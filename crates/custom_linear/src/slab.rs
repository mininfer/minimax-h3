#[cfg(doc)]
use crate::{QuantWeightSource, apply_linear};
use crate::{CustomLinearBackend, SlabSegment, SlabSliceSpec, Upload2dSpec};
use burn::{backend::Dispatch, module::Param, nn::Linear, tensor::Tensor};
use std::{fmt, fs::File, sync::Arc};

/// Scoped GPU residency group (`MTLResidencySet` on Apple Metal) keeping a model's weight slabs
/// wired/resident in unified memory while alive and releasing residency automatically on `Drop`.
#[derive(Clone, Default)]
pub struct WeightResidencyGroup {
    #[cfg(all(target_vendor = "apple", feature = "metal"))]
    pub(crate) inner: Arc<crate::metal::MetalResidencyGroup>,
    pub(crate) slabs: Arc<std::sync::Mutex<Vec<SharedWeightSlab>>>,
}

impl WeightResidencyGroup {
    /// Creates an empty [`WeightResidencyGroup`] backed by a fresh `MTLResidencySet` on Apple Metal.
    pub fn new() -> Self {
        Self::default()
    }

    /// Commits all registered weight buffers to the GPU residency set and requests active residency.
    pub fn activate(&self) {
        #[cfg(all(target_vendor = "apple", feature = "metal"))]
        self.inner.activate();
    }

    /// Clears retained slab references on this group.
    pub fn release_locks(&self) {
        if let Ok(mut list) = self.slabs.lock() {
            list.clear();
        }
    }
}

/// Returns `Some(recommendedMaxWorkingSetSize)` in bytes when the default Apple GPU supports
/// `MTLGPUFamily::Metal4` (`StorageModePrivate` slabs + `MTLResidencySet`), or `None` otherwise.
pub fn metal4_working_set_budget() -> Option<usize> {
    #[cfg(all(target_vendor = "apple", feature = "metal"))]
    {
        crate::metal::metal4_working_set_budget()
    }
    #[cfg(not(all(target_vendor = "apple", feature = "metal")))]
    {
        None
    }
}

struct PrefetchWorkerState {
    tasks: std::collections::VecDeque<(usize, usize)>,
    shutdown: bool,
}

type PrefetchWorkerSync = Arc<(std::sync::Mutex<PrefetchWorkerState>, std::sync::Condvar)>;
type PrefetchWorkerSlot = (PrefetchWorkerSync, Option<std::thread::JoinHandle<()>>);

/// Persistent 4-thread CPU page prefetcher touching 1 byte per 16 KB page of upcoming unwired
/// [`SharedWeightSlab`]s in parallel with GPU execution to hide XNU VM decompression.
pub struct SlabPrefetcher {
    workers: Vec<PrefetchWorkerSlot>,
    slabs: Vec<SharedWeightSlab>,
}

impl SlabPrefetcher {
    const NUM_WORKERS: usize = 4;
    const PAGE_BYTES: usize = 16_384;

    /// Spawns up to 4 persistent background worker threads bound to unwired CPU-mapped `Shared`
    /// `slabs` (`slabs[idx]` routed to worker `idx % 4`), skipping worker threads entirely when all
    /// slabs are wired in `MTLResidencySet`, use `StorageModePrivate` GPU memory, or `slabs` is empty.
    pub fn new(slabs: Vec<SharedWeightSlab>) -> Self {
        if slabs.is_empty()
            || slabs
                .iter()
                .all(|s| !matches!(s.shared_region(), Some((_, _, false))))
        {
            return Self {
                workers: Vec::new(),
                slabs: Vec::new(),
            };
        }
        let mut workers = Vec::with_capacity(Self::NUM_WORKERS);
        for _ in 0..Self::NUM_WORKERS {
            let pair = Arc::new((
                std::sync::Mutex::new(PrefetchWorkerState {
                    tasks: std::collections::VecDeque::with_capacity(16),
                    shutdown: false,
                }),
                std::sync::Condvar::new(),
            ));
            let pair_cl = pair.clone();
            let handle = std::thread::spawn(move || {
                let (lock, cvar) = &*pair_cl;
                loop {
                    let (addr, len) = {
                        let mut q = lock.lock().unwrap();
                        while q.tasks.is_empty() && !q.shutdown {
                            q = cvar.wait(q).unwrap();
                        }
                        if q.shutdown {
                            return;
                        }
                        q.tasks.pop_front().unwrap()
                    };
                    let mut acc = 0u8;
                    let mut off = 0usize;
                    while off < len {
                        acc ^= unsafe { std::ptr::read_volatile((addr + off) as *const u8) };
                        off += Self::PAGE_BYTES;
                    }
                    std::hint::black_box(acc);
                }
            });
            workers.push((pair, Some(handle)));
        }
        Self { workers, slabs }
    }

    /// Promotes slabs into XNU's active page queue in reverse (`N-1 ..= 0`) order across 4 threads
    /// (`1` thread per `MTLBuffer` to avoid `vm_object_lock` contention), leaving early layers at
    /// the head of MRU right before Step 1 begins.
    pub fn warm_mru_sync(&self) {
        let n = self.slabs.len();
        if n == 0 {
            return;
        }
        std::thread::scope(|s| {
            for lane in 0..Self::NUM_WORKERS.min(n) {
                let slabs_ref = &self.slabs;
                s.spawn(move || {
                    let mut acc = 0u8;
                    for idx in (0..n).rev() {
                        if idx % Self::NUM_WORKERS != lane {
                            continue;
                        }
                        if let Some((addr, len, false)) = slabs_ref[idx].shared_region() {
                            let mut off = 0usize;
                            while off < len {
                                acc ^= unsafe { std::ptr::read_volatile((addr + off) as *const u8) };
                                off += Self::PAGE_BYTES;
                            }
                        }
                    }
                    std::hint::black_box(acc);
                });
            }
        });
    }

    /// Assigns the entire `slabs[idx]` (`vm_object`) to worker `idx % NUM_WORKERS` so 4 distinct
    /// weight slabs decompress in parallel across 4 cores with zero intra-buffer XNU `vm_object_lock` contention.
    pub fn request(&self, idx: usize) {
        let Some(slab) = self.slabs.get(idx) else {
            return;
        };
        let Some((base_addr, total_bytes, false)) = slab.shared_region() else {
            return;
        };
        if total_bytes == 0 {
            return;
        }
        let w = idx % Self::NUM_WORKERS;
        let job = (base_addr, total_bytes);
        let (lock, cvar) = &*self.workers[w].0;
        if let Ok(mut q) = lock.lock()
            && !q.tasks.contains(&job)
        {
            while q.tasks.len() >= 16 {
                q.tasks.pop_front();
            }
            q.tasks.push_back(job);
            cvar.notify_one();
        }
    }
}

impl Drop for SlabPrefetcher {
    fn drop(&mut self) {
        for (pair, _) in &self.workers {
            let (lock, cvar) = &**pair;
            if let Ok(mut q) = lock.lock() {
                q.tasks.clear();
                q.shutdown = true;
                cvar.notify_all();
            }
        }
        for (_, handle_opt) in &mut self.workers {
            if let Some(h) = handle_opt.take() {
                let _ = h.join();
            }
        }
    }
}

impl fmt::Debug for SlabPrefetcher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SlabPrefetcher")
            .field("num_slabs", &self.slabs.len())
            .finish()
    }
}

impl fmt::Debug for WeightResidencyGroup {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WeightResidencyGroup").finish()
    }
}

pub(crate) struct SlabInitSource {
    pub(crate) nocache_file: Option<Arc<File>>,
    pub(crate) fallback_bytes: Arc<dyn AsRef<[u8]> + Send + Sync>,
    pub(crate) segments: Vec<SlabSegment>,
    pub(crate) residency: Option<WeightResidencyGroup>,
    pub(crate) private_gpu: bool,
}

pub(crate) struct SharedWeightSlabInner {
    pub(crate) total_bytes: usize,
    pub(crate) private_gpu: bool,
    pub(crate) init: std::sync::Mutex<Option<SlabInitSource>>,
    pub(crate) bg_wait: (std::sync::Mutex<bool>, std::sync::Condvar),
    #[cfg(all(target_vendor = "apple", feature = "metal"))]
    pub(crate) pending_private: std::sync::Mutex<Option<crate::metal::PendingPrivateUpload>>,
    pub(crate) lazy_tags: std::sync::Mutex<Vec<u64>>,
    #[cfg(all(target_vendor = "apple", feature = "metal"))]
    pub(crate) realized: std::sync::OnceLock<crate::metal::RealizedSlab>,
}

impl Drop for SharedWeightSlabInner {
    fn drop(&mut self) {
        #[cfg(all(target_vendor = "apple", feature = "metal"))]
        crate::metal::unregister_private_slab_tags(&self.lazy_tags);
    }
}

/// Opaque thread-safe handle to a `CubeCL` Metal device for background `StorageModePrivate` slab uploads.
#[derive(Clone)]
pub struct MetalDeviceSeed {
    #[cfg(all(target_vendor = "apple", feature = "metal"))]
    pub(crate) inner: crate::metal::MetalDeviceSeedInner,
}

impl MetalDeviceSeed {
    /// Opens an upload queue on the Metal device that will consume the weights.
    pub fn for_device(device: &burn::tensor::Device) -> Option<Self> {
        #[cfg(all(target_vendor = "apple", feature = "metal"))]
        if let burn_dispatch::DispatchDevice::Cube(cube @ cubecl::Device::Metal(_)) =
            device.as_dispatch()
        {
            let client = cube.client();
            let id = client
                .properties()
                .identity
                .physical
                .as_ref()?
                .registry_entry_id?;
            return crate::metal::MetalDeviceSeedInner::for_registry_id(id.get())
                .map(|inner| Self { inner });
        }
        #[cfg(not(all(target_vendor = "apple", feature = "metal")))]
        let _ = device;
        None
    }
}

/// Multi-parameter unified-memory slab packing checkpoint tensors into a dedicated `MTLBuffer`
/// (`256`-byte aligned sub-ranges) populated via parallel `F_NOCACHE` `pread`, dropping backing
/// file/mmap references immediately once realized.
#[derive(Clone)]
pub struct SharedWeightSlab {
    pub(crate) inner: Arc<SharedWeightSlabInner>,
}

impl SharedWeightSlab {
    /// Returns the total byte span covered by this slab.
    pub fn total_bytes(&self) -> usize {
        self.inner.total_bytes
    }

    /// Returns `true` if `[byte_offset .. byte_offset + byte_len]` is element-aligned and fits
    /// within [`Self::total_bytes`].
    pub fn can_slice(&self, byte_offset: usize, byte_len: usize, elem_size: usize) -> bool {
        elem_size > 0
            && byte_offset.is_multiple_of(elem_size)
            && byte_offset
                .checked_add(byte_len)
                .is_some_and(|end| end <= self.inner.total_bytes)
    }

    /// Attempts to map `path` (`0 .. page_floor(file_len)`) directly into a zero-copy unified-memory
    /// `MTLBuffer` (`MAP_PRIVATE` + `newBufferWithBytesNoCopy`) registered with `residency` when
    /// `aligned_len <= max_bytes` and supported by the default Metal 4 GPU.
    pub fn try_from_mmap_file(
        path: &std::path::Path,
        max_bytes: usize,
        residency: Option<WeightResidencyGroup>,
    ) -> Option<Self> {
        #[cfg(all(target_vendor = "apple", feature = "metal"))]
        {
            crate::metal::try_mmap_zero_copy_slab(path, max_bytes, residency)
        }
        #[cfg(not(all(target_vendor = "apple", feature = "metal")))]
        {
            let _ = (path, max_bytes, residency);
            None
        }
    }

    /// Pre-uploads a `private_gpu` slab into `StorageModePrivate` GPU memory on a background thread
    /// using its own dedicated DMA `MTLCommandQueue` without touching `CubeCL` compute state.
    pub fn realize_private_with_seed(&self, seed: &MetalDeviceSeed) {
        #[cfg(all(target_vendor = "apple", feature = "metal"))]
        {
            crate::metal::realize_private_on_device(&seed.inner, &self.inner);
        }
        #[cfg(not(all(target_vendor = "apple", feature = "metal")))]
        {
            let _ = seed;
        }
    }

    /// Streams a batch of `private_gpu` slabs into `StorageModePrivate` GPU memory across an
    /// 8-slot `128 MiB` host staging ring with an asynchronous completion reaper so NVMe `pread`
    /// never stalls on GPU compute command buffers or slab boundaries.
    pub fn realize_private_batch_with_seed(slabs: &[Self], seed: &MetalDeviceSeed) {
        #[cfg(all(target_vendor = "apple", feature = "metal"))]
        {
            crate::metal::realize_private_batch_on_device(&seed.inner, slabs);
        }
        #[cfg(not(all(target_vendor = "apple", feature = "metal")))]
        {
            let _ = (slabs, seed);
        }
    }

    /// Streams a batch of `private_gpu` slabs into `StorageModePrivate` GPU memory using dedicated
    /// `pread` workers and a private 4-slot staging ring so concurrent foreground GGUF staging never
    /// contends on global I/O or staging locks, stopping cleanly before the next slab if `stop` is set.
    pub fn realize_private_batch_direct_with_seed(
        slabs: &[Self],
        seed: &MetalDeviceSeed,
        io_threads: usize,
        stop: &std::sync::atomic::AtomicBool,
    ) {
        #[cfg(all(target_vendor = "apple", feature = "metal"))]
        {
            crate::metal::realize_private_batch_direct_on_device(&seed.inner, slabs, io_threads, stop);
        }
        #[cfg(not(all(target_vendor = "apple", feature = "metal")))]
        {
            let _ = (slabs, seed, io_threads, stop);
        }
    }

    /// Marks whether a background batch DMA worker owns uploading this slab; clearing wakes any
    /// foreground consumer waiting on completion without stealing the slab's `init` source.
    pub fn set_bg_pending(&self, pending: bool) {
        let (lock, cvar) = &self.inner.bg_wait;
        let mut guard = lock.lock().unwrap();
        *guard = pending;
        if !pending {
            cvar.notify_all();
        }
    }

    /// Stable pointer identity of the underlying slab allocation for deduplication across block descriptors.
    pub fn ptr_id(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }

    /// Releases cached host-staging `MTLBuffer`s used during `StorageModePrivate` DMA uploads.
    pub fn clear_staging_pool() {
        #[cfg(all(target_vendor = "apple", feature = "metal"))]
        crate::metal::clear_slab_staging_pool_pub();
    }

    pub(crate) fn shared_region(&self) -> Option<(usize, usize, bool)> {
        #[cfg(all(target_vendor = "apple", feature = "metal"))]
        {
            self.inner.realized.get().and_then(|r| r.shared_region())
        }
        #[cfg(not(all(target_vendor = "apple", feature = "metal")))]
        {
            None
        }
    }
}

impl fmt::Debug for SharedWeightSlab {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedWeightSlab")
            .field("total_bytes", &self.inner.total_bytes)
            .finish()
    }
}

/// Builder accumulating 256-byte-aligned tensor ranges into one [`SharedWeightSlab`].
pub struct SlabBuilder {
    nocache_file: Option<Arc<File>>,
    fallback_bytes: Arc<dyn AsRef<[u8]> + Send + Sync>,
    residency: Option<WeightResidencyGroup>,
    private_gpu: bool,
    cursor: usize,
    segments: Vec<SlabSegment>,
}

impl SlabBuilder {
    const ALIGN: usize = 256;

    /// Creates an empty [`SlabBuilder`] sourcing segments from `nocache_file` (when available on
    /// Unix) or `fallback_bytes`.
    pub fn new(
        nocache_file: Option<Arc<File>>,
        fallback_bytes: Arc<dyn AsRef<[u8]> + Send + Sync>,
    ) -> Self {
        Self {
            nocache_file,
            fallback_bytes,
            residency: None,
            private_gpu: false,
            cursor: 0,
            segments: Vec::with_capacity(8),
        }
    }

    /// Associates this slab with an optional [`WeightResidencyGroup`] so its `MTLBuffer` is wired
    /// when [`WeightResidencyGroup::activate`] is called.
    pub fn with_residency(mut self, residency: Option<WeightResidencyGroup>) -> Self {
        self.residency = residency;
        self
    }

    /// Uploads slab contents into `MTLResourceStorageModePrivate` GPU memory via pipelined
    /// `MTLBlitCommandEncoder` DMA so read-only `Linear` weights consume zero CPU `RSS` and
    /// bypass macOS anonymous VM compression. Only use for slabs consumed via [`apply_linear`].
    pub fn with_private_gpu(mut self, private_gpu: bool) -> Self {
        self.private_gpu = private_gpu;
        self
    }

    /// Reserves a 256-byte-aligned slot of `len` bytes sourced from `src_offset` and returns `dst_offset`.
    pub fn push(&mut self, src_offset: usize, len: usize) -> usize {
        let dst_offset = self.cursor.next_multiple_of(Self::ALIGN);
        self.segments.push(SlabSegment {
            src_offset,
            dst_offset,
            len,
        });
        self.cursor = dst_offset + len;
        dst_offset
    }

    /// Reserves a 256-byte-aligned slot of `len` bytes (`len` even), copying the second half
    /// `[src_offset + len/2 .. src_offset + len]` before the first half `[src_offset .. src_offset + len/2]`
    /// (converting Diffusers `[value; gate]` SwiGLU weights into `[gate; up]` order with zero CPU copy).
    pub fn push_swapped_halves(&mut self, src_offset: usize, len: usize) -> usize {
        let half = len / 2;
        let dst_offset = self.cursor.next_multiple_of(Self::ALIGN);
        self.segments.push(SlabSegment {
            src_offset: src_offset + half,
            dst_offset,
            len: half,
        });
        self.segments.push(SlabSegment {
            src_offset,
            dst_offset: dst_offset + half,
            len: len - half,
        });
        self.cursor = dst_offset + len;
        dst_offset
    }

    /// Returns the unrounded byte cursor accumulated across all pushed segments so far.
    pub fn total_bytes(&self) -> usize {
        self.cursor
    }

    /// Returns `true` if no segments have been pushed to this builder.
    pub fn is_empty(&self) -> bool {
        self.segments.is_empty()
    }

    /// Finalizes segment layout (rounding capacity up to a 4096-byte page multiple) and returns an
    /// unrealized [`SharedWeightSlab`] registered with any configured [`WeightResidencyGroup`].
    pub fn finish(self) -> SharedWeightSlab {
        let total_bytes = self.cursor.max(Self::ALIGN).next_multiple_of(4096);
        let residency_keep = self.residency.clone();
        let slab = SharedWeightSlab {
            inner: Arc::new(SharedWeightSlabInner {
                total_bytes,
                private_gpu: self.private_gpu,
                init: std::sync::Mutex::new(Some(SlabInitSource {
                    nocache_file: self.nocache_file,
                    fallback_bytes: self.fallback_bytes,
                    segments: self.segments,
                    residency: self.residency,
                    private_gpu: self.private_gpu,
                })),
                bg_wait: (std::sync::Mutex::new(false), std::sync::Condvar::new()),
                #[cfg(all(target_vendor = "apple", feature = "metal"))]
                pending_private: std::sync::Mutex::new(None),
                lazy_tags: std::sync::Mutex::new(Vec::new()),
                #[cfg(all(target_vendor = "apple", feature = "metal"))]
                realized: std::sync::OnceLock::new(),
            }),
        };
        if let Some(rg) = residency_keep
            && let Ok(mut list) = rg.slabs.lock()
        {
            list.push(slab.clone());
        }
        slab
    }
}

/// Uploads a 1D `[len]` parameter directly from an `Arc`-backed byte range matching `seed.dtype()`.
pub fn upload_1d_from_arc(
    seed: &Tensor<1>,
    len: usize,
    bytes: Arc<dyn AsRef<[u8]> + Send + Sync>,
    offset: usize,
    byte_len: usize,
) -> Tensor<1> {
    let spec = Upload2dSpec {
        bytes,
        offset,
        len: byte_len,
        rows: 1,
        cols: len,
    };
    Tensor::<2>::from_dispatch(Dispatch::custom_upload_2d(seed.clone().into_dispatch(), spec))
        .reshape([len])
}

/// Uploads a PyTorch `[d_out, d_in]` `Linear` directly into Metal unified memory from an `Arc`-backed
/// byte range (`Mmap`) with zero intermediate CPU buffer allocations and zero stream-flush stalls.
pub fn load_col_linear_from_arc(
    seed_w: &Tensor<1>,
    d_in: usize,
    d_out: usize,
    bytes: Arc<dyn AsRef<[u8]> + Send + Sync>,
    w_offset: usize,
    w_byte_len: usize,
    bias_opt: Option<(&Tensor<1>, usize, usize)>,
) -> Linear {
    let w_spec = Upload2dSpec {
        bytes: bytes.clone(),
        offset: w_offset,
        len: w_byte_len,
        rows: d_out,
        cols: d_in,
    };
    let w_2d = Tensor::<2>::from_dispatch(Dispatch::custom_upload_2d(
        seed_w.clone().into_dispatch(),
        w_spec,
    ));
    let weight = Param::from_tensor(w_2d.transpose())
        .save_mapper(|t| t.transpose())
        .load_mapper(|t| t.transpose());
    let bias = bias_opt.map(|(seed_b, b_off, b_len)| {
        Param::from_tensor(upload_1d_from_arc(seed_b, d_out, bytes, b_off, b_len))
    });
    Linear { weight, bias }
}

impl SharedWeightSlab {
    /// Eagerly realizes this slab's dedicated `MTLBuffer` (via parallel `F_NOCACHE` `pread` on Metal)
    /// when slices are consumed through [`QuantWeightSource::with_resident_slab`] rather than [`Self::tensor_2d`].
    pub fn realize(&self, seed_f32: &Tensor<1>) {
        let first_seg = self
            .inner
            .init
            .lock()
            .ok()
            .and_then(|g| g.as_ref().and_then(|s| s.segments.first().copied()));
        if let Some(seg) = first_seg
            && seg.len >= 4
        {
            let _ = self
                .tensor_2d(seed_f32, seg.src_offset, 0, 4, 1, 1)
                .into_data();
        }
    }

    /// Extracts a `[rows, cols]` `Tensor<2>` view from `dst_offset` within this shared slab.
    pub fn tensor_2d(
        &self,
        seed: &Tensor<1>,
        src_offset: usize,
        dst_offset: usize,
        byte_len: usize,
        rows: usize,
        cols: usize,
    ) -> Tensor<2> {
        let spec = SlabSliceSpec {
            slab: self.clone(),
            src_offset,
            dst_offset,
            len: byte_len,
            rows,
            cols,
        };
        Tensor::<2>::from_dispatch(Dispatch::custom_slab_2d(seed.clone().into_dispatch(), spec))
    }

    /// Extracts a 1D `[len]` `Tensor<1>` view from `dst_offset` within this shared slab.
    pub fn tensor_1d(
        &self,
        seed: &Tensor<1>,
        src_offset: usize,
        dst_offset: usize,
        byte_len: usize,
        len: usize,
    ) -> Tensor<1> {
        self.tensor_2d(seed, src_offset, dst_offset, byte_len, 1, len)
            .reshape([len])
    }

    /// Constructs a `LinearLayout::Col` [`Linear`] backed by sub-ranges of this shared slab.
    #[allow(clippy::too_many_arguments)]
    pub fn load_col_linear(
        &self,
        seed_w: &Tensor<1>,
        d_in: usize,
        d_out: usize,
        w_src_offset: usize,
        w_dst_offset: usize,
        w_byte_len: usize,
        bias_opt: Option<(&Tensor<1>, usize, usize, usize)>,
    ) -> Linear {
        let w_2d = self.tensor_2d(seed_w, w_src_offset, w_dst_offset, w_byte_len, d_out, d_in);
        let weight = Param::from_tensor(w_2d.transpose())
            .save_mapper(|t| t.transpose())
            .load_mapper(|t| t.transpose());
        let bias = bias_opt.map(|(seed_b, b_src, b_dst, b_len)| {
            Param::from_tensor(self.tensor_1d(seed_b, b_src, b_dst, b_len, d_out))
        });
        Linear { weight, bias }
    }
}
