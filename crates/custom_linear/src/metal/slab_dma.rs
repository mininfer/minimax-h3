use super::WeightBuffer;
use burn::tensor::Shape;
use burn_cubecl::{ops::numeric::empty_device_contiguous_dtype, tensor::CubeTensor};
use cubecl::{client::Client, server::Handle};
use cubecl_metal::compute::MetalServer;
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{
    MTLAllocation, MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus,
    MTLCommandEncoder, MTLCommandQueue, MTLDevice, MTLGPUFamily, MTLResidencySet,
    MTLResidencySetDescriptor, MTLResource, MTLResourceOptions,
};
use std::{
    collections::HashMap,
    fs::File,
    os::unix::fs::FileExt,
    sync::{
        Arc, Condvar, Mutex, OnceLock, RwLock,
        atomic::{AtomicBool, Ordering},
    },
};

struct MmapRegion {
    ptr: *mut core::ffi::c_void,
    map_len: usize,
}

unsafe impl Send for MmapRegion {}
unsafe impl Sync for MmapRegion {}

impl Drop for MmapRegion {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.map_len > 0 {
            unsafe extern "C" {
                fn munmap(addr: *mut core::ffi::c_void, len: usize) -> i32;
            }
            unsafe {
                let _ = munmap(self.ptr, self.map_len);
            }
        }
    }
}

pub(crate) struct MmapZeroCopyBuffer {
    // Field declaration order guarantees `buf` (`MTLBuffer`) drops BEFORE `region` calls `munmap`.
    buf: WeightBuffer,
    region: MmapRegion,
}

impl MmapZeroCopyBuffer {
    fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.region.ptr as *const u8, self.region.map_len) }
    }
}

struct MmapOwnerBytes(Arc<MmapZeroCopyBuffer>);

impl AsRef<[u8]> for MmapOwnerBytes {
    fn as_ref(&self) -> &[u8] {
        self.0.as_bytes()
    }
}

#[derive(Clone)]
struct ExternalSliceEntry {
    buf: Option<WeightBuffer>,
    lazy_private: Option<std::sync::Weak<crate::SharedWeightSlabInner>>,
    byte_offset: usize,
    byte_len: usize,
    align_256: bool,
    mmap_owner: Option<Arc<MmapZeroCopyBuffer>>,
}

type PrivateSliceMap = RwLock<HashMap<u64, ExternalSliceEntry>>;
static PRIVATE_SLAB_SLICES: OnceLock<PrivateSliceMap> = OnceLock::new();
static HAS_UNALIGNED_MMAP: AtomicBool = AtomicBool::new(false);
static RESOLVER_INIT: OnceLock<()> = OnceLock::new();

type RawSlabTagMap = Mutex<HashMap<(usize, usize, usize), (u64, Handle)>>;
static RAW_SLAB_TAG_CACHE: OnceLock<RawSlabTagMap> = OnceLock::new();

fn lookup_private_slab_slice(tag_gpu_addr: u64) -> Option<ExternalSliceEntry> {
    let map = PRIVATE_SLAB_SLICES.get()?;
    map.read().ok()?.get(&tag_gpu_addr).cloned()
}

pub(super) fn ensure_external_resolver_registered() {
    RESOLVER_INIT.get_or_init(|| {
        cubecl_metal::set_external_buffer_resolver(resolve_external_for_cubecl);
    });
}

fn resolve_external_for_cubecl(
    mtl_device: &ProtocolObject<dyn MTLDevice>,
    tag_gpu_addr: u64,
) -> Option<(Retained<ProtocolObject<dyn MTLBuffer>>, u64)> {
    let entry = lookup_private_slab_slice(tag_gpu_addr)?;
    let eff_off = if entry.align_256 {
        entry.byte_offset & !255usize
    } else {
        entry.byte_offset
    } as u64;
    if let Some(ref b) = entry.buf {
        return Some((b.0.clone(), eff_off));
    }
    let slab_inner = entry.lazy_private.as_ref()?.upgrade()?;
    match realize_lazy_private_on_device(mtl_device, &slab_inner) {
        RealizedSlab::Private { buf, .. } => Some((buf.0.clone(), eff_off)),
        RealizedSlab::Mmap { owner, .. } => Some((owner.buf.0.clone(), eff_off)),
        RealizedSlab::Shared { .. } => None,
    }
}

pub(super) fn lookup_unaligned_elem_rem(client: &Client, handle: &Handle, elem_sz: usize) -> u32 {
    if !HAS_UNALIGNED_MMAP.load(Ordering::Relaxed) || elem_sz == 0 {
        return 0;
    }
    let Ok(res) = client.get_resource::<MetalServer>(handle.clone()) else {
        return 0;
    };
    let buf_ref = res.resource().buffer();
    if buf_ref.length() != 256 {
        return 0;
    }
    let tag_addr = buf_ref.gpuAddress();
    drop(res);
    let Some(entry) = lookup_private_slab_slice(tag_addr) else {
        return 0;
    };
    if entry.align_256 && entry.byte_offset.is_multiple_of(elem_sz) {
        ((entry.byte_offset & 255usize) / elem_sz) as u32
    } else {
        0
    }
}

pub(super) fn alloc_external_tag_handle(client: &Client) -> Option<(Handle, u64)> {
    ensure_external_resolver_registered();
    let tag_h = client.memory_dedicated_allocation((), |()| client.empty(256));
    let res = client.get_resource::<MetalServer>(tag_h.clone()).ok()?;
    let tag_addr = res.resource().buffer().gpuAddress();
    drop(res);
    Some((tag_h, tag_addr))
}

pub(super) fn set_external_tag_slice(
    tag_addr: u64,
    buf: WeightBuffer,
    byte_offset: usize,
    byte_len: usize,
) {
    let map = PRIVATE_SLAB_SLICES.get_or_init(|| RwLock::new(HashMap::new()));
    if let Ok(mut guard) = map.write() {
        guard.insert(
            tag_addr,
            ExternalSliceEntry {
                buf: Some(buf),
                lazy_private: None,
                byte_offset,
                byte_len,
                align_256: false,
                mmap_owner: None,
            },
        );
    }
}


fn purge_raw_tag_cache_addrs(addrs: &[u64]) {
    if addrs.is_empty() {
        return;
    }
    if let Some(cache) = RAW_SLAB_TAG_CACHE.get()
        && let Ok(mut guard) = cache.lock()
    {
        guard.retain(|_, (addr, _)| !addrs.contains(addr));
    }
}

pub(crate) fn unregister_private_slab_tags(tags_mutex: &Mutex<Vec<u64>>) {
    if let Ok(list) = tags_mutex.lock() {
        if let Some(map) = PRIVATE_SLAB_SLICES.get()
            && let Ok(mut guard) = map.write()
        {
            for addr in list.iter() {
                guard.remove(addr);
            }
        }
        purge_raw_tag_cache_addrs(&list);
    }
}

pub(crate) enum RealizedSlab {
    Shared {
        handle: Handle,
        base_addr: usize,
        byte_len: usize,
        in_residency: AtomicBool,
    },
    Private {
        buf: WeightBuffer,
        tags: Mutex<Vec<u64>>,
    },
    Mmap {
        owner: Arc<MmapZeroCopyBuffer>,
        tags: Mutex<Vec<u64>>,
    },
}

impl RealizedSlab {
    pub(crate) fn shared_region(&self) -> Option<(usize, usize, bool)> {
        match self {
            RealizedSlab::Shared {
                base_addr,
                byte_len,
                in_residency,
                ..
            } if *base_addr != 0 && *byte_len != 0 => {
                Some((*base_addr, *byte_len, in_residency.load(Ordering::Acquire)))
            }
            _ => None,
        }
    }
}

impl Drop for RealizedSlab {
    fn drop(&mut self) {
        if let RealizedSlab::Private { tags, .. } | RealizedSlab::Mmap { tags, .. } = self
            && let Ok(list) = tags.get_mut()
        {
            if let Some(map) = PRIVATE_SLAB_SLICES.get()
                && let Ok(mut guard) = map.write()
            {
                for addr in list.iter() {
                    guard.remove(addr);
                }
            }
            purge_raw_tag_cache_addrs(list);
        }
    }
}

pub(crate) fn metal4_working_set_budget() -> Option<usize> {
    let dev = objc2_metal::MTLCreateSystemDefaultDevice()?;
    if !dev.supportsFamily(MTLGPUFamily::Metal4) {
        return None;
    }
    Some(dev.recommendedMaxWorkingSetSize() as usize)
}

#[derive(Clone, Copy)]
pub(super) enum IoChunk {
    Pread {
        file_off: u64,
        dst_addr: usize,
        len: usize,
    },
    Memcpy {
        src_addr: usize,
        dst_addr: usize,
        len: usize,
    },
}

struct IoBatchState {
    epoch: u64,
    file: Option<Arc<File>>,
    chunks: Vec<IoChunk>,
    next_idx: usize,
    completed_chunks: usize,
}

struct IoWorkerPool {
    submit_lock: Mutex<()>,
    state: Mutex<IoBatchState>,
    work_cv: Condvar,
    done_cv: Condvar,
}

static IO_POOL: OnceLock<Arc<IoWorkerPool>> = OnceLock::new();

fn io_worker_pool() -> &'static Arc<IoWorkerPool> {
    IO_POOL.get_or_init(|| {
        let pool = Arc::new(IoWorkerPool {
            submit_lock: Mutex::new(()),
            state: Mutex::new(IoBatchState {
                epoch: 0,
                file: None,
                chunks: Vec::new(),
                next_idx: 0,
                completed_chunks: 0,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });
        for _ in 0..8 {
            let p = pool.clone();
            std::thread::spawn(move || {
                loop {
                    let (file_opt, chunk) = {
                        let mut st = p.state.lock().unwrap();
                        while st.next_idx >= st.chunks.len() {
                            st = p.work_cv.wait(st).unwrap();
                        }
                        let idx = st.next_idx;
                        st.next_idx += 1;
                        (st.file.clone(), st.chunks[idx])
                    };
                    match chunk {
                        IoChunk::Pread {
                            file_off,
                            dst_addr,
                            len,
                        } => {
                            if let Some(f) = file_opt {
                                let dst = unsafe {
                                    std::slice::from_raw_parts_mut(dst_addr as *mut u8, len)
                                };
                                f.read_exact_at(dst, file_off)
                                    .expect("checkpoint pread failed");
                            }
                        }
                        IoChunk::Memcpy {
                            src_addr,
                            dst_addr,
                            len,
                        } => unsafe {
                            std::ptr::copy_nonoverlapping(
                                src_addr as *const u8,
                                dst_addr as *mut u8,
                                len,
                            );
                        },
                    }
                    let mut st = p.state.lock().unwrap();
                    st.completed_chunks += 1;
                    if st.completed_chunks >= st.chunks.len() {
                        p.done_cv.notify_all();
                    }
                }
            });
        }
        pool
    })
}

pub(super) fn run_io_chunks(file: Option<Arc<File>>, chunks: Vec<IoChunk>) {
    if chunks.is_empty() {
        return;
    }
    if chunks.len() == 1 {
        match chunks[0] {
            IoChunk::Pread {
                file_off,
                dst_addr,
                len,
            } => {
                if let Some(f) = file {
                    let dst = unsafe { std::slice::from_raw_parts_mut(dst_addr as *mut u8, len) };
                    let _ = f.read_exact_at(dst, file_off);
                }
            }
            IoChunk::Memcpy {
                src_addr,
                dst_addr,
                len,
            } => unsafe {
                std::ptr::copy_nonoverlapping(
                    src_addr as *const u8,
                    dst_addr as *mut u8,
                    len,
                );
            },
        }
        return;
    }
    let pool = io_worker_pool();
    let _submit_guard = pool.submit_lock.lock().unwrap();
    let mut st = pool.state.lock().unwrap();
    while st.completed_chunks < st.chunks.len() {
        st = pool.done_cv.wait(st).unwrap();
    }
    st.epoch = st.epoch.wrapping_add(1);
    let total = chunks.len();
    st.file = file;
    st.chunks = chunks;
    st.next_idx = 0;
    st.completed_chunks = 0;
    pool.work_cv.notify_all();
    while st.completed_chunks < total {
        st = pool.done_cv.wait(st).unwrap();
    }
    st.file = None;
    st.chunks.clear();
    st.next_idx = 0;
    st.completed_chunks = 0;
}

/// Uploads `[spec.rows, spec.cols]` bytes directly from `spec.bytes[spec.offset..]` into a dedicated
/// unified-memory `MTLBuffer` across up to 4 worker threads, eliminating CPU `Vec<u8>` intermediates.
pub(crate) fn try_upload_2d(seed: &CubeTensor, spec: &crate::Upload2dSpec) -> Option<CubeTensor> {
    if !matches!(seed.device, cubecl::Device::Metal(_)) {
        return None;
    }
    let elem_sz = seed.dtype.size();
    let expected_len = spec.rows.checked_mul(spec.cols)?.checked_mul(elem_sz)?;
    if expected_len != spec.len {
        return None;
    }
    let raw = spec
        .bytes
        .as_ref()
        .as_ref()
        .get(spec.offset..spec.offset.checked_add(spec.len)?)?;

    let client = seed.client.clone();
    if spec.len == 0 {
        return Some(empty_device_contiguous_dtype(
            client,
            seed.device.clone(),
            Shape::new([spec.rows, spec.cols]),
            seed.dtype,
        ));
    }

    let handle = client.memory_dedicated_allocation((), |()| client.empty(spec.len));
    let res = client.get_resource::<MetalServer>(handle.clone()).ok()?;
    let dst_base = res.resource().buffer().contents().as_ptr() as usize;
    let src_base = raw.as_ptr() as usize;
    let total_len = spec.len;

    if total_len >= 8 * 1024 * 1024 {
        let step = total_len.div_ceil(4);
        let mut chunks = Vec::with_capacity(4);
        let mut off = 0usize;
        while off < total_len {
            let n = (total_len - off).min(step);
            chunks.push(IoChunk::Memcpy {
                src_addr: src_base + off,
                dst_addr: dst_base + off,
                len: n,
            });
            off += n;
        }
        run_io_chunks(None, chunks);
    } else {
        unsafe {
            std::ptr::copy_nonoverlapping(src_base as *const u8, dst_base as *mut u8, total_len);
        }
    }
    drop(res);

    Some(CubeTensor::new_contiguous(
        client,
        seed.device.clone(),
        Shape::new([spec.rows, spec.cols]),
        handle,
        seed.dtype,
    ))
}

#[derive(Default)]
struct MetalResidencyInner {
    device: Option<Retained<ProtocolObject<dyn MTLDevice>>>,
    sets: Vec<Retained<ProtocolObject<dyn MTLResidencySet>>>,
    buffers: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
}

unsafe impl Send for MetalResidencyInner {}
unsafe impl Sync for MetalResidencyInner {}

#[derive(Default)]
pub(crate) struct MetalResidencyGroup {
    state: Mutex<MetalResidencyInner>,
}

impl MetalResidencyGroup {
    pub(crate) fn register_buffer(&self, buf: Retained<ProtocolObject<dyn MTLBuffer>>) {
        let mut st = self.state.lock().unwrap();
        if st.device.is_none() {
            st.device = Some(buf.device());
        }
        st.buffers.push(buf);
    }

    pub(crate) fn activate(&self) {
        let mut st = self.state.lock().unwrap();
        if st.buffers.is_empty() {
            for rset in &st.sets {
                rset.requestResidency();
            }
            return;
        }
        let Some(dev) = st.device.clone() else {
            return;
        };
        let desc = MTLResidencySetDescriptor::new();
        unsafe {
            desc.setInitialCapacity(st.buffers.len());
        }
        let Ok(rset) = dev.newResidencySetWithDescriptor_error(&desc) else {
            return;
        };
        for buf in &st.buffers {
            let alloc: &ProtocolObject<dyn MTLAllocation> = buf.as_ref();
            rset.addAllocation(alloc);
        }
        rset.commit();
        cubecl_metal::attach_residency_set(&dev, &rset);
        rset.requestResidency();
        st.buffers.clear();
        st.sets.push(rset);
    }
}

impl Drop for MetalResidencyGroup {
    fn drop(&mut self) {
        if let Ok(mut st) = self.state.lock() {
            if !st.sets.is_empty() {
                let dev_opt = st.device.take();
                for rset in st.sets.drain(..) {
                    if let Some(ref dev) = dev_opt {
                        cubecl_metal::detach_residency_set(dev, &rset);
                    }
                    rset.endResidency();
                }
            }
            st.buffers.clear();
        }
    }
}

const SLAB_STAGE_COUNT: usize = 8;
const SLAB_STAGE_CAP: usize = 128 * 1024 * 1024;
const SLAB_IO_CHUNK: usize = 16 * 1024 * 1024;

struct StageBuffers([Retained<ProtocolObject<dyn MTLBuffer>>; SLAB_STAGE_COUNT]);
unsafe impl Send for StageBuffers {}
unsafe impl Sync for StageBuffers {}
static STAGING_SAFE: OnceLock<Mutex<HashMap<usize, Arc<Mutex<StageBuffers>>>>> = OnceLock::new();

pub(crate) struct PendingPrivateUpload {
    priv_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    last_cmd: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    residency: Option<crate::WeightResidencyGroup>,
}
unsafe impl Send for PendingPrivateUpload {}

fn alloc_stage_ring(
    mtl_device: &ProtocolObject<dyn MTLDevice>,
) -> Option<[Retained<ProtocolObject<dyn MTLBuffer>>; SLAB_STAGE_COUNT]> {
    let mut vec = Vec::with_capacity(SLAB_STAGE_COUNT);
    for _ in 0..SLAB_STAGE_COUNT {
        vec.push(mtl_device.newBufferWithLength_options(
            SLAB_STAGE_CAP,
            MTLResourceOptions::StorageModeShared,
        )?);
    }
    vec.try_into().ok()
}

fn finish_pending_private(
    pending: PendingPrivateUpload,
) -> Option<Retained<ProtocolObject<dyn MTLBuffer>>> {
    if let Some(last_cmd) = pending.last_cmd {
        last_cmd.waitUntilCompleted();
        if last_cmd.status() == MTLCommandBufferStatus::Error {
            return None;
        }
    }
    if let Some(ref rg) = pending.residency {
        rg.inner.register_buffer(pending.priv_buf.clone());
    }
    Some(pending.priv_buf)
}

fn clear_slab_staging_pool() {
    if let Some(pool) = STAGING_SAFE.get()
        && let Ok(mut guard) = pool.lock()
    {
        guard.clear();
    }
}

pub(crate) fn clear_slab_staging_pool_pub() {
    clear_slab_staging_pool();
}

#[derive(Clone, Copy)]
struct BlitPiece {
    src_off: usize,
    stage_off: usize,
    dst_off: usize,
    len: usize,
}

fn build_slab_blit_batches(segments: &mut [crate::SlabSegment]) -> Vec<Vec<BlitPiece>> {
    segments.sort_unstable_by_key(|s| s.src_offset);
    let mut batches: Vec<Vec<BlitPiece>> = Vec::new();
    let mut cur_batch: Vec<BlitPiece> = Vec::new();
    let mut cur_stage_off = 0usize;

    for seg in segments.iter() {
        let mut rem = seg.len;
        let mut seg_pos = 0usize;
        while rem > 0 {
            let room = SLAB_STAGE_CAP - cur_stage_off;
            if room == 0 {
                batches.push(std::mem::take(&mut cur_batch));
                cur_stage_off = 0;
                continue;
            }
            let take = rem.min(room);
            cur_batch.push(BlitPiece {
                src_off: seg.src_offset + seg_pos,
                stage_off: cur_stage_off,
                dst_off: seg.dst_offset + seg_pos,
                len: take,
            });
            cur_stage_off = (cur_stage_off + take)
                .next_multiple_of(256)
                .min(SLAB_STAGE_CAP);
            seg_pos += take;
            rem -= take;
        }
    }
    if !cur_batch.is_empty() {
        batches.push(cur_batch);
    }
    batches
}

fn fill_slab_stage_buffer(
    stage_buf: &ProtocolObject<dyn MTLBuffer>,
    ops: &[BlitPiece],
    init: &crate::SlabInitSource,
) {
    let stage_base = stage_buf.contents().as_ptr() as usize;
    if let Some(ref f) = init.nocache_file {
        let mut chunks = Vec::with_capacity(ops.len() * 2);
        for op in ops {
            let mut off = 0usize;
            while off < op.len {
                let n = (op.len - off).min(SLAB_IO_CHUNK);
                chunks.push(IoChunk::Pread {
                    file_off: (op.src_off + off) as u64,
                    dst_addr: stage_base + op.stage_off + off,
                    len: n,
                });
                off += n;
            }
        }
        run_io_chunks(Some(f.clone()), chunks);
    } else {
        let backing: &[u8] = init.fallback_bytes.as_ref().as_ref();
        let mut chunks = Vec::with_capacity(ops.len() * 2);
        for op in ops {
            if let Some(raw) = backing.get(op.src_off..op.src_off + op.len) {
                let src_ptr = raw.as_ptr() as usize;
                let mut off = 0usize;
                while off < op.len {
                    let n = (op.len - off).min(SLAB_IO_CHUNK);
                    chunks.push(IoChunk::Memcpy {
                        src_addr: src_ptr + off,
                        dst_addr: stage_base + op.stage_off + off,
                        len: n,
                    });
                    off += n;
                }
            }
        }
        run_io_chunks(None, chunks);
    }
}

fn fill_slab_stage_buffer_direct(
    stage_buf: &ProtocolObject<dyn MTLBuffer>,
    ops: &[BlitPiece],
    init: &crate::SlabInitSource,
    io_threads: usize,
) {
    let stage_base = stage_buf.contents().as_ptr() as usize;
    let workers = io_threads.clamp(1, 4);
    if let Some(ref f) = init.nocache_file {
        let mut chunks = Vec::with_capacity(ops.len() * 2);
        for op in ops {
            let mut off = 0usize;
            while off < op.len {
                let n = (op.len - off).min(SLAB_IO_CHUNK);
                chunks.push((
                    (op.src_off + off) as u64,
                    stage_base + op.stage_off + off,
                    n,
                ));
                off += n;
            }
        }
        if chunks.len() <= 1 || workers == 1 {
            for (file_off, dst_addr, len) in chunks {
                let dst = unsafe { std::slice::from_raw_parts_mut(dst_addr as *mut u8, len) };
                f.read_exact_at(dst, file_off)
                    .expect("checkpoint direct pread failed");
            }
        } else {
            let cursor = std::sync::atomic::AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..workers.min(chunks.len()) {
                    let f_ref = f;
                    let chunks_ref = &chunks;
                    let cur_ref = &cursor;
                    s.spawn(move || {
                        loop {
                            let idx = cur_ref.fetch_add(1, Ordering::Relaxed);
                            if idx >= chunks_ref.len() {
                                break;
                            }
                            let (file_off, dst_addr, len) = chunks_ref[idx];
                            let dst =
                                unsafe { std::slice::from_raw_parts_mut(dst_addr as *mut u8, len) };
                            f_ref
                                .read_exact_at(dst, file_off)
                                .expect("checkpoint direct pread failed");
                        }
                    });
                }
            });
        }
    } else {
        let backing: &[u8] = init.fallback_bytes.as_ref().as_ref();
        for op in ops {
            if let Some(raw) = backing.get(op.src_off..op.src_off + op.len) {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        raw.as_ptr(),
                        (stage_base + op.stage_off) as *mut u8,
                        op.len,
                    );
                }
            }
        }
    }
}

pub(crate) fn realize_private_batch_direct_on_device(
    seed: &MetalDeviceSeedInner,
    slabs: &[crate::SharedWeightSlab],
    io_threads: usize,
    stop: &AtomicBool,
) {
    if slabs.is_empty() || stop.load(Ordering::Relaxed) {
        return;
    }
    let mtl_device: &ProtocolObject<dyn MTLDevice> = seed.dev.as_ref();
    let queue: &ProtocolObject<dyn MTLCommandQueue> = seed.queue.as_ref();
    const DIRECT_SLOTS: usize = 4;
    let mut stage_vec = Vec::with_capacity(DIRECT_SLOTS);
    for _ in 0..DIRECT_SLOTS {
        let Some(s) = mtl_device.newBufferWithLength_options(
            SLAB_STAGE_CAP,
            MTLResourceOptions::StorageModeShared,
        ) else {
            return;
        };
        stage_vec.push(s);
    }
    let stages: [Retained<ProtocolObject<dyn MTLBuffer>>; DIRECT_SLOTS] =
        match stage_vec.try_into() {
            Ok(arr) => arr,
            Err(_) => return,
        };

    std::thread::scope(|scope| {
        let (tx, rx) = std::sync::mpsc::channel::<crate::SharedWeightSlab>();
        let reaper = scope.spawn(move || {
            while let Ok(slab) = rx.recv() {
                realize_private_on_device(seed, &slab.inner);
                slab.set_bg_pending(false);
            }
        });

        let mut in_flight: [Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>; DIRECT_SLOTS] =
            std::array::from_fn(|_| None);
        let mut slot_cursor = 0usize;

        for slab in slabs {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            if !slab.inner.private_gpu || slab.inner.realized.get().is_some() {
                continue;
            }
            let mut init_guard = slab.inner.init.lock().unwrap();
            if slab.inner.realized.get().is_some()
                || slab.inner.pending_private.lock().unwrap().is_some()
            {
                continue;
            }
            let Some(mut init) = init_guard.take() else {
                continue;
            };

            let Some(priv_buf) = mtl_device.newBufferWithLength_options(
                slab.inner.total_bytes,
                MTLResourceOptions::StorageModePrivate,
            ) else {
                *init_guard = Some(init);
                continue;
            };

            let batches = build_slab_blit_batches(&mut init.segments);
            let mut last_cmd: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>> = None;
            let mut failed = false;

            for batch in &batches {
                let slot = slot_cursor & (DIRECT_SLOTS - 1);
                slot_cursor += 1;
                if let Some(prev) = in_flight[slot].take() {
                    prev.waitUntilCompleted();
                    if prev.status() == MTLCommandBufferStatus::Error {
                        failed = true;
                        break;
                    }
                }
                let st_buf: &ProtocolObject<dyn MTLBuffer> = stages[slot].as_ref();
                fill_slab_stage_buffer_direct(st_buf, batch, &init, io_threads);

                let Some(cmd) = queue.commandBuffer() else {
                    failed = true;
                    break;
                };
                let Some(blit) = cmd.blitCommandEncoder() else {
                    failed = true;
                    break;
                };
                for op in batch {
                    unsafe {
                        blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                            st_buf,
                            op.stage_off,
                            &priv_buf,
                            op.dst_off,
                            op.len,
                        );
                    }
                }
                blit.endEncoding();
                cmd.commit();
                last_cmd = Some(cmd.clone());
                in_flight[slot] = Some(cmd);
            }

            if failed {
                panic!("StorageModePrivate direct batch DMA blit failed on Metal 4 device");
            }

            *slab.inner.pending_private.lock().unwrap() = Some(PendingPrivateUpload {
                priv_buf,
                last_cmd,
                residency: init.residency.take(),
            });
            drop(init_guard);
            let _ = tx.send(slab.clone());
        }

        drop(tx);
        let _ = reaper.join();
        for cmd_opt in &mut in_flight {
            if let Some(cmd) = cmd_opt.take() {
                cmd.waitUntilCompleted();
            }
        }
    });
}

#[derive(Clone)]
pub(crate) struct MetalDeviceSeedInner {
    dev: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
}
unsafe impl Send for MetalDeviceSeedInner {}
unsafe impl Sync for MetalDeviceSeedInner {}

impl MetalDeviceSeedInner {
    pub(crate) fn for_registry_id(id: u64) -> Option<Self> {
        let dev = cubecl_metal::device::all_devices()
            .into_iter()
            .find(|dev| dev.registryID() == id)?;
        if !dev.supportsFamily(MTLGPUFamily::Metal4) {
            return None;
        }
        let queue = dev.newCommandQueue()?;
        Some(Self { dev, queue })
    }
}

fn realize_lazy_private_on_device<'a>(
    mtl_device: &ProtocolObject<dyn MTLDevice>,
    inner: &'a crate::SharedWeightSlabInner,
) -> &'a RealizedSlab {
    if inner.realized.get().is_none() {
        let (lock, cvar) = &inner.bg_wait;
        let mut pending = lock.lock().unwrap();
        while *pending && inner.realized.get().is_none() {
            pending = cvar.wait(pending).unwrap();
        }
    }
    inner.realized.get_or_init(|| {
        let (pending_opt, mut init_opt) = {
            let mut ig = inner.init.lock().unwrap();
            let p = inner.pending_private.lock().unwrap().take();
            let i = if p.is_none() { ig.take() } else { None };
            (p, i)
        };
        if let Some(pending) = pending_opt
            && let Some(priv_buf) = finish_pending_private(pending)
        {
            return RealizedSlab::Private {
                buf: WeightBuffer(priv_buf),
                tags: Mutex::new(Vec::with_capacity(8)),
            };
        }
        if let Some(ref mut init) = init_opt
            && let Some(priv_buf) =
                upload_slab_to_private_buffer(mtl_device, None, init, inner.total_bytes)
        {
            return RealizedSlab::Private {
                buf: WeightBuffer(priv_buf),
                tags: Mutex::new(Vec::with_capacity(8)),
            };
        }
        panic!("StorageModePrivate lazy slab upload failed on Metal 4 device");
    })
}

pub(crate) fn realize_private_on_device(
    seed: &MetalDeviceSeedInner,
    inner: &crate::SharedWeightSlabInner,
) {
    if !inner.private_gpu || inner.realized.get().is_some() {
        return;
    }
    let _ = inner.realized.get_or_init(|| {
        let (pending_opt, mut init_opt) = {
            let mut ig = inner.init.lock().unwrap();
            let p = inner.pending_private.lock().unwrap().take();
            let i = if p.is_none() { ig.take() } else { None };
            (p, i)
        };
        if let Some(pending) = pending_opt
            && let Some(priv_buf) = finish_pending_private(pending)
        {
            return RealizedSlab::Private {
                buf: WeightBuffer(priv_buf),
                tags: Mutex::new(Vec::new()),
            };
        }
        if let Some(ref mut init) = init_opt
            && let Some(priv_buf) = upload_slab_to_private_buffer(
                &seed.dev,
                Some(&seed.queue),
                init,
                inner.total_bytes,
            )
        {
            return RealizedSlab::Private {
                buf: WeightBuffer(priv_buf),
                tags: Mutex::new(Vec::new()),
            };
        }
        panic!("StorageModePrivate slab upload failed on Metal 4 device");
    });
}

pub(crate) fn realize_private_batch_on_device(
    seed: &MetalDeviceSeedInner,
    slabs: &[crate::SharedWeightSlab],
) {
    if slabs.is_empty() {
        return;
    }
    let mtl_device: &ProtocolObject<dyn MTLDevice> = seed.dev.as_ref();
    let queue: &ProtocolObject<dyn MTLCommandQueue> = seed.queue.as_ref();
    let dev_key = (mtl_device as *const ProtocolObject<dyn MTLDevice>).cast::<()>() as usize;

    let dev_stages_arc = {
        let pool = STAGING_SAFE.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = pool.lock().unwrap();
        if let Some(sb) = guard.get(&dev_key) {
            Some(sb.clone())
        } else if let Some(ring) = alloc_stage_ring(mtl_device) {
            let entry = Arc::new(Mutex::new(StageBuffers(ring)));
            guard.insert(dev_key, entry.clone());
            Some(entry)
        } else {
            None
        }
    };
    let mut pooled_guard = dev_stages_arc
        .as_ref()
        .and_then(|arc| arc.try_lock().ok());
    let temp_ring;
    let stages: &[Retained<ProtocolObject<dyn MTLBuffer>>; SLAB_STAGE_COUNT] =
        if let Some(ref mut g) = pooled_guard {
            &g.0
        } else if let Some(r) = alloc_stage_ring(mtl_device) {
            temp_ring = r;
            &temp_ring
        } else {
            for s in slabs {
                realize_private_on_device(seed, &s.inner);
            }
            return;
        };

    std::thread::scope(|scope| {
        let (tx, rx) = std::sync::mpsc::channel::<crate::SharedWeightSlab>();
        let reaper = scope.spawn(move || {
            while let Ok(slab) = rx.recv() {
                realize_private_on_device(seed, &slab.inner);
                slab.set_bg_pending(false);
            }
        });

        let mut in_flight: [Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>; SLAB_STAGE_COUNT] =
            std::array::from_fn(|_| None);
        let mut slot_cursor = 0usize;

        for slab in slabs {
            if !slab.inner.private_gpu || slab.inner.realized.get().is_some() {
                continue;
            }
            let mut init_guard = slab.inner.init.lock().unwrap();
            if slab.inner.realized.get().is_some()
                || slab.inner.pending_private.lock().unwrap().is_some()
            {
                continue;
            }
            let Some(mut init) = init_guard.take() else {
                continue;
            };

            let Some(priv_buf) = mtl_device.newBufferWithLength_options(
                slab.inner.total_bytes,
                MTLResourceOptions::StorageModePrivate,
            ) else {
                *init_guard = Some(init);
                continue;
            };

            let batches = build_slab_blit_batches(&mut init.segments);
            let mut last_cmd: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>> = None;
            let mut failed = false;

            for batch in &batches {
                let slot = slot_cursor & (SLAB_STAGE_COUNT - 1);
                slot_cursor += 1;
                if let Some(prev) = in_flight[slot].take() {
                    prev.waitUntilCompleted();
                    if prev.status() == MTLCommandBufferStatus::Error {
                        failed = true;
                        break;
                    }
                }
                let st_buf: &ProtocolObject<dyn MTLBuffer> = stages[slot].as_ref();
                fill_slab_stage_buffer(st_buf, batch, &init);

                let Some(cmd) = queue.commandBuffer() else {
                    failed = true;
                    break;
                };
                let Some(blit) = cmd.blitCommandEncoder() else {
                    failed = true;
                    break;
                };
                for op in batch {
                    unsafe {
                        blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                            st_buf,
                            op.stage_off,
                            &priv_buf,
                            op.dst_off,
                            op.len,
                        );
                    }
                }
                blit.endEncoding();
                cmd.commit();
                last_cmd = Some(cmd.clone());
                in_flight[slot] = Some(cmd);
            }

            if failed {
                panic!("StorageModePrivate batch DMA blit failed on Metal 4 device");
            }

            *slab.inner.pending_private.lock().unwrap() = Some(PendingPrivateUpload {
                priv_buf,
                last_cmd,
                residency: init.residency.take(),
            });
            drop(init_guard);
            let _ = tx.send(slab.clone());
        }

        drop(tx);
        let _ = reaper.join();
        for cmd_opt in &mut in_flight {
            if let Some(cmd) = cmd_opt.take() {
                cmd.waitUntilCompleted();
            }
        }
    });
}

fn upload_slab_to_private_buffer(
    mtl_device: &ProtocolObject<dyn MTLDevice>,
    reuse_queue: Option<&Retained<ProtocolObject<dyn MTLCommandQueue>>>,
    init: &mut crate::SlabInitSource,
    total_bytes: usize,
) -> Option<Retained<ProtocolObject<dyn MTLBuffer>>> {
    let priv_buf = mtl_device
        .newBufferWithLength_options(total_bytes, MTLResourceOptions::StorageModePrivate)?;
    let dev_key = (mtl_device as *const ProtocolObject<dyn MTLDevice>).cast::<()>() as usize;
    let owned_queue;
    let queue: &ProtocolObject<dyn MTLCommandQueue> = match reuse_queue {
        Some(q) => q.as_ref(),
        None => {
            owned_queue = mtl_device.newCommandQueue()?;
            owned_queue.as_ref()
        }
    };

    let dev_stages_arc = {
        let pool = STAGING_SAFE.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = pool.lock().unwrap();
        if let Some(sb) = guard.get(&dev_key) {
            Some(sb.clone())
        } else if let Some(ring) = alloc_stage_ring(mtl_device) {
            let entry = Arc::new(Mutex::new(StageBuffers(ring)));
            guard.insert(dev_key, entry.clone());
            Some(entry)
        } else {
            None
        }
    };
    let mut pooled_guard = dev_stages_arc
        .as_ref()
        .and_then(|arc| arc.try_lock().ok());
    let temp_ring;
    let stages: &[Retained<ProtocolObject<dyn MTLBuffer>>; SLAB_STAGE_COUNT] =
        if let Some(ref mut g) = pooled_guard {
            &g.0
        } else {
            temp_ring = alloc_stage_ring(mtl_device)?;
            &temp_ring
        };

    let batches = build_slab_blit_batches(&mut init.segments);
    if batches.is_empty() {
        if let Some(ref rg) = init.residency {
            rg.inner.register_buffer(priv_buf.clone());
        }
        return Some(priv_buf);
    }

    let mut in_flight: [Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>; SLAB_STAGE_COUNT] =
        std::array::from_fn(|_| None);
    let mut last_cmd: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>> = None;

    for (bi, batch) in batches.iter().enumerate() {
        let slot = bi & (SLAB_STAGE_COUNT - 1);
        if let Some(prev) = in_flight[slot].take() {
            prev.waitUntilCompleted();
            if prev.status() == MTLCommandBufferStatus::Error {
                return None;
            }
        }
        let st_buf: &ProtocolObject<dyn MTLBuffer> = stages[slot].as_ref();
        fill_slab_stage_buffer(st_buf, batch, init);

        let cmd = queue.commandBuffer()?;
        let blit = cmd.blitCommandEncoder()?;
        for op in batch {
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    st_buf,
                    op.stage_off,
                    &priv_buf,
                    op.dst_off,
                    op.len,
                );
            }
        }
        blit.endEncoding();
        cmd.commit();
        last_cmd = Some(cmd.clone());
        in_flight[slot] = Some(cmd);
    }

    for cmd_opt in &mut in_flight {
        if let Some(cmd) = cmd_opt.take() {
            cmd.waitUntilCompleted();
            if cmd.status() == MTLCommandBufferStatus::Error {
                return None;
            }
        }
    }
    if let Some(cmd) = last_cmd
        && cmd.status() == MTLCommandBufferStatus::Error
    {
        return None;
    }

    if let Some(ref rg) = init.residency {
        rg.inner.register_buffer(priv_buf.clone());
    }
    Some(priv_buf)
}

fn realize_slab_on_metal<'a>(
    client: &Client,
    mtl_device: Option<&Retained<ProtocolObject<dyn MTLDevice>>>,
    seed_handle: Option<&Handle>,
    inner: &'a crate::SharedWeightSlabInner,
) -> &'a RealizedSlab {
    if inner.realized.get().is_none() {
        let (lock, cvar) = &inner.bg_wait;
        let mut pending = lock.lock().unwrap();
        while *pending && inner.realized.get().is_none() {
            pending = cvar.wait(pending).unwrap();
        }
    }
    inner.realized.get_or_init(|| {
        let (pending_opt, mut init_opt) = {
            let mut ig = inner.init.lock().unwrap();
            let p = inner.pending_private.lock().unwrap().take();
            let i = if p.is_none() { ig.take() } else { None };
            (p, i)
        };
        if let Some(pending) = pending_opt
            && let Some(priv_buf) = finish_pending_private(pending)
        {
            return RealizedSlab::Private {
                buf: WeightBuffer(priv_buf),
                tags: Mutex::new(Vec::with_capacity(8)),
            };
        }
        if let Some(ref mut init) = init_opt
            && init.private_gpu
        {
            let dev_opt = mtl_device
                .cloned()
                .or_else(|| {
                    let sh = seed_handle?;
                    let seed_res = client.get_resource::<MetalServer>(sh.clone()).ok()?;
                    Some(seed_res.resource().buffer().device())
                })
                .or_else(|| objc2_metal::MTLCreateSystemDefaultDevice());
            if let Some(dev) = dev_opt
                && let Some(priv_buf) =
                    upload_slab_to_private_buffer(&dev, None, init, inner.total_bytes)
            {
                return RealizedSlab::Private {
                    buf: WeightBuffer(priv_buf),
                    tags: Mutex::new(Vec::with_capacity(8)),
                };
            }
        }

        let h = client.memory_dedicated_allocation((), |()| client.empty(inner.total_bytes));
        let mut base_addr = 0usize;
        let mut in_res = false;
        if let (Ok(res), Some(mut init)) = (client.get_resource::<MetalServer>(h.clone()), init_opt)
        {
            let mtl_buf = res.resource().retained();
            let dst_base = mtl_buf.contents().as_ptr() as usize;
            base_addr = dst_base;
            init.segments.sort_unstable_by_key(|s| s.src_offset);

            if let Some(ref f) = init.nocache_file {
                const CHUNK: usize = 8 * 1024 * 1024;
                let mut chunks = Vec::with_capacity(init.segments.len() * 4);
                for seg in &init.segments {
                    let mut off = 0usize;
                    while off < seg.len {
                        let n = (seg.len - off).min(CHUNK);
                        chunks.push(IoChunk::Pread {
                            file_off: (seg.src_offset + off) as u64,
                            dst_addr: dst_base + seg.dst_offset + off,
                            len: n,
                        });
                        off += n;
                    }
                }
                run_io_chunks(Some(f.clone()), chunks);
            } else {
                let backing: &[u8] = init.fallback_bytes.as_ref().as_ref();
                const CHUNK: usize = 8 * 1024 * 1024;
                let mut chunks = Vec::with_capacity(init.segments.len() * 2);
                for seg in &init.segments {
                    if let Some(raw) = backing.get(seg.src_offset..seg.src_offset + seg.len) {
                        let src_ptr = raw.as_ptr() as usize;
                        let mut off = 0usize;
                        while off < seg.len {
                            let n = (seg.len - off).min(CHUNK);
                            chunks.push(IoChunk::Memcpy {
                                src_addr: src_ptr + off,
                                dst_addr: dst_base + seg.dst_offset + off,
                                len: n,
                            });
                            off += n;
                        }
                    }
                }
                run_io_chunks(None, chunks);
            }
            if let Some(ref rg) = init.residency {
                in_res = true;
                rg.inner.register_buffer(mtl_buf);
            }
        }
        RealizedSlab::Shared {
            handle: h,
            base_addr,
            byte_len: inner.total_bytes,
            in_residency: AtomicBool::new(in_res),
        }
    })
}

pub(super) fn slab_raw_byte_handle(
    client: &Client,
    seed_handle: &Handle,
    slab: &crate::SharedWeightSlab,
    dst_offset: usize,
    len: usize,
) -> Option<Handle> {
    ensure_external_resolver_registered();
    let inner = &slab.inner;
    let end_off = dst_offset.checked_add(len)?;
    if end_off > inner.total_bytes {
        return None;
    }

    let cache_key = (slab.ptr_id(), dst_offset, len);
    if let Some(cache) = RAW_SLAB_TAG_CACHE.get()
        && let Ok(guard) = cache.lock()
        && let Some((_, h)) = guard.get(&cache_key)
    {
        return Some(h.clone());
    }

    match realize_slab_on_metal(client, None, Some(seed_handle), inner) {
        RealizedSlab::Shared {
            handle: base_handle,
            ..
        } => {
            let tail_bytes = inner.total_bytes - end_off;
            Some(
                base_handle
                    .clone()
                    .offset_start(dst_offset as u64)
                    .offset_end(tail_bytes as u64),
            )
        }
        RealizedSlab::Private { buf, tags } => {
            let (tag_h, tag_addr) = alloc_external_tag_handle(client)?;
            set_external_tag_slice(tag_addr, buf.clone(), dst_offset, len);
            tags.lock().unwrap().push(tag_addr);
            let cache = RAW_SLAB_TAG_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
            if let Ok(mut guard) = cache.lock() {
                guard.insert(cache_key, (tag_addr, tag_h.clone()));
            }
            Some(tag_h)
        }
        RealizedSlab::Mmap { owner, tags } => {
            let (tag_h, tag_addr) = alloc_external_tag_handle(client)?;
            let map = PRIVATE_SLAB_SLICES.get_or_init(|| RwLock::new(HashMap::new()));
            map.write().unwrap().insert(
                tag_addr,
                ExternalSliceEntry {
                    buf: Some(owner.buf.clone()),
                    lazy_private: None,
                    byte_offset: dst_offset,
                    byte_len: len,
                    align_256: false,
                    mmap_owner: Some(owner.clone()),
                },
            );
            tags.lock().unwrap().push(tag_addr);
            let cache = RAW_SLAB_TAG_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
            if let Ok(mut guard) = cache.lock() {
                guard.insert(cache_key, (tag_addr, tag_h.clone()));
            }
            Some(tag_h)
        }
    }
}

pub(crate) fn try_mmap_zero_copy_slab(
    path: &std::path::Path,
    max_bytes: usize,
    residency: Option<crate::WeightResidencyGroup>,
) -> Option<crate::SharedWeightSlab> {
    use std::os::unix::io::AsRawFd;

    if std::env::var_os("MINIMAX_NO_ZERO_COPY").is_some() {
        return None;
    }
    let file = File::open(path).ok()?;
    let file_len = usize::try_from(file.metadata().ok()?.len()).ok()?;

    unsafe extern "C" {
        fn sysconf(name: i32) -> isize;
        fn mmap(
            addr: *mut core::ffi::c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut core::ffi::c_void;
    }
    let raw_page = unsafe { sysconf(29) }; // _SC_PAGESIZE on Darwin
    let page_size = if raw_page >= 4096 {
        raw_page as usize
    } else {
        16_384
    };
    let aligned_len = (file_len / page_size) * page_size;
    if aligned_len < page_size || aligned_len > max_bytes {
        return None;
    }

    let dev = objc2_metal::MTLCreateSystemDefaultDevice()?;
    if !dev.supportsFamily(MTLGPUFamily::Metal4) || aligned_len > dev.maxBufferLength() as usize {
        return None;
    }

    const PROT_READ_WRITE: i32 = 0x01 | 0x02;
    const MAP_PRIVATE_FLAG: i32 = 0x0002;
    let map_failed = !0usize as *mut core::ffi::c_void;
    let ptr = unsafe {
        mmap(
            core::ptr::null_mut(),
            aligned_len,
            PROT_READ_WRITE,
            MAP_PRIVATE_FLAG,
            file.as_raw_fd(),
            0,
        )
    };
    drop(file);
    if ptr.is_null() || ptr == map_failed {
        return None;
    }
    let region = MmapRegion {
        ptr,
        map_len: aligned_len,
    };

    #[repr(transparent)]
    struct NilDeallocator(*const core::ffi::c_void);
    unsafe impl objc2::Encode for NilDeallocator {
        const ENCODING: objc2::Encoding = objc2::Encoding::Block;
    }

    let mtl_buf: Option<Retained<ProtocolObject<dyn MTLBuffer>>> = unsafe {
        objc2::msg_send![
            &*dev,
            newBufferWithBytesNoCopy: ptr,
            length: aligned_len,
            options: MTLResourceOptions::StorageModeShared,
            deallocator: NilDeallocator(core::ptr::null())
        ]
    };
    let mtl_buf = mtl_buf?;

    if std::env::var_os("MINIMAX_ZC_NO_RESIDENCY").is_none()
        && let Some(ref rg) = residency
    {
        rg.inner.register_buffer(mtl_buf.clone());
    }
    let owner = Arc::new(MmapZeroCopyBuffer {
        buf: WeightBuffer(mtl_buf),
        region,
    });
    let fallback_bytes: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(MmapOwnerBytes(owner.clone()));
    let realized = OnceLock::new();
    let _ = realized.set(RealizedSlab::Mmap {
        owner,
        tags: Mutex::new(Vec::with_capacity(64)),
    });

    let residency_keep = residency.clone();
    let slab = crate::SharedWeightSlab {
        inner: Arc::new(crate::SharedWeightSlabInner {
            total_bytes: aligned_len,
            private_gpu: false,
            init: Mutex::new(Some(crate::SlabInitSource {
                nocache_file: None,
                fallback_bytes,
                segments: Vec::new(),
                residency,
                private_gpu: false,
            })),
            bg_wait: (Mutex::new(false), std::sync::Condvar::new()),
            pending_private: Mutex::new(None),
            lazy_tags: Mutex::new(Vec::new()),
            realized,
        }),
    };
    if let Some(rg) = residency_keep
        && let Ok(mut list) = rg.slabs.lock()
    {
        list.push(slab.clone());
    }
    Some(slab)
}

pub(crate) fn materialize_external_weight_if_needed(weight: CubeTensor) -> CubeTensor {
    let Some(map) = PRIVATE_SLAB_SLICES.get() else {
        return weight;
    };
    if map.read().map_or(true, |g| g.is_empty()) {
        return weight;
    }
    let Ok(res) = weight.client.get_resource::<MetalServer>(weight.handle.clone()) else {
        return weight;
    };
    let buf_ref = res.resource().buffer();
    if buf_ref.length() != 256 {
        return weight;
    }
    let tag_addr = buf_ref.gpuAddress();
    drop(res);
    let Some(entry) = lookup_private_slab_slice(tag_addr) else {
        return weight;
    };
    let Some(owner) = entry.mmap_owner else {
        return weight;
    };
    let dims = weight.meta.shape();
    let strides = weight.meta.strides();
    if dims.len() != 2 {
        return weight;
    }
    let (k, n) = (dims[0], dims[1]);
    let col_major = (k <= 1 || strides[0] == 1) && (n <= 1 || strides[1] >= k);
    let (phys_rows, phys_cols) = if col_major { (n, k) } else { (k, n) };
    let spec = crate::Upload2dSpec {
        bytes: Arc::new(MmapOwnerBytes(owner)),
        offset: entry.byte_offset,
        len: entry.byte_len,
        rows: phys_rows,
        cols: phys_cols,
    };
    let Some(uploaded) = try_upload_2d(&weight, &spec) else {
        return weight;
    };
    if col_major {
        let mut transposed = uploaded;
        transposed.meta.strides = vec![1, k].into();
        transposed.meta.shape = Shape::new([k, n]);
        transposed
    } else {
        uploaded
    }
}

/// Realizes a [`crate::SharedWeightSlab`] into a single dedicated `MTLBuffer` on first access
/// (either `StorageModePrivate` via pipelined DMA blit, zero-copy `Mmap`, or `StorageModeShared`
/// via `F_NOCACHE` parallel `pread`) and returns a zero-copy `[rows, cols]` sub-handle view.
pub(crate) fn try_slab_2d(seed: &CubeTensor, spec: &crate::SlabSliceSpec) -> Option<CubeTensor> {
    if !matches!(seed.device, cubecl::Device::Metal(_)) {
        return None;
    }
    ensure_external_resolver_registered();
    let elem_sz = seed.dtype.size();
    let expected_len = spec.rows.checked_mul(spec.cols)?.checked_mul(elem_sz)?;
    if expected_len != spec.len {
        return None;
    }
    let inner = &spec.slab.inner;
    let end_off = spec.dst_offset.checked_add(spec.len)?;
    if end_off > inner.total_bytes {
        return None;
    }

    let client = seed.client.clone();
    if spec.len == 0 {
        return Some(empty_device_contiguous_dtype(
            client,
            seed.device.clone(),
            Shape::new([spec.rows, spec.cols]),
            seed.dtype,
        ));
    }

    if inner.private_gpu && inner.realized.get().is_none() {
        let tag_h = client.memory_dedicated_allocation((), |()| client.empty(256));
        let res = client.get_resource::<MetalServer>(tag_h.clone()).ok()?;
        let tag_addr = res.resource().buffer().gpuAddress();
        drop(res);
        let map = PRIVATE_SLAB_SLICES.get_or_init(|| RwLock::new(HashMap::new()));
        map.write().unwrap().insert(
            tag_addr,
            ExternalSliceEntry {
                buf: None,
                lazy_private: Some(Arc::downgrade(&spec.slab.inner)),
                byte_offset: spec.dst_offset,
                byte_len: spec.len,
                align_256: false,
                mmap_owner: None,
            },
        );
        inner.lazy_tags.lock().unwrap().push(tag_addr);
        return Some(CubeTensor::new_contiguous(
            client,
            seed.device.clone(),
            Shape::new([spec.rows, spec.cols]),
            tag_h,
            seed.dtype,
        ));
    }

    let realized = realize_slab_on_metal(&client, None, Some(&seed.handle), inner);

    match realized {
        RealizedSlab::Shared {
            handle: base_handle,
            ..
        } => {
            let tail_bytes = inner.total_bytes - end_off;
            let sub_handle = base_handle
                .clone()
                .offset_start(spec.dst_offset as u64)
                .offset_end(tail_bytes as u64);
            Some(CubeTensor::new_contiguous(
                client,
                seed.device.clone(),
                Shape::new([spec.rows, spec.cols]),
                sub_handle,
                seed.dtype,
            ))
        }
        RealizedSlab::Private { buf, tags } => {
            let tag_h = client.memory_dedicated_allocation((), |()| client.empty(256));
            let res = client.get_resource::<MetalServer>(tag_h.clone()).ok()?;
            let tag_addr = res.resource().buffer().gpuAddress();
            drop(res);
            let map = PRIVATE_SLAB_SLICES.get_or_init(|| RwLock::new(HashMap::new()));
            map.write().unwrap().insert(
                tag_addr,
                ExternalSliceEntry {
                    buf: Some(buf.clone()),
                    lazy_private: None,
                    byte_offset: spec.dst_offset,
                    byte_len: spec.len,
                    align_256: false,
                    mmap_owner: None,
                },
            );
            tags.lock().unwrap().push(tag_addr);
            Some(CubeTensor::new_contiguous(
                client,
                seed.device.clone(),
                Shape::new([spec.rows, spec.cols]),
                tag_h,
                seed.dtype,
            ))
        }
        RealizedSlab::Mmap { owner, tags } => {
            if elem_sz == 0 || !spec.dst_offset.is_multiple_of(elem_sz) {
                return None;
            }
            if (spec.dst_offset & 255usize) != 0 {
                HAS_UNALIGNED_MMAP.store(true, Ordering::Relaxed);
            }
            let tag_h = client.memory_dedicated_allocation((), |()| client.empty(256));
            let res = client.get_resource::<MetalServer>(tag_h.clone()).ok()?;
            let tag_addr = res.resource().buffer().gpuAddress();
            drop(res);
            let map = PRIVATE_SLAB_SLICES.get_or_init(|| RwLock::new(HashMap::new()));
            map.write().unwrap().insert(
                tag_addr,
                ExternalSliceEntry {
                    buf: Some(owner.buf.clone()),
                    lazy_private: None,
                    byte_offset: spec.dst_offset,
                    byte_len: spec.len,
                    align_256: true,
                    mmap_owner: Some(owner.clone()),
                },
            );
            tags.lock().unwrap().push(tag_addr);
            Some(CubeTensor::new_contiguous(
                client,
                seed.device.clone(),
                Shape::new([spec.rows, spec.cols]),
                tag_h,
                seed.dtype,
            ))
        }
    }
}
