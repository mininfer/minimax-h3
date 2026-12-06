//! GGUF v3 reader and Burn [`ModuleStore`] implementation.
//!
//! Supports unquantized (`F32 = 0`, `F16 = 1`, `BF16 = 30`), legacy block-quantized (`Q5_0 = 6`,
//! `Q8_0 = 8`), and 256-element K-quant (`Q2_K = 10`, `Q3_K = 11`, `Q4_K = 12`, `Q5_K = 13`,
//! `Q6_K = 14`) tensors:
//! - **Shape & prefix normalization**: Strips optional `"model.diffusion_model."` prefixes,
//!   reverses little-endian GGUF dimension order (`ne[0..rank] -> shape[rank-1..=0]`) into standard
//!   PyTorch/Burn row-major order, and restores Comfy-GGUF shapes from
//!   `comfy.gguf.orig_shape.<name>` metadata when present.
//! - **Zero-copy & resident Metal paths**: Exposes 2D quantized weights directly as
//!   [`custom_linear::QuantWeightSource`] views via [`GgufStore::quant_weight`] (backed by `Mmap`
//!   and an optional Apple `F_NOCACHE` file descriptor for resident slab `pread`), while
//!   dequantizing 1D norms/biases, selective vocabulary rows ([`GgufStore::embedding`]), and
//!   fallback `ModuleStore` tensors in parallel on the CPU via [`dequantize_f32`].

use crate::model_store::PyTorchNormAdapter;
use crate::{DType, Device, Tensor, TensorData};
use anyhow::{Context, Result, bail, ensure};
use burn::store::{
    ApplyResult, ModuleAdapter, ModuleSnapshot, ModuleStore, StoreTensor, bridge, burn_pack::Error as PackError,
};
use burn::tensor::Shape;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).context("GGUF offset overflow")?;
        let b = self.data.get(self.pos..end).context("truncated GGUF")?;
        self.pos = end;
        Ok(b)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes(8)?.try_into()?))
    }

    fn string(&mut self) -> Result<String> {
        let n = usize::try_from(self.u64()?)?;
        Ok(std::str::from_utf8(self.bytes(n)?)?.to_owned())
    }

    fn value(&mut self, t: u32, depth: usize) -> Result<serde_json::Value> {
        ensure!(depth < 8, "GGUF metadata nesting too deep");
        Ok(match t {
            0 => self.bytes(1)?[0].into(),
            1 => (self.bytes(1)?[0] as i8).into(),
            2 => u16::from_le_bytes(self.bytes(2)?.try_into()?).into(),
            3 => i16::from_le_bytes(self.bytes(2)?.try_into()?).into(),
            4 => self.u32()?.into(),
            5 => (self.u32()? as i32).into(),
            6 => f32::from_bits(self.u32()?).into(),
            7 => (self.bytes(1)?[0] != 0).into(),
            8 => self.string()?.into(),
            9 => {
                let ty = self.u32()?;
                let n = usize::try_from(self.u64()?)?;
                ensure!(n <= self.data.len(), "invalid GGUF metadata array length");
                let mut arr = Vec::with_capacity(n);
                for _ in 0..n {
                    arr.push(self.value(ty, depth + 1)?);
                }
                arr.into()
            }
            10 => self.u64()?.into(),
            11 => (self.u64()? as i64).into(),
            12 => f64::from_bits(self.u64()?).into(),
            _ => bail!("unknown GGUF metadata type {t}"),
        })
    }
}

/// Parsed header metadata and byte location for a single tensor in a [`GgufStore`].
#[derive(Clone, Debug)]
pub struct GgufEntry {
    /// Logical PyTorch/Burn row-major shape (after reversing GGUF dimensions or applying `orig_shape`).
    pub shape: Vec<usize>,
    /// Raw GGUF `ggml_type` discriminant (`0` = `F32`, `1` = `F16`, `6` = `Q5_0`, `8` = `Q8_0`,
    /// `10..=14` = `Q2_K..=Q6_K`, `30` = `BF16`).
    pub ty: u32,
    /// Byte offset relative to [`GgufStore::data_base`].
    pub offset: usize,
    /// Total packed byte length of the tensor payload.
    pub bytes: usize,
}

fn block_spec(ty: u32) -> Result<(usize, usize)> {
    custom_linear::gguf::gguf_block_spec(ty).with_context(|| format!("unsupported GGUF tensor type {ty}"))
}

/// Dequantizes a sequence of complete GGUF blocks into FP32 host values.
pub fn dequantize_f32(data: &[u8], ty: u32) -> Result<Vec<f32>> {
    custom_linear::gguf::dequantize_f32(data, ty).map_err(anyhow::Error::msg)
}

struct MmapBytes(memmap2::Mmap);

impl AsRef<[u8]> for MmapBytes {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

struct GgufInner {
    staging: custom_linear::GgufStaging,
    map: Arc<MmapBytes>,
    nocache_file: Option<Arc<File>>,
    entries: HashMap<String, GgufEntry>,
    metadata: HashMap<String, serde_json::Value>,
    base: usize,
}

fn build_gguf_tensor(
    inner: Arc<GgufInner>,
    name: String,
    entry: GgufEntry,
    target_dtype: DType,
) -> StoreTensor {
    let shape = Shape::from(entry.shape.clone());
    let declared = shape.clone();
    bridge::deferred(name, target_dtype, shape, None, move || {
        let start = inner.base + entry.offset;
        let slice = &inner.map.0[start..start + entry.bytes];
        let vals = dequantize_f32(slice, entry.ty)
            .map_err(|e| PackError::ValidationError(e.to_string()))?;
        match target_dtype {
            DType::F32 => Ok(TensorData::new(vals, declared.clone())),
            DType::BF16 => {
                let bf: Vec<half::bf16> = vals.into_iter().map(half::bf16::from_f32).collect();
                Ok(TensorData::new(bf, declared.clone()))
            }
            DType::F16 => {
                let f16s: Vec<half::f16> = vals.into_iter().map(half::f16::from_f32).collect();
                Ok(TensorData::new(f16s, declared.clone()))
            }
            other => Err(PackError::ValidationError(format!(
                "unsupported GGUF target dtype {other:?}"
            ))),
        }
    })
    .into()
}

/// Burn [`ModuleStore`] backed by a memory-mapped GGUF v3 file.
pub struct GgufStore {
    inner: Arc<GgufInner>,
    target_dtype: DType,
    tensors: BTreeMap<String, StoreTensor>,
    adapter: Box<dyn ModuleAdapter>,
    allow_partial: bool,
}

impl GgufStore {
    /// Memory-maps a GGUF v3 checkpoint at `path`, parses metadata and tensor descriptors, and
    /// prepares deferred dequantization into `target_dtype` (`F32`, `BF16`, or `F16`).
    ///
    /// Advises `MADV_SEQUENTIAL` on Unix and opens an optional `F_NOCACHE` file descriptor on Apple
    /// platforms for direct slab population.
    ///
    /// # Errors
    ///
    /// Returns an error if `path` cannot be opened or mapped, does not begin with a valid GGUF v3
    /// header, contains duplicate or out-of-bounds tensor entries, or uses an unsupported tensor
    /// type or alignment.
    pub fn open(path: &Path, target_dtype: DType) -> Result<Self> {
        let f = File::open(path).with_context(|| format!("failed to open '{}'", path.display()))?;
        let map = unsafe { memmap2::Mmap::map(&f)? };
        let nocache_file = File::open(path).ok().map(|nf| {
            #[cfg(target_vendor = "apple")]
            unsafe {
                use std::os::unix::io::AsRawFd;
                let _ = libc::fcntl(nf.as_raw_fd(), libc::F_NOCACHE, 1);
            }
            Arc::new(nf)
        });
        #[cfg(unix)]
        if !map.is_empty() {
            unsafe {
                let _ = libc::madvise(
                    map.as_ptr() as *mut libc::c_void,
                    map.len(),
                    libc::MADV_SEQUENTIAL,
                );
            }
        }
        let mut r = Reader { data: &map, pos: 0 };
        ensure!(
            r.bytes(4)? == b"GGUF" && r.u32()? == 3,
            "expected GGUF version 3 in '{}'",
            path.display()
        );
        let count = r.u64()?;
        let nmeta = r.u64()?;
        let mut metadata = HashMap::new();
        for _ in 0..nmeta {
            let k = r.string()?;
            let t = r.u32()?;
            let v = r.value(t, 0)?;
            ensure!(metadata.insert(k, v).is_none(), "duplicate GGUF metadata");
        }

        let mut entries = HashMap::new();
        for _ in 0..count {
            let raw_name = r.string()?;
            let name = raw_name
                .strip_prefix("model.diffusion_model.")
                .unwrap_or(&raw_name)
                .to_owned();
            let rank = r.u32()?;
            ensure!(rank > 0 && rank <= 8, "invalid GGUF rank {rank}");
            let mut shape = Vec::with_capacity(rank as usize);
            for _ in 0..rank {
                shape.push(usize::try_from(r.u64()?)?);
            }
            shape.reverse();
            let ty = r.u32()?;
            let offset = usize::try_from(r.u64()?)?;
            if let Some(orig) = metadata
                .get(&format!("comfy.gguf.orig_shape.{raw_name}"))
                .or_else(|| metadata.get(&format!("comfy.gguf.orig_shape.{name}")))
            {
                shape = orig
                    .as_array()
                    .context("invalid comfy.gguf.orig_shape")?
                    .iter()
                    .map(|n| {
                        n.as_u64()
                            .context("invalid dimension")
                            .and_then(|v| Ok(usize::try_from(v)?))
                    })
                    .collect::<Result<_>>()?;
            }
            let numel = shape
                .iter()
                .try_fold(1usize, |a, &b| a.checked_mul(b).context("GGUF shape overflow"))?;
            let (bs, bbytes) = block_spec(ty)?;
            ensure!(numel.is_multiple_of(bs), "nonintegral GGUF quantization block");
            let bytes = (numel / bs)
                .checked_mul(bbytes)
                .context("GGUF tensor byte size overflow")?;
            ensure!(
                entries
                    .insert(
                        name,
                        GgufEntry {
                            shape,
                            ty,
                            offset,
                            bytes,
                        },
                    )
                    .is_none(),
                "duplicate GGUF tensor"
            );
        }

        let align = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .unwrap_or(32) as usize;
        ensure!(align.is_power_of_two(), "invalid GGUF alignment");
        let base = r.pos.div_ceil(align) * align;
        for (name, e) in &entries {
            ensure!(
                base.checked_add(e.offset)
                    .and_then(|x| x.checked_add(e.bytes))
                    .is_some_and(|end| end <= map.len()),
                "truncated GGUF tensor '{name}'"
            );
        }

        let inner = Arc::new(GgufInner {
            staging: Default::default(),
            map: Arc::new(MmapBytes(map)),
            nocache_file,
            entries,
            metadata,
            base,
        });
        let mut tensors = BTreeMap::new();
        for (name, entry) in &inner.entries {
            tensors.insert(
                name.clone(),
                build_gguf_tensor(inner.clone(), name.clone(), entry.clone(), target_dtype),
            );
        }

        Ok(Self {
            inner,
            target_dtype,
            tensors,
            adapter: Box::new(PyTorchNormAdapter),
            allow_partial: false,
        })
    }

    /// Returns the parsed GGUF header key-value metadata map.
    pub fn metadata(&self) -> &HashMap<String, serde_json::Value> {
        &self.inner.metadata
    }

    /// Configures whether [`ModuleStore::apply_to`] permits missing module parameters.
    pub fn allow_partial(mut self, allow: bool) -> Self {
        self.allow_partial = allow;
        self
    }

    /// Returns `true` if the GGUF file contains a tensor named `name` (after prefix normalization).
    pub fn has_entry(&self, name: &str) -> bool {
        self.inner.entries.contains_key(name)
    }

    /// Looks up the raw [`GgufEntry`] descriptor for `name`.
    pub fn entry(&self, name: &str) -> Option<&GgufEntry> {
        self.inner.entries.get(name)
    }

    /// Returns the aligned byte offset in the file where tensor payloads begin.
    pub fn data_base(&self) -> usize {
        self.inner.base
    }

    /// Returns a shared byte-slice handle to the underlying memory map.
    pub fn shared_mmap_bytes(&self) -> Arc<dyn AsRef<[u8]> + Send + Sync> {
        self.inner.map.clone()
    }

    /// Returns the optional `F_NOCACHE` file handle used for page-cache-bypassing slab `pread`.
    pub fn nocache_file(&self) -> Option<Arc<File>> {
        self.inner.nocache_file.clone()
    }

    /// Creates a lightweight store view excluding tensors whose names start with `excluded_prefix` (e.g. `"blocks."`).
    pub fn without_prefix(&self, excluded_prefix: &str) -> Self {
        let tensors = self
            .tensors
            .iter()
            .filter(|(name, _)| !name.starts_with(excluded_prefix))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        Self {
            inner: self.inner.clone(),
            target_dtype: self.target_dtype,
            tensors,
            adapter: self.adapter.clone(),
            allow_partial: self.allow_partial,
        }
    }

    /// Create a scoped view over tensors under `prefix` (e.g. `"model.layers.0."` or `"visual."`),
    /// stripping `prefix` so a submodule can load directly via `submod.load_from(&mut sub)`.
    pub fn sub_store(&self, prefix: &str) -> Self {
        let mut tensors = BTreeMap::new();
        for (name, entry) in &self.inner.entries {
            if let Some(stripped) = name.strip_prefix(prefix) {
                tensors.insert(
                    stripped.to_string(),
                    build_gguf_tensor(
                        self.inner.clone(),
                        stripped.to_string(),
                        entry.clone(),
                        self.target_dtype,
                    ),
                );
            }
        }
        Self {
            inner: self.inner.clone(),
            target_dtype: self.target_dtype,
            tensors,
            adapter: self.adapter.clone(),
            allow_partial: self.allow_partial,
        }
    }

    /// Read a tensor directly into an `f32` host vector (useful for CPU bilinear `pos_embed`).
    pub fn values_f32(&self, name: &str) -> Result<Vec<f32>> {
        let e = self
            .inner
            .entries
            .get(name)
            .with_context(|| format!("missing GGUF tensor '{name}'"))?;
        let start = self.inner.base + e.offset;
        dequantize_f32(&self.inner.map.0[start..start + e.bytes], e.ty)
    }

    /// Return a zero-copy [`custom_linear::QuantWeightSource`] view over a 2D `[out, in]` GGUF weight.
    pub fn quant_weight(&self, name: &str) -> Result<custom_linear::QuantWeightSource> {
        let e = self
            .inner
            .entries
            .get(name)
            .with_context(|| format!("missing GGUF weight '{name}'"))?;
        ensure!(
            e.shape.len() == 2,
            "expected 2D GGUF weight for '{name}', got {:?}",
            e.shape
        );
        Ok(custom_linear::QuantWeightSource {
            bytes: self.inner.map.clone(),
            nocache_file: self.inner.nocache_file.clone(),
            offset: self.inner.base + e.offset,
            len: e.bytes,
            gguf_ty: e.ty,
            out_features: e.shape[0],
            in_features: e.shape[1],
            resident_slab: None,
            staging: self.inner.staging.clone(),
        })
    }

    /// Dequantize a 1D GGUF parameter directly into an `f32` host vector.
    pub fn dequantize_1d_f32(&self, name: &str) -> Result<Vec<f32>> {
        let e = self
            .inner
            .entries
            .get(name)
            .with_context(|| format!("missing GGUF 1D tensor '{name}'"))?;
        ensure!(
            e.shape.len() == 1,
            "expected 1D GGUF tensor for '{name}', got {:?}",
            e.shape
        );
        let start = self.inner.base + e.offset;
        dequantize_f32(&self.inner.map.0[start..start + e.bytes], e.ty)
    }

    /// Dequantize and upload a small 1D GGUF parameter (`RmsNorm` weight or `Linear` bias).
    pub fn tensor_1d(&self, name: &str, dtype: DType, device: &Device) -> Result<Tensor<1>> {
        let e = self
            .inner
            .entries
            .get(name)
            .with_context(|| format!("missing GGUF 1D tensor '{name}'"))?;
        ensure!(
            e.shape.len() == 1,
            "expected 1D GGUF tensor for '{name}', got {:?}",
            e.shape
        );
        let start = self.inner.base + e.offset;
        let vals = dequantize_f32(&self.inner.map.0[start..start + e.bytes], e.ty)?;
        let t = Tensor::<1>::from_data(TensorData::new(vals, [e.shape[0]]), device);
        Ok(if dtype == DType::F32 { t } else { t.cast(dtype) })
    }

    /// Advise the OS pager to release file-backed `mmap` pages for completed layers under `prefix`.
    pub fn evict_prefix_pages(&self, prefix: &str) {
        #[cfg(unix)]
        {
            const PAGE: usize = 16_384;
            let map_len = self.inner.map.0.len();
            let base_ptr = self.inner.map.0.as_ptr();
            for (name, e) in &self.inner.entries {
                if !name.starts_with(prefix) || e.bytes < 256 * 1024 {
                    continue;
                }
                let start = self.inner.base + e.offset;
                let end = (start + e.bytes).min(map_len);
                let start_page = start.div_ceil(PAGE) * PAGE;
                let end_page = (end / PAGE) * PAGE;
                if end_page > start_page {
                    unsafe {
                        let _ = libc::madvise(
                            base_ptr.add(start_page) as *mut libc::c_void,
                            end_page - start_page,
                            libc::MADV_DONTNEED,
                        );
                    }
                }
            }
        }
        #[cfg(not(unix))]
        let _ = prefix;
    }

    /// Dequantize only the requested token embedding rows (`[ids.len(), hidden]`) without
    /// materializing the full 151k-row vocabulary table.
    pub fn embedding(&self, ids: &[u32], device: &Device) -> Result<Tensor<2>> {
        let e = self
            .inner
            .entries
            .get("model.embed_tokens.weight")
            .context("missing 'model.embed_tokens.weight' in GGUF")?;
        ensure!(e.shape.len() == 2, "invalid embedding rank");
        let width = e.shape[1];
        let (bs, bbytes) = block_spec(e.ty)?;
        ensure!(width.is_multiple_of(bs), "unaligned embedding row width");
        let stride = width / bs * bbytes;
        let mut out = Vec::with_capacity(ids.len() * width);
        for &id in ids {
            let row = id as usize;
            ensure!(row < e.shape[0], "token id {id} out of vocabulary ({})", e.shape[0]);
            let start = self.inner.base + e.offset + row * stride;
            out.extend(dequantize_f32(&self.inner.map.0[start..start + stride], e.ty)?);
        }
        Ok(Tensor::from_data(
            TensorData::new(out, [ids.len(), width]),
            device,
        ))
    }
}

impl ModuleStore for GgufStore {
    type Error = String;

    fn collect_from<M: ModuleSnapshot>(&mut self, _module: &M) -> Result<(), Self::Error> {
        Err("GgufStore is read-only".to_string())
    }

    fn apply_to<M: ModuleSnapshot>(&mut self, module: &mut M) -> Result<ApplyResult, Self::Error> {
        let tensors: Vec<StoreTensor> = self.tensors.values().cloned().collect();
        let result = module.apply(tensors, None, Some(self.adapter.clone()), false);
        if !result.errors.is_empty() {
            return Err(format!("GGUF apply errors: {:?}", result.errors));
        }
        if !self.allow_partial && !result.missing.is_empty() {
            return Err(format!("Missing tensors in GGUF: {:?}", result.missing));
        }
        Ok(result)
    }

    fn get_tensor(&mut self, name: &str) -> Result<Option<&StoreTensor>, Self::Error> {
        Ok(self.tensors.get(name))
    }

    fn get_all_tensors(&mut self) -> Result<&BTreeMap<String, StoreTensor>, Self::Error> {
        Ok(&self.tensors)
    }

    fn keys(&mut self) -> Result<Vec<String>, Self::Error> {
        Ok(self.tensors.keys().cloned().collect())
    }
}
