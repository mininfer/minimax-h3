//! Memory-mapped SafeTensors [`ModuleStore`], checkpoint format translation, and PyTorch/Burn adapters.
//!
//! [`MmapSafetensorsStore`] parses SafeTensors headers once and serves zero-copy or deferred slices
//! across four checkpoint layouts:
//! - Single `.safetensors` files (`model.safetensors`, `diffusion_pytorch_model.safetensors`, or standalone files).
//! - Multi-shard Hugging Face directories indexed by `*.safetensors.index.json`.
//! - Official `MiniMaxAI/MiniMax-H3-Image` directories (`transformer/` plus `pdd_config.json` and
//!   `pdd_fused_heads.safetensors`, converting full PDD heads `[P, 96, H]` into stacked delta layout
//!   `[H_0, H_1 - H_0, ..., H_{P-1} - H_0]` on `final_layer.video_out`).
//! - Diffusers DiT checkpoints (`transformer_diffusers/`, `VideoRebirthAI/hyperflow-h3-flash`),
//!   automatically compacting `dropped_blocks`, swapping SwiGLU `[value; gate]` halves into
//!   `[gate; up]` order (`swap_first_axis_halves`), synthesizing missing `rope.inv_freq` or
//!   `hyperflow_gate` parameters from `config.json`, and converting `pdd_proj_out.{0..P-1}` heads.
//!
//! On Unix/Apple hosts, shard maps advise `MADV_SEQUENTIAL`, evict interior 16 KB pages via
//! `MADV_DONTNEED` on checkpoints `>= 24` GiB, and expose `F_NOCACHE` file descriptors for parallel
//! `pread` into [`custom_linear::SharedWeightSlab`] buffers.

use crate::{DType, TensorData};
use anyhow::{Context, Result, anyhow, bail};
use burn::store::{
    ApplyResult, FloatCastAdapter, KeyRemapper, ModuleAdapter, ModuleContext, ModuleSnapshot,
    ModuleStore, StoreTensor, bridge, burn_pack::Error as PackError,
};
use burn::tensor::{BoolStore, Shape};
use memmap2::Mmap;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Locate an optional external Burn `DitConfig` JSON file next to `weights_path`:
/// checks `<stem>.config.json` first, and only falls back to `<parent>/config.json` when it
/// matches Burn `DitConfig` (i.e. contains `"dit_layers"` rather than a Diffusers `config.json`).
pub fn sidecar_config_path(weights_path: &Path) -> Option<PathBuf> {
    if weights_path.is_file()
        && let Some(stem) = weights_path.file_stem().and_then(|s| s.to_str())
    {
        let named = weights_path.with_file_name(format!("{stem}.config.json"));
        if named.is_file() {
            return Some(named);
        }
    }
    let dir_cfg = if weights_path.is_dir() {
        weights_path.join("config.json")
    } else {
        weights_path.parent()?.join("config.json")
    };
    if dir_cfg.is_file()
        && let Ok(txt) = std::fs::read_to_string(&dir_cfg)
        && txt.contains("\"dit_layers\"")
    {
        return Some(dir_cfg);
    }
    None
}

fn is_norm_module(module_type: &str) -> bool {
    matches!(
        module_type,
        "Struct:BatchNorm" | "Struct:LayerNorm" | "Struct:GroupNorm" | "Struct:RmsNorm"
    )
}

/// Adapter for PyTorch checkpoints when `Linear` layers are constructed with `LinearLayout::Col`:
/// renames normalization `weight`/`bias` -> `gamma`/`beta` while keeping `Linear.weight` in
/// `[d_out, d_in]` so GPU `load_mapper` performs an `O(1)` stride flip without CPU transposition.
#[derive(Debug, Clone, Copy, Default)]
pub struct PyTorchNormAdapter;

impl ModuleAdapter for PyTorchNormAdapter {
    fn adapt(&self, mut tensor: StoreTensor, ctx: ModuleContext<'_>) -> StoreTensor {
        let Some(module_type) = ctx.module_type() else {
            return tensor;
        };
        if is_norm_module(module_type) {
            let param = tensor.name().rsplit('.').next().unwrap_or("");
            let renamed = match param {
                "weight" => Some("gamma"),
                "bias" => Some("beta"),
                _ => None,
            };
            if let Some(new_name) = renamed {
                let keep = tensor.name().rfind('.').map(|i| i + 1).unwrap_or(0);
                tensor.set_name(format!("{}{new_name}", &tensor.name()[..keep]));
            }
        }
        tensor
    }

    fn get_alternative_param_name(&self, param_name: &str, module_type: &str) -> Option<String> {
        if is_norm_module(module_type) {
            match param_name {
                "gamma" => Some("weight".to_string()),
                "beta" => Some("bias".to_string()),
                _ => None,
            }
        } else {
            None
        }
    }

    fn clone_box(&self) -> Box<dyn ModuleAdapter> {
        Box::new(*self)
    }
}

/// Adapter for H3-Image VAE checkpoints that store single-frame 2D convolutions as 5D
/// `CausalConv3d` weights `[oc, ic, kt, kh, kw]` or 2D `register_tokens` `[num_reg, dim]`.
#[derive(Debug, Clone, Copy, Default)]
pub struct ImageVaeAdapter;

impl ModuleAdapter for ImageVaeAdapter {
    fn adapt(&self, tensor: StoreTensor, ctx: ModuleContext<'_>) -> StoreTensor {
        let Some(module_type) = ctx.module_type() else {
            return tensor;
        };
        let param = tensor.name().rsplit('.').next().unwrap_or("");

        if module_type == "Struct:Conv2d" && param == "weight" && tensor.shape().len() == 5 {
            return slice_causal_conv_t1(tensor);
        }
        if module_type == "Struct:VitDecoder"
            && param == "register_tokens"
            && tensor.shape().len() == 2
        {
            return unsqueeze_register_tokens(tensor);
        }
        tensor
    }

    fn clone_box(&self) -> Box<dyn ModuleAdapter> {
        Box::new(*self)
    }
}

fn slice_causal_conv_t1(tensor: StoreTensor) -> StoreTensor {
    let [oc, ic, kt, kh, kw] = [
        tensor.shape()[0],
        tensor.shape()[1],
        tensor.shape()[2],
        tensor.shape()[3],
        tensor.shape()[4],
    ];
    assert!(kt >= 1, "CausalConv3d temporal kernel size must be >= 1");
    let (name, dtype) = (tensor.name().to_owned(), tensor.dtype());
    let target_shape = Shape::new([oc, ic, kh, kw]);
    let out_shape = target_shape.clone();

    bridge::map_data(tensor, name, dtype, target_shape, move |data| {
        if kt == 1 {
            let (bytes, _, dt) = data.into_parts();
            return TensorData::from_bytes(bytes, out_shape.clone(), dt);
        }
        let elem_size = data.dtype().size();
        let spatial_bytes = kh * kw * elem_size;
        let chunk_bytes = kt * spatial_bytes;
        let tap_offset = (kt - 1) * spatial_bytes;
        let src = data.as_bytes();
        let mut out = Vec::with_capacity(oc * ic * spatial_bytes);
        for chunk in src.chunks_exact(chunk_bytes) {
            out.extend_from_slice(&chunk[tap_offset..]);
        }
        TensorData::from_bytes_vec(out, out_shape.clone(), data.dtype())
    })
}

fn unsqueeze_register_tokens(tensor: StoreTensor) -> StoreTensor {
    let [num_reg, dim] = [tensor.shape()[0], tensor.shape()[1]];
    let (name, dtype) = (tensor.name().to_owned(), tensor.dtype());
    let target_shape = Shape::new([1, num_reg, dim]);
    let out_shape = target_shape.clone();

    bridge::map_data(tensor, name, dtype, target_shape, move |data| {
        let (bytes, _, dt) = data.into_parts();
        TensorData::from_bytes(bytes, out_shape.clone(), dt)
    })
}

/// Adapter for AudioVAE checkpoints that store BigVGAN `LogSnake1d` parameters (`alpha`, `beta`)
/// as 1D `[C]` tensors, reshaping them to `[1, C, 1]` on load to match `Snake1d`.
#[derive(Debug, Clone, Copy, Default)]
pub struct AudioVaeAdapter;

impl ModuleAdapter for AudioVaeAdapter {
    fn adapt(&self, tensor: StoreTensor, ctx: ModuleContext<'_>) -> StoreTensor {
        let Some(module_type) = ctx.module_type() else {
            return tensor;
        };
        let param = tensor.name().rsplit('.').next().unwrap_or("");
        if module_type == "Struct:LogSnake1d"
            && matches!(param, "alpha" | "beta")
            && tensor.shape().len() == 1
        {
            return unsqueeze_channel_1d(tensor);
        }
        tensor
    }

    fn clone_box(&self) -> Box<dyn ModuleAdapter> {
        Box::new(*self)
    }
}

fn unsqueeze_channel_1d(tensor: StoreTensor) -> StoreTensor {
    let c = tensor.shape()[0];
    let (name, dtype) = (tensor.name().to_owned(), tensor.dtype());
    let target_shape = Shape::new([1, c, 1]);
    let out_shape = target_shape.clone();

    bridge::map_data(tensor, name, dtype, target_shape, move |data| {
        let (bytes, _, dt) = data.into_parts();
        TensorData::from_bytes(bytes, out_shape.clone(), dt)
    })
}

fn map_safetensor_dtype(dt: safetensors::Dtype) -> Result<DType> {
    use safetensors::Dtype as St;
    Ok(match dt {
        St::F64 => DType::F64,
        St::F32 => DType::F32,
        St::F16 => DType::F16,
        St::BF16 => DType::BF16,
        St::I64 => DType::I64,
        St::I32 => DType::I32,
        St::I16 => DType::I16,
        St::I8 => DType::I8,
        St::U64 => DType::U64,
        St::U32 => DType::U32,
        St::U8 => DType::U8,
        St::BOOL => DType::Bool(BoolStore::Native),
        other => bail!("unsupported safetensors dtype {other:?}"),
    })
}

#[cfg(unix)]
fn should_bypass_mmap_cache() -> bool {
    static BYPASS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *BYPASS.get_or_init(|| {
        if std::env::var_os("MINIMAX_FORCE_NOCACHE").is_some() {
            return true;
        }
        #[cfg(target_vendor = "apple")]
        {
            let mut mem: u64 = 0;
            let mut size = std::mem::size_of::<u64>();
            let rc = unsafe {
                libc::sysctlbyname(
                    c"hw.memsize".as_ptr(),
                    (&mut mem as *mut u64).cast::<libc::c_void>(),
                    &mut size,
                    std::ptr::null_mut(),
                    0,
                )
            };
            if rc == 0 && mem > 0 {
                return mem < 48 * (1u64 << 30);
            }
        }
        let pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) };
        let page_sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if pages > 0 && page_sz > 0 {
            (pages as u64).saturating_mul(page_sz as u64) < 48 * (1u64 << 30)
        } else {
            false
        }
    })
}

#[cfg(unix)]
fn madvise_sequential_mmap(map: &Mmap) {
    if !should_bypass_mmap_cache() {
        return;
    }
    if !map.is_empty() {
        unsafe {
            let _ = libc::madvise(
                map.as_ptr() as *mut libc::c_void,
                map.len(),
                libc::MADV_SEQUENTIAL,
            );
        }
    }
}

#[cfg(not(unix))]
fn madvise_sequential_mmap(_map: &Mmap) {}

#[cfg(unix)]
fn madvise_dontneed_interior(map: &Mmap, range: &Range<usize>) {
    if !should_bypass_mmap_cache() {
        return;
    }
    const PAGE: usize = 16_384;
    const LARGE_CHECKPOINT_BYTES: usize = 24 * (1usize << 30);
    if map.len() < LARGE_CHECKPOINT_BYTES || range.len() < 256 * 1024 || range.end > map.len() {
        return;
    }
    let start_page = range.start.div_ceil(PAGE) * PAGE;
    let end_page = (range.end / PAGE) * PAGE;
    if end_page > start_page {
        unsafe {
            let _ = libc::madvise(
                map.as_ptr().add(start_page) as *mut libc::c_void,
                end_page - start_page,
                libc::MADV_DONTNEED,
            );
        }
    }
}

#[cfg(not(unix))]
fn madvise_dontneed_interior(_map: &Mmap, _range: &Range<usize>) {}

fn build_deferred_slice(
    map: Arc<Mmap>,
    name: String,
    dtype: DType,
    shape: Shape,
    range: Range<usize>,
    swap_first_axis_halves: bool,
) -> StoreTensor {
    let declared = shape.clone();
    bridge::deferred(name, dtype, shape, None, move || {
        let slice = map.get(range.clone()).ok_or_else(|| {
            PackError::ValidationError("safetensors slice out of bounds".to_string())
        })?;
        let owned = if swap_first_axis_halves {
            let half = slice.len() / 2;
            let mut v = Vec::with_capacity(slice.len());
            v.extend_from_slice(&slice[half..]);
            v.extend_from_slice(&slice[..half]);
            v
        } else {
            slice.to_vec()
        };
        madvise_dontneed_interior(&map, &range);
        TensorData::try_from_bytes_vec(owned, declared.clone(), dtype)
            .map_err(|e| PackError::TensorBytesSizeMismatch(e.to_string()))
    })
    .into()
}

fn build_in_memory_f32_tensor(name: String, shape: Shape, values: Vec<f32>) -> StoreTensor {
    let declared = shape.clone();
    bridge::deferred(name, DType::F32, shape, None, move || {
        Ok(TensorData::new(values.clone(), declared.clone()))
    })
    .into()
}

struct ShardBacking {
    path: PathBuf,
    map: Arc<Mmap>,
    nocache_file: Option<Arc<File>>,
}

/// Byte-range location of an on-disk SafeTensors parameter within a single- or multi-shard [`MmapSafetensorsStore`].
#[derive(Clone, Debug)]
pub struct RawTensorEntry {
    /// Zero-based index of the backing shard in [`MmapSafetensorsStore`].
    pub shard_idx: usize,
    /// Element [`DType`] stored on disk.
    pub dtype: DType,
    /// Logical tensor [`Shape`] declared in the SafeTensors header.
    pub shape: Shape,
    /// Half-open byte range `start..end` inside `shard_idx`'s memory map.
    pub range: Range<usize>,
    /// When `true`, swaps the two equal halves along axis 0 (`[value; gate] -> [gate; up]`) on load.
    pub swap_first_axis_halves: bool,
}

/// Fast single-parse memory-mapped SafeTensors `ModuleStore` supporting single files,
/// multi-shard `*.safetensors.index.json` directories, official `MiniMax-H3-Image`
/// (`transformer/` + `pdd_fused_heads.safetensors`), and Diffusers checkpoints
/// (`transformer_diffusers/`, `VideoRebirthAI/hyperflow-h3-flash/*_bf16`).
pub struct MmapSafetensorsStore {
    shards: Arc<Vec<ShardBacking>>,
    raw_entries: Arc<HashMap<String, RawTensorEntry>>,
    metadata: Arc<HashMap<String, String>>,
    tensors: BTreeMap<String, StoreTensor>,
    adapter: Box<dyn ModuleAdapter>,
    allow_partial: bool,
}

struct SharedMmapBytes(Arc<Mmap>);

impl AsRef<[u8]> for SharedMmapBytes {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

enum ResolvedCheckpoint {
    SingleFile {
        file: PathBuf,
        dir_config: Option<PathBuf>,
        extra_roots: Vec<PathBuf>,
    },
    ShardedIndex {
        index_file: PathBuf,
        shard_dir: PathBuf,
        dir_config: Option<PathBuf>,
        extra_roots: Vec<PathBuf>,
    },
}

fn resolve_checkpoint_target(path: &Path) -> Result<ResolvedCheckpoint> {
    let extra_for_dir = |dir: &Path| -> Vec<PathBuf> {
        let mut roots = vec![dir.to_path_buf()];
        if matches!(
            dir.file_name().and_then(|s| s.to_str()),
            Some("transformer" | "transformer_diffusers")
        ) && let Some(parent) = dir.parent()
        {
            roots.push(parent.to_path_buf());
        }
        roots
    };

    if path.is_file() {
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if fname.ends_with(".safetensors.index.json") {
            let shard_dir = path
                .parent()
                .ok_or_else(|| anyhow!("index file '{}' has no parent dir", path.display()))?
                .to_path_buf();
            let cfg = shard_dir.join("config.json");
            return Ok(ResolvedCheckpoint::ShardedIndex {
                index_file: path.to_path_buf(),
                dir_config: cfg.is_file().then_some(cfg),
                extra_roots: extra_for_dir(&shard_dir),
                shard_dir,
            });
        }
        let is_canonical_model_file = matches!(
            fname,
            "model.safetensors" | "diffusion_pytorch_model.safetensors"
        );
        let dir_config = if is_canonical_model_file {
            path.parent()
                .map(|d| d.join("config.json"))
                .filter(|p| p.is_file())
        } else {
            None
        };
        let extra_roots = if is_canonical_model_file {
            path.parent().map(extra_for_dir).unwrap_or_default()
        } else {
            Vec::new()
        };
        return Ok(ResolvedCheckpoint::SingleFile {
            file: path.to_path_buf(),
            dir_config,
            extra_roots,
        });
    }

    if path.is_dir() {
        let candidates = [
            path.to_path_buf(),
            path.join("transformer"),
            path.join("transformer_diffusers"),
        ];
        for dir in candidates {
            if !dir.is_dir() {
                continue;
            }
            for idx_name in [
                "model.safetensors.index.json",
                "diffusion_pytorch_model.safetensors.index.json",
            ] {
                let idx = dir.join(idx_name);
                if idx.is_file() {
                    let cfg = dir.join("config.json");
                    return Ok(ResolvedCheckpoint::ShardedIndex {
                        index_file: idx,
                        dir_config: cfg.is_file().then_some(cfg),
                        extra_roots: extra_for_dir(&dir),
                        shard_dir: dir,
                    });
                }
            }
            for single_name in ["model.safetensors", "diffusion_pytorch_model.safetensors"] {
                let sf = dir.join(single_name);
                if sf.is_file() {
                    let cfg = dir.join("config.json");
                    return Ok(ResolvedCheckpoint::SingleFile {
                        file: sf,
                        dir_config: cfg.is_file().then_some(cfg),
                        extra_roots: extra_for_dir(&dir),
                    });
                }
            }
        }
        bail!(
            "no SafeTensors model or index found inside directory '{}'",
            path.display()
        );
    }

    // Fall through to File::open error for clear missing-file diagnostics.
    Ok(ResolvedCheckpoint::SingleFile {
        file: path.to_path_buf(),
        dir_config: None,
        extra_roots: Vec::new(),
    })
}

fn open_shard_backing(path: &Path) -> Result<ShardBacking> {
    let file = File::open(path).with_context(|| format!("failed to open '{}'", path.display()))?;
    let map = Arc::new(unsafe { Mmap::map(&file)? });
    let nocache_file = File::open(path).ok().map(|nf| {
        #[cfg(target_vendor = "apple")]
        if should_bypass_mmap_cache() {
            unsafe {
                use std::os::unix::io::AsRawFd;
                let _ = libc::fcntl(nf.as_raw_fd(), libc::F_NOCACHE, 1);
            }
        }
        Arc::new(nf)
    });
    madvise_sequential_mmap(&map);
    Ok(ShardBacking {
        path: path.to_path_buf(),
        map,
        nocache_file,
    })
}

fn read_tensor_f32(shard: &ShardBacking, entry: &RawTensorEntry) -> Result<Vec<f32>> {
    let bytes = shard
        .map
        .get(entry.range.clone())
        .ok_or_else(|| anyhow!("safetensors slice out of bounds"))?;
    Ok(match entry.dtype {
        DType::F32 => bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        DType::F16 => bytes
            .chunks_exact(2)
            .map(|c| half::f16::from_le_bytes(c.try_into().unwrap()).to_f32())
            .collect(),
        DType::BF16 => bytes
            .chunks_exact(2)
            .map(|c| half::bf16::from_le_bytes(c.try_into().unwrap()).to_f32())
            .collect(),
        other => bail!("expected float tensor for PDD head conversion, got {other:?}"),
    })
}

fn convert_full_pdd_heads_to_delta(
    heads_w: &[Vec<f32>],
    heads_b: &[Vec<f32>],
    out_dim: usize,
    hidden_size: usize,
) -> Result<((Shape, Vec<f32>), (Shape, Vec<f32>))> {
    let p = heads_w.len();
    anyhow::ensure!(
        p >= 2 && heads_b.len() == p,
        "invalid PDD head count ({p})"
    );
    let mut w_stacked = Vec::with_capacity(p * out_dim * hidden_size);
    let mut b_stacked = Vec::with_capacity(p * out_dim);
    w_stacked.extend_from_slice(&heads_w[0]);
    b_stacked.extend_from_slice(&heads_b[0]);
    for k in 1..p {
        anyhow::ensure!(
            heads_w[k].len() == out_dim * hidden_size && heads_b[k].len() == out_dim,
            "PDD head {k} shape mismatch"
        );
        for (v, &v0) in heads_w[k].iter().zip(&heads_w[0]) {
            w_stacked.push(*v - v0);
        }
        for (v, &v0) in heads_b[k].iter().zip(&heads_b[0]) {
            b_stacked.push(*v - v0);
        }
    }
    Ok((
        (Shape::new([p * out_dim, hidden_size]), w_stacked),
        (Shape::new([p * out_dim]), b_stacked),
    ))
}

fn translate_diffusers_dit_key(
    key: &str,
    raw_to_compact: &HashMap<usize, usize>,
    dropped: &HashSet<usize>,
) -> Option<(String, bool)> {
    let map_block_tail = |tail: &str| -> Option<(String, bool)> {
        match tail {
            "norm1.weight" | "norm2.weight" | "adaln_proj.linear.weight" | "adaln_proj.linear.bias" => {
                Some((tail.to_string(), false))
            }
            "adaln_linear.weight" => Some(("adaln_proj.linear.weight".to_string(), false)),
            "adaln_linear.bias" => Some(("adaln_proj.linear.bias".to_string(), false)),
            "attn.norm_q.weight" => Some(("attn.q_norm.weight".to_string(), false)),
            "attn.norm_k.weight" => Some(("attn.k_norm.weight".to_string(), false)),
            "ff.net.0.proj.weight" => Some(("mlp.fc1.weight".to_string(), true)),
            "ff.net.0.proj.down.weight" => Some(("mlp.fc1.down.weight".to_string(), false)),
            "ff.net.0.proj.up.weight" => Some(("mlp.fc1.up.weight".to_string(), true)),
            "ff.net.2.weight" => Some(("mlp.fc2.weight".to_string(), false)),
            "ff.net.2.down.weight" => Some(("mlp.fc2.down.weight".to_string(), false)),
            "ff.net.2.up.weight" => Some(("mlp.fc2.up.weight".to_string(), false)),
            _ => {
                for (df, nat) in [
                    ("attn.to_q.", "attn.q_proj."),
                    ("attn.to_k.", "attn.k_proj."),
                    ("attn.to_v.", "attn.v_proj."),
                    ("attn.to_out.0.", "attn.out_proj."),
                ] {
                    if let Some(rest) = tail.strip_prefix(df) {
                        return Some((format!("{nat}{rest}"), false));
                    }
                }
                None
            }
        }
    };

    if let Some(rest) = key.strip_prefix("transformer_blocks.") {
        let dot = rest.find('.')?;
        let raw_idx: usize = rest[..dot].parse().ok()?;
        if dropped.contains(&raw_idx) {
            return None;
        }
        let compact_idx = *raw_to_compact.get(&raw_idx)?;
        let (mapped_tail, swap) = map_block_tail(&rest[dot + 1..])?;
        return Some((format!("blocks.{compact_idx}.{mapped_tail}"), swap));
    }

    if let Some(rest) = key.strip_prefix("token_refiner.refiner_blocks.") {
        let dot = rest.find('.')?;
        let idx: usize = rest[..dot].parse().ok()?;
        let (mapped_tail, swap) = map_block_tail(&rest[dot + 1..])?;
        return Some((format!("token_refiner.blocks.{idx}.{mapped_tail}"), swap));
    }

    let direct = match key {
        "context_embedder.weight" | "caption_projection.0.weight" => "condition_proj.weight",
        "context_embedder.bias" | "caption_projection.0.bias" => "condition_proj.bias",
        "proj_in.weight" | "patch_embed.proj.weight" => "video_patch_proj.weight",
        "proj_in.bias" | "patch_embed.proj.bias" => "video_patch_proj.bias",
        "audio_proj_in.weight" | "audio_patch_embed.proj.weight" => "audio_patch_proj.weight",
        "audio_proj_in.bias" | "audio_patch_embed.proj.bias" => "audio_patch_proj.bias",
        "proj_out.weight" => "final_layer.video_out.weight",
        "proj_out.bias" => "final_layer.video_out.bias",
        "audio_proj_out.weight" => "final_layer.audio_out.weight",
        "audio_proj_out.bias" => "final_layer.audio_out.bias",
        "norm_out.linear.weight" | "norm_out_linear.weight" => "final_layer.adaln_proj.linear.weight",
        "norm_out.linear.bias" | "norm_out_linear.bias" => "final_layer.adaln_proj.linear.bias",
        "norm_out.norm.weight" | "norm_out.weight" => "final_layer.norm.weight",
        "token_refiner.final_norm.weight" | "token_refiner.norm_out.weight" => {
            "token_refiner.final_norm.weight"
        }
        "time_embedder.linear_1.weight" | "time_embed.timestep_embedder.linear_1.weight" => {
            "time_embedder.proj_in.weight"
        }
        "time_embedder.linear_1.bias" | "time_embed.timestep_embedder.linear_1.bias" => {
            "time_embedder.proj_in.bias"
        }
        "time_embedder.linear_2.weight" | "time_embed.timestep_embedder.linear_2.weight" => {
            "time_embedder.proj_out.weight"
        }
        "time_embedder.linear_2.bias" | "time_embed.timestep_embedder.linear_2.bias" => {
            "time_embedder.proj_out.bias"
        }
        "endpoint_time_embedder.linear_1.weight"
        | "endpoint_time_embed.timestep_embedder.linear_1.weight" => {
            "endpoint_time_embedder.proj_in.weight"
        }
        "endpoint_time_embedder.linear_1.bias"
        | "endpoint_time_embed.timestep_embedder.linear_1.bias" => {
            "endpoint_time_embedder.proj_in.bias"
        }
        "endpoint_time_embedder.linear_2.weight"
        | "endpoint_time_embed.timestep_embedder.linear_2.weight" => {
            "endpoint_time_embedder.proj_out.weight"
        }
        "endpoint_time_embedder.linear_2.bias"
        | "endpoint_time_embed.timestep_embedder.linear_2.bias" => {
            "endpoint_time_embedder.proj_out.bias"
        }
        "adaln_curves" => "adaln_t_table",
        "rope.inv_freq" | "hyperflow_gate" => key,
        _ if key.starts_with("pdd_proj_out.") => return None,
        _ => key,
    };
    Some((direct.to_string(), false))
}

impl MmapSafetensorsStore {
    /// Opens a single `.safetensors` file, a `*.safetensors.index.json` manifest, or a checkpoint
    /// directory (`transformer/`, `transformer_diffusers/`, or root model directory).
    ///
    /// Defaults to [`PyTorchNormAdapter`] and strict completeness (`allow_partial = false`).
    ///
    /// # Errors
    ///
    /// Returns an error if `path` or any referenced shard cannot be opened or memory-mapped, if
    /// SafeTensors/index JSON metadata is malformed, or if PDD head shapes are inconsistent.
    pub fn open(path: &Path) -> Result<Self> {
        let resolved = resolve_checkpoint_target(path)?;
        let mut shards = Vec::new();
        let mut metadata_map: HashMap<String, String> = HashMap::new();
        let mut disk_entries: HashMap<String, RawTensorEntry> = HashMap::new();
        let (dir_config_path, extra_roots) = match resolved {
            ResolvedCheckpoint::SingleFile {
                file,
                dir_config,
                extra_roots,
            } => {
                let backing = open_shard_backing(&file)?;
                let (_, header) = safetensors::SafeTensors::read_metadata(&backing.map)
                    .with_context(|| {
                        format!("invalid safetensors metadata in '{}'", file.display())
                    })?;
                if let Some(m) = header.metadata() {
                    metadata_map.extend(m.clone());
                }
                let st = safetensors::SafeTensors::deserialize(&backing.map)
                    .with_context(|| {
                        format!("invalid safetensors container in '{}'", file.display())
                    })?;
                let base_ptr = backing.map.as_ptr() as usize;
                for (name, view) in st.tensors() {
                    let dtype = map_safetensor_dtype(view.dtype())?;
                    let shape = Shape::from(view.shape().to_vec());
                    let start = view.data().as_ptr() as usize - base_ptr;
                    let range = start..start + view.data().len();
                    disk_entries.insert(
                        name,
                        RawTensorEntry {
                            shard_idx: 0,
                            dtype,
                            shape,
                            range,
                            swap_first_axis_halves: false,
                        },
                    );
                }
                shards.push(backing);
                (dir_config, extra_roots)
            }
            ResolvedCheckpoint::ShardedIndex {
                index_file,
                shard_dir,
                dir_config,
                extra_roots,
            } => {
                let idx_val: serde_json::Value = serde_json::from_slice(
                    &std::fs::read(&index_file).with_context(|| {
                        format!("failed to read '{}'", index_file.display())
                    })?,
                )
                .with_context(|| format!("invalid JSON in '{}'", index_file.display()))?;
                let weight_map = idx_val
                    .get("weight_map")
                    .and_then(|v| v.as_object())
                    .ok_or_else(|| {
                        anyhow!("missing 'weight_map' in '{}'", index_file.display())
                    })?;
                let mut shard_names: Vec<String> = weight_map
                    .values()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect();
                shard_names.sort();
                shard_names.dedup();
                for (shard_idx, rel_name) in shard_names.iter().enumerate() {
                    let sp = shard_dir.join(rel_name);
                    let backing = open_shard_backing(&sp)?;
                    let (_, header) = safetensors::SafeTensors::read_metadata(&backing.map)
                        .with_context(|| {
                            format!("invalid safetensors metadata in '{}'", sp.display())
                        })?;
                    if shard_idx == 0
                        && let Some(m) = header.metadata()
                    {
                        metadata_map.extend(m.clone());
                    }
                    let st = safetensors::SafeTensors::deserialize(&backing.map)
                        .with_context(|| {
                            format!("invalid safetensors container in '{}'", sp.display())
                        })?;
                    let base_ptr = backing.map.as_ptr() as usize;
                    for (name, view) in st.tensors() {
                        let dtype = map_safetensor_dtype(view.dtype())?;
                        let shape = Shape::from(view.shape().to_vec());
                        let start = view.data().as_ptr() as usize - base_ptr;
                        let range = start..start + view.data().len();
                        disk_entries.insert(
                            name,
                            RawTensorEntry {
                                shard_idx,
                                dtype,
                                shape,
                                range,
                                swap_first_axis_halves: false,
                            },
                        );
                    }
                    shards.push(backing);
                }
                (dir_config, extra_roots)
            }
        };

        let dir_cfg_json: Option<serde_json::Value> = match dir_config_path {
            Some(ref p) => std::fs::read(p)
                .ok()
                .and_then(|b| serde_json::from_slice(&b).ok()),
            None => None,
        };
        if let Some(ref cfg_v) = dir_cfg_json {
            metadata_map.insert("hf_config_json".to_string(), cfg_v.to_string());
        }

        let is_diffusers_dit = disk_entries.contains_key("context_embedder.weight")
            || disk_entries.contains_key("caption_projection.0.weight");

        let mut raw_entries: HashMap<String, RawTensorEntry> = HashMap::new();
        let mut tensors: BTreeMap<String, StoreTensor> = BTreeMap::new();

        if is_diffusers_dit {
            let dropped: HashSet<usize> = dir_cfg_json
                .as_ref()
                .and_then(|v| v.get("dropped_blocks"))
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_u64().map(|u| u as usize))
                        .collect()
                })
                .unwrap_or_default();
            let mut max_raw_block = dir_cfg_json
                .as_ref()
                .and_then(|v| v.get("num_layers"))
                .and_then(|v| v.as_u64())
                .map(|u| u as usize)
                .unwrap_or(0);
            for k in disk_entries.keys() {
                if let Some(rest) = k.strip_prefix("transformer_blocks.")
                    && let Some(dot) = rest.find('.')
                    && let Ok(idx) = rest[..dot].parse::<usize>()
                {
                    max_raw_block = max_raw_block.max(idx + 1);
                }
            }
            let mut raw_to_compact = HashMap::new();
            let mut next_compact = 0usize;
            for r_idx in 0..max_raw_block {
                if !dropped.contains(&r_idx) {
                    raw_to_compact.insert(r_idx, next_compact);
                    next_compact += 1;
                }
            }

            // Collect optional Diffusers `pdd_proj_out.{0..P-1}` heads before moving `disk_entries`.
            let mut pdd_idx = 0usize;
            let mut diff_pdd_w = Vec::new();
            let mut diff_pdd_b = Vec::new();
            let mut diff_hidden = 0usize;
            let mut diff_out = 0usize;
            while let (Some(we), Some(be)) = (
                disk_entries.get(&format!("pdd_proj_out.{pdd_idx}.weight")),
                disk_entries.get(&format!("pdd_proj_out.{pdd_idx}.bias")),
            ) {
                diff_out = we.shape[0];
                diff_hidden = we.shape[1];
                diff_pdd_w.push(read_tensor_f32(&shards[we.shard_idx], we)?);
                diff_pdd_b.push(read_tensor_f32(&shards[be.shard_idx], be)?);
                pdd_idx += 1;
            }

            for (orig_name, mut entry) in disk_entries {
                let Some((mapped_name, swap)) =
                    translate_diffusers_dit_key(&orig_name, &raw_to_compact, &dropped)
                else {
                    continue;
                };
                entry.swap_first_axis_halves = swap;
                let shard_map = shards[entry.shard_idx].map.clone();
                tensors.insert(
                    mapped_name.clone(),
                    build_deferred_slice(
                        shard_map,
                        mapped_name.clone(),
                        entry.dtype,
                        entry.shape.clone(),
                        entry.range.clone(),
                        entry.swap_first_axis_halves,
                    ),
                );
                raw_entries.insert(mapped_name, entry);
            }

            if !diff_pdd_w.is_empty() {
                let ((ws, wv), (bs, bv)) =
                    convert_full_pdd_heads_to_delta(&diff_pdd_w, &diff_pdd_b, diff_out, diff_hidden)?;
                raw_entries.remove("final_layer.video_out.weight");
                raw_entries.remove("final_layer.video_out.bias");
                tensors.insert(
                    "final_layer.video_out.weight".to_string(),
                    build_in_memory_f32_tensor("final_layer.video_out.weight".to_string(), ws, wv),
                );
                tensors.insert(
                    "final_layer.video_out.bias".to_string(),
                    build_in_memory_f32_tensor("final_layer.video_out.bias".to_string(), bs, bv),
                );
            }

            if !tensors.contains_key("rope.inv_freq") {
                let rope_len = dir_cfg_json
                    .as_ref()
                    .and_then(|v| v.get("rope_inv_freq_len"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(16) as usize;
                let rope_full = (rope_len * 2) as f32;
                let inv_freq: Vec<f32> = (0..rope_len)
                    .map(|j| 10_000.0f32.powf(-((2 * j) as f32) / rope_full))
                    .collect();
                tensors.insert(
                    "rope.inv_freq".to_string(),
                    build_in_memory_f32_tensor(
                        "rope.inv_freq".to_string(),
                        Shape::new([rope_len]),
                        inv_freq,
                    ),
                );
            }

            if !tensors.contains_key("hyperflow_gate")
                && let Some(gate_val) = dir_cfg_json
                    .as_ref()
                    .and_then(|v| v.get("hyperflow_gate"))
                    .and_then(|v| v.as_f64())
            {
                tensors.insert(
                    "hyperflow_gate".to_string(),
                    build_in_memory_f32_tensor(
                        "hyperflow_gate".to_string(),
                        Shape::new([1]),
                        vec![gate_val as f32],
                    ),
                );
            }
        } else {
            for (name, entry) in disk_entries {
                let shard_map = shards[entry.shard_idx].map.clone();
                tensors.insert(
                    name.clone(),
                    build_deferred_slice(
                        shard_map,
                        name.clone(),
                        entry.dtype,
                        entry.shape.clone(),
                        entry.range.clone(),
                        false,
                    ),
                );
                raw_entries.insert(name, entry);
            }
        }

        // Official `MiniMaxAI/MiniMax-H3-Image` root / `transformer/` directory support:
        // attach `pdd_config.json` sigmas and convert `pdd_fused_heads.safetensors` (`[6, 96, 5376]`)
        // into stacked delta format `[H_0, H_1 - H_0, ..., H_5 - H_0]` when `video_out` is 96-row base.
        let is_dit = tensors.contains_key("condition_proj.weight");
        if is_dit {
            for root in &extra_roots {
                let pdd_cfg = root.join("pdd_config.json");
                if pdd_cfg.is_file()
                    && !metadata_map.contains_key("pdd_sigmas_json")
                    && let Ok(bytes) = std::fs::read(&pdd_cfg)
                    && let Ok(val) = serde_json::from_slice::<serde_json::Value>(&bytes)
                    && let Some(sigmas) = val.get("sigmas")
                {
                    metadata_map.insert("pdd_sigmas_json".to_string(), sigmas.to_string());
                }

                let fused_path = root.join("pdd_fused_heads.safetensors");
                let needs_fused = tensors
                    .get("final_layer.video_out.weight")
                    .is_none_or(|t| t.shape()[0] == 96);
                if fused_path.is_file() && needs_fused {
                    let fh_backing = open_shard_backing(&fused_path)?;
                    let fh_st = safetensors::SafeTensors::deserialize(&fh_backing.map)
                        .with_context(|| {
                            format!("invalid safetensors in '{}'", fused_path.display())
                        })?;
                    let w_view = fh_st
                        .tensor("video_out.weight")
                        .context("missing 'video_out.weight' in pdd_fused_heads.safetensors")?;
                    let b_view = fh_st
                        .tensor("video_out.bias")
                        .context("missing 'video_out.bias' in pdd_fused_heads.safetensors")?;
                    anyhow::ensure!(
                        w_view.shape().len() == 3 && b_view.shape().len() == 2,
                        "unexpected pdd_fused_heads shapes: w={:?}, b={:?}",
                        w_view.shape(),
                        b_view.shape()
                    );
                    let (p, out_dim, hidden) =
                        (w_view.shape()[0], w_view.shape()[1], w_view.shape()[2]);
                    let base_ptr = fh_backing.map.as_ptr() as usize;
                    let w_start = w_view.data().as_ptr() as usize - base_ptr;
                    let b_start = b_view.data().as_ptr() as usize - base_ptr;
                    let w_all = read_tensor_f32(
                        &fh_backing,
                        &RawTensorEntry {
                            shard_idx: 0,
                            dtype: map_safetensor_dtype(w_view.dtype())?,
                            shape: Shape::from(w_view.shape().to_vec()),
                            range: w_start..w_start + w_view.data().len(),
                            swap_first_axis_halves: false,
                        },
                    )?;
                    let b_all = read_tensor_f32(
                        &fh_backing,
                        &RawTensorEntry {
                            shard_idx: 0,
                            dtype: map_safetensor_dtype(b_view.dtype())?,
                            shape: Shape::from(b_view.shape().to_vec()),
                            range: b_start..b_start + b_view.data().len(),
                            swap_first_axis_halves: false,
                        },
                    )?;
                    let heads_w: Vec<Vec<f32>> =
                        w_all.chunks_exact(out_dim * hidden).map(|c| c.to_vec()).collect();
                    let heads_b: Vec<Vec<f32>> =
                        b_all.chunks_exact(out_dim).map(|c| c.to_vec()).collect();
                    anyhow::ensure!(heads_w.len() == p && heads_b.len() == p, "PDD head slice mismatch");
                    let ((ws, wv), (bs, bv)) =
                        convert_full_pdd_heads_to_delta(&heads_w, &heads_b, out_dim, hidden)?;
                    raw_entries.remove("final_layer.video_out.weight");
                    raw_entries.remove("final_layer.video_out.bias");
                    tensors.insert(
                        "final_layer.video_out.weight".to_string(),
                        build_in_memory_f32_tensor("final_layer.video_out.weight".to_string(), ws, wv),
                    );
                    tensors.insert(
                        "final_layer.video_out.bias".to_string(),
                        build_in_memory_f32_tensor("final_layer.video_out.bias".to_string(), bs, bv),
                    );
                    break;
                }
            }
        }

        Ok(Self {
            shards: Arc::new(shards),
            raw_entries: Arc::new(raw_entries),
            metadata: Arc::new(metadata_map),
            tensors,
            adapter: Box::new(PyTorchNormAdapter),
            allow_partial: false,
        })
    }

    /// Replaces the [`ModuleAdapter`] applied during [`ModuleStore::apply_to`].
    pub fn with_adapter(mut self, adapter: impl ModuleAdapter + 'static) -> Self {
        self.adapter = Box::new(adapter);
        self
    }

    /// Configures whether [`ModuleStore::apply_to`] permits missing module parameters.
    pub fn allow_partial(mut self, allow: bool) -> Self {
        self.allow_partial = allow;
        self
    }

    /// Applies regex key-remapping rules in `remapper` to all stored tensor names.
    pub fn remap(mut self, remapper: &KeyRemapper) -> Self {
        if remapper.is_empty() {
            return self;
        }
        let vec_tensors: Vec<StoreTensor> = self.tensors.into_values().collect();
        let (remapped, _) = remapper.remap(vec_tensors);
        self.tensors = remapped.into_iter().map(|t| (t.name().to_owned(), t)).collect();
        self
    }

    /// Returns the SafeTensors `__metadata__` map (augmented with `hf_config_json` or `pdd_sigmas_json` when discovered).
    pub fn metadata(&self) -> &HashMap<String, String> {
        &self.metadata
    }

    /// Creates a lightweight sub-store containing only tensors under `prefix` (e.g. `"blocks.0."`),
    /// stripping `prefix` from tensor names so a single submodule can call `.load_from(&mut sub)`.
    pub fn sub_store(&self, prefix: &str) -> Self {
        let mut tensors = BTreeMap::new();
        for (name, pack) in &self.tensors {
            if let Some(stripped) = name.strip_prefix(prefix) {
                let mut cloned = pack.clone();
                cloned.set_name(stripped);
                tensors.insert(stripped.to_string(), cloned);
            }
        }
        Self {
            shards: self.shards.clone(),
            raw_entries: self.raw_entries.clone(),
            metadata: self.metadata.clone(),
            tensors,
            adapter: self.adapter.clone(),
            allow_partial: self.allow_partial,
        }
    }

    /// Creates a lightweight store view excluding tensors under `excluded_prefix` (e.g. `"blocks."`).
    pub fn without_prefix(&self, excluded_prefix: &str) -> Self {
        let tensors = self
            .tensors
            .iter()
            .filter(|(name, _)| !name.starts_with(excluded_prefix))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        Self {
            shards: self.shards.clone(),
            raw_entries: self.raw_entries.clone(),
            metadata: self.metadata.clone(),
            tensors,
            adapter: self.adapter.clone(),
            allow_partial: self.allow_partial,
        }
    }

    /// Returns the number of memory-mapped SafeTensors shard files in this store.
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    /// Returns a shared byte-slice handle for `shard_idx`'s memory map.
    pub fn shard_mmap_bytes(&self, shard_idx: usize) -> Arc<dyn AsRef<[u8]> + Send + Sync> {
        Arc::new(SharedMmapBytes(self.shards[shard_idx].map.clone()))
    }

    /// Returns the optional `F_NOCACHE` file descriptor for `shard_idx`.
    pub fn shard_nocache_file(&self, shard_idx: usize) -> Option<Arc<File>> {
        self.shards[shard_idx].nocache_file.clone()
    }

    /// Returns the on-disk file path of `shard_idx`.
    pub fn shard_path(&self, shard_idx: usize) -> Option<&Path> {
        self.shards.get(shard_idx).map(|s| s.path.as_path())
    }

    /// Looks up the on-disk [`RawTensorEntry`] for `name` (absent for synthesized in-memory tensors).
    pub fn raw_entry(&self, name: &str) -> Option<&RawTensorEntry> {
        self.raw_entries.get(name)
    }

    /// Returns a shared byte-slice handle for shard `0`'s memory map.
    pub fn shared_mmap_bytes(&self) -> Arc<dyn AsRef<[u8]> + Send + Sync> {
        self.shard_mmap_bytes(0)
    }

    /// Returns the optional `F_NOCACHE` file descriptor for shard `0`.
    pub fn nocache_file(&self) -> Option<Arc<File>> {
        self.shard_nocache_file(0)
    }

    /// Returns `(dtype, shape, byte_range)` for an unswapped parameter residing in shard `0`.
    pub fn raw_tensor_range(&self, name: &str) -> Option<(DType, &Shape, Range<usize>)> {
        let e = self.raw_entries.get(name)?;
        if e.shard_idx != 0 || e.swap_first_axis_halves {
            return None;
        }
        Some((e.dtype, &e.shape, e.range.clone()))
    }

    /// Returns `(dtype, shape, bytes, byte_range)` for any unswapped on-disk parameter across shards.
    pub fn raw_tensor_slice(&self, name: &str) -> Option<(DType, &Shape, &[u8], Range<usize>)> {
        let e = self.raw_entries.get(name)?;
        if e.swap_first_axis_halves {
            return None;
        }
        let bytes = self.shards.get(e.shard_idx)?.map.get(e.range.clone())?;
        Some((e.dtype, &e.shape, bytes, e.range.clone()))
    }

    /// Advises the OS pager (`MADV_DONTNEED`) to release interior 16 KB pages in `range` on shard `0`
    /// when the checkpoint exceeds 24 GiB.
    pub fn evict_range(&self, range: &Range<usize>) {
        if let Some(s0) = self.shards.first() {
            madvise_dontneed_interior(&s0.map, range);
        }
    }
}

impl ModuleStore for MmapSafetensorsStore {
    type Error = String;

    fn collect_from<M: ModuleSnapshot>(&mut self, _module: &M) -> Result<(), Self::Error> {
        Err("MmapSafetensorsStore is read-only".to_string())
    }

    fn apply_to<M: ModuleSnapshot>(&mut self, module: &mut M) -> Result<ApplyResult, Self::Error> {
        let tensors: Vec<StoreTensor> = self.tensors.values().cloned().collect();
        let result = module.apply(tensors, None, Some(self.adapter.clone()), false);
        if !result.errors.is_empty() {
            return Err(format!("Safetensors apply errors: {:?}", result.errors));
        }
        if !self.allow_partial && !result.missing.is_empty() {
            return Err(format!("Missing tensors in safetensors: {:?}", result.missing));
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

/// Lightweight header inspection helpers implemented for every Burn [`ModuleStore`].
pub trait StoreProbe: ModuleStore {
    /// Returns `true` if the store contains a tensor named `name`.
    fn has(&mut self, name: &str) -> Result<bool> {
        self.get_tensor(name)
            .map(|t| t.is_some())
            .map_err(|e| anyhow!("{e}"))
    }

    /// Returns the declared dimensions of tensor `name` without materializing its payload.
    fn shape(&mut self, name: &str) -> Result<Vec<usize>> {
        self.get_tensor(name)
            .map_err(|e| anyhow!("{e}"))?
            .map(|p| p.shape().to_vec())
            .ok_or_else(|| anyhow!("missing tensor '{name}'"))
    }

    /// Returns the declared [`DType`] of tensor `name` without materializing its payload.
    fn dtype(&mut self, name: &str) -> Result<DType> {
        self.get_tensor(name)
            .map_err(|e| anyhow!("{e}"))?
            .map(|p| p.dtype())
            .ok_or_else(|| anyhow!("missing tensor '{name}'"))
    }

    /// Counts contiguous numbered layers `{prefix}.{0..N}.{suffix}` present in the store.
    fn count_layers(&mut self, prefix: &str, suffix: &str) -> Result<usize> {
        let mut idx = 0usize;
        while self.has(&format!("{prefix}.{idx}.{suffix}"))? {
            idx += 1;
        }
        Ok(idx)
    }
}

impl<S: ModuleStore> StoreProbe for S {}

/// Standard PyTorch `.safetensors` store preserving on-disk dtypes (`BF16`/`F16`/`F32`).
pub fn pytorch_store(path: &Path) -> Result<MmapSafetensorsStore> {
    MmapSafetensorsStore::open(path)
}

/// `.safetensors` store casting all floating-point parameters to `F32` on load (used for FP16 VideoVAE).
pub fn f32_pytorch_store(path: &Path) -> Result<MmapSafetensorsStore> {
    Ok(MmapSafetensorsStore::open(path)?
        .with_adapter(PyTorchNormAdapter.chain(FloatCastAdapter::to(DType::F32))))
}

/// `.safetensors` store with key remapping for the DAC encoder + BigVGAN Audio VAE.
pub fn audio_vae_store(path: &Path) -> Result<MmapSafetensorsStore> {
    let mut rules: Vec<(String, String)> = vec![
        (
            r"^decoder\.ups\.(\d+)\.0\.".to_string(),
            "decoder.ups.${1}.".to_string(),
        ),
        (
            r"^encoder\.block\.0\.".to_string(),
            "encoder.conv_in.".to_string(),
        ),
    ];
    for stage in 0..5 {
        let b = stage + 1;
        rules.push((
            format!(r"^encoder\.block\.{b}\.block\.(\d+)\.block\.0\."),
            format!("encoder.stages.{stage}.units.${{1}}.act1."),
        ));
        rules.push((
            format!(r"^encoder\.block\.{b}\.block\.(\d+)\.block\.1\."),
            format!("encoder.stages.{stage}.units.${{1}}.conv1."),
        ));
        rules.push((
            format!(r"^encoder\.block\.{b}\.block\.(\d+)\.block\.2\."),
            format!("encoder.stages.{stage}.units.${{1}}.act2."),
        ));
        rules.push((
            format!(r"^encoder\.block\.{b}\.block\.(\d+)\.block\.3\."),
            format!("encoder.stages.{stage}.units.${{1}}.conv2."),
        ));
        rules.push((
            format!(r"^encoder\.block\.{b}\.block\.3\."),
            format!("encoder.stages.{stage}.act_down."),
        ));
        rules.push((
            format!(r"^encoder\.block\.{b}\.block\.4\."),
            format!("encoder.stages.{stage}.conv_down."),
        ));
    }
    rules.push((
        r"^encoder\.block\.6\.".to_string(),
        "encoder.act_out.".to_string(),
    ));
    rules.push((
        r"^encoder\.block\.7\.".to_string(),
        "encoder.conv_out.".to_string(),
    ));

    let remapper = KeyRemapper::from_patterns(rules).context("invalid AudioVae key remapper")?;
    Ok(MmapSafetensorsStore::open(path)?
        .remap(&remapper)
        .with_adapter(
            PyTorchNormAdapter
                .chain(AudioVaeAdapter)
                .chain(FloatCastAdapter::to(DType::F32)),
        ))
}

/// Decode-only `.safetensors` store for BigVGAN `AudioVae` skipping `encoder.*`, `pre_block.*`,
/// and `mean_proj.*` weights and avoiding 33 unused encoder regex compilations.
pub fn audio_vae_decoder_store(path: &Path) -> Result<MmapSafetensorsStore> {
    let remapper = KeyRemapper::new()
        .add_pattern(r"^decoder\.ups\.(\d+)\.0\.", "decoder.ups.${1}.")
        .context("invalid AudioVae decoder key remapper")?;
    Ok(MmapSafetensorsStore::open(path)?
        .without_prefix("encoder.")
        .without_prefix("pre_block.")
        .without_prefix("mean_proj.")
        .remap(&remapper)
        .allow_partial(true)
        .with_adapter(
            PyTorchNormAdapter
                .chain(AudioVaeAdapter)
                .chain(FloatCastAdapter::to(DType::F32)),
        ))
}

/// `.safetensors` store for H3-Image VAE checkpoints (handles `decoder.blocks.*` alias,
/// 5D->4D `CausalConv3d` weight slicing, 2D->3D `register_tokens`, `F32` upcasting, and
/// official `MiniMaxAI/MiniMax-H3-Image/vae/diffusion_pytorch_model.safetensors` directories).
pub fn image_vae_store(path: &Path) -> Result<MmapSafetensorsStore> {
    let resolved = if path.is_dir() {
        let vae_sub = path.join("vae/diffusion_pytorch_model.safetensors");
        let direct_dp = path.join("diffusion_pytorch_model.safetensors");
        let direct_m = path.join("model.safetensors");
        if vae_sub.is_file() {
            vae_sub
        } else if direct_dp.is_file() {
            direct_dp
        } else if direct_m.is_file() {
            direct_m
        } else {
            path.to_path_buf()
        }
    } else {
        path.to_path_buf()
    };
    let remapper = KeyRemapper::new()
        .add_pattern(r"^decoder\.blocks\.", "decoder.transformer_blocks.")
        .context("invalid ImageVae key remapper")?;
    Ok(MmapSafetensorsStore::open(&resolved)?
        .remap(&remapper)
        .with_adapter(
            PyTorchNormAdapter
                .chain(ImageVaeAdapter)
                .chain(FloatCastAdapter::to(DType::F32)),
        ))
}
