//! Multimodal Diffusion Transformer (`DiT`) architecture, timestep conditioning, PDD image head,
//! and unified-memory residency engine for MiniMax H3 and HyperFlow.
//!
//! # Architecture Overview
//!
//! [`Dit`] processes a single packed sequence of modality segments defined by
//! [`crate::layout::Layout`] (`Text`, optional `VisualCondition` / `AudioCondition`, `Audio`, and
//! `Video`):
//!
//! 1. **Prompt refinement**: Unnormalized Qwen3-VL hidden states (`[N_txt, text_dim]`) are
//!    projected to `hidden_size` via `condition_proj` and refined once per prompt by the
//!    unmodulated bidirectional [`TokenRefiner`]. [`DitRunner::release_refiner`] can then drop the
//!    refiner blocks (~`1.2 GiB`) before iterative denoising begins.
//! 2. **Dual-stream AV vs. single-stream Image modes**:
//!    - *Audio-Video (`fl2va`, `ref2va`, `HyperFlow`)*: `2x2` patchified video latents (`96` dims
//!      via [`patchify`]) and packed stereo audio latents (`32` dims via [`pack_audio`]) are
//!      embedded by `video_patch_proj` and `audio_patch_proj`, attended jointly across `dit_layers`
//!      modulated [`DitBlock`]s with 3-axis partial RoPE, and projected to flow velocities by
//!      `final_layer.video_out` and `final_layer.audio_out` ([`DitRunner::forward`],
//!      [`DitRunner::forward_step`]).
//!    - *H3-Image*: Sets `audio_patch_proj` and `audio_out` to `None` and decodes single-frame
//!      image velocity fields through a stacked Piecewise Distribution Distillation (`PDD`) head
//!      in `final_layer.video_out` ([`DitRunner::forward_image`], [`pdd_sample_sigmas`]).
//! 3. **Generalized projections ([`LinearProj`], [`QkvProj`])**: Every block projection transparently
//!    dispatches dense column-major GEMMs ([`LinearProj::Dense`]), GPU-dequantized GGUF
//!    super-blocks ([`LinearProj::Quant`]), or low-rank factorized `down -> up` pairs
//!    ([`LinearProj::LowRank`], used in distilled HyperFlow blocks) with either fused or split QKV
//!    layouts.
//!
//! # Timestep Conditioning (`1`-Time vs. `2`-Time `(t, r)`)
//!
//! [`TimeModulation`] unifies three checkpoint conditioning conventions:
//!
//! - **Pre-baked curve table ([`TimeModulation::CurveTable`])**: Comfy-packaged checkpoints store
//!   `adaln_t_table` (`[adaln_steps, adaln_rank]`, `1025 x 8`) with `SiLU` already folded in;
//!   [`TimeModulation::embed`] linearly interpolates adjacent rows over `t in [0.0, 1.0]`.
//! - **1-time sinusoidal embedder ([`TimeModulation::Embedder`], `two_time == false`)**: Official
//!   checkpoints evaluate [`TimeEmbedder`] (`flip_sin_to_cos = true` sinusoidal embedding + 2-layer
//!   MLP) followed by a post-MLP `SiLU` in `F32`.
//! - **HyperFlow 2-time `(t, r)` embedder (`two_time == true`)**: Evaluates both `time_embedder(t)`
//!   at the current timestep and `endpoint_time_embedder(r)` at the step endpoint, blends them as
//!   `cur + (end - cur) * hyperflow_gate`, and applies `SiLU` in `F32`.
//!
//! # `F_NOCACHE` Slab Packing and Ring Prefetching
//!
//! When `stream_weights == false`, [`DitRunner::load`] packs per-block SafeTensors or GGUF weights
//! into contiguous `SharedWeightSlab` allocations backed by `F_NOCACHE` file descriptors so disk
//! reads bypass macOS kernel page-cache duplication (pinning up to `MINIMAX_RESIDENCY_BLOCKS`
//! blocks when residency groups are active). After loading, the runner requests available
//! slabs in `28..38`. During denoising it requests a slab 16 blocks ahead, wrapping at the last block.
//! When `stream_weights == true`, blocks stream one at a time from mmap/GGUF storage with
//! per-block page eviction and pool cleanup.
use crate::gguf::GgufStore;
use crate::layout::{Kind, Layout, SegmentRow};
use crate::model_store::{
    MmapSafetensorsStore, RawTensorEntry, StoreProbe, pytorch_store, sidecar_config_path,
};
use crate::norm::RmsNorm;
use crate::ops::{self, apply_linear, col_linear};
use crate::{DType, Device, Tensor, TensorData, sync_and_cleanup};
use anyhow::{Context, Result, anyhow, bail, ensure};
use burn::config::Config;
use burn::module::{Initializer, Param};
use burn::nn::Linear;
use burn::store::{ApplyResult, ModuleStore};
use burn::tensor::activation::silu;
use contracts::debug_requires;
use std::collections::HashMap;
use std::path::Path;

/// Default 6-step (`7`-point) Piecewise Distribution Distillation (`PDD`) sigma grid for H3-Image.
pub const DEFAULT_PDD_SIGMAS: [f32; 7] = [
    1.0,
    0.967_523_694_038_391_1_f64 as f32,
    0.887_548_506_259_918_2_f64 as f32,
    0.75,
    0.532_773_911_952_972_4_f64 as f32,
    0.232_008_874_416_351_32_f64 as f32,
    0.0,
];

/// Official `VideoRebirthAI/hyperflow-h3-flash` raw unshifted 4-step (`5`-point) sigma schedule.
pub const HYPERFLOW_SIGMAS_4: [f32; 5] = [1.0, 0.681_872, 0.205_019, 0.036_496, 0.0];

/// Official `VideoRebirthAI/hyperflow-h3-flash` raw unshifted 6-step (`7`-point, default) sigma schedule.
pub const HYPERFLOW_SIGMAS_6: [f32; 7] = [
    1.0, 0.825_217, 0.471_725, 0.147_401, 0.049_626, 0.015_517, 0.0,
];

/// Official `VideoRebirthAI/hyperflow-h3-flash` raw unshifted 8-step (`9`-point) sigma schedule.
pub const HYPERFLOW_SIGMAS_8: [f32; 9] = [
    1.0, 0.931_506, 0.839_236, 0.703_462, 0.5, 0.296_538, 0.160_764, 0.068_494, 0.0,
];

/// Applies flow-matching noise-schedule time shifting `shift * s / (1 + (shift - 1) * s)` over
/// `s in [0.0, 1.0]`, clamping `<= 0.0` to `0.0` and `>= 1.0` to `1.0`.
///
/// MiniMax H3 audio-video schedules apply `shift = 12.0` to video sigmas and `shift = 3.0` to
/// audio sigmas.
///
/// # Examples
///
/// ```
/// use minimax_h3::dit::shift_sigma;
///
/// assert_eq!(shift_sigma(0.0, 12.0), 0.0);
/// assert_eq!(shift_sigma(1.0, 12.0), 1.0);
/// assert!((shift_sigma(0.5, 3.0) - 0.75).abs() < 1e-6);
/// ```
#[inline]
pub fn shift_sigma(s: f32, shift: f32) -> f32 {
    if s <= 0.0 {
        0.0
    } else if s >= 1.0 {
        1.0
    } else {
        shift * s / (1.0 + (shift - 1.0) * s)
    }
}

/// Packs `2x2` spatial latent patches from `[1, C, T, H, W]` into `[T * H * W / 4, C * 4]`.
///
/// # Panics
///
/// Panics if the batch dimension `z.dims()[0] != 1` or if `H` or `W` is odd.
pub fn patchify(z: Tensor<5>) -> Tensor<2> {
    let [b, c, t, h, w] = z.dims();
    assert_eq!(b, 1);
    assert_eq!(h % 2 + w % 2, 0);
    z.reshape([c, t, h / 2, 2, w / 2, 2])
        .permute([1, 2, 4, 0, 3, 5])
        .reshape([t * h * w / 4, c * 4])
}

/// Unpacks `[T * H * W / 4, 96]` `2x2` patch tokens back into `[1, 24, T, H, W]` video/image latents.
///
/// # Panics
///
/// Panics if `H` or `W` is odd or if `z` does not contain `T * (H / 2) * (W / 2) * 96` elements.
pub fn unpatchify(z: Tensor<2>, [t, h, w]: [usize; 3]) -> Tensor<5> {
    z.reshape([t, h / 2, w / 2, 24, 2, 2])
        .permute([3, 0, 1, 4, 2, 5])
        .reshape([1, 24, t, h, w])
}

/// Flattens `[1, C, S, T]` stereo audio latents into sequence-major `[S * T, C]` DiT tokens.
pub fn pack_audio(z: Tensor<4>) -> Tensor<2> {
    let [_, c, s, t] = z.dims();
    z.reshape([c, s, t]).permute([1, 2, 0]).reshape([s * t, c])
}

/// Reshapes `[2 * T, C]` DiT audio output tokens back into `[1, C, 2, T]` stereo audio latents.
pub fn unpack_audio(z: Tensor<2>) -> Tensor<4> {
    let [n, c] = z.dims();
    z.reshape([2, n / 2, c])
        .permute([2, 0, 1])
        .reshape([1, c, 2, n / 2])
}

/// Resamples a descending `[1.0, ..., 0.0]` PDD or HyperFlow sigma `grid` to `points` knots via
/// piecewise-linear interpolation.
///
/// Returns `grid.to_vec()` unchanged when `points == grid.len()`, and pins the endpoints to `1.0`
/// and `0.0` otherwise.
///
/// # Errors
///
/// Returns an error if `points < 2` or `grid.len() < 2`.
///
/// # Examples
///
/// ```
/// use minimax_h3::dit::{DEFAULT_PDD_SIGMAS, pdd_sample_sigmas};
///
/// let same = pdd_sample_sigmas(7, &DEFAULT_PDD_SIGMAS).unwrap();
/// assert_eq!(same, DEFAULT_PDD_SIGMAS);
///
/// let sub = pdd_sample_sigmas(4, &DEFAULT_PDD_SIGMAS).unwrap();
/// assert_eq!(sub.len(), 4);
/// assert_eq!((sub[0], sub[3]), (1.0, 0.0));
/// ```
pub fn pdd_sample_sigmas(points: usize, grid: &[f32]) -> Result<Vec<f32>> {
    ensure!(
        points >= 2 && grid.len() >= 2,
        "PDD sampler requires >= 2 grid points"
    );
    if points == grid.len() {
        return Ok(grid.to_vec());
    }
    let rev: Vec<f32> = grid.iter().copied().rev().collect();
    let n = (rev.len() - 1) as f32;
    Ok((0..points)
        .map(|idx| {
            if idx == 0 {
                1.0
            } else if idx + 1 == points {
                0.0
            } else {
                let percent = idx as f32 / (points - 1) as f32;
                let pos = (1.0 - percent).clamp(0.0, 1.0) * n;
                let lo = (pos.floor() as usize).min(rev.len() - 2);
                let frac = pos - lo as f32;
                rev[lo] + (rev[lo + 1] - rev[lo]) * frac
            }
        })
        .collect())
}

/// Returns `true` when `path` points to an existing regular file with a `.gguf` extension
/// (case-insensitive).
pub fn is_gguf_path(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

/// Architectural and noise-schedule configuration for [`Dit`] and [`DitRunner`].
///
/// Can be constructed from presets ([`DitConfig::h3_av`]), loaded from sidecar JSON, or probed
/// directly from SafeTensors / Diffusers / GGUF checkpoints via [`DitConfig::resolve_path`].
#[derive(Config, Debug)]
pub struct DitConfig {
    /// Input width of text conditioning states entering `condition_proj` (`5120` for Qwen3-VL 32B).
    pub text_dim: usize,
    /// Shared residual stream width across [`TokenRefiner`] and [`DitBlock`]s (`5376` in H3 AV).
    pub hidden_size: usize,
    /// Total query/key/value inner width (`heads * head_dim`, `7168` in H3 AV).
    pub attn_dim: usize,
    /// Per-head attention width (`128`).
    pub head_dim: usize,
    /// SwiGLU intermediate width in [`DitBlock`] (`fc1` projects to `2 * ffn_dim`).
    pub ffn_dim: usize,
    /// Optional distinct SwiGLU intermediate width for [`TokenRefiner`] blocks (`None` uses `ffn_dim`).
    pub refiner_ffn_dim: Option<usize>,
    /// Number of bidirectional [`RefinerBlock`]s inside [`TokenRefiner`] (`2` in H3 AV).
    pub refiner_layers: usize,
    /// Number of active modulated [`DitBlock`] layers (`50` in full H3 AV).
    pub dit_layers: usize,
    /// Patchified video/image input width (`96 = 24 * 2 * 2`).
    pub video_patch_dim: usize,
    /// Packed audio input width (`Some(32)` for AV checkpoints, `None` for H3-Image).
    pub audio_patch_dim: Option<usize>,
    /// Number of inverse frequencies per spatial/temporal axis (`16`, yielding `3 * 16 = 48` rotary pairs).
    pub rope_dim: usize,
    /// Row count of pre-baked `adaln_t_table` (`1025` when `use_time_embedder == false`, `0` otherwise).
    pub adaln_steps: usize,
    /// Bottleneck width of timestep embeddings feeding per-block `adaln_proj` (`8` in H3 AV).
    pub adaln_rank: usize,
    /// Output width of `final_layer.video_out` (`96` for 1-head AV, `96 * pdd_steps` for PDD H3-Image).
    pub video_out_dim: usize,
    /// Output width of `final_layer.audio_out` (`Some(32)` for AV checkpoints, `None` for H3-Image).
    pub audio_out_dim: Option<usize>,
    /// Epsilon (`1e-5` default) used by all [`RmsNorm`] layers in [`Dit`].
    #[config(default = 1e-5)]
    pub norm_eps: f64,
    /// Optional explicit `(pdd_steps + 1)`-point PDD sigma schedule read from checkpoint metadata.
    pub pdd_sigmas: Option<Vec<f32>>,
    /// Whether timestep embeddings come from [`TimeEmbedder`] (`true`) instead of `adaln_t_table` (`false`).
    #[config(default = false)]
    pub use_time_embedder: bool,
    /// Whether `endpoint_time_embedder` is active for HyperFlow 2-time `(t, r)` conditioning.
    #[config(default = false)]
    pub two_time: bool,
    /// Sinusoidal channel count entering [`TimeEmbedder::proj_in`] (`256` default).
    #[config(default = 256)]
    pub timestep_input_dim: usize,
    /// Hidden width between [`TimeEmbedder::proj_in`] and [`TimeEmbedder::proj_out`] (`5376` default).
    #[config(default = 5376)]
    pub time_embed_hidden_size: usize,
    /// Interpolation weight (`0.25` default) blending `endpoint_time_embedder` into `time_embedder`.
    #[config(default = 0.25)]
    pub hyperflow_gate: f32,
    /// Optional raw unshifted HyperFlow sigma schedule embedded in the checkpoint.
    pub hyperflow_sigmas: Option<Vec<f32>>,
}

impl DitConfig {
    /// Returns the preset [`DitConfig`] for Comfy-Org MiniMax H3 audio-video checkpoints (`fl2va`
    /// and `ref2va`).
    ///
    /// # Examples
    ///
    /// ```
    /// use minimax_h3::dit::DitConfig;
    ///
    /// let cfg = DitConfig::h3_av();
    /// assert_eq!(cfg.dit_layers, 50);
    /// assert_eq!(cfg.hidden_size, 5376);
    /// assert_eq!(cfg.effective_refiner_ffn_dim(), 14336);
    /// ```
    pub fn h3_av() -> Self {
        Self {
            text_dim: 5120,
            hidden_size: 5376,
            attn_dim: 7168,
            head_dim: 128,
            ffn_dim: 14336,
            refiner_ffn_dim: None,
            refiner_layers: 2,
            dit_layers: 50,
            video_patch_dim: 96,
            audio_patch_dim: Some(32),
            rope_dim: 16,
            adaln_steps: 1025,
            adaln_rank: 8,
            video_out_dim: 96,
            audio_out_dim: Some(32),
            norm_eps: 1e-5,
            pdd_sigmas: None,
            use_time_embedder: false,
            two_time: false,
            timestep_input_dim: 256,
            time_embed_hidden_size: 5376,
            hyperflow_gate: 0.25,
            hyperflow_sigmas: None,
        }
    }

    /// Returns `refiner_ffn_dim` when explicitly set, falling back to `self.ffn_dim`.
    pub fn effective_refiner_ffn_dim(&self) -> usize {
        self.refiner_ffn_dim.unwrap_or(self.ffn_dim)
    }

    /// Resolves [`DitConfig`] from a `.gguf` file, `.safetensors` file, or sharded/Diffusers
    /// checkpoint directory at `path`.
    ///
    /// # Errors
    ///
    /// Returns an error if `path` cannot be opened or if sidecar/checkpoint probing fails.
    pub fn resolve_path(path: &Path) -> Result<Self> {
        if is_gguf_path(path) {
            let mut store = GgufStore::open(path, DType::F32)?;
            Self::resolve_gguf(path, &mut store)
        } else {
            let mut store = pytorch_store(path)?;
            Self::resolve(path, &mut store)
        }
    }

    /// Resolves [`DitConfig`] from an open SafeTensors `store` (checking external sidecar JSON and
    /// header metadata before probing tensor shapes, PDD head counts, and HyperFlow scalars).
    ///
    /// # Errors
    ///
    /// Returns an error if required tensors are missing or if `pdd_steps` / `pdd_sigmas` metadata
    /// disagrees with `final_layer.video_out.weight` dimensions.
    pub fn resolve(path: &Path, store: &mut MmapSafetensorsStore) -> Result<Self> {
        if let Some(cfg_path) = sidecar_config_path(path) {
            return Self::load(&cfg_path).map_err(|e| anyhow!("{e}"));
        }

        let mut meta_steps: Option<usize> = None;
        let mut meta_sigmas: Option<Vec<f32>> = None;
        if let Some(raw) = store.metadata().get("dit_config") {
            return serde_json::from_str(raw).map_err(|e| anyhow!("{e}"));
        }
        if let Some(raw) = store.metadata().get("pdd_sigmas_json")
            && let Ok(arr) = serde_json::from_str::<Vec<f32>>(raw)
            && !arr.is_empty()
        {
            meta_sigmas = Some(arr);
        }
        if let Some(raw) = store.metadata().get("config") {
            if let Ok(cfg) = serde_json::from_str::<Self>(raw) {
                return Ok(cfg);
            }
            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(raw)
                && let Some(tr) = parsed.get("transformer")
            {
                if let Some(s) = tr.get("pdd_steps").and_then(|v| v.as_u64()) {
                    meta_steps = Some(s as usize);
                }
                if let Some(arr) = tr.get("pdd_sigmas").and_then(|v| v.as_array()) {
                    let vals: Vec<f32> = arr
                        .iter()
                        .filter_map(|v| v.as_f64().map(|x| x as f32))
                        .collect();
                    if !vals.is_empty() {
                        meta_sigmas = Some(vals);
                    }
                }
            }
        }

        let mut cfg = Self::from_store(store)?;
        if let Some(pack) = store.get_tensor("hyperflow_gate").ok().flatten().cloned()
            && let Ok(td) = pack.into_data()
            && let Ok(vals) = td.try_to_vec::<f32>()
            && let Some(&g) = vals.first()
        {
            cfg.hyperflow_gate = g;
        }
        if let Some(pack) = store.get_tensor("hyperflow_sigmas").ok().flatten().cloned()
            && let Ok(td) = pack.into_data()
            && let Ok(vals) = td.try_to_vec::<f32>()
            && vals.len() >= 2
        {
            cfg.hyperflow_sigmas = Some(vals);
        }

        let inferred_steps = cfg.video_out_dim / 96;
        if let Some(ms) = meta_steps {
            ensure!(
                ms == inferred_steps,
                "checkpoint pdd_steps metadata ({ms}) disagrees with video_out rows ({})",
                cfg.video_out_dim
            );
        }
        if let Some(s) = meta_sigmas {
            ensure!(
                s.len() == inferred_steps + 1,
                "pdd_sigmas length {} must equal pdd_steps + 1 ({})",
                s.len(),
                inferred_steps + 1
            );
            cfg.pdd_sigmas = Some(s);
        }
        Ok(cfg)
    }

    /// Resolves [`DitConfig`] from an open [`GgufStore`] (checking sidecar JSON, probing tensor
    /// shapes, and reading optional `hyperflow_gate`, `hyperflow_sigmas`, and `minimax_h3.pdd_sigmas`).
    ///
    /// # Errors
    ///
    /// Returns an error if sidecar parsing fails or if required GGUF tensors are missing.
    pub fn resolve_gguf(path: &Path, store: &mut GgufStore) -> Result<Self> {
        if let Some(cfg_path) = sidecar_config_path(path) {
            return Self::load(&cfg_path).map_err(|e| anyhow!("{e}"));
        }
        let mut cfg = Self::from_store(store)?;
        if store.has_entry("hyperflow_gate")
            && let Ok(vals) = store.values_f32("hyperflow_gate")
            && let Some(&g) = vals.first()
        {
            cfg.hyperflow_gate = g;
        }
        if store.has_entry("hyperflow_sigmas")
            && let Ok(vals) = store.values_f32("hyperflow_sigmas")
            && vals.len() >= 2
        {
            cfg.hyperflow_sigmas = Some(vals);
        }
        if let Some(arr) = store
            .metadata()
            .get("minimax_h3.pdd_sigmas")
            .and_then(|v| v.as_array())
        {
            let vals: Vec<f32> = arr
                .iter()
                .filter_map(|v| v.as_f64().map(|x| x as f32))
                .collect();
            if vals.len() == cfg.video_out_dim / 96 + 1 {
                cfg.pdd_sigmas = Some(vals);
            }
        }
        Ok(cfg)
    }

    /// Infers [`DitConfig`] purely by probing tensor shapes and presence flags in `store`
    /// (supporting fused/split QKV, dense/low-rank projections, `adaln_t_table` vs.
    /// `time_embedder` / `endpoint_time_embedder`, and AV vs. Image heads).
    ///
    /// # Errors
    ///
    /// Returns an error if mandatory DiT tensors are absent or have invalid shapes.
    pub fn from_store<S: StoreProbe>(store: &mut S) -> Result<Self> {
        let cond = store.shape("condition_proj.weight")?;
        let attn_dim = if store.has("blocks.0.attn.qkv_proj.weight")? {
            store.shape("blocks.0.attn.qkv_proj.weight")?[0] / 3
        } else if store.has("blocks.0.attn.qkv_proj.up.weight")? {
            store.shape("blocks.0.attn.qkv_proj.up.weight")?[0] / 3
        } else if store.has("blocks.0.attn.q_proj.weight")? {
            store.shape("blocks.0.attn.q_proj.weight")?[0]
        } else if store.has("blocks.0.attn.q_proj.up.weight")? {
            store.shape("blocks.0.attn.q_proj.up.weight")?[0]
        } else {
            bail!("missing blocks.0 attention Q/QKV weights");
        };
        let q_norm = store.shape("blocks.0.attn.q_norm.weight")?;
        let ffn_dim = if store.has("blocks.0.mlp.fc2.weight")? {
            store.shape("blocks.0.mlp.fc2.weight")?[1]
        } else if store.has("blocks.0.mlp.fc1.weight")? {
            store.shape("blocks.0.mlp.fc1.weight")?[0] / 2
        } else if store.has("blocks.0.mlp.fc1.up.weight")? {
            store.shape("blocks.0.mlp.fc1.up.weight")?[0] / 2
        } else {
            bail!("missing blocks.0 MLP weights");
        };
        let refiner_ffn_dim = if store.has("token_refiner.blocks.0.mlp.fc2.weight")? {
            let rf = store.shape("token_refiner.blocks.0.mlp.fc2.weight")?[1];
            (rf != ffn_dim).then_some(rf)
        } else {
            None
        };
        let vp = store.shape("video_patch_proj.weight")?;
        let rope = store.shape("rope.inv_freq")?;
        let vo = store.shape("final_layer.video_out.weight")?;

        let (adaln_steps, adaln_rank, use_time_embedder, two_time, timestep_input_dim, time_embed_hidden_size) =
            if store.has("adaln_t_table")? {
                let adaln = store.shape("adaln_t_table")?;
                (adaln[0], adaln[1], false, false, 256, cond[0])
            } else if store.has("time_embedder.proj_in.weight")? {
                let pi = store.shape("time_embedder.proj_in.weight")?;
                let po = store.shape("time_embedder.proj_out.weight")?;
                let has_end = store.has("endpoint_time_embedder.proj_in.weight")?;
                (0, po[0], true, has_end, pi[1], pi[0])
            } else {
                bail!("checkpoint has neither 'adaln_t_table' nor 'time_embedder.proj_in.weight'");
            };

        let refiner_layers = store.count_layers("token_refiner.blocks", "norm1.weight")?;
        let dit_layers = store.count_layers("blocks", "norm1.weight")?;
        ensure!(
            refiner_layers > 0 && dit_layers > 0,
            "invalid DiT layer counts (refiner={refiner_layers}, dit={dit_layers})"
        );
        ensure!(
            vo[0] > 0 && vo[0].is_multiple_of(96),
            "final_layer.video_out.weight rows ({}) must be a positive multiple of 96",
            vo[0]
        );

        let audio_patch_dim = if store.has("audio_patch_proj.weight")? {
            Some(store.shape("audio_patch_proj.weight")?[1])
        } else {
            None
        };
        let audio_out_dim = if store.has("final_layer.audio_out.weight")? {
            Some(store.shape("final_layer.audio_out.weight")?[0])
        } else {
            None
        };

        Ok(Self {
            text_dim: cond[1],
            hidden_size: cond[0],
            attn_dim,
            head_dim: q_norm[0],
            ffn_dim,
            refiner_ffn_dim,
            refiner_layers,
            dit_layers,
            video_patch_dim: vp[1],
            audio_patch_dim,
            rope_dim: rope[0],
            adaln_steps,
            adaln_rank,
            video_out_dim: vo[0],
            audio_out_dim,
            norm_eps: 1e-5,
            pdd_sigmas: None,
            use_time_embedder,
            two_time,
            timestep_input_dim,
            time_embed_hidden_size,
            hyperflow_gate: 0.25,
            hyperflow_sigmas: None,
        })
    }

    /// Returns `(pdd_steps, base_sigmas)` for H3-Image PDD denoising (`pdd_steps = video_out_dim / 96`),
    /// using `self.pdd_sigmas` when present, [`DEFAULT_PDD_SIGMAS`] when `pdd_steps == 6`, or a
    /// uniform descending grid otherwise.
    pub fn pdd_schedule(&self) -> (usize, Vec<f32>) {
        let pdd_steps = self.video_out_dim / 96;
        let sigmas = if let Some(s) = &self.pdd_sigmas {
            s.clone()
        } else if pdd_steps == 6 {
            DEFAULT_PDD_SIGMAS.to_vec()
        } else {
            (0..=pdd_steps)
                .map(|k| 1.0 - k as f32 / pdd_steps as f32)
                .collect()
        };
        (pdd_steps, sigmas)
    }

    /// Resolves `(grid_points, video_sigmas, audio_sigmas)` for audio-video denoising, applying
    /// `shift = 12.0` to video and `shift = 3.0` to audio via [`shift_sigma`].
    ///
    /// Passing `requested_points == 0` selects the model family default: `7` grid points (`6` steps
    /// on [`HYPERFLOW_SIGMAS_6`]) when `self.two_time == true`, or `25` grid points (`24` uniform
    /// Euler steps) when `self.two_time == false`.
    ///
    /// # Errors
    ///
    /// Returns an error if `requested_points == 1` (fewer than `2` grid points).
    pub fn av_schedules(&self, requested_points: usize) -> Result<(usize, Vec<f32>, Vec<f32>)> {
        if self.two_time {
            let base = self
                .hyperflow_sigmas
                .as_deref()
                .unwrap_or(&HYPERFLOW_SIGMAS_6);
            let raw = match requested_points {
                0 | 7 => base.to_vec(),
                5 => HYPERFLOW_SIGMAS_4.to_vec(),
                9 => HYPERFLOW_SIGMAS_8.to_vec(),
                pts if pts >= 2 => pdd_sample_sigmas(pts, base)?,
                other => bail!("HyperFlow steps must be 0 or >= 2, got {other}"),
            };
            let vs: Vec<f32> = raw.iter().map(|&s| shift_sigma(s, 12.0)).collect();
            let as_: Vec<f32> = raw.iter().map(|&s| shift_sigma(s, 3.0)).collect();
            Ok((raw.len(), vs, as_))
        } else {
            let pts = if requested_points == 0 {
                25
            } else {
                requested_points
            };
            ensure!(pts >= 2, "Euler needs >= 2 grid points, got {pts}");
            let build = |shift: f32| -> Vec<f32> {
                (0..pts)
                    .map(|i| {
                        let step = -1.0f32 / (pts - 1) as f32;
                        let s = if i < pts / 2 {
                            step.mul_add(i as f32, 1.0)
                        } else {
                            -step * (pts - 1 - i) as f32
                        };
                        shift_sigma(s, shift)
                    })
                    .collect()
            };
            Ok((pts, build(12.0), build(3.0)))
        }
    }

    /// Allocates a single uninitialized dense [`DitBlock`] matching `self` on `dev`.
    pub fn init_block(&self, dev: &Device) -> DitBlock {
        DitBlock::new(self, dev)
    }

    /// Allocates an uninitialized [`Dit`] with `num_blocks` [`DitBlock`]s on `dev` (pass `0` for a
    /// blockless streaming shell).
    pub fn init_with_blocks(&self, num_blocks: usize, dev: &Device) -> Dit {
        let time_mod = if self.use_time_embedder {
            let make_emb = || TimeEmbedder {
                freq_dim: self.timestep_input_dim,
                proj_in: LinearProj::Dense(col_linear(
                    self.timestep_input_dim,
                    self.time_embed_hidden_size,
                    true,
                    dev,
                )),
                proj_out: LinearProj::Dense(col_linear(
                    self.time_embed_hidden_size,
                    self.adaln_rank,
                    true,
                    dev,
                )),
            };
            TimeModulation::Embedder {
                time_embedder: make_emb(),
                endpoint_time_embedder: self.two_time.then(make_emb),
                hyperflow_gate: self.hyperflow_gate,
            }
        } else {
            TimeModulation::CurveTable(Tensor::<2>::zeros(
                [self.adaln_steps.max(2), self.adaln_rank],
                dev,
            ))
        };

        Dit {
            condition_proj: LinearProj::Dense(col_linear(self.text_dim, self.hidden_size, true, dev)),
            token_refiner: TokenRefiner {
                blocks: (0..self.refiner_layers)
                    .map(|_| RefinerBlock::new(self, dev))
                    .collect(),
                final_norm: RmsNorm::new(self.hidden_size, self.norm_eps, dev),
            },
            video_patch_proj: col_linear(self.video_patch_dim, self.hidden_size, true, dev),
            audio_patch_proj: self
                .audio_patch_dim
                .map(|d| col_linear(d, self.hidden_size, true, dev)),
            rope: RopeFreqs {
                inv_freq: Initializer::Zeros.init([self.rope_dim], dev),
            },
            time_mod,
            blocks: (0..num_blocks).map(|_| DitBlock::new(self, dev)).collect(),
            final_layer: FinalLayer::new(self, dev),
        }
    }

    /// Allocates an uninitialized [`Dit`] with all `self.dit_layers` blocks on `dev`.
    pub fn init(&self, dev: &Device) -> Dit {
        self.init_with_blocks(self.dit_layers, dev)
    }
}

// ============================================================================
// Generalized Linear / Low-Rank / GGUF Quantized Projections
// ============================================================================

/// Generalized affine projection supporting dense `Linear`, GGUF quantized GPU super-blocks, and
/// low-rank `down -> up` factorizations.
#[derive(Clone, Debug)]
pub enum LinearProj {
    /// Column-major dense `F32`/`F16`/`BF16` projection executed via [`apply_linear`].
    Dense(Linear),
    /// On-GPU GGUF quantized projection (`Q8_0`, `Q5_0`, or `Q2_K..Q6_K`) executed via
    /// `custom_linear::gguf_qlinear_optional`.
    Quant {
        /// Quantized super-block source (backed by mmap or a resident `SharedWeightSlab`).
        weight: custom_linear::QuantWeightSource,
        /// Optional additive bias of shape `[out_features]`.
        bias: Option<Tensor<1>>,
    },
    /// Two-stage low-rank projection `up(down(x))` used in distilled HyperFlow blocks.
    LowRank {
        /// Rank-reducing projection (`in_features -> rank`).
        down: Box<LinearProj>,
        /// Rank-expanding projection (`rank -> out_features`).
        up: Box<LinearProj>,
    },
}

impl LinearProj {
    /// Returns the expected trailing input feature dimension.
    pub fn in_features(&self) -> usize {
        match self {
            Self::Dense(l) => l.weight.dims()[0],
            Self::Quant { weight, .. } => weight.in_features,
            Self::LowRank { down, .. } => down.in_features(),
        }
    }

    /// Returns the produced trailing output feature dimension.
    pub fn out_features(&self) -> usize {
        match self {
            Self::Dense(l) => l.weight.dims()[1],
            Self::Quant { weight, .. } => weight.out_features,
            Self::LowRank { up, .. } => up.out_features(),
        }
    }

    /// Returns `true` if `self` is the [`LinearProj::Quant`] variant.
    pub fn is_quant(&self) -> bool {
        matches!(self, Self::Quant { .. })
    }

    /// Applies the dense, quantized, or low-rank projection over the trailing axis of `x`.
    pub fn forward<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        match self {
            Self::Dense(l) => apply_linear(l, x),
            Self::Quant { weight, bias } => {
                let dt = x.dtype();
                let b = bias
                    .as_ref()
                    .map(|b| if b.dtype() == dt { b.clone() } else { b.clone().cast(dt) });
                custom_linear::gguf_qlinear_optional(x, weight.clone(), b)
            }
            Self::LowRank { down, up } => up.forward(down.forward(x)),
        }
    }
}

/// Fused (`qkv_proj`) or split (`q_proj`, `k_proj`, `v_proj`) attention input projections.
#[derive(Clone, Debug)]
pub enum QkvProj {
    /// Single fused projection producing `[S, 3 * attn_dim]`.
    Fused(LinearProj),
    /// Separate `Q`, `K`, and `V` projections (used by Diffusers and low-rank HyperFlow checkpoints).
    Split {
        /// Query projection (`hidden_size -> attn_dim`).
        q: LinearProj,
        /// Key projection (`hidden_size -> attn_dim`).
        k: LinearProj,
        /// Value projection (`hidden_size -> attn_dim`).
        v: LinearProj,
    },
}

impl QkvProj {
    /// Returns the input `hidden_size` accepted by `self`.
    pub fn in_features(&self) -> usize {
        match self {
            Self::Fused(p) => p.in_features(),
            Self::Split { q, .. } => q.in_features(),
        }
    }

    /// Returns the per-component (`Q`, `K`, or `V`) inner attention width (`heads * head_dim`).
    pub fn attn_dim(&self) -> usize {
        match self {
            Self::Fused(p) => p.out_features() / 3,
            Self::Split { q, .. } => q.out_features(),
        }
    }

    /// Computes concatenated `[Q, K, V]` of shape `[S, 3 * attn_dim]` from `x: [S, hidden_size]`.
    pub fn forward_qkv(&self, x: Tensor<2>) -> Tensor<2> {
        match self {
            Self::Fused(p) => p.forward(x),
            Self::Split { q, k, v } => {
                let q_out = q.forward(x.clone());
                let k_out = k.forward(x.clone());
                let v_out = v.forward(x);
                Tensor::cat(vec![q_out, k_out, v_out], 1)
            }
        }
    }
}

// --- Submodules ---

/// Bidirectional multi-head self-attention with per-head QK [`RmsNorm`] and optional 3-axis RoPE.
#[derive(Debug)]
pub struct Attention {
    /// Fused or split query/key/value input projection.
    pub qkv_proj: QkvProj,
    /// Per-head query [`RmsNorm`] (`[head_dim]`).
    pub q_norm: RmsNorm,
    /// Per-head key [`RmsNorm`] (`[head_dim]`).
    pub k_norm: RmsNorm,
    /// Output projection (`attn_dim -> hidden_size`).
    pub out_proj: LinearProj,
}

impl Attention {
    /// Allocates a dense fused-QKV [`Attention`] sublayer from `cfg` on `dev`.
    pub fn new(cfg: &DitConfig, dev: &Device) -> Self {
        Self {
            qkv_proj: QkvProj::Fused(LinearProj::Dense(col_linear(
                cfg.hidden_size,
                3 * cfg.attn_dim,
                false,
                dev,
            ))),
            q_norm: RmsNorm::new(cfg.head_dim, cfg.norm_eps, dev),
            k_norm: RmsNorm::new(cfg.head_dim, cfg.norm_eps, dev),
            out_proj: LinearProj::Dense(col_linear(cfg.attn_dim, cfg.hidden_size, false, dev)),
        }
    }

    /// Evaluates bidirectional multi-head self-attention over `x: [S, hidden_size]`, keeping `V` in
    /// 2D `[S, attn_dim]` form for [`ops::attention_seq_v2d`].
    ///
    /// `Attn(x) = W_out * SDPA(RoPE(RMS_q(Q)), RoPE(RMS_k(K)), V)`
    ///
    /// $$\operatorname{Attn}(x) = W_{\text{out}}\operatorname{SDPA}\!\left(\operatorname{RoPE}(\operatorname{RMS}_q(Q)), \operatorname{RoPE}(\operatorname{RMS}_k(K)), V\right)$$
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `x.dims()[1] != self.qkv_proj.in_features()` or if `rope` tables
    /// do not match `[S, <= head_dim / 2]`.
    #[debug_requires(
        x.dims()[1] == self.qkv_proj.in_features(),
        "Attention input width mismatch"
    )]
    #[debug_requires(
        rope.is_none_or(|(c, s)| {
            c.dims()[0] == x.dims()[0]
                && s.dims() == c.dims()
                && c.dims()[1] * 2 <= self.q_norm.gamma.dims()[0]
        }),
        "Attention RoPE cos/sin shape mismatch"
    )]
    #[debug_ensures(ret.dtype() == old(x.dtype()) && ret.dims() == old(x.dims()))]
    pub fn forward(&self, x: Tensor<2>, rope: Option<&(Tensor<2>, Tensor<2>)>) -> Tensor<2> {
        let y = self.forward_inner(x, rope);
        self.out_proj.forward(y)
    }

    fn forward_inner(&self, x: Tensor<2>, rope: Option<&(Tensor<2>, Tensor<2>)>) -> Tensor<2> {
        let s = x.dims()[0];
        let d = self.q_norm.gamma.shape().dims::<1>()[0];
        let inner = self.qkv_proj.attn_dim();
        let heads = inner / d;

        let (q, k, v_2d) = match &self.qkv_proj {
            QkvProj::Fused(proj) => {
                let qkv = proj.forward(x);
                if d == 128
                    && matches!(qkv.dtype(), DType::BF16 | DType::F16)
                    && std::env::var_os("MINIMAX_NO_FUSED_QKV_SDPA").is_none()
                {
                    let fp32_rope = std::env::var_os("MINIMAX_FP32_ROPE").is_some();
                    return crate::kernels::dit_attention(
                        qkv,
                        self.q_norm.gamma.val(),
                        self.k_norm.gamma.val(),
                        rope,
                        s,
                        heads,
                        self.q_norm.eps as f32,
                        fp32_rope,
                    )
                    .reshape([s, inner]);
                }
                let q_raw = qkv.clone().slice([0..s, 0..inner]).reshape([s, heads, d]);
                let q = match rope {
                    Some((cos, sin)) => {
                        ops::rope(self.q_norm.forward(q_raw), cos.clone(), sin.clone())
                    }
                    None => self.q_norm.forward(q_raw),
                };
                let k_raw = qkv
                    .clone()
                    .slice([0..s, inner..2 * inner])
                    .reshape([s, heads, d]);
                let k = match rope {
                    Some((cos, sin)) => {
                        ops::rope(self.k_norm.forward(k_raw), cos.clone(), sin.clone())
                    }
                    None => self.k_norm.forward(k_raw),
                };
                let v = qkv.slice([0..s, 2 * inner..3 * inner]);
                (q, k, v)
            }
            QkvProj::Split { q, k, v } => {
                let q_3d = q.forward(x.clone()).reshape([s, heads, d]);
                let q_out = match rope {
                    Some((cos, sin)) => {
                        ops::rope(self.q_norm.forward(q_3d), cos.clone(), sin.clone())
                    }
                    None => self.q_norm.forward(q_3d),
                };
                let k_3d = k.forward(x.clone()).reshape([s, heads, d]);
                let k_out = match rope {
                    Some((cos, sin)) => {
                        ops::rope(self.k_norm.forward(k_3d), cos.clone(), sin.clone())
                    }
                    None => self.k_norm.forward(k_3d),
                };
                let v_2d = v.forward(x);
                (q_out, k_out, v_2d)
            }
        };
        ops::attention_seq_v2d(q, k, v_2d, false).reshape([s, inner])
    }
}

/// Fused split-half SwiGLU feed-forward sublayer (`hidden_size -> 2 * ffn_dim -> hidden_size`).
#[derive(Debug)]
pub struct SwiGluMlp {
    /// Gate-and-up projection (`hidden_size -> 2 * ffn_dim`).
    pub fc1: LinearProj,
    /// Down projection (`ffn_dim -> hidden_size`).
    pub fc2: LinearProj,
}

impl SwiGluMlp {
    /// Allocates a dense [`SwiGluMlp`] with explicit `hidden_size` and `ffn_dim` widths.
    pub fn new_with_dim(hidden_size: usize, ffn_dim: usize, dev: &Device) -> Self {
        Self {
            fc1: LinearProj::Dense(col_linear(hidden_size, 2 * ffn_dim, false, dev)),
            fc2: LinearProj::Dense(col_linear(ffn_dim, hidden_size, false, dev)),
        }
    }

    /// Allocates a dense [`SwiGluMlp`] using `cfg.hidden_size` and `cfg.ffn_dim`.
    pub fn new(cfg: &DitConfig, dev: &Device) -> Self {
        Self::new_with_dim(cfg.hidden_size, cfg.ffn_dim, dev)
    }

    /// Evaluates `fc2(swiglu(fc1(x)))` over `x: [S, hidden_size]`.
    ///
    /// $$\operatorname{MLP}(x) = W_2 \operatorname{SwiGLU}(W_1 x), \quad \operatorname{SwiGLU}([g, u]) = \operatorname{SiLU}(g) \odot u$$
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `x.dims()[1] != self.fc1.in_features()`.
    #[debug_requires(
        x.dims()[1] == self.fc1.in_features(),
        "SwiGluMlp input width mismatch"
    )]
    #[debug_ensures(ret.dtype() == old(x.dtype()) && ret.dims() == old(x.dims()))]
    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let act = self.forward_act(x);
        self.fc2.forward(act)
    }

    pub fn forward_act(&self, x: Tensor<2>) -> Tensor<2> {
        match &self.fc1 {
            LinearProj::Dense(lin)
                if lin.bias.is_none()
                    && (lin.weight.dims()[1] <= 2048
                        || x.dims()[0] <= 256
                        || std::env::var_os("MINIMAX_FORCE_FUSED_SWIGLU").is_some()) =>
            {
                custom_linear::apply_linear_swiglu(lin, x)
            }
            other => ops::swiglu(other.forward(x)),
        }
    }
}

/// Unmodulated pre-[`RmsNorm`] bidirectional transformer block inside [`TokenRefiner`].
#[derive(Debug)]
pub struct RefinerBlock {
    /// Pre-attention [`RmsNorm`].
    pub norm1: RmsNorm,
    /// Position-free (`rope = None`) bidirectional [`Attention`].
    pub attn: Attention,
    /// Pre-MLP [`RmsNorm`].
    pub norm2: RmsNorm,
    /// SwiGLU feed-forward network (`effective_refiner_ffn_dim`).
    pub mlp: SwiGluMlp,
}

impl RefinerBlock {
    /// Allocates a dense [`RefinerBlock`] from `cfg` on `dev`.
    pub fn new(cfg: &DitConfig, dev: &Device) -> Self {
        Self {
            norm1: RmsNorm::new(cfg.hidden_size, cfg.norm_eps, dev),
            attn: Attention::new(cfg, dev),
            norm2: RmsNorm::new(cfg.hidden_size, cfg.norm_eps, dev),
            mlp: SwiGluMlp::new_with_dim(cfg.hidden_size, cfg.effective_refiner_ffn_dim(), dev),
        }
    }

    /// Evaluates `h' = h + Attn(RMS_1(h))` followed by `y = h' + MLP(RMS_2(h'))`.
    ///
    /// $$h' = h + \operatorname{Attn}(\operatorname{RMS}_1(h)), \quad y = h' + \operatorname{MLP}(\operatorname{RMS}_2(h'))$$
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `h.dims()[1] != self.norm1.gamma.dims()[0]`.
    #[debug_requires(
        h.dims()[1] == self.norm1.gamma.dims()[0],
        "RefinerBlock hidden width mismatch"
    )]
    #[debug_ensures(ret.dtype() == old(h.dtype()) && ret.dims() == old(h.dims()))]
    pub fn forward(&self, h: Tensor<2>) -> Tensor<2> {
        let h = h.clone() + self.attn.forward(self.norm1.forward(h), None);
        h.clone() + self.mlp.forward(self.norm2.forward(h))
    }
}

/// Bidirectional prompt-refinement stack executed once per prompt before DiT denoising steps.
#[derive(Debug)]
pub struct TokenRefiner {
    /// Ordered stack of [`RefinerBlock`]s (cleared by [`DitRunner::release_refiner`]).
    pub blocks: Vec<RefinerBlock>,
    /// Terminal [`RmsNorm`] applied after the last [`RefinerBlock`].
    pub final_norm: RmsNorm,
}

impl TokenRefiner {
    /// Refines projected prompt embeddings `h: [N_txt, hidden_size]` through `blocks` and
    /// `final_norm`.
    ///
    /// $$\operatorname{Refine}(h) = \operatorname{RMS}_{\text{final}}\!\left((B_L \circ \cdots \circ B_1)(h)\right)$$
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `h.dims()[1] != self.final_norm.gamma.dims()[0]`.
    #[debug_requires(
        h.dims()[1] == self.final_norm.gamma.dims()[0],
        "TokenRefiner hidden width mismatch"
    )]
    #[debug_ensures(ret.dtype() == old(h.dtype()) && ret.dims() == old(h.dims()))]
    pub fn forward(&self, mut h: Tensor<2>) -> Tensor<2> {
        for blk in &self.blocks {
            h = blk.forward(h);
        }
        self.final_norm.forward(h)
    }
}

/// Low-rank AdaLN-Zero modulation projection wrapper (`adaln_rank -> K * hidden_size`).
#[derive(Debug)]
pub struct AdaLn {
    /// Projection mapping `[ts_count, adaln_rank]` timestep embeddings to shift/scale/gate tuples.
    pub linear: LinearProj,
}

/// Modulated multimodal DiT transformer block with per-segment `(shift, scale, gate)` AdaLN-Zero.
#[derive(Debug)]
pub struct DitBlock {
    /// Projects `[ts_count, adaln_rank]` into `[ts_count * 3, 6, hidden_size]` modality/timestep modulations.
    pub adaln_proj: AdaLn,
    /// Pre-attention [`RmsNorm`].
    pub norm1: RmsNorm,
    /// Full-sequence bidirectional [`Attention`] with 3-axis RoPE.
    pub attn: Attention,
    /// Pre-MLP [`RmsNorm`].
    pub norm2: RmsNorm,
    /// SwiGLU feed-forward sublayer.
    pub mlp: SwiGluMlp,
}

fn coalesce_segments(segments: &[SegmentRow]) -> Vec<SegmentRow> {
    let mut out: Vec<SegmentRow> = Vec::with_capacity(segments.len());
    for s in segments {
        if let Some(last) = out.last_mut()
            && last.end == s.start
            && last.row == s.row
        {
            last.end = s.end;
        } else {
            out.push(s.clone());
        }
    }
    out
}

struct ModulationPlan {
    coalesced: Vec<SegmentRow>,
    triples: Vec<(usize, usize, usize)>,
    unique_rows: Vec<usize>,
    token_rows: Option<Tensor<1, burn::tensor::Int>>,
}

impl ModulationPlan {
    fn new(segments: &[SegmentRow], seq_len: usize, dev: &Device) -> Self {
        let coalesced = coalesce_segments(segments);
        let triples: Vec<(usize, usize, usize)> =
            coalesced.iter().map(|s| (s.start, s.end, s.row)).collect();
        let mut unique_rows: Vec<usize> = Vec::with_capacity(coalesced.len());
        for seg in &coalesced {
            if !unique_rows.contains(&seg.row) {
                unique_rows.push(seg.row);
            }
        }
        let token_rows = if (2..=8).contains(&unique_rows.len()) && seq_len != 0 {
            let mut rows = vec![unique_rows[0] as i64; seq_len];
            for seg in &coalesced {
                rows[seg.start.min(seq_len)..seg.end.min(seq_len)].fill(seg.row as i64);
            }
            Some(Tensor::from_data(TensorData::new(rows, [seq_len]), dev))
        } else {
            None
        };
        Self {
            coalesced,
            triples,
            unique_rows,
            token_rows,
        }
    }
}

fn modulate_with_plan(
    x: Tensor<2>,
    m_dt: &Tensor<3>,
    plan: &ModulationPlan,
    shift: usize,
    scale: usize,
) -> Tensor<2> {
    let [_, width] = x.dims();
    let get_slot_1d = |row: usize, slot: usize| -> Tensor<2> {
        m_dt.clone()
            .slice([row..row + 1, slot..slot + 1, 0..width])
            .reshape([1, width])
    };
    if plan.unique_rows.len() == 1 {
        let r0 = plan.unique_rows[0];
        return x * (get_slot_1d(r0, scale) + 1.0) + get_slot_1d(r0, shift);
    }
    if let Some(rows) = &plan.token_rows {
        let table = |slot| {
            m_dt.clone()
                .slice([0..m_dt.dims()[0], slot..slot + 1, 0..width])
                .reshape([m_dt.dims()[0], width])
        };
        return x * (table(scale) + 1.).select(0, rows.clone())
            + table(shift).select(0, rows.clone());
    }
    let mut parts = Vec::with_capacity(plan.coalesced.len());
    for seg in &plan.coalesced {
        let h = x.clone().slice([seg.start..seg.end, 0..width]);
        parts.push(h * (get_slot_1d(seg.row, scale) + 1.0) + get_slot_1d(seg.row, shift));
    }
    Tensor::cat(parts, 0)
}

fn gate_with_plan(
    x: Tensor<2>,
    other: Tensor<2>,
    m_dt: &Tensor<3>,
    plan: &ModulationPlan,
    gate_idx: usize,
) -> Tensor<2> {
    let [_, width] = x.dims();
    let dtype = x.dtype();
    let get_gate = |row: usize| -> Tensor<2> {
        m_dt.clone()
            .slice([row..row + 1, gate_idx..gate_idx + 1, 0..width])
            .reshape([1, width])
    };
    if plan.unique_rows.len() == 1 {
        return ops::gated_residual(x, other, get_gate(plan.unique_rows[0]));
    }
    if let Some(rows) = &plan.token_rows {
        let table = m_dt
            .clone()
            .slice([0..m_dt.dims()[0], gate_idx..gate_idx + 1, 0..width])
            .reshape([m_dt.dims()[0], width]);
        let gate = table.select(0, rows.clone()).cast(DType::F32);
        return (x.cast(DType::F32) + other.cast(DType::F32) * gate).cast(dtype);
    }
    let mut parts = Vec::with_capacity(plan.coalesced.len());
    for seg in &plan.coalesced {
        parts.push(ops::gated_residual(
            x.clone().slice([seg.start..seg.end, 0..width]),
            other.clone().slice([seg.start..seg.end, 0..width]),
            get_gate(seg.row),
        ));
    }
    Tensor::cat(parts, 0)
}

impl DitBlock {
    /// Allocates an uninitialized dense [`DitBlock`] matching `cfg` on `dev`.
    pub fn new(cfg: &DitConfig, dev: &Device) -> Self {
        Self {
            adaln_proj: AdaLn {
                linear: LinearProj::Dense(col_linear(
                    cfg.adaln_rank,
                    18 * cfg.hidden_size,
                    true,
                    dev,
                )),
            },
            norm1: RmsNorm::new(cfg.hidden_size, cfg.norm_eps, dev),
            attn: Attention::new(cfg, dev),
            norm2: RmsNorm::new(cfg.hidden_size, cfg.norm_eps, dev),
            mlp: SwiGluMlp::new(cfg, dev),
        }
    }

    /// Evaluates one AdaLN-modulated multimodal transformer block across packed modality `segments`.
    ///
    /// Coalesces adjacent segments sharing a modulation row, fuses `RmsNorm` + multi-segment AdaLN
    /// modulation via `mini-neptune`, and fuses dense output projections with AdaLN residual gating
    /// via `custom_linear::apply_linear_residual_gated`:
    /// - `h' = h + g_1 * Attn(RMS_1(h) * (1 + gamma_1) + beta_1, RoPE)`
    /// - `y = h' + g_2 * MLP(RMS_2(h') * (1 + gamma_2) + beta_2)`
    ///
    /// $$h' = h + g_1 \odot \operatorname{Attn}\!\left(\operatorname{RMS}_1(h) \odot (1 + \gamma_1) + \beta_1\right), \quad y = h' + g_2 \odot \operatorname{MLP}\!\left(\operatorname{RMS}_2(h') \odot (1 + \gamma_2) + \beta_2\right)$$
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `h` width mismatches `norm1`, `ts_count == 0`, `segments` is
    /// empty, or `emb` shape does not equal `[ts_count, adaln_rank]`.
    #[debug_requires(
        h.dims()[1] == self.norm1.gamma.dims()[0] && ts_count > 0 && !segments.is_empty(),
        "DitBlock hidden width or segment layout mismatch"
    )]
    #[debug_requires(
        emb.dims() == [ts_count, self.adaln_proj.linear.in_features()],
        "DitBlock timestep embedding shape mismatch"
    )]
    #[debug_ensures(ret.dtype() == old(h.dtype()) && ret.dims() == old(h.dims()))]
    pub fn forward(
        &self,
        h: Tensor<2>,
        emb: &Tensor<2>,
        ts_count: usize,
        segments: &[SegmentRow],
        rope: &(Tensor<2>, Tensor<2>),
    ) -> Tensor<2> {
        let plan = ModulationPlan::new(segments, h.dims()[0], &h.device());
        self.forward_with_plan(h, emb, ts_count, &plan, rope)
    }

    fn forward_with_plan(
        &self,
        h: Tensor<2>,
        emb: &Tensor<2>,
        ts_count: usize,
        plan: &ModulationPlan,
        rope: &(Tensor<2>, Tensor<2>),
    ) -> Tensor<2> {
        let hidden = h.dims()[1];
        let adaln_in = if self.adaln_proj.linear.is_quant()
            && !self.adaln_proj.linear.in_features().is_multiple_of(256)
        {
            emb.clone().cast(h.dtype())
        } else {
            emb.clone()
        };
        let m = self
            .adaln_proj
            .linear
            .forward(adaln_in)
            .cast(h.dtype())
            .reshape([ts_count * 3, 6, hidden]);

        let n1 = self.norm1.forward(h.clone());
        let a_in = modulate_with_plan(n1, &m, plan, 0, 1);
        let attn_y = self.attn.forward_inner(a_in, Some(rope));
        let h1 = match &self.attn.out_proj {
            LinearProj::Dense(lin) if plan.triples.len() <= 16 => {
                custom_linear::apply_linear_residual_gated(
                    lin,
                    attn_y,
                    h,
                    &m,
                    &plan.triples,
                    2,
                )
            }
            other => gate_with_plan(h, other.forward(attn_y), &m, plan, 2),
        };

        let n2 = self.norm2.forward(h1.clone());
        let m_in = modulate_with_plan(n2, &m, plan, 3, 4);
        let mlp_act = self.mlp.forward_act(m_in);
        match &self.mlp.fc2 {
            LinearProj::Dense(lin) if plan.triples.len() <= 16 => {
                custom_linear::apply_linear_residual_gated(
                    lin,
                    mlp_act,
                    h1,
                    &m,
                    &plan.triples,
                    5,
                )
            }
            other => gate_with_plan(h1, other.forward(mlp_act), &m, plan, 5),
        }
    }
}

/// Inverse frequency vector (`rope.inv_freq`, `[rope_dim]`) replicated across `[t, h, w]` axes.
#[derive(Debug)]
pub struct RopeFreqs {
    /// Per-axis inverse rotary frequencies of shape `[rope_dim]` (`[16]` -> `48` total pairs).
    pub inv_freq: Param<Tensor<1>>,
}

/// Sinusoidal timestep MLP (`Timesteps` + `proj_in -> SiLU -> proj_out`) operating in `F32`.
#[derive(Debug)]
pub struct TimeEmbedder {
    /// Sinusoidal channel width (`timestep_input_dim`, must be even; typically `256`).
    pub freq_dim: usize,
    /// First MLP projection (`freq_dim -> time_embed_hidden_size`).
    pub proj_in: LinearProj,
    /// Second MLP projection (`time_embed_hidden_size -> adaln_rank`).
    pub proj_out: LinearProj,
}

impl TimeEmbedder {
    /// Evaluates sinusoidal `Timesteps(num_channels = freq_dim, flip_sin_to_cos = true,
    /// downscale_freq_shift = 0)` over unscaled `ts` in `[0.0, 1.0]`, followed by
    /// `proj_out(silu(proj_in(emb)))` in `F32`.
    pub fn forward(&self, ts: &[f32], dev: &Device) -> Tensor<2> {
        let half = self.freq_dim / 2;
        let ln_10000 = 10_000.0f32.ln();
        let freqs: Vec<f32> = (0..half)
            .map(|i| (-ln_10000 * (i as f32) / (half as f32)).exp())
            .collect();
        let mut emb = Vec::with_capacity(ts.len() * self.freq_dim);
        for &t in ts {
            for &f in &freqs {
                emb.push((t * f).cos());
            }
            for &f in &freqs {
                emb.push((t * f).sin());
            }
        }
        let x = Tensor::<2>::from_data(TensorData::new(emb, [ts.len(), self.freq_dim]), dev);
        self.proj_out.forward(silu(self.proj_in.forward(x)))
    }
}

/// Timestep-to-`adaln_rank` conditioning source shared by all [`DitBlock`]s and [`FinalLayer`].
#[derive(Debug)]
pub enum TimeModulation {
    /// Pre-baked `[adaln_steps, adaln_rank]` curve table (`SiLU` already folded into table values).
    CurveTable(Tensor<2>),
    /// Official [`TimeEmbedder`] (plus optional HyperFlow endpoint embedder) with post-MLP `SiLU`
    /// evaluated in `F32`.
    Embedder {
        /// Primary current-timestep (`t`) sinusoidal embedder.
        time_embedder: TimeEmbedder,
        /// Optional HyperFlow step-endpoint (`r`) sinusoidal embedder (`Some` when `two_time == true`).
        endpoint_time_embedder: Option<TimeEmbedder>,
        /// Linear blend factor (`cur + (end - cur) * hyperflow_gate`) applied before `SiLU`.
        hyperflow_gate: f32,
    },
}

impl TimeModulation {
    /// Maps `(t_cur, r_end)` timestep `pairs` (`[N, 2]`) to `[N, adaln_rank]` `F32` conditioning
    /// vectors.
    ///
    /// [`TimeModulation::CurveTable`] linearly interpolates `t_cur` over `0..adaln_steps` (ignoring
    /// `r_end`); [`TimeModulation::Embedder`] evaluates `time_embedder` (and blends
    /// `endpoint_time_embedder` by `hyperflow_gate` when present) before applying `SiLU`.
    pub fn embed(&self, pairs: &[[f32; 2]], dev: &Device) -> Tensor<2> {
        match self {
            Self::CurveTable(table) => {
                let table = table.clone().cast(DType::F32);
                let [grid, rank] = table.dims();
                let mut rows = Vec::with_capacity(pairs.len());
                for &[t, _] in pairs {
                    let p = t.clamp(0.0, 1.0) * (grid - 1) as f32;
                    let i = (p.floor() as usize).min(grid - 2);
                    let lo = table.clone().slice([i..i + 1, 0..rank]);
                    let hi = table.clone().slice([i + 1..i + 2, 0..rank]);
                    rows.push(ops::lerp(lo, hi, p - i as f32));
                }
                Tensor::cat(rows, 0)
            }
            Self::Embedder {
                time_embedder,
                endpoint_time_embedder,
                hyperflow_gate,
            } => {
                let cur_ts: Vec<f32> = pairs.iter().map(|p| p[0]).collect();
                let cur = time_embedder.forward(&cur_ts, dev);
                let temb = match endpoint_time_embedder {
                    Some(end_emb) => {
                        let end_ts: Vec<f32> = pairs.iter().map(|p| p[1]).collect();
                        let end = end_emb.forward(&end_ts, dev);
                        cur.clone() + (end - cur) * *hyperflow_gate
                    }
                    None => cur,
                };
                silu(temb)
            }
        }
    }
}

/// Terminal AdaLN-modulated output head projecting hidden states to video/image and optional audio
/// velocities.
#[derive(Debug)]
pub struct FinalLayer {
    /// Projects `[ts_count, adaln_rank]` to `[ts_count, 2, hidden_size]` `(shift, scale)` pairs.
    pub adaln_proj: AdaLn,
    /// Pre-output [`RmsNorm`] over `hidden_size`.
    pub norm: RmsNorm,
    /// Video/image patch velocity projection (`hidden_size -> video_out_dim`, stacked for PDD).
    pub video_out: Linear,
    /// Optional stereo audio velocity projection (`hidden_size -> 32` on AV models, `None` on Image).
    pub audio_out: Option<Linear>,
}

impl FinalLayer {
    /// Allocates an uninitialized [`FinalLayer`] from `cfg` on `dev`.
    pub fn new(cfg: &DitConfig, dev: &Device) -> Self {
        Self {
            adaln_proj: AdaLn {
                linear: LinearProj::Dense(col_linear(
                    cfg.adaln_rank,
                    2 * cfg.hidden_size,
                    true,
                    dev,
                )),
            },
            norm: RmsNorm::new(cfg.hidden_size, cfg.norm_eps, dev),
            video_out: col_linear(cfg.hidden_size, cfg.video_out_dim, true, dev),
            audio_out: cfg
                .audio_out_dim
                .map(|d| col_linear(cfg.hidden_size, d, true, dev)),
        }
    }
}

/// PDD stacked output head (`_pdd_head`): column block `0` of Burn `Linear.weight`
/// (`[hidden, out_dim * pdd_steps]`) is the base head and blocks `1..pdd_steps` are
/// per-step offsets blended by `dt` across `[start, stop)`.
fn pdd_head(
    layer: &Linear,
    x: Tensor<2>,
    out_dim: usize,
    sigma: f32,
    sigma_next: f32,
    grid: &[f32],
) -> Result<Tensor<2>> {
    let full_w = layer.weight.val().cast(DType::F32);
    let [hidden, total_out] = full_w.dims();
    ensure!(
        total_out.is_multiple_of(out_dim),
        "video_out width {total_out} must be divisible by {out_dim}"
    );
    let pdd_steps = total_out / out_dim;
    if pdd_steps == 1 {
        return Ok(apply_linear(layer, x.cast(DType::F32)));
    }
    ensure!(
        grid.len() == pdd_steps + 1,
        "pdd_head grid length {} must be {}",
        grid.len(),
        pdd_steps + 1
    );
    let nearest = |target: f32| -> usize {
        let mut best = 0usize;
        let mut best_err = (grid[0] - target).abs();
        for (k, &g) in grid.iter().enumerate().skip(1) {
            let err = (g - target).abs();
            if err < best_err {
                best = k;
                best_err = err;
            }
        }
        best
    };
    let start = nearest(sigma).min(pdd_steps - 1);
    let stop = nearest(sigma_next).max(start + 1);
    let dts: Vec<f32> = (start..stop).map(|k| grid[k] - grid[k + 1]).collect();
    let total_dt: f32 = dts.iter().sum();
    ensure!(total_dt > 0.0, "non-positive PDD interval [{start}, {stop})");

    let mut w_eff = full_w.clone().slice([0..hidden, 0..out_dim]);
    for k in start.max(1)..stop {
        let wk = dts[k - start] / total_dt;
        w_eff = w_eff
            + full_w
                .clone()
                .slice([0..hidden, k * out_dim..(k + 1) * out_dim])
                * wk;
    }
    let mut y = x.cast(DType::F32).matmul(w_eff);
    if let Some(bias) = &layer.bias {
        let full_b = bias.val().cast(DType::F32);
        let mut b_eff = full_b.clone().slice(0..out_dim);
        for k in start.max(1)..stop {
            let wk = dts[k - start] / total_dt;
            b_eff = b_eff + full_b.clone().slice(k * out_dim..(k + 1) * out_dim) * wk;
        }
        y = y + b_eff.unsqueeze::<2>();
    }
    Ok(y)
}

/// Complete MiniMax H3 / HyperFlow Diffusion Transformer module hierarchy.
#[derive(Debug)]
pub struct Dit {
    /// Projects Qwen3-VL text hidden states (`text_dim -> hidden_size`).
    pub condition_proj: LinearProj,
    /// Bidirectional prompt refiner executed once per conditioning sequence.
    pub token_refiner: TokenRefiner,
    /// `2x2` video/image latent patch stem (`video_patch_dim -> hidden_size`).
    pub video_patch_proj: Linear,
    /// Optional packed stereo audio stem (`32 -> hidden_size` on AV models).
    pub audio_patch_proj: Option<Linear>,
    /// Per-axis inverse rotary frequencies (`rope.inv_freq`).
    pub rope: RopeFreqs,
    /// Curve-table or sinusoidal `(t, r)` timestep modulation source.
    pub time_mod: TimeModulation,
    /// Resident [`DitBlock`] stack (empty in streaming shells where [`DitRunner`] streams per block).
    pub blocks: Vec<DitBlock>,
    /// Terminal AdaLN-modulated velocity output head.
    pub final_layer: FinalLayer,
}

// ============================================================================
// SafeTensors & GGUF Loaders (Single-File, Multi-Shard, Low-Rank, Quantized)
// ============================================================================

fn st_tensor<const D: usize>(
    store: &mut MmapSafetensorsStore,
    name: &str,
    expected: [usize; D],
    dev: &Device,
    applied: &mut Vec<String>,
) -> Result<Tensor<D>> {
    let pack = store
        .get_tensor(name)
        .map_err(|e| anyhow!("{e}"))?
        .cloned()
        .ok_or_else(|| anyhow!("missing SafeTensors parameter '{name}'"))?;
    ensure!(
        pack.shape() == expected.as_slice(),
        "shape mismatch on '{name}': got {:?}, expected {:?}",
        pack.shape(),
        expected
    );
    let data = pack.into_data().map_err(|e| anyhow!("{e}"))?;
    applied.push(name.to_string());
    Ok(Tensor::<D>::from_data(data, dev))
}

fn st_dense_linear(
    store: &mut MmapSafetensorsStore,
    prefix: &str,
    d_in: usize,
    d_out: usize,
    has_bias: bool,
    dev: &Device,
    applied: &mut Vec<String>,
) -> Result<Linear> {
    let wk = format!("{prefix}.weight");
    if std::env::var_os("MINIMAX_ST_TENSOR_SHELL").is_none()
        && let Some(we) = store.raw_entry(&wk).cloned()
        && matches!(we.dtype, DType::BF16 | DType::F16 | DType::F32)
    {
        ensure!(
            we.shape.as_slice() == [d_out, d_in],
            "shape mismatch on '{wk}': got {:?}, expected [{d_out}, {d_in}]",
            we.shape.as_slice()
        );
        let seed_for = |dt: DType| -> Tensor<1> {
            match dt {
                DType::F32 => Tensor::<1>::zeros([1], dev),
                other => Tensor::<1>::zeros([1], dev).cast(other),
            }
        };
        let seed_w = seed_for(we.dtype);
        let want_row_major = std::env::var_os("MINIMAX_ROW_MAJOR_SHELL").is_some();
        let to_row_major_if_half = |mut lin: Linear, dt: DType| -> Linear {
            if want_row_major && matches!(dt, DType::BF16 | DType::F16) {
                let w = custom_linear::into_contiguous(lin.weight.val());
                lin.weight = Param::from_tensor(w)
                    .save_mapper(|t| t.transpose())
                    .load_mapper(|t| t.transpose());
            }
            lin
        };
        if !we.swap_first_axis_halves {
            let w_bytes = store.shard_mmap_bytes(we.shard_idx);
            if has_bias {
                let bk = format!("{prefix}.bias");
                if let Some(be) = store.raw_entry(&bk).cloned()
                    && be.shard_idx == we.shard_idx
                    && matches!(be.dtype, DType::BF16 | DType::F16 | DType::F32)
                {
                    ensure!(
                        be.shape.as_slice() == [d_out],
                        "shape mismatch on '{bk}': got {:?}, expected [{d_out}]",
                        be.shape.as_slice()
                    );
                    let seed_b = seed_for(be.dtype);
                    applied.push(wk);
                    applied.push(bk);
                    return Ok(to_row_major_if_half(
                        custom_linear::load_col_linear_from_arc(
                            &seed_w,
                            d_in,
                            d_out,
                            w_bytes,
                            we.range.start,
                            we.range.len(),
                            Some((&seed_b, be.range.start, be.range.len())),
                        ),
                        we.dtype,
                    ));
                }
            } else {
                applied.push(wk);
                return Ok(to_row_major_if_half(
                    custom_linear::load_col_linear_from_arc(
                        &seed_w,
                        d_in,
                        d_out,
                        w_bytes,
                        we.range.start,
                        we.range.len(),
                        None,
                    ),
                    we.dtype,
                ));
            }
        } else if !has_bias {
            let mut sb = custom_linear::SlabBuilder::new(
                store.shard_nocache_file(we.shard_idx),
                store.shard_mmap_bytes(we.shard_idx),
            );
            let dst = sb.push_swapped_halves(we.range.start, we.range.len());
            let slab = sb.finish();
            applied.push(wk);
            return Ok(to_row_major_if_half(
                slab.load_col_linear(
                    &seed_w,
                    d_in,
                    d_out,
                    we.range.start,
                    dst,
                    we.range.len(),
                    None,
                ),
                we.dtype,
            ));
        }
    }

    let w_2d = st_tensor::<2>(store, &wk, [d_out, d_in], dev, applied)?;
    let weight = Param::from_tensor(w_2d.transpose())
        .save_mapper(|t| t.transpose())
        .load_mapper(|t| t.transpose());
    let bias = if has_bias {
        let bk = format!("{prefix}.bias");
        Some(Param::from_tensor(st_tensor::<1>(
            store,
            &bk,
            [d_out],
            dev,
            applied,
        )?))
    } else {
        None
    };
    Ok(Linear { weight, bias })
}

fn st_proj(
    store: &mut MmapSafetensorsStore,
    prefix: &str,
    d_in: usize,
    d_out: usize,
    has_bias: bool,
    dev: &Device,
    applied: &mut Vec<String>,
) -> Result<LinearProj> {
    let down_k = format!("{prefix}.down.weight");
    if store.has(&down_k)? {
        ensure!(!has_bias, "unexpected bias on low-rank projection '{prefix}'");
        let rank = store.shape(&down_k)?[0];
        let down = st_dense_linear(store, &format!("{prefix}.down"), d_in, rank, false, dev, applied)?;
        let up = st_dense_linear(store, &format!("{prefix}.up"), rank, d_out, false, dev, applied)?;
        Ok(LinearProj::LowRank {
            down: Box::new(LinearProj::Dense(down)),
            up: Box::new(LinearProj::Dense(up)),
        })
    } else {
        Ok(LinearProj::Dense(st_dense_linear(
            store, prefix, d_in, d_out, has_bias, dev, applied,
        )?))
    }
}

fn st_qkv_proj(
    store: &mut MmapSafetensorsStore,
    prefix: &str,
    hidden: usize,
    attn_dim: usize,
    dev: &Device,
    applied: &mut Vec<String>,
) -> Result<QkvProj> {
    if store.has(&format!("{prefix}.qkv_proj.weight"))?
        || store.has(&format!("{prefix}.qkv_proj.down.weight"))?
    {
        Ok(QkvProj::Fused(st_proj(
            store,
            &format!("{prefix}.qkv_proj"),
            hidden,
            3 * attn_dim,
            false,
            dev,
            applied,
        )?))
    } else {
        Ok(QkvProj::Split {
            q: st_proj(store, &format!("{prefix}.q_proj"), hidden, attn_dim, false, dev, applied)?,
            k: st_proj(store, &format!("{prefix}.k_proj"), hidden, attn_dim, false, dev, applied)?,
            v: st_proj(store, &format!("{prefix}.v_proj"), hidden, attn_dim, false, dev, applied)?,
        })
    }
}

fn st_rms(
    store: &mut MmapSafetensorsStore,
    prefix: &str,
    dim: usize,
    eps: f64,
    dev: &Device,
    applied: &mut Vec<String>,
) -> Result<RmsNorm> {
    let wk = format!("{prefix}.weight");
    let t = st_tensor::<1>(store, &wk, [dim], dev, applied)?;
    Ok(RmsNorm {
        gamma: Param::from_tensor(t),
        eps,
    })
}

fn st_dit_block_direct(
    store: &mut MmapSafetensorsStore,
    idx: usize,
    cfg: &DitConfig,
    dev: &Device,
    applied: &mut Vec<String>,
) -> Result<DitBlock> {
    let p = format!("blocks.{idx}");
    Ok(DitBlock {
        adaln_proj: AdaLn {
            linear: st_proj(
                store,
                &format!("{p}.adaln_proj.linear"),
                cfg.adaln_rank,
                18 * cfg.hidden_size,
                true,
                dev,
                applied,
            )?,
        },
        norm1: st_rms(store, &format!("{p}.norm1"), cfg.hidden_size, cfg.norm_eps, dev, applied)?,
        attn: Attention {
            qkv_proj: st_qkv_proj(store, &format!("{p}.attn"), cfg.hidden_size, cfg.attn_dim, dev, applied)?,
            q_norm: st_rms(store, &format!("{p}.attn.q_norm"), cfg.head_dim, cfg.norm_eps, dev, applied)?,
            k_norm: st_rms(store, &format!("{p}.attn.k_norm"), cfg.head_dim, cfg.norm_eps, dev, applied)?,
            out_proj: st_proj(
                store,
                &format!("{p}.attn.out_proj"),
                cfg.attn_dim,
                cfg.hidden_size,
                false,
                dev,
                applied,
            )?,
        },
        norm2: st_rms(store, &format!("{p}.norm2"), cfg.hidden_size, cfg.norm_eps, dev, applied)?,
        mlp: SwiGluMlp {
            fc1: st_proj(
                store,
                &format!("{p}.mlp.fc1"),
                cfg.hidden_size,
                2 * cfg.ffn_dim,
                false,
                dev,
                applied,
            )?,
            fc2: st_proj(
                store,
                &format!("{p}.mlp.fc2"),
                cfg.ffn_dim,
                cfg.hidden_size,
                false,
                dev,
                applied,
            )?,
        },
    })
}

fn st_shell(
    store: &mut MmapSafetensorsStore,
    cfg: &DitConfig,
    dev: &Device,
    applied: &mut Vec<String>,
) -> Result<Dit> {
    let condition_proj = st_proj(
        store,
        "condition_proj",
        cfg.text_dim,
        cfg.hidden_size,
        true,
        dev,
        applied,
    )?;
    let r_ffn = cfg.effective_refiner_ffn_dim();
    let mut ref_blocks = Vec::with_capacity(cfg.refiner_layers);
    for i in 0..cfg.refiner_layers {
        let p = format!("token_refiner.blocks.{i}");
        ref_blocks.push(RefinerBlock {
            norm1: st_rms(store, &format!("{p}.norm1"), cfg.hidden_size, cfg.norm_eps, dev, applied)?,
            attn: Attention {
                qkv_proj: st_qkv_proj(store, &format!("{p}.attn"), cfg.hidden_size, cfg.attn_dim, dev, applied)?,
                q_norm: st_rms(store, &format!("{p}.attn.q_norm"), cfg.head_dim, cfg.norm_eps, dev, applied)?,
                k_norm: st_rms(store, &format!("{p}.attn.k_norm"), cfg.head_dim, cfg.norm_eps, dev, applied)?,
                out_proj: st_proj(
                    store,
                    &format!("{p}.attn.out_proj"),
                    cfg.attn_dim,
                    cfg.hidden_size,
                    false,
                    dev,
                    applied,
                )?,
            },
            norm2: st_rms(store, &format!("{p}.norm2"), cfg.hidden_size, cfg.norm_eps, dev, applied)?,
            mlp: SwiGluMlp {
                fc1: st_proj(
                    store,
                    &format!("{p}.mlp.fc1"),
                    cfg.hidden_size,
                    2 * r_ffn,
                    false,
                    dev,
                    applied,
                )?,
                fc2: st_proj(
                    store,
                    &format!("{p}.mlp.fc2"),
                    r_ffn,
                    cfg.hidden_size,
                    false,
                    dev,
                    applied,
                )?,
            },
        });
    }
    let token_refiner = TokenRefiner {
        blocks: ref_blocks,
        final_norm: st_rms(
            store,
            "token_refiner.final_norm",
            cfg.hidden_size,
            cfg.norm_eps,
            dev,
            applied,
        )?,
    };
    let video_patch_proj = st_dense_linear(
        store,
        "video_patch_proj",
        cfg.video_patch_dim,
        cfg.hidden_size,
        true,
        dev,
        applied,
    )?;
    let audio_patch_proj = match cfg.audio_patch_dim {
        Some(d) => Some(st_dense_linear(
            store,
            "audio_patch_proj",
            d,
            cfg.hidden_size,
            true,
            dev,
            applied,
        )?),
        None => None,
    };
    let inv_freq = st_tensor::<1>(store, "rope.inv_freq", [cfg.rope_dim], dev, applied)?;

    let time_mod = if cfg.use_time_embedder {
        let load_te = |s: &mut MmapSafetensorsStore, pfx: &str, app: &mut Vec<String>| -> Result<TimeEmbedder> {
            Ok(TimeEmbedder {
                freq_dim: cfg.timestep_input_dim,
                proj_in: st_proj(
                    s,
                    &format!("{pfx}.proj_in"),
                    cfg.timestep_input_dim,
                    cfg.time_embed_hidden_size,
                    true,
                    dev,
                    app,
                )?,
                proj_out: st_proj(
                    s,
                    &format!("{pfx}.proj_out"),
                    cfg.time_embed_hidden_size,
                    cfg.adaln_rank,
                    true,
                    dev,
                    app,
                )?,
            })
        };
        let time_embedder = load_te(store, "time_embedder", applied)?;
        let endpoint_time_embedder = if cfg.two_time {
            Some(load_te(store, "endpoint_time_embedder", applied)?)
        } else {
            None
        };
        if store.has("hyperflow_gate")? {
            applied.push("hyperflow_gate".to_string());
        }
        if store.has("hyperflow_sigmas")? {
            applied.push("hyperflow_sigmas".to_string());
        }
        TimeModulation::Embedder {
            time_embedder,
            endpoint_time_embedder,
            hyperflow_gate: cfg.hyperflow_gate,
        }
    } else {
        let table = st_tensor::<2>(
            store,
            "adaln_t_table",
            [cfg.adaln_steps, cfg.adaln_rank],
            dev,
            applied,
        )?;
        TimeModulation::CurveTable(table)
    };

    let final_layer = FinalLayer {
        adaln_proj: AdaLn {
            linear: st_proj(
                store,
                "final_layer.adaln_proj.linear",
                cfg.adaln_rank,
                2 * cfg.hidden_size,
                true,
                dev,
                applied,
            )?,
        },
        norm: st_rms(store, "final_layer.norm", cfg.hidden_size, cfg.norm_eps, dev, applied)?,
        video_out: st_dense_linear(
            store,
            "final_layer.video_out",
            cfg.hidden_size,
            cfg.video_out_dim,
            true,
            dev,
            applied,
        )?,
        audio_out: match cfg.audio_out_dim {
            Some(d) => Some(st_dense_linear(
                store,
                "final_layer.audio_out",
                cfg.hidden_size,
                d,
                true,
                dev,
                applied,
            )?),
            None => None,
        },
    };

    Ok(Dit {
        condition_proj,
        token_refiner,
        video_patch_proj,
        audio_patch_proj,
        rope: RopeFreqs {
            inv_freq: Param::from_tensor(inv_freq),
        },
        time_mod,
        blocks: Vec::new(),
        final_layer,
    })
}

// --- GGUF Loader Helpers ---

fn gguf_dtype(ty: u32) -> Option<DType> {
    match ty {
        0 => Some(DType::F32),
        1 => Some(DType::F16),
        30 => Some(DType::BF16),
        _ => None,
    }
}

fn gguf_dense_linear(
    store: &GgufStore,
    prefix: &str,
    d_in: usize,
    d_out: usize,
    has_bias: bool,
    target_dtype: DType,
    dev: &Device,
    applied: &mut Vec<String>,
) -> Result<Linear> {
    let wk = format!("{prefix}.weight");
    let e = store
        .entry(&wk)
        .with_context(|| format!("missing GGUF tensor '{wk}'"))?;
    ensure!(
        e.shape.as_slice() == [d_out, d_in],
        "shape mismatch on '{wk}': got {:?}, expected [{d_out}, {d_in}]",
        e.shape
    );
    let vals = store.values_f32(&wk)?;
    let w_f32 = Tensor::<2>::from_data(TensorData::new(vals, [d_out, d_in]), dev);
    let dt = gguf_dtype(e.ty).unwrap_or(target_dtype);
    let w_2d = if dt == DType::F32 { w_f32 } else { w_f32.cast(dt) };
    let weight = Param::from_tensor(w_2d.transpose())
        .save_mapper(|t| t.transpose())
        .load_mapper(|t| t.transpose());
    applied.push(wk);
    let bias = if has_bias {
        let bk = format!("{prefix}.bias");
        let b = store.tensor_1d(&bk, dt, dev)?;
        ensure!(b.dims() == [d_out], "bias shape mismatch on '{bk}'");
        applied.push(bk);
        Some(Param::from_tensor(b))
    } else {
        None
    };
    Ok(Linear { weight, bias })
}

fn gguf_proj_streaming(
    store: &GgufStore,
    prefix: &str,
    d_in: usize,
    d_out: usize,
    has_bias: bool,
    dtype: DType,
    dev: &Device,
    applied: &mut Vec<String>,
) -> Result<LinearProj> {
    let down_k = format!("{prefix}.down.weight");
    if let Some(de) = store.entry(&down_k) {
        ensure!(!has_bias, "unexpected bias on low-rank GGUF projection '{prefix}'");
        let rank = de.shape[0];
        let down = gguf_proj_streaming(
            store,
            &format!("{prefix}.down"),
            d_in,
            rank,
            false,
            dtype,
            dev,
            applied,
        )?;
        let up = gguf_proj_streaming(
            store,
            &format!("{prefix}.up"),
            rank,
            d_out,
            false,
            dtype,
            dev,
            applied,
        )?;
        return Ok(LinearProj::LowRank {
            down: Box::new(down),
            up: Box::new(up),
        });
    }

    let wk = format!("{prefix}.weight");
    let e = store
        .entry(&wk)
        .with_context(|| format!("missing GGUF weight '{wk}'"))?;
    ensure!(
        e.shape.as_slice() == [d_out, d_in],
        "shape mismatch on '{wk}': got {:?}, expected [{d_out}, {d_in}]",
        e.shape
    );
    if gguf_dtype(e.ty).is_some() {
        return Ok(LinearProj::Dense(gguf_dense_linear(
            store, prefix, d_in, d_out, has_bias, dtype, dev, applied,
        )?));
    }
    let weight = store.quant_weight(&wk)?;
    applied.push(wk);
    let bias = if has_bias {
        let bk = format!("{prefix}.bias");
        let b = store.tensor_1d(&bk, dtype, dev)?;
        ensure!(b.dims() == [d_out], "bias shape mismatch on '{bk}'");
        applied.push(bk);
        Some(b)
    } else {
        None
    };
    Ok(LinearProj::Quant { weight, bias })
}

fn gguf_qkv_streaming(
    store: &GgufStore,
    prefix: &str,
    hidden: usize,
    attn_dim: usize,
    dtype: DType,
    dev: &Device,
    applied: &mut Vec<String>,
) -> Result<QkvProj> {
    if store.has_entry(&format!("{prefix}.qkv_proj.weight"))
        || store.has_entry(&format!("{prefix}.qkv_proj.down.weight"))
    {
        Ok(QkvProj::Fused(gguf_proj_streaming(
            store,
            &format!("{prefix}.qkv_proj"),
            hidden,
            3 * attn_dim,
            false,
            dtype,
            dev,
            applied,
        )?))
    } else {
        Ok(QkvProj::Split {
            q: gguf_proj_streaming(
                store,
                &format!("{prefix}.q_proj"),
                hidden,
                attn_dim,
                false,
                dtype,
                dev,
                applied,
            )?,
            k: gguf_proj_streaming(
                store,
                &format!("{prefix}.k_proj"),
                hidden,
                attn_dim,
                false,
                dtype,
                dev,
                applied,
            )?,
            v: gguf_proj_streaming(
                store,
                &format!("{prefix}.v_proj"),
                hidden,
                attn_dim,
                false,
                dtype,
                dev,
                applied,
            )?,
        })
    }
}

fn gguf_rms(
    store: &GgufStore,
    prefix: &str,
    dim: usize,
    eps: f64,
    dev: &Device,
    applied: &mut Vec<String>,
) -> Result<RmsNorm> {
    let wk = format!("{prefix}.weight");
    let t = store.tensor_1d(&wk, DType::F32, dev)?;
    ensure!(t.dims() == [dim], "norm shape mismatch on '{wk}'");
    applied.push(wk);
    Ok(RmsNorm {
        gamma: Param::from_tensor(t),
        eps,
    })
}

fn gguf_dit_block_streaming(
    store: &GgufStore,
    idx: usize,
    cfg: &DitConfig,
    dtype: DType,
    dev: &Device,
    applied: &mut Vec<String>,
) -> Result<DitBlock> {
    let p = format!("blocks.{idx}");
    Ok(DitBlock {
        adaln_proj: AdaLn {
            linear: gguf_proj_streaming(
                store,
                &format!("{p}.adaln_proj.linear"),
                cfg.adaln_rank,
                18 * cfg.hidden_size,
                true,
                dtype,
                dev,
                applied,
            )?,
        },
        norm1: gguf_rms(store, &format!("{p}.norm1"), cfg.hidden_size, cfg.norm_eps, dev, applied)?,
        attn: Attention {
            qkv_proj: gguf_qkv_streaming(
                store,
                &format!("{p}.attn"),
                cfg.hidden_size,
                cfg.attn_dim,
                dtype,
                dev,
                applied,
            )?,
            q_norm: gguf_rms(
                store,
                &format!("{p}.attn.q_norm"),
                cfg.head_dim,
                cfg.norm_eps,
                dev,
                applied,
            )?,
            k_norm: gguf_rms(
                store,
                &format!("{p}.attn.k_norm"),
                cfg.head_dim,
                cfg.norm_eps,
                dev,
                applied,
            )?,
            out_proj: gguf_proj_streaming(
                store,
                &format!("{p}.attn.out_proj"),
                cfg.attn_dim,
                cfg.hidden_size,
                false,
                dtype,
                dev,
                applied,
            )?,
        },
        norm2: gguf_rms(store, &format!("{p}.norm2"), cfg.hidden_size, cfg.norm_eps, dev, applied)?,
        mlp: SwiGluMlp {
            fc1: gguf_proj_streaming(
                store,
                &format!("{p}.mlp.fc1"),
                cfg.hidden_size,
                2 * cfg.ffn_dim,
                false,
                dtype,
                dev,
                applied,
            )?,
            fc2: gguf_proj_streaming(
                store,
                &format!("{p}.mlp.fc2"),
                cfg.ffn_dim,
                cfg.hidden_size,
                false,
                dtype,
                dev,
                applied,
            )?,
        },
    })
}

fn gguf_shell(
    store: &GgufStore,
    cfg: &DitConfig,
    dtype: DType,
    resident_shell: bool,
    dev: &Device,
    applied: &mut Vec<String>,
) -> Result<Dit> {
    let mut shell_sb = custom_linear::SlabBuilder::new(store.nocache_file(), store.shared_mmap_bytes());
    let base = store.data_base();
    let cond_dst = if resident_shell
        && let Some(ce) = store.entry("condition_proj.weight")
        && gguf_dtype(ce.ty).is_none()
    {
        Some(shell_sb.push(base + ce.offset, ce.bytes))
    } else {
        None
    };
    let final_adaln_dst = if resident_shell
        && let Some(fe) = store.entry("final_layer.adaln_proj.linear.weight")
        && gguf_dtype(fe.ty).is_none()
    {
        Some(shell_sb.push(base + fe.offset, fe.bytes))
    } else {
        None
    };
    let shell_slab = (!shell_sb.is_empty()).then(|| {
        let s = shell_sb.finish();
        let seed_f32 = Tensor::<1>::zeros([1], dev);
        s.realize(&seed_f32);
        s
    });

    let mut condition_proj = gguf_proj_streaming(
        store,
        "condition_proj",
        cfg.text_dim,
        cfg.hidden_size,
        true,
        dtype,
        dev,
        applied,
    )?;
    if let (LinearProj::Quant { weight, .. }, Some(slab), Some(dst)) =
        (&mut condition_proj, &shell_slab, cond_dst)
    {
        weight.resident_slab = Some((slab.clone(), dst));
    }

    let r_ffn = cfg.effective_refiner_ffn_dim();
    let mut ref_blocks = Vec::with_capacity(cfg.refiner_layers);
    for i in 0..cfg.refiner_layers {
        let p = format!("token_refiner.blocks.{i}");
        ref_blocks.push(RefinerBlock {
            norm1: gguf_rms(store, &format!("{p}.norm1"), cfg.hidden_size, cfg.norm_eps, dev, applied)?,
            attn: Attention {
                qkv_proj: gguf_qkv_streaming(
                    store,
                    &format!("{p}.attn"),
                    cfg.hidden_size,
                    cfg.attn_dim,
                    dtype,
                    dev,
                    applied,
                )?,
                q_norm: gguf_rms(
                    store,
                    &format!("{p}.attn.q_norm"),
                    cfg.head_dim,
                    cfg.norm_eps,
                    dev,
                    applied,
                )?,
                k_norm: gguf_rms(
                    store,
                    &format!("{p}.attn.k_norm"),
                    cfg.head_dim,
                    cfg.norm_eps,
                    dev,
                    applied,
                )?,
                out_proj: gguf_proj_streaming(
                    store,
                    &format!("{p}.attn.out_proj"),
                    cfg.attn_dim,
                    cfg.hidden_size,
                    false,
                    dtype,
                    dev,
                    applied,
                )?,
            },
            norm2: gguf_rms(store, &format!("{p}.norm2"), cfg.hidden_size, cfg.norm_eps, dev, applied)?,
            mlp: SwiGluMlp {
                fc1: gguf_proj_streaming(
                    store,
                    &format!("{p}.mlp.fc1"),
                    cfg.hidden_size,
                    2 * r_ffn,
                    false,
                    dtype,
                    dev,
                    applied,
                )?,
                fc2: gguf_proj_streaming(
                    store,
                    &format!("{p}.mlp.fc2"),
                    r_ffn,
                    cfg.hidden_size,
                    false,
                    dtype,
                    dev,
                    applied,
                )?,
            },
        });
    }
    let token_refiner = TokenRefiner {
        blocks: ref_blocks,
        final_norm: gguf_rms(
            store,
            "token_refiner.final_norm",
            cfg.hidden_size,
            cfg.norm_eps,
            dev,
            applied,
        )?,
    };

    let video_patch_proj = gguf_dense_linear(
        store,
        "video_patch_proj",
        cfg.video_patch_dim,
        cfg.hidden_size,
        true,
        DType::F32,
        dev,
        applied,
    )?;
    let audio_patch_proj = match cfg.audio_patch_dim {
        Some(d) => Some(gguf_dense_linear(
            store,
            "audio_patch_proj",
            d,
            cfg.hidden_size,
            true,
            DType::F32,
            dev,
            applied,
        )?),
        None => None,
    };
    let inv_freq = store.tensor_1d("rope.inv_freq", DType::F32, dev)?;
    applied.push("rope.inv_freq".to_string());

    let time_mod = if cfg.use_time_embedder {
        let load_te = |pfx: &str, app: &mut Vec<String>| -> Result<TimeEmbedder> {
            Ok(TimeEmbedder {
                freq_dim: cfg.timestep_input_dim,
                proj_in: LinearProj::Dense(gguf_dense_linear(
                    store,
                    &format!("{pfx}.proj_in"),
                    cfg.timestep_input_dim,
                    cfg.time_embed_hidden_size,
                    true,
                    DType::F32,
                    dev,
                    app,
                )?),
                proj_out: LinearProj::Dense(gguf_dense_linear(
                    store,
                    &format!("{pfx}.proj_out"),
                    cfg.time_embed_hidden_size,
                    cfg.adaln_rank,
                    true,
                    DType::F32,
                    dev,
                    app,
                )?),
            })
        };
        let time_embedder = load_te("time_embedder", applied)?;
        let endpoint_time_embedder = if cfg.two_time {
            Some(load_te("endpoint_time_embedder", applied)?)
        } else {
            None
        };
        if store.has_entry("hyperflow_gate") {
            applied.push("hyperflow_gate".to_string());
        }
        if store.has_entry("hyperflow_sigmas") {
            applied.push("hyperflow_sigmas".to_string());
        }
        TimeModulation::Embedder {
            time_embedder,
            endpoint_time_embedder,
            hyperflow_gate: cfg.hyperflow_gate,
        }
    } else {
        let vals = store.values_f32("adaln_t_table")?;
        applied.push("adaln_t_table".to_string());
        let table = Tensor::<2>::from_data(
            TensorData::new(vals, [cfg.adaln_steps, cfg.adaln_rank]),
            dev,
        );
        TimeModulation::CurveTable(table)
    };

    let mut final_adaln = gguf_proj_streaming(
        store,
        "final_layer.adaln_proj.linear",
        cfg.adaln_rank,
        2 * cfg.hidden_size,
        true,
        dtype,
        dev,
        applied,
    )?;
    if let (LinearProj::Quant { weight, .. }, Some(slab), Some(dst)) =
        (&mut final_adaln, &shell_slab, final_adaln_dst)
    {
        weight.resident_slab = Some((slab.clone(), dst));
    }

    let final_layer = FinalLayer {
        adaln_proj: AdaLn { linear: final_adaln },
        norm: gguf_rms(store, "final_layer.norm", cfg.hidden_size, cfg.norm_eps, dev, applied)?,
        video_out: gguf_dense_linear(
            store,
            "final_layer.video_out",
            cfg.hidden_size,
            cfg.video_out_dim,
            true,
            DType::F32,
            dev,
            applied,
        )?,
        audio_out: match cfg.audio_out_dim {
            Some(d) => Some(gguf_dense_linear(
                store,
                "final_layer.audio_out",
                cfg.hidden_size,
                d,
                true,
                DType::F32,
                dev,
                applied,
            )?),
            None => None,
        },
    };

    Ok(Dit {
        condition_proj,
        token_refiner,
        video_patch_proj,
        audio_patch_proj,
        rope: RopeFreqs {
            inv_freq: Param::from_tensor(inv_freq),
        },
        time_mod,
        blocks: Vec::new(),
        final_layer,
    })
}

impl Dit {
    /// Pre-plans and returns the first `max_blocks` `StorageModePrivate` `2`-block slabs keyed by
    /// `(grp_start, shard_idx, unrounded_bytes)` without touching `CubeCL` compute resources.
    fn plan_head_private_slabs_from_safetensors(
        store: &MmapSafetensorsStore,
        config: &DitConfig,
        residency: Option<custom_linear::WeightResidencyGroup>,
        private_for_dtype: Option<DType>,
        max_blocks: usize,
    ) -> Result<(
        Vec<custom_linear::SharedWeightSlab>,
        HashMap<(usize, usize, usize), custom_linear::SharedWeightSlab>,
    )> {
        let want_private = private_for_dtype.is_some()
            && custom_linear::metal4_working_set_budget().is_some()
            && std::env::var_os("MINIMAX_SHARED_SLABS").is_none()
            && std::env::var_os("MINIMAX_DISABLE_METAL4").is_none()
            && std::env::var_os("MINIMAX_WHOLE_MMAP_ZC").is_none();
        if !want_private || max_blocks == 0 {
            return Ok((Vec::new(), HashMap::new()));
        }

        let n_shards = store.shard_count();
        let mut norm_sbs: Vec<custom_linear::SlabBuilder> = (0..n_shards)
            .map(|si| {
                custom_linear::SlabBuilder::new(
                    store.shard_nocache_file(si),
                    store.shard_mmap_bytes(si),
                )
            })
            .collect();

        enum HeadProj {
            Dense { w: RawTensorEntry },
            LowRank { down: Box<HeadProj>, up: Box<HeadProj> },
        }
        enum HeadQkv {
            Fused(HeadProj),
            Split { q: HeadProj, k: HeadProj, v: HeadProj },
        }

        fn reg_p(
            s: &MmapSafetensorsStore,
            norm_sbs: &mut [custom_linear::SlabBuilder],
            prefix: &str,
            d_in: usize,
            d_out: usize,
            has_bias: bool,
        ) -> Result<HeadProj> {
            let down_k = format!("{prefix}.down.weight");
            if let Some(de) = s.raw_entry(&down_k) {
                ensure!(!has_bias, "unexpected bias on low-rank '{prefix}'");
                let rank = de.shape[0];
                let down = reg_p(s, norm_sbs, &format!("{prefix}.down"), d_in, rank, false)?;
                let up = reg_p(s, norm_sbs, &format!("{prefix}.up"), rank, d_out, false)?;
                return Ok(HeadProj::LowRank {
                    down: Box::new(down),
                    up: Box::new(up),
                });
            }
            let wk = format!("{prefix}.weight");
            let w = s
                .raw_entry(&wk)
                .cloned()
                .ok_or_else(|| anyhow!("missing DiT tensor '{wk}'"))?;
            ensure!(w.shape.as_slice() == [d_out, d_in], "shape mismatch on '{wk}'");
            if has_bias {
                let bk = format!("{prefix}.bias");
                let be = s
                    .raw_entry(&bk)
                    .cloned()
                    .ok_or_else(|| anyhow!("missing DiT tensor '{bk}'"))?;
                let _ = norm_sbs[be.shard_idx].push(be.range.start, be.range.len());
            }
            Ok(HeadProj::Dense { w })
        }

        let reg_r = |s: &MmapSafetensorsStore,
                     norm_sbs: &mut [custom_linear::SlabBuilder],
                     prefix: &str|
         -> Result<()> {
            let wk = format!("{prefix}.weight");
            let e = s
                .raw_entry(&wk)
                .ok_or_else(|| anyhow!("missing DiT norm '{wk}'"))?;
            let _ = norm_sbs[e.shard_idx].push(e.range.start, e.range.len());
            Ok(())
        };

        let mut all_recs = Vec::with_capacity(config.dit_layers);
        for i in 0..config.dit_layers {
            let p = format!("blocks.{i}");
            let adaln = reg_p(
                store,
                &mut norm_sbs,
                &format!("{p}.adaln_proj.linear"),
                config.adaln_rank,
                18 * config.hidden_size,
                true,
            )?;
            reg_r(store, &mut norm_sbs, &format!("{p}.norm1"))?;
            let qkv = if store.raw_entry(&format!("{p}.attn.qkv_proj.weight")).is_some()
                || store
                    .raw_entry(&format!("{p}.attn.qkv_proj.down.weight"))
                    .is_some()
            {
                HeadQkv::Fused(reg_p(
                    store,
                    &mut norm_sbs,
                    &format!("{p}.attn.qkv_proj"),
                    config.hidden_size,
                    3 * config.attn_dim,
                    false,
                )?)
            } else {
                HeadQkv::Split {
                    q: reg_p(store, &mut norm_sbs, &format!("{p}.attn.q_proj"), config.hidden_size, config.attn_dim, false)?,
                    k: reg_p(store, &mut norm_sbs, &format!("{p}.attn.k_proj"), config.hidden_size, config.attn_dim, false)?,
                    v: reg_p(store, &mut norm_sbs, &format!("{p}.attn.v_proj"), config.hidden_size, config.attn_dim, false)?,
                }
            };
            reg_r(store, &mut norm_sbs, &format!("{p}.attn.q_norm"))?;
            reg_r(store, &mut norm_sbs, &format!("{p}.attn.k_norm"))?;
            let out_proj = reg_p(
                store,
                &mut norm_sbs,
                &format!("{p}.attn.out_proj"),
                config.attn_dim,
                config.hidden_size,
                false,
            )?;
            reg_r(store, &mut norm_sbs, &format!("{p}.norm2"))?;
            let fc1 = reg_p(
                store,
                &mut norm_sbs,
                &format!("{p}.mlp.fc1"),
                config.hidden_size,
                2 * config.ffn_dim,
                false,
            )?;
            let fc2 = reg_p(
                store,
                &mut norm_sbs,
                &format!("{p}.mlp.fc2"),
                config.ffn_dim,
                config.hidden_size,
                false,
            )?;
            all_recs.push((adaln, qkv, out_proj, fc1, fc2));
        }

        fn p_bytes(rec: &HeadProj, act_dtype: Option<DType>) -> usize {
            match rec {
                HeadProj::Dense { w } => {
                    if !w.swap_first_axis_halves && w.range.len() <= 8 * 1024 * 1024 {
                        return 0;
                    }
                    let priv_ok = act_dtype.is_some_and(|act| {
                        matches!(w.dtype, DType::BF16 | DType::F16 | DType::F32)
                            && (w.dtype == act
                                || (act == DType::F32 && matches!(w.dtype, DType::BF16 | DType::F16)))
                    });
                    if priv_ok { w.range.len().next_multiple_of(256) } else { 0 }
                }
                HeadProj::LowRank { down, up } => p_bytes(down, act_dtype) + p_bytes(up, act_dtype),
            }
        }

        fn reg_small(
            rec: &HeadProj,
            act_dtype: Option<DType>,
            norm_sbs: &mut [custom_linear::SlabBuilder],
            pre_norm_dsts: &mut HashMap<(usize, usize), usize>,
        ) {
            match rec {
                HeadProj::Dense { w } => {
                    let is_small = !w.swap_first_axis_halves && w.range.len() <= 8 * 1024 * 1024;
                    let priv_ok = act_dtype.is_some_and(|act| {
                        matches!(w.dtype, DType::BF16 | DType::F16 | DType::F32)
                            && (w.dtype == act
                                || (act == DType::F32 && matches!(w.dtype, DType::BF16 | DType::F16)))
                    });
                    if is_small || !priv_ok {
                        let key = (w.shard_idx, w.range.start);
                        pre_norm_dsts.entry(key).or_insert_with(|| {
                            if w.swap_first_axis_halves {
                                norm_sbs[w.shard_idx].push_swapped_halves(w.range.start, w.range.len())
                            } else {
                                norm_sbs[w.shard_idx].push(w.range.start, w.range.len())
                            }
                        });
                    }
                }
                HeadProj::LowRank { down, up } => {
                    reg_small(down, act_dtype, norm_sbs, pre_norm_dsts);
                    reg_small(up, act_dtype, norm_sbs, pre_norm_dsts);
                }
            }
        }

        let mut pre_norm_dsts = HashMap::new();
        for (adaln, qkv, out_proj, fc1, fc2) in &all_recs {
            reg_small(adaln, private_for_dtype, &mut norm_sbs, &mut pre_norm_dsts);
            match qkv {
                HeadQkv::Fused(p) => reg_small(p, private_for_dtype, &mut norm_sbs, &mut pre_norm_dsts),
                HeadQkv::Split { q, k, v } => {
                    reg_small(q, private_for_dtype, &mut norm_sbs, &mut pre_norm_dsts);
                    reg_small(k, private_for_dtype, &mut norm_sbs, &mut pre_norm_dsts);
                    reg_small(v, private_for_dtype, &mut norm_sbs, &mut pre_norm_dsts);
                }
            }
            reg_small(out_proj, private_for_dtype, &mut norm_sbs, &mut pre_norm_dsts);
            reg_small(fc1, private_for_dtype, &mut norm_sbs, &mut pre_norm_dsts);
            reg_small(fc2, private_for_dtype, &mut norm_sbs, &mut pre_norm_dsts);
        }

        let mut wired_bytes: usize = norm_sbs
            .iter()
            .filter(|sb| !sb.is_empty())
            .map(|sb| sb.total_bytes().next_multiple_of(4096))
            .sum();

        let residency_pct = std::env::var("MINIMAX_RESIDENCY_PCT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(64)
            .clamp(10, 90);
        let metal4_ws_budget = custom_linear::metal4_working_set_budget().map(|ws| {
            let cap = (ws / 100) * residency_pct;
            cap.min(ws.saturating_sub(11 * 1024 * 1024 * 1024))
        });
        let explicit_residency_cutoff = std::env::var("MINIMAX_RESIDENCY_BLOCKS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok());

        fn push_w(
            rec: &HeadProj,
            pre_norm_dsts: &HashMap<(usize, usize), usize>,
            shard_sbs: &mut HashMap<usize, custom_linear::SlabBuilder>,
            store: &MmapSafetensorsStore,
            blk_rg: &Option<custom_linear::WeightResidencyGroup>,
        ) {
            match rec {
                HeadProj::Dense { w } => {
                    if pre_norm_dsts.contains_key(&(w.shard_idx, w.range.start)) {
                        return;
                    }
                    let sb = shard_sbs.entry(w.shard_idx).or_insert_with(|| {
                        custom_linear::SlabBuilder::new(
                            store.shard_nocache_file(w.shard_idx),
                            store.shard_mmap_bytes(w.shard_idx),
                        )
                        .with_residency(blk_rg.clone())
                        .with_private_gpu(true)
                    });
                    if w.swap_first_axis_halves {
                        let _ = sb.push_swapped_halves(w.range.start, w.range.len());
                    } else {
                        let _ = sb.push(w.range.start, w.range.len());
                    }
                }
                HeadProj::LowRank { down, up } => {
                    push_w(down, pre_norm_dsts, shard_sbs, store, blk_rg);
                    push_w(up, pre_norm_dsts, shard_sbs, store, blk_rg);
                }
            }
        }

        let limit = max_blocks.min(config.dit_layers);
        let mut ordered = Vec::with_capacity(limit.div_ceil(2));
        let mut map = HashMap::with_capacity(limit.div_ceil(2));
        for grp_start in (0..limit).step_by(2) {
            let grp_end = (grp_start + 2).min(config.dit_layers);
            let grp_bytes: usize = all_recs[grp_start..grp_end]
                .iter()
                .map(|(a, q, o, f1, f2)| {
                    let bq = match q {
                        HeadQkv::Fused(p) => p_bytes(p, private_for_dtype),
                        HeadQkv::Split { q, k, v } => {
                            p_bytes(q, private_for_dtype)
                                + p_bytes(k, private_for_dtype)
                                + p_bytes(v, private_for_dtype)
                        }
                    };
                    (p_bytes(a, private_for_dtype)
                        + bq
                        + p_bytes(o, private_for_dtype)
                        + p_bytes(f1, private_for_dtype)
                        + p_bytes(f2, private_for_dtype))
                    .next_multiple_of(4096)
                })
                .sum();
            let within_budget = match explicit_residency_cutoff {
                Some(cut) => grp_end <= cut,
                None => match metal4_ws_budget {
                    Some(budget) => wired_bytes.saturating_add(grp_bytes) <= budget,
                    None => grp_end <= 28,
                },
            };
            let grp_rg = if within_budget { residency.clone() } else { None };

            let mut shard_sbs: HashMap<usize, custom_linear::SlabBuilder> = HashMap::new();
            for (adaln, qkv, out_proj, fc1, fc2) in &all_recs[grp_start..grp_end] {
                push_w(adaln, &pre_norm_dsts, &mut shard_sbs, store, &grp_rg);
                match qkv {
                    HeadQkv::Fused(p) => push_w(p, &pre_norm_dsts, &mut shard_sbs, store, &grp_rg),
                    HeadQkv::Split { q, k, v } => {
                        push_w(q, &pre_norm_dsts, &mut shard_sbs, store, &grp_rg);
                        push_w(k, &pre_norm_dsts, &mut shard_sbs, store, &grp_rg);
                        push_w(v, &pre_norm_dsts, &mut shard_sbs, store, &grp_rg);
                    }
                }
                push_w(out_proj, &pre_norm_dsts, &mut shard_sbs, store, &grp_rg);
                push_w(fc1, &pre_norm_dsts, &mut shard_sbs, store, &grp_rg);
                push_w(fc2, &pre_norm_dsts, &mut shard_sbs, store, &grp_rg);
            }
            let mut shard_keys: Vec<usize> = shard_sbs.keys().copied().collect();
            shard_keys.sort_unstable();
            for sk in shard_keys {
                let sb = shard_sbs.remove(&sk).unwrap();
                let unrounded = sb.total_bytes();
                if grp_rg.is_some() {
                    wired_bytes = wired_bytes.saturating_add(unrounded.next_multiple_of(4096));
                }
                let slab = sb.finish();
                ordered.push(slab.clone());
                map.insert((grp_start, sk, unrounded), slab);
            }
        }
        Ok((ordered, map))
    }

    fn load_resident_from_safetensors(
        store: &mut MmapSafetensorsStore,
        config: &DitConfig,
        dev: &Device,
        residency: Option<custom_linear::WeightResidencyGroup>,
        private_for_dtype: Option<DType>,
        preloaded_shell: Option<(Self, Vec<String>)>,
        mut prebuilt_blk_slabs: Option<
            &mut HashMap<(usize, usize, usize), custom_linear::SharedWeightSlab>,
        >,
    ) -> Result<(
        Self,
        ApplyResult,
        Vec<custom_linear::SharedWeightSlab>,
        usize,
    )> {
        let (mut dit, mut applied_names) = match preloaded_shell {
            Some(pair) => pair,
            None => {
                let mut names = Vec::new();
                let shell = st_shell(store, config, dev, &mut names)?;
                (shell, names)
            }
        };

        let seed_bf16 = Tensor::<1>::zeros([1], dev).cast(DType::BF16);
        let seed_f16 = Tensor::<1>::zeros([1], dev).cast(DType::F16);
        let seed_f32 = Tensor::<1>::zeros([1], dev);
        let seed_for = |dt: DType| -> Result<&Tensor<1>> {
            match dt {
                DType::BF16 => Ok(&seed_bf16),
                DType::F16 => Ok(&seed_f16),
                DType::F32 => Ok(&seed_f32),
                other => bail!("unsupported DiT parameter dtype {other:?}"),
            }
        };

        let n_shards = store.shard_count();
        let mut norm_sbs: Vec<custom_linear::SlabBuilder> = (0..n_shards)
            .map(|si| {
                custom_linear::SlabBuilder::new(
                    store.shard_nocache_file(si),
                    store.shard_mmap_bytes(si),
                )
                .with_residency(residency.clone())
            })
            .collect();

        enum StProjRec {
            Dense {
                w: RawTensorEntry,
                d_in: usize,
                d_out: usize,
                bias: Option<(RawTensorEntry, usize)>,
            },
            LowRank {
                down: Box<StProjRec>,
                up: Box<StProjRec>,
            },
        }
        enum StQkvRec {
            Fused(StProjRec),
            Split {
                q: StProjRec,
                k: StProjRec,
                v: StProjRec,
            },
        }
        struct StRmsRec {
            e: RawTensorEntry,
            dim: usize,
            dst: usize,
        }

        fn reg_proj(
            s: &MmapSafetensorsStore,
            norm_sbs: &mut [custom_linear::SlabBuilder],
            prefix: &str,
            d_in: usize,
            d_out: usize,
            has_bias: bool,
            acc: &mut Vec<String>,
        ) -> Result<StProjRec> {
            let down_k = format!("{prefix}.down.weight");
            if let Some(de) = s.raw_entry(&down_k) {
                ensure!(!has_bias, "unexpected bias on low-rank '{prefix}'");
                let rank = de.shape[0];
                let down = reg_proj(s, norm_sbs, &format!("{prefix}.down"), d_in, rank, false, acc)?;
                let up = reg_proj(s, norm_sbs, &format!("{prefix}.up"), rank, d_out, false, acc)?;
                return Ok(StProjRec::LowRank {
                    down: Box::new(down),
                    up: Box::new(up),
                });
            }
            let wk = format!("{prefix}.weight");
            let w = s
                .raw_entry(&wk)
                .cloned()
                .ok_or_else(|| anyhow!("missing DiT tensor '{wk}'"))?;
            ensure!(
                w.shape.as_slice() == [d_out, d_in],
                "shape mismatch on '{wk}': got {:?}, expected [{d_out}, {d_in}]",
                w.shape.as_slice()
            );
            acc.push(wk);
            let bias = if has_bias {
                let bk = format!("{prefix}.bias");
                let be = s
                    .raw_entry(&bk)
                    .cloned()
                    .ok_or_else(|| anyhow!("missing DiT tensor '{bk}'"))?;
                ensure!(be.shape.as_slice() == [d_out], "shape mismatch on '{bk}'");
                let dst = norm_sbs[be.shard_idx].push(be.range.start, be.range.len());
                acc.push(bk);
                Some((be, dst))
            } else {
                None
            };
            Ok(StProjRec::Dense {
                w,
                d_in,
                d_out,
                bias,
            })
        }

        fn reg_qkv(
            s: &MmapSafetensorsStore,
            norm_sbs: &mut [custom_linear::SlabBuilder],
            prefix: &str,
            hidden: usize,
            attn_dim: usize,
            acc: &mut Vec<String>,
        ) -> Result<StQkvRec> {
            if s.raw_entry(&format!("{prefix}.qkv_proj.weight")).is_some()
                || s.raw_entry(&format!("{prefix}.qkv_proj.down.weight")).is_some()
            {
                Ok(StQkvRec::Fused(reg_proj(
                    s,
                    norm_sbs,
                    &format!("{prefix}.qkv_proj"),
                    hidden,
                    3 * attn_dim,
                    false,
                    acc,
                )?))
            } else {
                Ok(StQkvRec::Split {
                    q: reg_proj(s, norm_sbs, &format!("{prefix}.q_proj"), hidden, attn_dim, false, acc)?,
                    k: reg_proj(s, norm_sbs, &format!("{prefix}.k_proj"), hidden, attn_dim, false, acc)?,
                    v: reg_proj(s, norm_sbs, &format!("{prefix}.v_proj"), hidden, attn_dim, false, acc)?,
                })
            }
        }

        let reg_rms = |s: &MmapSafetensorsStore,
                       norm_sbs: &mut [custom_linear::SlabBuilder],
                       prefix: &str,
                       dim: usize,
                       acc: &mut Vec<String>|
         -> Result<StRmsRec> {
            let wk = format!("{prefix}.weight");
            let e = s
                .raw_entry(&wk)
                .cloned()
                .ok_or_else(|| anyhow!("missing DiT norm '{wk}'"))?;
            ensure!(e.shape.as_slice() == [dim], "shape mismatch on '{wk}'");
            let dst = norm_sbs[e.shard_idx].push(e.range.start, e.range.len());
            acc.push(wk);
            Ok(StRmsRec { e, dim, dst })
        };

        let mut all_recs = Vec::with_capacity(config.dit_layers);
        for i in 0..config.dit_layers {
            let p = format!("blocks.{i}");
            let adaln = reg_proj(
                store,
                &mut norm_sbs,
                &format!("{p}.adaln_proj.linear"),
                config.adaln_rank,
                18 * config.hidden_size,
                true,
                &mut applied_names,
            )?;
            let norm1 = reg_rms(store, &mut norm_sbs, &format!("{p}.norm1"), config.hidden_size, &mut applied_names)?;
            let qkv = reg_qkv(store, &mut norm_sbs, &format!("{p}.attn"), config.hidden_size, config.attn_dim, &mut applied_names)?;
            let q_norm = reg_rms(store, &mut norm_sbs, &format!("{p}.attn.q_norm"), config.head_dim, &mut applied_names)?;
            let k_norm = reg_rms(store, &mut norm_sbs, &format!("{p}.attn.k_norm"), config.head_dim, &mut applied_names)?;
            let out_proj = reg_proj(
                store,
                &mut norm_sbs,
                &format!("{p}.attn.out_proj"),
                config.attn_dim,
                config.hidden_size,
                false,
                &mut applied_names,
            )?;
            let norm2 = reg_rms(store, &mut norm_sbs, &format!("{p}.norm2"), config.hidden_size, &mut applied_names)?;
            let fc1 = reg_proj(
                store,
                &mut norm_sbs,
                &format!("{p}.mlp.fc1"),
                config.hidden_size,
                2 * config.ffn_dim,
                false,
                &mut applied_names,
            )?;
            let fc2 = reg_proj(
                store,
                &mut norm_sbs,
                &format!("{p}.mlp.fc2"),
                config.ffn_dim,
                config.hidden_size,
                false,
                &mut applied_names,
            )?;
            all_recs.push((adaln, norm1, qkv, q_norm, k_norm, out_proj, norm2, fc1, fc2));
        }

        enum DstSlot {
            ZeroCopy(usize),
            NormSlab(usize),
            BlockSlab(usize),
        }

        fn proj_private_bytes(rec: &StProjRec, act_dtype: Option<DType>, want_private: bool) -> usize {
            match rec {
                StProjRec::Dense { w, .. } => {
                    if !w.swap_first_axis_halves && w.range.len() <= 8 * 1024 * 1024 {
                        return 0;
                    }
                    let priv_ok = want_private
                        && act_dtype.is_some_and(|act| {
                            matches!(w.dtype, DType::BF16 | DType::F16 | DType::F32)
                                && (w.dtype == act
                                    || (act == DType::F32
                                        && matches!(w.dtype, DType::BF16 | DType::F16)))
                        });
                    if priv_ok || !want_private {
                        w.range.len().next_multiple_of(256)
                    } else {
                        0
                    }
                }
                StProjRec::LowRank { down, up } => {
                    proj_private_bytes(down, act_dtype, want_private)
                        + proj_private_bytes(up, act_dtype, want_private)
                }
            }
        }

        fn reg_small_or_nonpriv_in_norm(
            rec: &StProjRec,
            act_dtype: Option<DType>,
            want_private: bool,
            norm_sbs: &mut [custom_linear::SlabBuilder],
            pre_norm_dsts: &mut HashMap<(usize, usize), usize>,
        ) {
            match rec {
                StProjRec::Dense { w, .. } => {
                    let is_small = !w.swap_first_axis_halves && w.range.len() <= 8 * 1024 * 1024;
                    let priv_ok = want_private
                        && act_dtype.is_some_and(|act| {
                            matches!(w.dtype, DType::BF16 | DType::F16 | DType::F32)
                                && (w.dtype == act
                                    || (act == DType::F32
                                        && matches!(w.dtype, DType::BF16 | DType::F16)))
                        });
                    if is_small || (want_private && !priv_ok) {
                        let key = (w.shard_idx, w.range.start);
                        pre_norm_dsts.entry(key).or_insert_with(|| {
                            if w.swap_first_axis_halves {
                                norm_sbs[w.shard_idx].push_swapped_halves(w.range.start, w.range.len())
                            } else {
                                norm_sbs[w.shard_idx].push(w.range.start, w.range.len())
                            }
                        });
                    }
                }
                StProjRec::LowRank { down, up } => {
                    reg_small_or_nonpriv_in_norm(down, act_dtype, want_private, norm_sbs, pre_norm_dsts);
                    reg_small_or_nonpriv_in_norm(up, act_dtype, want_private, norm_sbs, pre_norm_dsts);
                }
            }
        }

        let want_private = private_for_dtype.is_some()
            && custom_linear::metal4_working_set_budget().is_some()
            && std::env::var_os("MINIMAX_SHARED_SLABS").is_none()
            && std::env::var_os("MINIMAX_DISABLE_METAL4").is_none()
            && std::env::var_os("MINIMAX_WHOLE_MMAP_ZC").is_none();

        let mut pre_norm_dsts: HashMap<(usize, usize), usize> = HashMap::new();
        for (adaln, _, qkv, _, _, out_proj, _, fc1, fc2) in &all_recs {
            reg_small_or_nonpriv_in_norm(adaln, private_for_dtype, want_private, &mut norm_sbs, &mut pre_norm_dsts);
            match qkv {
                StQkvRec::Fused(p) => {
                    reg_small_or_nonpriv_in_norm(p, private_for_dtype, want_private, &mut norm_sbs, &mut pre_norm_dsts);
                }
                StQkvRec::Split { q, k, v } => {
                    reg_small_or_nonpriv_in_norm(q, private_for_dtype, want_private, &mut norm_sbs, &mut pre_norm_dsts);
                    reg_small_or_nonpriv_in_norm(k, private_for_dtype, want_private, &mut norm_sbs, &mut pre_norm_dsts);
                    reg_small_or_nonpriv_in_norm(v, private_for_dtype, want_private, &mut norm_sbs, &mut pre_norm_dsts);
                }
            }
            reg_small_or_nonpriv_in_norm(out_proj, private_for_dtype, want_private, &mut norm_sbs, &mut pre_norm_dsts);
            reg_small_or_nonpriv_in_norm(fc1, private_for_dtype, want_private, &mut norm_sbs, &mut pre_norm_dsts);
            reg_small_or_nonpriv_in_norm(fc2, private_for_dtype, want_private, &mut norm_sbs, &mut pre_norm_dsts);
        }

        let norm_slabs: Vec<Option<custom_linear::SharedWeightSlab>> = norm_sbs
            .into_iter()
            .map(|sb| (!sb.is_empty()).then(|| sb.with_residency(residency.clone()).finish()))
            .collect();

        let build_rms = |r: &StRmsRec| -> Result<RmsNorm> {
            let slab = norm_slabs[r.e.shard_idx]
                .as_ref()
                .ok_or_else(|| anyhow!("missing norm slab"))?;
            let t = slab.tensor_1d(seed_for(r.e.dtype)?, r.e.range.start, r.dst, r.e.range.len(), r.dim);
            Ok(RmsNorm {
                gamma: Param::from_tensor(t),
                eps: config.norm_eps,
            })
        };

        #[allow(clippy::too_many_arguments)]
        fn push_proj_w(
            rec: &StProjRec,
            pre_norm_dsts: &HashMap<(usize, usize), usize>,
            zc_slabs: &HashMap<usize, custom_linear::SharedWeightSlab>,
            shard_sbs: &mut HashMap<usize, custom_linear::SlabBuilder>,
            store: &MmapSafetensorsStore,
            blk_rg: &Option<custom_linear::WeightResidencyGroup>,
            private_gpu: bool,
            dsts: &mut Vec<DstSlot>,
        ) {
            match rec {
                StProjRec::Dense { w, .. } => {
                    if let Some(&ndst) = pre_norm_dsts.get(&(w.shard_idx, w.range.start)) {
                        dsts.push(DstSlot::NormSlab(ndst));
                        return;
                    }
                    if !w.swap_first_axis_halves
                        && let Some(zc) = zc_slabs.get(&w.shard_idx)
                        && zc.can_slice(w.range.start, w.range.len(), w.dtype.size())
                    {
                        dsts.push(DstSlot::ZeroCopy(w.range.start));
                        return;
                    }
                    let sb = shard_sbs.entry(w.shard_idx).or_insert_with(|| {
                        custom_linear::SlabBuilder::new(
                            store.shard_nocache_file(w.shard_idx),
                            store.shard_mmap_bytes(w.shard_idx),
                        )
                        .with_residency(blk_rg.clone())
                        .with_private_gpu(private_gpu)
                    });
                    let dst = if w.swap_first_axis_halves {
                        sb.push_swapped_halves(w.range.start, w.range.len())
                    } else {
                        sb.push(w.range.start, w.range.len())
                    };
                    dsts.push(DstSlot::BlockSlab(dst));
                }
                StProjRec::LowRank { down, up } => {
                    push_proj_w(down, pre_norm_dsts, zc_slabs, shard_sbs, store, blk_rg, private_gpu, dsts);
                    push_proj_w(up, pre_norm_dsts, zc_slabs, shard_sbs, store, blk_rg, private_gpu, dsts);
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn build_proj_in_slab<'a, F>(
            rec: &StProjRec,
            zc_slabs: &HashMap<usize, custom_linear::SharedWeightSlab>,
            shard_slabs: &HashMap<usize, custom_linear::SharedWeightSlab>,
            norm_slabs: &[Option<custom_linear::SharedWeightSlab>],
            seed_for: &F,
            cursor: &mut usize,
            dsts: &[DstSlot],
        ) -> Result<LinearProj>
        where
            F: Fn(DType) -> Result<&'a Tensor<1>>,
        {
            match rec {
                StProjRec::Dense {
                    w,
                    d_in,
                    d_out,
                    bias,
                } => {
                    let slot = &dsts[*cursor];
                    *cursor += 1;
                    let (slab, w_dst) = match *slot {
                        DstSlot::ZeroCopy(off) => (
                            zc_slabs
                                .get(&w.shard_idx)
                                .ok_or_else(|| anyhow!("missing zero-copy shard slab"))?,
                            off,
                        ),
                        DstSlot::NormSlab(off) => (
                            norm_slabs[w.shard_idx]
                                .as_ref()
                                .ok_or_else(|| anyhow!("missing pre-registered norm slab"))?,
                            off,
                        ),
                        DstSlot::BlockSlab(off) => (
                            shard_slabs
                                .get(&w.shard_idx)
                                .ok_or_else(|| anyhow!("missing block shard slab"))?,
                            off,
                        ),
                    };
                    let w_2d = slab.tensor_2d(
                        seed_for(w.dtype)?,
                        w.range.start,
                        w_dst,
                        w.range.len(),
                        *d_out,
                        *d_in,
                    );
                    let weight = Param::from_tensor(w_2d.transpose())
                        .save_mapper(|t| t.transpose())
                        .load_mapper(|t| t.transpose());
                    let bias_p = match bias {
                        Some((be, b_dst)) => {
                            let n_slab = norm_slabs[be.shard_idx]
                                .as_ref()
                                .ok_or_else(|| anyhow!("missing bias norm slab"))?;
                            Some(Param::from_tensor(n_slab.tensor_1d(
                                seed_for(be.dtype)?,
                                be.range.start,
                                *b_dst,
                                be.range.len(),
                                *d_out,
                            )))
                        }
                        None => None,
                    };
                    Ok(LinearProj::Dense(Linear {
                        weight,
                        bias: bias_p,
                    }))
                }
                StProjRec::LowRank { down, up } => Ok(LinearProj::LowRank {
                    down: Box::new(build_proj_in_slab(
                        down,
                        zc_slabs,
                        shard_slabs,
                        norm_slabs,
                        seed_for,
                        cursor,
                        dsts,
                    )?),
                    up: Box::new(build_proj_in_slab(
                        up,
                        zc_slabs,
                        shard_slabs,
                        norm_slabs,
                        seed_for,
                        cursor,
                        dsts,
                    )?),
                }),
            }
        }

        // Keep wired residency safely below macOS's dynamic `iogpu` wired-collector watermark (~42 GiB on 64 GiB)
        // while keeping all remaining blocks in unwired `StorageModePrivate` IOGPU superpages (0 CPU RSS).
        let residency_pct = std::env::var("MINIMAX_RESIDENCY_PCT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(64)
            .clamp(10, 90);
        let metal4_ws_budget = custom_linear::metal4_working_set_budget().map(|ws| {
            let cap = (ws / 100) * residency_pct;
            cap.min(ws.saturating_sub(11 * 1024 * 1024 * 1024))
        });
        let explicit_residency_cutoff = std::env::var("MINIMAX_RESIDENCY_BLOCKS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok());
        let mut wired_bytes: usize = norm_slabs
            .iter()
            .flatten()
            .map(|s| s.total_bytes().next_multiple_of(4096))
            .sum();
        let mut zc_slabs: HashMap<usize, custom_linear::SharedWeightSlab> = HashMap::new();
        if residency.is_some()
            && std::env::var_os("MINIMAX_WHOLE_MMAP_ZC").is_some()
            && let Some(budget) = custom_linear::metal4_working_set_budget()
        {
            for si in 0..n_shards {
                if let Some(spath) = store.shard_path(si)
                    && let Some(zc) = custom_linear::SharedWeightSlab::try_from_mmap_file(
                        spath,
                        budget,
                        residency.clone(),
                    )
                {
                    zc_slabs.insert(si, zc);
                }
            }
        }
        let group_step = if want_private { 2usize } else { 1usize };
        let mut blk_slabs =
            Vec::with_capacity(config.dit_layers.div_ceil(group_step) + zc_slabs.len());
        for zc in zc_slabs.values() {
            blk_slabs.push(zc.clone());
        }
        let zc_prefix_slabs = blk_slabs.len();
        dit.blocks.reserve(config.dit_layers);

        let block_slab_bytes = |rec_tuple: &(
            StProjRec,
            StRmsRec,
            StQkvRec,
            StRmsRec,
            StRmsRec,
            StProjRec,
            StRmsRec,
            StProjRec,
            StProjRec,
        )|
         -> usize {
            let (adaln, _, qkv, _, _, out_proj, _, fc1, fc2) = rec_tuple;
            let ba = proj_private_bytes(adaln, private_for_dtype, want_private);
            let bq = match qkv {
                StQkvRec::Fused(p) => proj_private_bytes(p, private_for_dtype, want_private),
                StQkvRec::Split { q, k, v } => {
                    proj_private_bytes(q, private_for_dtype, want_private)
                        + proj_private_bytes(k, private_for_dtype, want_private)
                        + proj_private_bytes(v, private_for_dtype, want_private)
                }
            };
            let bo = proj_private_bytes(out_proj, private_for_dtype, want_private);
            let bf1 = proj_private_bytes(fc1, private_for_dtype, want_private);
            let bf2 = proj_private_bytes(fc2, private_for_dtype, want_private);
            (ba + bq + bo + bf1 + bf2).next_multiple_of(4096)
        };

        for grp_start in (0..config.dit_layers).step_by(group_step) {
            let grp_end = (grp_start + group_step).min(config.dit_layers);
            let grp_bytes: usize = (grp_start..grp_end)
                .map(|bi| block_slab_bytes(&all_recs[bi]))
                .sum();
            let within_budget = match explicit_residency_cutoff {
                Some(cut) => grp_end <= cut,
                None => match metal4_ws_budget {
                    Some(budget) => wired_bytes.saturating_add(grp_bytes) <= budget,
                    None => grp_end <= 28,
                },
            };
            let grp_rg = if within_budget {
                residency.clone()
            } else {
                None
            };

            let mut shard_sbs: HashMap<usize, custom_linear::SlabBuilder> = HashMap::new();
            let mut per_blk_dsts: Vec<Vec<DstSlot>> = Vec::with_capacity(grp_end - grp_start);

            for rec_tuple in &all_recs[grp_start..grp_end] {
                let (adaln, _, qkv, _, _, out_proj, _, fc1, fc2) = rec_tuple;
                let mut dsts = Vec::with_capacity(12);
                push_proj_w(adaln, &pre_norm_dsts, &zc_slabs, &mut shard_sbs, store, &grp_rg, want_private, &mut dsts);
                match qkv {
                    StQkvRec::Fused(p) => {
                        push_proj_w(p, &pre_norm_dsts, &zc_slabs, &mut shard_sbs, store, &grp_rg, want_private, &mut dsts)
                    }
                    StQkvRec::Split { q, k, v } => {
                        push_proj_w(q, &pre_norm_dsts, &zc_slabs, &mut shard_sbs, store, &grp_rg, want_private, &mut dsts);
                        push_proj_w(k, &pre_norm_dsts, &zc_slabs, &mut shard_sbs, store, &grp_rg, want_private, &mut dsts);
                        push_proj_w(v, &pre_norm_dsts, &zc_slabs, &mut shard_sbs, store, &grp_rg, want_private, &mut dsts);
                    }
                }
                push_proj_w(out_proj, &pre_norm_dsts, &zc_slabs, &mut shard_sbs, store, &grp_rg, want_private, &mut dsts);
                push_proj_w(fc1, &pre_norm_dsts, &zc_slabs, &mut shard_sbs, store, &grp_rg, want_private, &mut dsts);
                push_proj_w(fc2, &pre_norm_dsts, &zc_slabs, &mut shard_sbs, store, &grp_rg, want_private, &mut dsts);
                per_blk_dsts.push(dsts);
            }

            let mut shard_keys: Vec<usize> = shard_sbs.keys().copied().collect();
            shard_keys.sort_unstable();
            let mut shard_slabs = HashMap::with_capacity(shard_keys.len());
            for sk in shard_keys {
                let sb = shard_sbs.remove(&sk).unwrap();
                let unrounded = sb.total_bytes();
                if grp_rg.is_some() {
                    wired_bytes = wired_bytes.saturating_add(unrounded.next_multiple_of(4096));
                }
                let slab = if let Some(s) = prebuilt_blk_slabs
                    .as_mut()
                    .and_then(|m| m.remove(&(grp_start, sk, unrounded)))
                {
                    s
                } else {
                    sb.finish()
                };
                blk_slabs.push(slab.clone());
                shard_slabs.insert(sk, slab);
            }

            for (local_i, rec_tuple) in all_recs[grp_start..grp_end].iter().enumerate() {
                let (adaln, norm1, qkv, q_norm, k_norm, out_proj, norm2, fc1, fc2) = rec_tuple;
                let dsts = &per_blk_dsts[local_i];

                let mut cur = 0usize;
                let adaln_p = build_proj_in_slab(adaln, &zc_slabs, &shard_slabs, &norm_slabs, &seed_for, &mut cur, dsts)?;
                let qkv_p = match qkv {
                    StQkvRec::Fused(p) => QkvProj::Fused(build_proj_in_slab(
                        p,
                        &zc_slabs,
                        &shard_slabs,
                        &norm_slabs,
                        &seed_for,
                        &mut cur,
                        dsts,
                    )?),
                    StQkvRec::Split { q, k, v } => QkvProj::Split {
                        q: build_proj_in_slab(q, &zc_slabs, &shard_slabs, &norm_slabs, &seed_for, &mut cur, dsts)?,
                        k: build_proj_in_slab(k, &zc_slabs, &shard_slabs, &norm_slabs, &seed_for, &mut cur, dsts)?,
                        v: build_proj_in_slab(v, &zc_slabs, &shard_slabs, &norm_slabs, &seed_for, &mut cur, dsts)?,
                    },
                };
                let out_p = build_proj_in_slab(out_proj, &zc_slabs, &shard_slabs, &norm_slabs, &seed_for, &mut cur, dsts)?;
                let fc1_p = build_proj_in_slab(fc1, &zc_slabs, &shard_slabs, &norm_slabs, &seed_for, &mut cur, dsts)?;
                let fc2_p = build_proj_in_slab(fc2, &zc_slabs, &shard_slabs, &norm_slabs, &seed_for, &mut cur, dsts)?;

                dit.blocks.push(DitBlock {
                    adaln_proj: AdaLn { linear: adaln_p },
                    norm1: build_rms(norm1)?,
                    attn: Attention {
                        qkv_proj: qkv_p,
                        q_norm: build_rms(q_norm)?,
                        k_norm: build_rms(k_norm)?,
                        out_proj: out_p,
                    },
                    norm2: build_rms(norm2)?,
                    mlp: SwiGluMlp {
                        fc1: fc1_p,
                        fc2: fc2_p,
                    },
                });
            }

            if grp_end % 16 == 0 || grp_end == config.dit_layers {
                crate::sync_only(dev)?;
            }
        }
        for ns in norm_slabs.iter().flatten() {
            ns.realize(&seed_f32);
        }
        if let Some(first) = dit.blocks.first() {
            let _ = first.norm1.gamma.val().slice(0..1).into_data();
        }

        let all_keys = store.keys().unwrap_or_default();
        let applied_set: std::collections::HashSet<&str> =
            applied_names.iter().map(String::as_str).collect();
        let unused: Vec<String> = all_keys
            .into_iter()
            .filter(|k| !applied_set.contains(k.as_str()))
            .collect();
        let report = ApplyResult {
            applied: applied_names,
            skipped: Vec::new(),
            missing: Vec::new(),
            unused,
            errors: Vec::new(),
        };
        let sync_blocks = std::env::var("MINIMAX_SYNC_HEAD_BLOCKS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(36)
            .min(config.dit_layers);
        let head_slab_split = if want_private {
            (zc_prefix_slabs + sync_blocks.div_ceil(group_step)).min(blk_slabs.len())
        } else {
            blk_slabs.len()
        };
        Ok((dit, report, blk_slabs, head_slab_split))
    }

    fn load_resident_from_gguf(
        store: &GgufStore,
        config: &DitConfig,
        dtype: DType,
        dev: &Device,
        residency: Option<custom_linear::WeightResidencyGroup>,
        preloaded_shell: Option<(Self, Vec<String>)>,
    ) -> Result<(Self, ApplyResult, Vec<custom_linear::SharedWeightSlab>)> {
        let (mut dit, mut applied_names) = match preloaded_shell {
            Some(pair) => pair,
            None => {
                let mut names = Vec::new();
                let shell = gguf_shell(store, config, dtype, true, dev, &mut names)?;
                (shell, names)
            }
        };

        let seed_bf16 = Tensor::<1>::zeros([1], dev).cast(DType::BF16);
        let seed_f16 = Tensor::<1>::zeros([1], dev).cast(DType::F16);
        let seed_f32 = Tensor::<1>::zeros([1], dev);
        let seed_for = |dt: DType| -> Result<&Tensor<1>> {
            match dt {
                DType::BF16 => Ok(&seed_bf16),
                DType::F16 => Ok(&seed_f16),
                DType::F32 => Ok(&seed_f32),
                other => bail!("unsupported GGUF dense dtype {other:?}"),
            }
        };

        let mmap_arc = store.shared_mmap_bytes();
        let nocache_fd = store.nocache_file();
        let data_base = store.data_base();
        let residency_cutoff = std::env::var("MINIMAX_RESIDENCY_BLOCKS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(50);

        fn push_gguf_proj(
            store: &GgufStore,
            prefix: &str,
            base: usize,
            sb: &mut custom_linear::SlabBuilder,
            dsts: &mut Vec<usize>,
        ) -> Result<()> {
            let down_k = format!("{prefix}.down.weight");
            if store.has_entry(&down_k) {
                push_gguf_proj(store, &format!("{prefix}.down"), base, sb, dsts)?;
                push_gguf_proj(store, &format!("{prefix}.up"), base, sb, dsts)?;
                return Ok(());
            }
            let wk = format!("{prefix}.weight");
            let e = store
                .entry(&wk)
                .with_context(|| format!("missing GGUF weight '{wk}'"))?;
            dsts.push(sb.push(base + e.offset, e.bytes));
            Ok(())
        }

        #[allow(clippy::too_many_arguments)]
        fn build_gguf_proj_resident<'a, F>(
            store: &GgufStore,
            prefix: &str,
            d_in: usize,
            d_out: usize,
            has_bias: bool,
            dtype: DType,
            base: usize,
            slab: &custom_linear::SharedWeightSlab,
            seed_for: &F,
            dev: &Device,
            cursor: &mut usize,
            dsts: &[usize],
            acc: &mut Vec<String>,
        ) -> Result<LinearProj>
        where
            F: Fn(DType) -> Result<&'a Tensor<1>>,
        {
            let down_k = format!("{prefix}.down.weight");
            if let Some(de) = store.entry(&down_k) {
                ensure!(!has_bias, "unexpected bias on low-rank GGUF '{prefix}'");
                let rank = de.shape[0];
                let down = build_gguf_proj_resident(
                    store,
                    &format!("{prefix}.down"),
                    d_in,
                    rank,
                    false,
                    dtype,
                    base,
                    slab,
                    seed_for,
                    dev,
                    cursor,
                    dsts,
                    acc,
                )?;
                let up = build_gguf_proj_resident(
                    store,
                    &format!("{prefix}.up"),
                    rank,
                    d_out,
                    false,
                    dtype,
                    base,
                    slab,
                    seed_for,
                    dev,
                    cursor,
                    dsts,
                    acc,
                )?;
                return Ok(LinearProj::LowRank {
                    down: Box::new(down),
                    up: Box::new(up),
                });
            }

            let wk = format!("{prefix}.weight");
            let e = store
                .entry(&wk)
                .with_context(|| format!("missing GGUF weight '{wk}'"))?;
            ensure!(
                e.shape.as_slice() == [d_out, d_in],
                "shape mismatch on '{wk}': got {:?}, expected [{d_out}, {d_in}]",
                e.shape
            );
            let w_dst = dsts[*cursor];
            *cursor += 1;
            acc.push(wk.clone());

            if let Some(dt) = gguf_dtype(e.ty) {
                let w_2d = slab.tensor_2d(seed_for(dt)?, base + e.offset, w_dst, e.bytes, d_out, d_in);
                let weight = Param::from_tensor(w_2d.transpose())
                    .save_mapper(|t| t.transpose())
                    .load_mapper(|t| t.transpose());
                let bias = if has_bias {
                    let bk = format!("{prefix}.bias");
                    let b = store.tensor_1d(&bk, dt, dev)?;
                    acc.push(bk);
                    Some(Param::from_tensor(b))
                } else {
                    None
                };
                Ok(LinearProj::Dense(Linear { weight, bias }))
            } else {
                let weight = store
                    .quant_weight(&wk)?
                    .with_resident_slab(slab.clone(), w_dst);
                let bias = if has_bias {
                    let bk = format!("{prefix}.bias");
                    let b = store.tensor_1d(&bk, dtype, dev)?;
                    acc.push(bk);
                    Some(b)
                } else {
                    None
                };
                Ok(LinearProj::Quant { weight, bias })
            }
        }

        let mut blk_slabs = Vec::with_capacity(config.dit_layers);
        dit.blocks.reserve(config.dit_layers);
        for idx in 0..config.dit_layers {
            let p = format!("blocks.{idx}");
            let blk_rg = if idx < residency_cutoff {
                residency.clone()
            } else {
                None
            };
            let mut blk_sb =
                custom_linear::SlabBuilder::new(nocache_fd.clone(), mmap_arc.clone())
                    .with_residency(blk_rg);
            let mut dsts = Vec::with_capacity(12);
            push_gguf_proj(store, &format!("{p}.adaln_proj.linear"), data_base, &mut blk_sb, &mut dsts)?;
            let fused_qkv = store.has_entry(&format!("{p}.attn.qkv_proj.weight"))
                || store.has_entry(&format!("{p}.attn.qkv_proj.down.weight"));
            if fused_qkv {
                push_gguf_proj(store, &format!("{p}.attn.qkv_proj"), data_base, &mut blk_sb, &mut dsts)?;
            } else {
                push_gguf_proj(store, &format!("{p}.attn.q_proj"), data_base, &mut blk_sb, &mut dsts)?;
                push_gguf_proj(store, &format!("{p}.attn.k_proj"), data_base, &mut blk_sb, &mut dsts)?;
                push_gguf_proj(store, &format!("{p}.attn.v_proj"), data_base, &mut blk_sb, &mut dsts)?;
            }
            push_gguf_proj(store, &format!("{p}.attn.out_proj"), data_base, &mut blk_sb, &mut dsts)?;
            push_gguf_proj(store, &format!("{p}.mlp.fc1"), data_base, &mut blk_sb, &mut dsts)?;
            push_gguf_proj(store, &format!("{p}.mlp.fc2"), data_base, &mut blk_sb, &mut dsts)?;

            let blk_slab = blk_sb.finish();
            let mut cur = 0usize;
            let adaln_p = build_gguf_proj_resident(
                store,
                &format!("{p}.adaln_proj.linear"),
                config.adaln_rank,
                18 * config.hidden_size,
                true,
                dtype,
                data_base,
                &blk_slab,
                &seed_for,
                dev,
                &mut cur,
                &dsts,
                &mut applied_names,
            )?;
            let qkv_p = if fused_qkv {
                QkvProj::Fused(build_gguf_proj_resident(
                    store,
                    &format!("{p}.attn.qkv_proj"),
                    config.hidden_size,
                    3 * config.attn_dim,
                    false,
                    dtype,
                    data_base,
                    &blk_slab,
                    &seed_for,
                    dev,
                    &mut cur,
                    &dsts,
                    &mut applied_names,
                )?)
            } else {
                QkvProj::Split {
                    q: build_gguf_proj_resident(
                        store,
                        &format!("{p}.attn.q_proj"),
                        config.hidden_size,
                        config.attn_dim,
                        false,
                        dtype,
                        data_base,
                        &blk_slab,
                        &seed_for,
                        dev,
                        &mut cur,
                        &dsts,
                        &mut applied_names,
                    )?,
                    k: build_gguf_proj_resident(
                        store,
                        &format!("{p}.attn.k_proj"),
                        config.hidden_size,
                        config.attn_dim,
                        false,
                        dtype,
                        data_base,
                        &blk_slab,
                        &seed_for,
                        dev,
                        &mut cur,
                        &dsts,
                        &mut applied_names,
                    )?,
                    v: build_gguf_proj_resident(
                        store,
                        &format!("{p}.attn.v_proj"),
                        config.hidden_size,
                        config.attn_dim,
                        false,
                        dtype,
                        data_base,
                        &blk_slab,
                        &seed_for,
                        dev,
                        &mut cur,
                        &dsts,
                        &mut applied_names,
                    )?,
                }
            };
            let out_p = build_gguf_proj_resident(
                store,
                &format!("{p}.attn.out_proj"),
                config.attn_dim,
                config.hidden_size,
                false,
                dtype,
                data_base,
                &blk_slab,
                &seed_for,
                dev,
                &mut cur,
                &dsts,
                &mut applied_names,
            )?;
            let fc1_p = build_gguf_proj_resident(
                store,
                &format!("{p}.mlp.fc1"),
                config.hidden_size,
                2 * config.ffn_dim,
                false,
                dtype,
                data_base,
                &blk_slab,
                &seed_for,
                dev,
                &mut cur,
                &dsts,
                &mut applied_names,
            )?;
            let fc2_p = build_gguf_proj_resident(
                store,
                &format!("{p}.mlp.fc2"),
                config.ffn_dim,
                config.hidden_size,
                false,
                dtype,
                data_base,
                &blk_slab,
                &seed_for,
                dev,
                &mut cur,
                &dsts,
                &mut applied_names,
            )?;

            blk_slab.realize(&seed_f32);
            dit.blocks.push(DitBlock {
                adaln_proj: AdaLn { linear: adaln_p },
                norm1: gguf_rms(store, &format!("{p}.norm1"), config.hidden_size, config.norm_eps, dev, &mut applied_names)?,
                attn: Attention {
                    qkv_proj: qkv_p,
                    q_norm: gguf_rms(store, &format!("{p}.attn.q_norm"), config.head_dim, config.norm_eps, dev, &mut applied_names)?,
                    k_norm: gguf_rms(store, &format!("{p}.attn.k_norm"), config.head_dim, config.norm_eps, dev, &mut applied_names)?,
                    out_proj: out_p,
                },
                norm2: gguf_rms(store, &format!("{p}.norm2"), config.hidden_size, config.norm_eps, dev, &mut applied_names)?,
                mlp: SwiGluMlp {
                    fc1: fc1_p,
                    fc2: fc2_p,
                },
            });
            blk_slabs.push(blk_slab);
            if (idx + 1) % 16 == 0 || idx + 1 == config.dit_layers {
                crate::sync_only(dev)?;
            }
        }
        drop((nocache_fd, mmap_arc));

        let report = ApplyResult {
            applied: applied_names,
            skipped: Vec::new(),
            missing: Vec::new(),
            unused: Vec::new(),
            errors: Vec::new(),
        };
        Ok((dit, report, blk_slabs))
    }

    /// Loads the complete [`Dit`] module with all `dit_layers` blocks resident in `F_NOCACHE`
    /// `SharedWeightSlab`s on `dev` from a `.safetensors` file, `.gguf` file, or checkpoint
    /// directory.
    ///
    /// # Errors
    ///
    /// Returns an error if `path` cannot be opened, if [`DitConfig`] resolution fails, or if any
    /// checkpoint tensor is missing or mismatched.
    pub fn load(path: &Path, dev: &Device) -> Result<(Self, ApplyResult)> {
        if is_gguf_path(path) {
            let mut store = GgufStore::open(path, DType::BF16)?;
            let config = DitConfig::resolve_gguf(path, &mut store)?;
            let (dit, applied, _) =
                Self::load_resident_from_gguf(&store, &config, DType::BF16, dev, None, None)?;
            Ok((dit, applied))
        } else {
            let mut store = pytorch_store(path)?;
            let config = DitConfig::resolve(path, &mut store)?;
            let (dit, applied, _, _) =
                Self::load_resident_from_safetensors(&mut store, &config, dev, None, None, None, None)?;
            Ok((dit, applied))
        }
    }

    /// Loads a single [`DitBlock`] (`blocks.{block_idx}`) along with its resolved [`DitConfig`] for
    /// isolated operator micro-benchmarks.
    ///
    /// # Errors
    ///
    /// Returns an error if `path` cannot be opened or if `blocks.{block_idx}.*` tensors are missing.
    pub fn load_single_block(
        path: &Path,
        block_idx: usize,
        dtype: DType,
        dev: &Device,
    ) -> Result<(DitConfig, DitBlock)> {
        let mut applied = Vec::new();
        if is_gguf_path(path) {
            let mut store = GgufStore::open(path, dtype)?;
            let cfg = DitConfig::resolve_gguf(path, &mut store)?;
            let mut blk_sb =
                custom_linear::SlabBuilder::new(store.nocache_file(), store.shared_mmap_bytes());
            let base = store.data_base();
            let pfx = format!("blocks.{block_idx}.");
            let mut dst_by_name = HashMap::new();
            for suffix in [
                "adaln_proj.linear.weight",
                "attn.qkv_proj.weight",
                "attn.q_proj.weight",
                "attn.q_proj.down.weight",
                "attn.q_proj.up.weight",
                "attn.k_proj.weight",
                "attn.k_proj.down.weight",
                "attn.k_proj.up.weight",
                "attn.v_proj.weight",
                "attn.v_proj.down.weight",
                "attn.v_proj.up.weight",
                "attn.out_proj.weight",
                "attn.out_proj.down.weight",
                "attn.out_proj.up.weight",
                "mlp.fc1.weight",
                "mlp.fc1.down.weight",
                "mlp.fc1.up.weight",
                "mlp.fc2.weight",
                "mlp.fc2.down.weight",
                "mlp.fc2.up.weight",
            ] {
                let full = format!("{pfx}{suffix}");
                if let Some(e) = store.entry(&full)
                    && gguf_dtype(e.ty).is_none()
                {
                    dst_by_name.insert(full, blk_sb.push(base + e.offset, e.bytes));
                }
            }
            let mut blk = gguf_dit_block_streaming(&store, block_idx, &cfg, dtype, dev, &mut applied)?;
            if !blk_sb.is_empty() {
                let slab = blk_sb.finish();
                let seed_f32 = Tensor::<1>::zeros([1], dev);
                slab.realize(&seed_f32);
                fn attach_slab(
                    proj: &mut LinearProj,
                    prefix: &str,
                    slab: &custom_linear::SharedWeightSlab,
                    map: &HashMap<String, usize>,
                ) {
                    match proj {
                        LinearProj::Quant { weight, .. } => {
                            if let Some(&dst) = map.get(&format!("{prefix}.weight")) {
                                weight.resident_slab = Some((slab.clone(), dst));
                            }
                        }
                        LinearProj::LowRank { down, up } => {
                            attach_slab(down, &format!("{prefix}.down"), slab, map);
                            attach_slab(up, &format!("{prefix}.up"), slab, map);
                        }
                        LinearProj::Dense(_) => {}
                    }
                }
                attach_slab(&mut blk.adaln_proj.linear, &format!("{pfx}adaln_proj.linear"), &slab, &dst_by_name);
                match &mut blk.attn.qkv_proj {
                    QkvProj::Fused(pr) => attach_slab(pr, &format!("{pfx}attn.qkv_proj"), &slab, &dst_by_name),
                    QkvProj::Split { q, k, v } => {
                        attach_slab(q, &format!("{pfx}attn.q_proj"), &slab, &dst_by_name);
                        attach_slab(k, &format!("{pfx}attn.k_proj"), &slab, &dst_by_name);
                        attach_slab(v, &format!("{pfx}attn.v_proj"), &slab, &dst_by_name);
                    }
                }
                attach_slab(&mut blk.attn.out_proj, &format!("{pfx}attn.out_proj"), &slab, &dst_by_name);
                attach_slab(&mut blk.mlp.fc1, &format!("{pfx}mlp.fc1"), &slab, &dst_by_name);
                attach_slab(&mut blk.mlp.fc2, &format!("{pfx}mlp.fc2"), &slab, &dst_by_name);
            }
            Ok((cfg, blk))
        } else {
            let mut store = pytorch_store(path)?;
            let cfg = DitConfig::resolve(path, &mut store)?;
            let blk = st_dit_block_direct(&mut store, block_idx, &cfg, dev, &mut applied)?;
            Ok((cfg, blk))
        }
    }

    /// Projects Qwen3-VL hidden states `x: [N_txt, text_dim]` through `condition_proj` and
    /// [`TokenRefiner`] to `[N_txt, hidden_size]`.
    pub fn refine_text(&self, x: Tensor<2>) -> Tensor<2> {
        let h = self.condition_proj.forward(x);
        self.token_refiner.forward(h)
    }
}

type CachedRope = (Vec<[f64; 3]>, DType, (Tensor<2>, Tensor<2>));

enum StreamStore {
    Safetensors(MmapSafetensorsStore),
    Gguf(GgufStore),
}

/// High-level [`Dit`] execution engine supporting both `F_NOCACHE` slab-resident execution (with
/// initial slab requests and per-block ring prefetching) and memory-bounded per-block
/// streaming across SafeTensors and GGUF checkpoints.
///
/// # Examples
///
/// ```no_run
/// use minimax_h3::dit::DitRunner;
/// use minimax_h3::{DType, Tensor};
/// use std::path::Path;
///
/// let dev = minimax_h3::device();
/// let mut runner = DitRunner::load(Path::new("h3_av.gguf"), DType::BF16, false, &dev)?;
/// let raw_prompt = Tensor::<2>::zeros([16, runner.config.text_dim], &dev);
/// let refined = runner.refine(raw_prompt);
/// runner.release_refiner();
/// assert_eq!(refined.dims(), [16, runner.config.hidden_size]);
/// # Ok::<(), anyhow::Error>(())
/// ```
pub struct DitRunner {
    /// Loaded [`Dit`] module (holding all blocks when resident, or only shell layers when streaming).
    pub dit: Dit,
    /// Resolved architectural and schedule configuration.
    pub config: DitConfig,
    /// Working activation [`DType`] (`BF16`, `F16`, or `F32`) for refiner and DiT blocks.
    pub dtype: DType,
    stream_store: Option<StreamStore>,
    _residency: Option<custom_linear::WeightResidencyGroup>,
    _blk_slabs: Vec<custom_linear::SharedWeightSlab>,
    bg_dma: Option<std::thread::JoinHandle<()>>,
    prefetcher: Option<custom_linear::SlabPrefetcher>,
    device: Device,
    rope_cache: Option<CachedRope>,
}

impl Drop for DitRunner {
    fn drop(&mut self) {
        if let Some(h) = self.bg_dma.take() {
            let _ = h.join();
        }
        self.prefetcher.take();
        if let Some(rg) = self._residency.take() {
            rg.release_locks();
            drop(rg);
        }
    }
}

/// Background handle pre-uploading head `StorageModePrivate` DiT block slabs during prompt
/// conditioning using dedicated lock-free `pread` workers.
pub struct DitHeadPrestage {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    join: Option<
        std::thread::JoinHandle<
            Result<(
                custom_linear::WeightResidencyGroup,
                HashMap<(usize, usize, usize), custom_linear::SharedWeightSlab>,
            )>,
        >,
    >,
}

impl DitHeadPrestage {
    fn request_stop(&self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

impl Drop for DitHeadPrestage {
    fn drop(&mut self) {
        self.request_stop();
        if let Some(h) = self.join.take() {
            let _ = h.join();
        }
    }
}

impl DitRunner {
    /// Device on which this runner's tensors and weights live.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Spawns a single-owner background preloader for the first `MINIMAX_PRESTAGE_BLOCKS` (default `34`)
    /// DiT blocks into `StorageModePrivate` GPU memory while `Qwen3-VL` conditioning runs.
    pub fn spawn_head_prestage(
        path: &Path,
        dtype: DType,
        stream_weights: bool,
        dev: &Device,
    ) -> Option<DitHeadPrestage> {
        if stream_weights
            || is_gguf_path(path)
            || !matches!(dtype, DType::BF16 | DType::F16)
            || std::env::var_os("MINIMAX_ENABLE_PRESTAGE").is_none()
            || std::env::var_os("MINIMAX_NO_PRESTAGE").is_some()
            || std::env::var_os("MINIMAX_NO_FAST_DIT_BLOCKS").is_some()
            || std::env::var_os("MINIMAX_SHARED_SLABS").is_some()
            || std::env::var_os("MINIMAX_DISABLE_METAL4").is_some()
            || std::env::var_os("MINIMAX_WHOLE_MMAP_ZC").is_some()
        {
            return None;
        }
        let prestage_blocks = std::env::var("MINIMAX_PRESTAGE_BLOCKS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(38);
        if prestage_blocks == 0 {
            return None;
        }
        let seed = custom_linear::MetalDeviceSeed::for_device(dev)?;
        let io_threads = std::env::var("MINIMAX_PRESTAGE_IO_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(3)
            .clamp(1, 4);
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_bg = stop.clone();
        let path_buf = path.to_path_buf();
        let handle = std::thread::spawn(move || -> Result<_> {
            let mut store = pytorch_store(&path_buf)?;
            let config = DitConfig::resolve(&path_buf, &mut store)?;
            if config.head_dim != 128 {
                return Ok((custom_linear::WeightResidencyGroup::new(), HashMap::new()));
            }
            let rg = custom_linear::WeightResidencyGroup::new();
            let (ordered, map) = Dit::plan_head_private_slabs_from_safetensors(
                &store,
                &config,
                Some(rg.clone()),
                Some(dtype),
                prestage_blocks,
            )?;
            drop(store);
            custom_linear::SharedWeightSlab::realize_private_batch_direct_with_seed(
                &ordered,
                &seed,
                io_threads,
                &stop_bg,
            );
            Ok((rg, map))
        });
        Some(DitHeadPrestage {
            stop,
            join: Some(handle),
        })
    }
    const PREFETCH_AHEAD: usize = 16;

    fn prefetch_resident_slabs(
        slabs: &[custom_linear::SharedWeightSlab],
    ) -> custom_linear::SlabPrefetcher {
        let prefetcher = custom_linear::SlabPrefetcher::new(slabs.to_vec());
        for idx in 28..38.min(slabs.len()) {
            prefetcher.request(idx);
        }
        prefetcher
    }

    /// Loads a [`DitRunner`] from a `.gguf` file, `.safetensors` file, or sharded/Diffusers
    /// directory at `path`.
    ///
    /// When `stream_weights == false`, packs all block weights into `F_NOCACHE`
    /// `SharedWeightSlab`s (`MTLResourceStorageModePrivate` + `MTLResidencySet` on Metal 4 within
    /// working-set budget), flushes temporary load buffers via [`sync_and_cleanup`], and starts
    /// prefetching resident block slabs. When `stream_weights == true`, loads
    /// only the non-block shell and streams each [`DitBlock`] on demand per denoising step.
    ///
    /// # Errors
    ///
    /// Returns an error if `path` cannot be opened, if [`DitConfig`] resolution fails, or if weight
    /// loading or device synchronization fails.
    pub fn load(path: &Path, dtype: DType, stream_weights: bool, dev: &Device) -> Result<Self> {
        if is_gguf_path(path) {
            let mut store = GgufStore::open(path, dtype)?;
            let config = DitConfig::resolve_gguf(path, &mut store)?;
            if stream_weights {
                let mut applied = Vec::new();
                let dit = gguf_shell(&store, &config, dtype, false, dev, &mut applied)?;
                Ok(Self {
                    dit,
                    config,
                    dtype,
                    stream_store: Some(StreamStore::Gguf(store)),
                    _residency: None,
                    _blk_slabs: Vec::new(),
                    bg_dma: None,
                    prefetcher: None,
                    device: dev.clone(),
                    rope_cache: None,
                })
            } else {
                let rg = custom_linear::WeightResidencyGroup::new();
                let (dit, _, blk_slabs) = Dit::load_resident_from_gguf(
                    &store,
                    &config,
                    dtype,
                    dev,
                    Some(rg.clone()),
                    None,
                )?;
                drop(store);
                if let Some(seed) = custom_linear::MetalDeviceSeed::for_device(dev) {
                    for s in &blk_slabs {
                        s.realize_private_with_seed(&seed);
                    }
                    custom_linear::SharedWeightSlab::clear_staging_pool();
                }
                sync_and_cleanup(dev)?;
                rg.activate();
                let prefetcher = Self::prefetch_resident_slabs(&blk_slabs);
                Ok(Self {
                    dit,
                    config,
                    dtype,
                    stream_store: None,
                    _residency: Some(rg),
                    _blk_slabs: blk_slabs,
                    bg_dma: None,
                    prefetcher: Some(prefetcher),
                    device: dev.clone(),
                    rope_cache: None,
                })
            }
        } else {
            let mut store = pytorch_store(path)?;
            let config = DitConfig::resolve(path, &mut store)?;
            if stream_weights {
                let mut applied = Vec::new();
                let dit = st_shell(&mut store, &config, dev, &mut applied)?;
                Ok(Self {
                    dit,
                    config,
                    dtype,
                    stream_store: Some(StreamStore::Safetensors(store)),
                    _residency: None,
                    _blk_slabs: Vec::new(),
                    bg_dma: None,
                    prefetcher: None,
                    device: dev.clone(),
                    rope_cache: None,
                })
            } else {
                let rg = custom_linear::WeightResidencyGroup::new();
                let (dit, _, blk_slabs, _) = Dit::load_resident_from_safetensors(
                    &mut store,
                    &config,
                    dev,
                    Some(rg.clone()),
                    Some(dtype),
                    None,
                    None,
                )?;
                drop(store);
                if let Some(seed) = custom_linear::MetalDeviceSeed::for_device(dev) {
                    for s in &blk_slabs {
                        s.realize_private_with_seed(&seed);
                    }
                    custom_linear::SharedWeightSlab::clear_staging_pool();
                }
                sync_and_cleanup(dev)?;
                rg.activate();
                let prefetcher = Self::prefetch_resident_slabs(&blk_slabs);
                Ok(Self {
                    dit,
                    config,
                    dtype,
                    stream_store: None,
                    _residency: Some(rg),
                    _blk_slabs: blk_slabs,
                    bg_dma: None,
                    prefetcher: Some(prefetcher),
                    device: dev.clone(),
                    rope_cache: None,
                })
            }
        }
    }

    /// Loads a [`DitRunner`] while evaluating and immediately releasing [`TokenRefiner`] (`~1.4 GiB`)
    /// **before** staging the `dit_layers` resident block slabs, minimizing peak unified-memory
    /// overlap and returning `(runner, refined_prompt, weight_load_seconds, refiner_seconds)`.
    ///
    /// # Errors
    ///
    /// Returns an error if `path` cannot be opened, if [`DitConfig`] resolution fails, or if weight
    /// loading, prompt refinement, or device synchronization fails.
    pub fn load_with_prompt(
        path: &Path,
        dtype: DType,
        stream_weights: bool,
        prompt: Tensor<2>,
        dev: &Device,
    ) -> Result<(Self, Tensor<2>, f64, f64)> {
        Self::load_with_prompt_and_prestage(path, dtype, stream_weights, prompt, dev, None)
    }

    /// Variant of [`Self::load_with_prompt`] consuming an optional [`DitHeadPrestage`] started
    /// before multimodal prompt conditioning.
    pub fn load_with_prompt_and_prestage(
        path: &Path,
        dtype: DType,
        stream_weights: bool,
        prompt: Tensor<2>,
        dev: &Device,
        prestage: Option<DitHeadPrestage>,
    ) -> Result<(Self, Tensor<2>, f64, f64)> {
        let (runner, text, load, refine, ()) =
            Self::load_for_sampling(path, dtype, stream_weights, prompt, dev, prestage, |_| {
                Ok(())
            })?;
        Ok((runner, text, load, refine))
    }

    // The checkpoint supplies the schedule. Publish it before running the refiner so
    // an embedding host can report progress and cancel without loading a second copy.
    pub(crate) fn load_for_sampling<S>(
        path: &Path,
        dtype: DType,
        stream_weights: bool,
        prompt: Tensor<2>,
        dev: &Device,
        mut prestage: Option<DitHeadPrestage>,
        before_refine: impl FnOnce(&DitConfig) -> Result<S>,
    ) -> Result<(Self, Tensor<2>, f64, f64, S)> {
        if stream_weights {
            let t_load = std::time::Instant::now();
            let mut runner = Self::load(path, dtype, true, dev)?;
            sync_and_cleanup(dev)?;
            let load_secs = t_load.elapsed().as_secs_f64();
            let schedule = before_refine(&runner.config)?;
            let t_ref = std::time::Instant::now();
            let refined = runner.refine(prompt);
            runner.release_refiner();
            sync_and_cleanup(dev)?;
            let ref_secs = t_ref.elapsed().as_secs_f64();
            return Ok((runner, refined, load_secs, ref_secs, schedule));
        }

        if is_gguf_path(path) {
            let t_shell = std::time::Instant::now();
            let mut store = GgufStore::open(path, dtype)?;
            let config = DitConfig::resolve_gguf(path, &mut store)?;
            let mut applied = Vec::new();
            let mut shell = gguf_shell(&store, &config, dtype, true, dev, &mut applied)?;
            sync_and_cleanup(dev)?;
            let shell_secs = t_shell.elapsed().as_secs_f64();

            let schedule = before_refine(&config)?;
            let t_ref = std::time::Instant::now();
            let refined = shell.refine_text(prompt.cast(dtype));
            let _ = refined.clone().slice([0..1, 0..1]).into_data();
            shell.token_refiner.blocks.clear();
            sync_and_cleanup(dev)?;
            let ref_secs = t_ref.elapsed().as_secs_f64();

            let t_blocks = std::time::Instant::now();
            let rg = custom_linear::WeightResidencyGroup::new();
            let (dit, _, blk_slabs) = Dit::load_resident_from_gguf(
                &store,
                &config,
                dtype,
                dev,
                Some(rg.clone()),
                Some((shell, applied)),
            )?;
            drop(store);
            sync_and_cleanup(dev)?;
            rg.activate();
            let prefetcher = Self::prefetch_resident_slabs(&blk_slabs);
            let load_secs = shell_secs + t_blocks.elapsed().as_secs_f64();

            let runner = Self {
                dit,
                config,
                dtype,
                stream_store: None,
                _residency: Some(rg),
                _blk_slabs: blk_slabs,
                bg_dma: None,
                prefetcher: Some(prefetcher),
                device: dev.clone(),
                rope_cache: None,
            };
            Ok((runner, refined, load_secs, ref_secs, schedule))
        } else {
            let t_shell = std::time::Instant::now();
            let mut store = pytorch_store(path)?;
            let config = DitConfig::resolve(path, &mut store)?;
            let mut applied = Vec::new();
            let mut shell = st_shell(&mut store, &config, dev, &mut applied)?;
            sync_and_cleanup(dev)?;
            let shell_secs = t_shell.elapsed().as_secs_f64();

            let schedule = before_refine(&config)?;
            let t_ref = std::time::Instant::now();
            let refined = shell.refine_text(prompt.cast(dtype));
            let _ = refined.clone().slice([0..1, 0..1]).into_data();
            shell.token_refiner.blocks.clear();
            sync_and_cleanup(dev)?;
            let ref_secs = t_ref.elapsed().as_secs_f64();

            let t_blocks = std::time::Instant::now();
            if let Some(ref p) = prestage {
                p.request_stop();
            }
            let (rg, mut prebuilt_map) = match prestage.as_mut().and_then(|p| p.join.take()) {
                Some(h) => {
                    let (r, m) = h
                        .join()
                        .map_err(|_| anyhow!("DiT head pre-stage worker panicked"))??;
                    (r, Some(m))
                }
                None => (custom_linear::WeightResidencyGroup::new(), None),
            };
            let (dit, _, blk_slabs, head_slab_split) = Dit::load_resident_from_safetensors(
                &mut store,
                &config,
                dev,
                Some(rg.clone()),
                Some(dtype),
                Some((shell, applied)),
                prebuilt_map.as_mut(),
            )?;
            ensure!(
                prebuilt_map.as_ref().is_none_or(|m| m.is_empty()),
                "unmatched pre-staged DiT block slabs remained after load"
            );
            drop(store);
            sync_and_cleanup(dev)?;

            let bg_dma = if matches!(dtype, DType::BF16 | DType::F16)
                && std::env::var_os("MINIMAX_NO_BG_TAIL_DMA").is_none()
                && std::env::var_os("MINIMAX_SYNC_SLAB_LOAD").is_none()
                && let Some(seed) = custom_linear::MetalDeviceSeed::for_device(dev)
            {
                let (head_slabs, tail_slice) = blk_slabs.split_at(head_slab_split);
                let tail_slabs = tail_slice.to_vec();
                custom_linear::SharedWeightSlab::realize_private_batch_with_seed(head_slabs, &seed);
                rg.activate();
                if tail_slabs.is_empty() {
                    custom_linear::SharedWeightSlab::clear_staging_pool();
                    None
                } else {
                    for s in &tail_slabs {
                        s.set_bg_pending(true);
                    }
                    Some(std::thread::spawn(move || {
                        struct BgGuard<'a>(&'a [custom_linear::SharedWeightSlab]);
                        impl Drop for BgGuard<'_> {
                            fn drop(&mut self) {
                                for s in self.0 {
                                    s.set_bg_pending(false);
                                }
                                custom_linear::SharedWeightSlab::clear_staging_pool();
                            }
                        }
                        let _guard = BgGuard(&tail_slabs);
                        custom_linear::SharedWeightSlab::realize_private_batch_with_seed(
                            &tail_slabs,
                            &seed,
                        );
                    }))
                }
            } else {
                if let Some(seed) = custom_linear::MetalDeviceSeed::for_device(dev) {
                    custom_linear::SharedWeightSlab::realize_private_batch_with_seed(
                        &blk_slabs, &seed,
                    );
                    custom_linear::SharedWeightSlab::clear_staging_pool();
                }
                rg.activate();
                None
            };

            let prefetcher = Self::prefetch_resident_slabs(&blk_slabs);
            let load_secs = shell_secs + t_blocks.elapsed().as_secs_f64();

            let runner = Self {
                dit,
                config,
                dtype,
                stream_store: None,
                _residency: Some(rg),
                _blk_slabs: blk_slabs,
                bg_dma,
                prefetcher: Some(prefetcher),
                device: dev.clone(),
                rope_cache: None,
            };
            Ok((runner, refined, load_secs, ref_secs, schedule))
        }
    }

    /// Casts `text: [N_txt, text_dim]` to `self.dtype` and refines it into `[N_txt, hidden_size]`
    /// via [`Dit::refine_text`].
    pub fn refine(&self, text: Tensor<2>) -> Tensor<2> {
        self.dit.refine_text(text.cast(self.dtype))
    }

    /// Drops `token_refiner.blocks` once [`DitRunner::refine`] has materialized `[N_txt, hidden_size]`
    /// prompt embeddings, freeing ~`1.2 GiB` of unified memory before denoising.
    pub fn release_refiner(&mut self) {
        self.dit.token_refiner.blocks.clear();
    }

    fn rope_for_layout(&mut self, layout: &Layout) -> Result<(Tensor<2>, Tensor<2>)> {
        if let Some((positions, dt, (cos, sin))) = &self.rope_cache
            && *dt == self.dtype
            && positions == &layout.positions
        {
            return Ok((cos.clone(), sin.clone()));
        }
        let inv = self
            .dit
            .rope
            .inv_freq
            .val()
            .cast(DType::F32)
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|e| anyhow!("{e:?}"))?;
        let mut angles = Vec::with_capacity(layout.positions.len() * inv.len() * 3);
        for p in &layout.positions {
            for coord in p {
                for &f in &inv {
                    angles.push(*coord as f32 * f);
                }
            }
        }
        let angles = Tensor::<2>::from_data(
            TensorData::new(angles, [layout.positions.len(), inv.len() * 3]),
            &self.device,
        );
        let rope = (
            angles.clone().cos().cast(self.dtype),
            angles.sin().cast(self.dtype),
        );
        self.rope_cache = Some((layout.positions.clone(), self.dtype, rope.clone()));
        Ok(rope)
    }

    fn run_blocks(
        &mut self,
        mut h: Tensor<2>,
        layout: &Layout,
        pairs: &[[f32; 2]],
        segments: &[SegmentRow],
    ) -> Result<(Tensor<2>, Tensor<3>)> {
        let [seq_len, hidden] = h.dims();
        let ts_count = pairs.len();
        let rope = self.rope_for_layout(layout)?;
        let emb = self.dit.time_mod.embed(pairs, &self.device);
        let plan = ModulationPlan::new(segments, seq_len, &self.device);

        if let Some(ref mut stream) = self.stream_store {
            let mut dummy_applied = Vec::new();
            for i in 0..self.config.dit_layers {
                dummy_applied.clear();
                let block = match stream {
                    StreamStore::Safetensors(st) => {
                        st_dit_block_direct(st, i, &self.config, &self.device, &mut dummy_applied)?
                    }
                    StreamStore::Gguf(gg) => gguf_dit_block_streaming(
                        gg,
                        i,
                        &self.config,
                        self.dtype,
                        &self.device,
                        &mut dummy_applied,
                    )?,
                };
                h = block.forward_with_plan(h, &emb, ts_count, &plan, &rope);
                drop(block);
                if let StreamStore::Gguf(gg) = stream {
                    gg.evict_prefix_pages(&format!("blocks.{i}."));
                }
                sync_and_cleanup(&self.device)?;
            }
        } else {
            let n_blocks = self.dit.blocks.len();
            for (idx, block) in self.dit.blocks.iter().enumerate() {
                if let Some(pf) = &self.prefetcher {
                    pf.request((idx + Self::PREFETCH_AHEAD) % n_blocks);
                }
                h = block.forward_with_plan(h, &emb, ts_count, &plan, &rope);
            }
            if let Some(h_dma) = self.bg_dma.take() {
                let _ = h_dma.join();
                if let Some(ref rg) = self._residency {
                    rg.activate();
                }
            }
        }

        let final_in = if self.dit.final_layer.adaln_proj.linear.is_quant()
            && !self
                .dit
                .final_layer
                .adaln_proj
                .linear
                .in_features()
                .is_multiple_of(256)
        {
            emb.cast(self.dtype)
        } else {
            emb
        };
        let final_m = self
            .dit
            .final_layer
            .adaln_proj
            .linear
            .forward(final_in)
            .cast(DType::F32)
            .reshape([ts_count, 2, hidden]);
        Ok((h, final_m))
    }

    /// Predicts joint audio-video flow-matching velocities `(v_video, v_audio)` in `F32` at a
    /// single `[sigma_video, sigma_audio]` pair (convenience wrapper forwarding `sigmas_next = sigmas`
    /// to [`DitRunner::forward_step`]).
    ///
    /// # Errors
    ///
    /// Returns an error if [`DitRunner::forward_step`] fails.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        video: Tensor<5>,
        audio: Tensor<4>,
        text: Tensor<2>,
        layout: &Layout,
        sigmas: [f32; 2],
        visual_cond: Option<Tensor<2>>,
        audio_cond: Option<Tensor<2>>,
        text_tags: Option<&[usize]>,
    ) -> Result<(Tensor<5>, Tensor<4>)> {
        self.forward_step(
            video,
            audio,
            text,
            layout,
            sigmas,
            sigmas,
            visual_cond,
            audio_cond,
            text_tags,
        )
    }

    /// Predicts joint audio-video flow velocities `(v_video, v_audio)` in `F32`, supporting both
    /// standard 1-time Euler (`two_time == false`) and HyperFlow 2-time `(t_cur, r_end)` interval
    /// conditioning (`two_time == true`).
    ///
    /// Automatically refines `text` when `text.dims()[1] != hidden_size` (or reuses pre-refined
    /// `[N_txt, hidden_size]` embeddings directly), packs modality segments according to `layout`,
    /// runs all DiT blocks (issuing ring prefetches when resident), and unpatchifies
    /// the modulated [`FinalLayer`] outputs.
    ///
    /// $$v_m = \operatorname{Unpack}_m\!\left(W_{\text{out}, m}\!\left(\operatorname{RMS}_{\text{final}}(h_m) \odot (1 + \gamma_m) + \beta_m\right)\right), \quad m \in \{\text{video}, \text{audio}\}$$
    ///
    /// # Errors
    ///
    /// Returns an error if the model lacks `audio_patch_proj` / `audio_out`, if `layout` references
    /// missing `visual_cond` or `audio_cond` rows, or if timestep layout or block streaming fails.
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `video` is not `[1, 24, T, H, W]` or `audio` is not
    /// `[1, 32, 2, Ta]`.
    #[debug_requires(
        video.dims()[0] == 1 && video.dims()[1] == 24 && audio.dims()[0] == 1 && audio.dims()[1] == 32,
        "DitRunner::forward_step expects video [1, 24, T, H, W] and audio [1, 32, 2, Ta]"
    )]
    #[debug_ensures(ret.as_ref().is_ok_and(|(v, a)| {
        v.dtype() == DType::F32
            && a.dtype() == DType::F32
            && v.dims() == old(video.dims())
            && a.dims() == old(audio.dims())
    }))]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step(
        &mut self,
        video: Tensor<5>,
        audio: Tensor<4>,
        text: Tensor<2>,
        layout: &Layout,
        sigmas: [f32; 2],
        sigmas_next: [f32; 2],
        visual_cond: Option<Tensor<2>>,
        audio_cond: Option<Tensor<2>>,
        text_tags: Option<&[usize]>,
    ) -> Result<(Tensor<5>, Tensor<4>)> {
        let dtype = self.dtype;
        let hidden = self.config.hidden_size;
        ensure!(
            self.dit.audio_patch_proj.is_some() && self.dit.final_layer.audio_out.is_some(),
            "audio-video forward requires audio_patch_proj and final_layer.audio_out"
        );

        let text = if text.dims()[1] == hidden {
            text.cast(dtype)
        } else {
            self.refine(text)
        };
        let audio_proj = self.dit.audio_patch_proj.as_ref().unwrap();
        let video =
            apply_linear(&self.dit.video_patch_proj, patchify(video).cast(DType::F32)).cast(dtype);
        let audio = apply_linear(audio_proj, pack_audio(audio).cast(DType::F32)).cast(dtype);
        let vc = visual_cond
            .map(|z| apply_linear(&self.dit.video_patch_proj, z.cast(DType::F32)).cast(dtype));
        let ac = audio_cond.map(|z| apply_linear(audio_proj, z.cast(DType::F32)).cast(dtype));

        let mut parts = Vec::with_capacity(layout.segments.len());
        let (mut vo, mut ao) = (0usize, 0usize);
        for s in &layout.segments {
            let n = s.end - s.start;
            parts.push(match s.kind {
                Kind::Text => text.clone(),
                Kind::Video => video.clone(),
                Kind::Audio => audio.clone(),
                Kind::VisualCondition => {
                    let p = vc
                        .as_ref()
                        .ok_or_else(|| anyhow!("missing visual condition rows"))?
                        .clone()
                        .slice([vo..vo + n, 0..hidden]);
                    vo += n;
                    p
                }
                Kind::AudioCondition => {
                    let p = ac
                        .as_ref()
                        .ok_or_else(|| anyhow!("missing audio condition rows"))?
                        .clone()
                        .slice([ao..ao + n, 0..hidden]);
                    ao += n;
                    p
                }
            });
        }
        let h = Tensor::cat(parts, 0);
        let eff_next = if self.config.two_time {
            sigmas_next
        } else {
            sigmas
        };
        let (pairs, segments, vr, ar) =
            layout.timesteps_two_time(sigmas[0], sigmas[1], eff_next[0], eff_next[1], text_tags)?;
        let (h, m) = self.run_blocks(h, layout, &pairs, &segments)?;

        let finish = |start: usize, end: usize, row: usize, out_layer: &Linear| -> Tensor<2> {
            let n = self
                .dit
                .final_layer
                .norm
                .forward(h.clone().slice([start..end, 0..hidden]));
            let scale = m
                .clone()
                .slice([row..row + 1, 1..2, 0..hidden])
                .reshape([1, hidden]);
            let shift = m
                .clone()
                .slice([row..row + 1, 0..1, 0..hidden])
                .reshape([1, hidden]);
            apply_linear(out_layer, n.cast(DType::F32) * (scale + 1.0) + shift)
        };

        let v = finish(
            layout.video_start,
            layout.positions.len(),
            vr,
            &self.dit.final_layer.video_out,
        );
        let audio_out = self.dit.final_layer.audio_out.as_ref().unwrap();
        let a = finish(layout.audio_start, layout.video_start, ar, audio_out);
        Ok((unpatchify(v, layout.video_shape), unpack_audio(a)))
    }

    /// Predicts H3-Image flow velocity (`[1, 24, 1, H, W]`) in `F32` across `[sigma, sigma_next)`
    /// using the stacked PDD output head over `pdd_grid`.
    ///
    /// Blends column block `0` (base head) of `final_layer.video_out` with per-step delta blocks
    /// `1..pdd_steps` weighted by `dt / total_dt` across the active `[sigma, sigma_next)` interval
    /// on `pdd_grid`, then unpatchifies back to `[1, 24, 1, H, W]`.
    ///
    /// $$v_{\text{img}} = \operatorname{Unpatchify}\!\left(\operatorname{PDD}_{\sigma \to \sigma'}\!\left(\operatorname{RMS}_{\text{final}}(h_{\text{img}}) \odot (1 + \gamma) + \beta\right)\right)$$
    ///
    /// # Errors
    ///
    /// Returns an error if `layout` contains audio segments, if required `visual_cond` rows are
    /// missing, or if `pdd_grid` length or interval `[sigma, sigma_next)` is invalid for
    /// `final_layer.video_out`.
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `image` is not `[1, 24, 1, H, W]` or if `pdd_grid.len() < 2`.
    #[debug_requires(
        image.dims()[0] == 1 && image.dims()[1] == 24 && image.dims()[2] == 1 && pdd_grid.len() >= 2,
        "DitRunner::forward_image expects image [1, 24, 1, H, W] and >= 2 PDD grid points"
    )]
    #[debug_ensures(ret.as_ref().is_ok_and(|v| {
        v.dtype() == DType::F32 && v.dims() == old(image.dims())
    }))]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_image(
        &mut self,
        image: Tensor<5>,
        text: Tensor<2>,
        layout: &Layout,
        sigma: f32,
        sigma_next: f32,
        pdd_grid: &[f32],
        visual_cond: Option<Tensor<2>>,
        text_tags: Option<&[usize]>,
    ) -> Result<Tensor<5>> {
        let dtype = self.dtype;
        let hidden = self.config.hidden_size;
        let text = if text.dims()[1] == hidden {
            text.cast(dtype)
        } else {
            self.refine(text)
        };
        let image =
            apply_linear(&self.dit.video_patch_proj, patchify(image).cast(DType::F32)).cast(dtype);
        let vc = visual_cond
            .map(|z| apply_linear(&self.dit.video_patch_proj, z.cast(DType::F32)).cast(dtype));

        let mut parts = Vec::with_capacity(layout.segments.len());
        let mut vo = 0usize;
        for s in &layout.segments {
            let n = s.end - s.start;
            parts.push(match s.kind {
                Kind::Text => text.clone(),
                Kind::Video => image.clone(),
                Kind::VisualCondition => {
                    let p = vc
                        .as_ref()
                        .ok_or_else(|| anyhow!("missing visual condition rows"))?
                        .clone()
                        .slice([vo..vo + n, 0..hidden]);
                    vo += n;
                    p
                }
                Kind::Audio | Kind::AudioCondition => {
                    bail!("H3-Image forward does not accept audio segments")
                }
            });
        }
        let h = Tensor::cat(parts, 0);
        let (ts, segments, vr) = layout.timesteps_image(sigma, text_tags)?;
        let pairs: Vec<[f32; 2]> = ts.into_iter().map(|t| [t, t]).collect();
        let (h, m) = self.run_blocks(h, layout, &pairs, &segments)?;

        let n = self
            .dit
            .final_layer
            .norm
            .forward(h.slice([layout.video_start..layout.positions.len(), 0..hidden]));
        let scale = m
            .clone()
            .slice([vr..vr + 1, 1..2, 0..hidden])
            .reshape([1, hidden]);
        let shift = m.slice([vr..vr + 1, 0..1, 0..hidden]).reshape([1, hidden]);
        let modulated = n.cast(DType::F32) * (scale + 1.0) + shift;
        let v = pdd_head(
            &self.dit.final_layer.video_out,
            modulated,
            96,
            sigma,
            sigma_next,
            pdd_grid,
        )?;
        Ok(unpatchify(v, layout.video_shape))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device;
    use crate::layout::Condition;
    use std::io::Write;

    #[test]
    fn modulation_selects_the_row_assigned_to_each_token() {
        let dev = device();
        let x = Tensor::<2>::ones([5, 2], &dev);
        let values: Vec<f32> = (0..3)
            .flat_map(|r| {
                (0..6).flat_map(move |slot| (0..2).map(move |c| (r * 10 + slot * 2 + c) as f32))
            })
            .collect();
        let m = Tensor::<3>::from_data(TensorData::new(values, [3, 6, 2]), &dev);
        for (ranges, rows) in [
            (vec![(0, 2, 1), (2, 5, 2)], [1, 1, 2, 2, 2]),
            (vec![(0, 2, 1), (1, 3, 2), (4, 5, 0)], [1, 2, 2, 1, 0]),
        ] {
            let segments: Vec<_> = ranges
                .into_iter()
                .map(|(start, end, row)| SegmentRow { start, end, row })
                .collect();
            let plan = ModulationPlan::new(&segments, 5, &dev);
            let y = modulate_with_plan(x.clone(), &m, &plan, 0, 1);
            let z = gate_with_plan(x.clone(), x.clone(), &m, &plan, 2);
            let expected = |gate: bool| {
                rows.into_iter()
                    .flat_map(|r| {
                        (0..2).map(move |c| {
                            let x = (r * 10 + c) as f32;
                            if gate {
                                1. + (x + 4.)
                            } else {
                                1. + (x + 2.) + x
                            }
                        })
                    })
                    .collect::<Vec<_>>()
            };
            assert_eq!(y.into_data().try_to_vec::<f32>().unwrap(), expected(false));
            assert_eq!(z.into_data().try_to_vec::<f32>().unwrap(), expected(true));
        }
    }

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (((s & 0xFFFF) as f32 / 32768.0) - 1.0) * scale
            })
            .collect()
    }

    fn write_safetensors_file(path: &Path, tensors: &[(&str, Vec<usize>, &[f32])]) {
        let mut header_obj = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, shape, vals) in tensors {
            let byte_len = vals.len() * 4;
            header_obj.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [offset, offset + byte_len],
                }),
            );
            offset += byte_len;
        }
        let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header_obj)).unwrap();
        while !hdr_bytes.len().is_multiple_of(8) {
            hdr_bytes.push(b' ');
        }
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p).unwrap();
        }
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hdr_bytes).unwrap();
        for (_, _, vals) in tensors {
            for &v in *vals {
                f.write_all(&v.to_le_bytes()).unwrap();
            }
        }
    }

    fn quantize_q8_0(vals: &[f32]) -> Vec<u8> {
        assert!(vals.len().is_multiple_of(32));
        let mut out = Vec::with_capacity((vals.len() / 32) * 34);
        for blk in vals.chunks_exact(32) {
            let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let d = if amax == 0.0 { 0.0 } else { amax / 127.0 };
            let d_f16 = half::f16::from_f32(d);
            let d_eff = d_f16.to_f32();
            out.extend_from_slice(&d_f16.to_le_bytes());
            for &v in blk {
                let q = if d_eff == 0.0 {
                    0i8
                } else {
                    (v / d_eff).round().clamp(-127.0, 127.0) as i8
                };
                out.push(q as u8);
            }
        }
        out
    }

    fn write_gguf_v3_file(path: &Path, entries: &[(&str, Vec<usize>, u32, Vec<u8>)]) {
        fn push_str(buf: &mut Vec<u8>, s: &str) {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&0u64.to_le_bytes()); // 0 metadata kvs

        let mut offsets = Vec::with_capacity(entries.len());
        let mut data_cursor = 0usize;
        for (name, shape, ty, raw) in entries {
            data_cursor = data_cursor.next_multiple_of(32);
            offsets.push(data_cursor);
            push_str(&mut hdr, name);
            hdr.extend_from_slice(&(shape.len() as u32).to_le_bytes());
            for &dim in shape.iter().rev() {
                hdr.extend_from_slice(&(dim as u64).to_le_bytes());
            }
            hdr.extend_from_slice(&ty.to_le_bytes());
            hdr.extend_from_slice(&(data_cursor as u64).to_le_bytes());
            data_cursor += raw.len();
        }
        let base = hdr.len().div_ceil(32) * 32;
        hdr.resize(base, 0u8);
        for ((_, _, _, raw), &off) in entries.iter().zip(&offsets) {
            hdr.resize(base + off, 0u8);
            hdr.extend_from_slice(raw);
        }
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p).unwrap();
        }
        std::fs::write(path, hdr).unwrap();
    }

    fn swap_halves_f32(src: &[f32]) -> Vec<f32> {
        let half = src.len() / 2;
        let mut out = Vec::with_capacity(src.len());
        out.extend_from_slice(&src[half..]);
        out.extend_from_slice(&src[..half]);
        out
    }

    #[test]
    fn official_h3_image_multishard_and_diffusers_match_comfy_curve_table() {
        let dev = device();
        let tmp = std::env::temp_dir().join(format!("neptune_h3_img_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let text_dim = 64usize;
        let hidden = 128usize;
        let attn_dim = 256usize;
        let head_dim = 128usize;
        let ffn_dim = 256usize;
        let rope_dim = 16usize;
        let adaln_rank = 32usize;
        let freq_dim = 256usize;
        let te_hidden = 64usize;

        let cond_w = det_vec(hidden * text_dim, 1, 0.1);
        let cond_b = det_vec(hidden, 2, 0.05);
        let vp_w = det_vec(hidden * 96, 3, 0.1);
        let vp_b = det_vec(hidden, 4, 0.05);
        let inv_freq: Vec<f32> = (0..rope_dim)
            .map(|j| 10_000.0f32.powf(-((2 * j) as f32) / (2 * rope_dim) as f32))
            .collect();

        let te_in_w = det_vec(te_hidden * freq_dim, 5, 0.1);
        let te_in_b = det_vec(te_hidden, 6, 0.05);
        let te_out_w = det_vec(adaln_rank * te_hidden, 7, 0.1);
        let te_out_b = det_vec(adaln_rank, 8, 0.05);

        // Precompute exact 1025-row curve table matching `silu(time_embedder(t))`
        let te = TimeEmbedder {
            freq_dim,
            proj_in: LinearProj::Dense(Linear {
                weight: Param::from_tensor(
                    Tensor::<2>::from_data(TensorData::new(te_in_w.clone(), [te_hidden, freq_dim]), &dev)
                        .transpose(),
                ),
                bias: Some(Param::from_tensor(Tensor::<1>::from_data(
                    TensorData::new(te_in_b.clone(), [te_hidden]),
                    &dev,
                ))),
            }),
            proj_out: LinearProj::Dense(Linear {
                weight: Param::from_tensor(
                    Tensor::<2>::from_data(TensorData::new(te_out_w.clone(), [adaln_rank, te_hidden]), &dev)
                        .transpose(),
                ),
                bias: Some(Param::from_tensor(Tensor::<1>::from_data(
                    TensorData::new(te_out_b.clone(), [adaln_rank]),
                    &dev,
                ))),
            }),
        };
        let grid_ts: Vec<f32> = (0..1025).map(|i| i as f32 / 1024.0).collect();
        let table_vals = silu(te.forward(&grid_ts, &dev))
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        let ref_n1 = det_vec(hidden, 10, 1.0);
        let ref_q = det_vec(attn_dim * hidden, 11, 0.08);
        let ref_k = det_vec(attn_dim * hidden, 12, 0.08);
        let ref_v = det_vec(attn_dim * hidden, 13, 0.08);
        let ref_qkv = [ref_q.as_slice(), ref_k.as_slice(), ref_v.as_slice()].concat();
        let ref_qn = det_vec(head_dim, 14, 1.0);
        let ref_kn = det_vec(head_dim, 15, 1.0);
        let ref_o = det_vec(hidden * attn_dim, 16, 0.08);
        let ref_n2 = det_vec(hidden, 17, 1.0);
        let ref_fc1 = det_vec(2 * ffn_dim * hidden, 18, 0.08);
        let ref_fc2 = det_vec(hidden * ffn_dim, 19, 0.08);
        let ref_fn = det_vec(hidden, 20, 1.0);

        let b0_ad_w = det_vec(18 * hidden * adaln_rank, 21, 0.05);
        let b0_ad_b = det_vec(18 * hidden, 22, 0.02);
        let b0_n1 = det_vec(hidden, 23, 1.0);
        let b0_q = det_vec(attn_dim * hidden, 24, 0.08);
        let b0_k = det_vec(attn_dim * hidden, 25, 0.08);
        let b0_v = det_vec(attn_dim * hidden, 26, 0.08);
        let b0_qkv = [b0_q.as_slice(), b0_k.as_slice(), b0_v.as_slice()].concat();
        let b0_qn = det_vec(head_dim, 27, 1.0);
        let b0_kn = det_vec(head_dim, 28, 1.0);
        let b0_o = det_vec(hidden * attn_dim, 29, 0.08);
        let b0_n2 = det_vec(hidden, 30, 1.0);
        let b0_fc1 = det_vec(2 * ffn_dim * hidden, 31, 0.08);
        let b0_fc2 = det_vec(hidden * ffn_dim, 32, 0.08);

        let fl_ad_w = det_vec(2 * hidden * adaln_rank, 40, 0.05);
        let fl_ad_b = det_vec(2 * hidden, 41, 0.02);
        let fl_n = det_vec(hidden, 42, 1.0);

        let heads_w: Vec<Vec<f32>> = (0..6).map(|k| det_vec(96 * hidden, 50 + k, 0.06)).collect();
        let heads_b: Vec<Vec<f32>> = (0..6).map(|k| det_vec(96, 60 + k, 0.03)).collect();
        let full_w_flat: Vec<f32> = heads_w.iter().flatten().copied().collect();
        let full_b_flat: Vec<f32> = heads_b.iter().flatten().copied().collect();
        let mut delta_w = heads_w[0].clone();
        let mut delta_b = heads_b[0].clone();
        for k in 1..6 {
            delta_w.extend(heads_w[k].iter().zip(&heads_w[0]).map(|(a, b)| a - b));
            delta_b.extend(heads_b[k].iter().zip(&heads_b[0]).map(|(a, b)| a - b));
        }

        // 1. Comfy single-file format
        let comfy_path = tmp.join("comfy_h3_image.safetensors");
        write_safetensors_file(
            &comfy_path,
            &[
                ("condition_proj.weight", vec![hidden, text_dim], &cond_w),
                ("condition_proj.bias", vec![hidden], &cond_b),
                ("video_patch_proj.weight", vec![hidden, 96], &vp_w),
                ("video_patch_proj.bias", vec![hidden], &vp_b),
                ("rope.inv_freq", vec![rope_dim], &inv_freq),
                ("adaln_t_table", vec![1025, adaln_rank], &table_vals),
                ("token_refiner.blocks.0.norm1.weight", vec![hidden], &ref_n1),
                ("token_refiner.blocks.0.attn.qkv_proj.weight", vec![3 * attn_dim, hidden], &ref_qkv),
                ("token_refiner.blocks.0.attn.q_norm.weight", vec![head_dim], &ref_qn),
                ("token_refiner.blocks.0.attn.k_norm.weight", vec![head_dim], &ref_kn),
                ("token_refiner.blocks.0.attn.out_proj.weight", vec![hidden, attn_dim], &ref_o),
                ("token_refiner.blocks.0.norm2.weight", vec![hidden], &ref_n2),
                ("token_refiner.blocks.0.mlp.fc1.weight", vec![2 * ffn_dim, hidden], &ref_fc1),
                ("token_refiner.blocks.0.mlp.fc2.weight", vec![hidden, ffn_dim], &ref_fc2),
                ("token_refiner.final_norm.weight", vec![hidden], &ref_fn),
                ("blocks.0.adaln_proj.linear.weight", vec![18 * hidden, adaln_rank], &b0_ad_w),
                ("blocks.0.adaln_proj.linear.bias", vec![18 * hidden], &b0_ad_b),
                ("blocks.0.norm1.weight", vec![hidden], &b0_n1),
                ("blocks.0.attn.qkv_proj.weight", vec![3 * attn_dim, hidden], &b0_qkv),
                ("blocks.0.attn.q_norm.weight", vec![head_dim], &b0_qn),
                ("blocks.0.attn.k_norm.weight", vec![head_dim], &b0_kn),
                ("blocks.0.attn.out_proj.weight", vec![hidden, attn_dim], &b0_o),
                ("blocks.0.norm2.weight", vec![hidden], &b0_n2),
                ("blocks.0.mlp.fc1.weight", vec![2 * ffn_dim, hidden], &b0_fc1),
                ("blocks.0.mlp.fc2.weight", vec![hidden, ffn_dim], &b0_fc2),
                ("final_layer.adaln_proj.linear.weight", vec![2 * hidden, adaln_rank], &fl_ad_w),
                ("final_layer.adaln_proj.linear.bias", vec![2 * hidden], &fl_ad_b),
                ("final_layer.norm.weight", vec![hidden], &fl_n),
                ("final_layer.video_out.weight", vec![576, hidden], &delta_w),
                ("final_layer.video_out.bias", vec![576], &delta_b),
            ],
        );

        // 2. Official MiniMaxAI/MiniMax-H3-Image repo layout (2 shards + pdd_fused_heads.safetensors + pdd_config.json)
        let off_root = tmp.join("official_repo");
        let off_tr = off_root.join("transformer");
        write_safetensors_file(
            &off_root.join("pdd_fused_heads.safetensors"),
            &[
                ("video_out.weight", vec![6, 96, hidden], &full_w_flat),
                ("video_out.bias", vec![6, 96], &full_b_flat),
            ],
        );
        std::fs::write(
            off_root.join("pdd_config.json"),
            serde_json::to_vec(&serde_json::json!({
                "num_inference_steps": 6,
                "sigmas": DEFAULT_PDD_SIGMAS,
            }))
            .unwrap(),
        )
        .unwrap();
        write_safetensors_file(
            &off_tr.join("model-00001-of-00002.safetensors"),
            &[
                ("condition_proj.weight", vec![hidden, text_dim], &cond_w),
                ("condition_proj.bias", vec![hidden], &cond_b),
                ("video_patch_proj.weight", vec![hidden, 96], &vp_w),
                ("video_patch_proj.bias", vec![hidden], &vp_b),
                ("rope.inv_freq", vec![rope_dim], &inv_freq),
                ("time_embedder.proj_in.weight", vec![te_hidden, freq_dim], &te_in_w),
                ("time_embedder.proj_in.bias", vec![te_hidden], &te_in_b),
                ("time_embedder.proj_out.weight", vec![adaln_rank, te_hidden], &te_out_w),
                ("time_embedder.proj_out.bias", vec![adaln_rank], &te_out_b),
                ("token_refiner.blocks.0.norm1.weight", vec![hidden], &ref_n1),
                ("token_refiner.blocks.0.attn.qkv_proj.weight", vec![3 * attn_dim, hidden], &ref_qkv),
                ("token_refiner.blocks.0.attn.q_norm.weight", vec![head_dim], &ref_qn),
                ("token_refiner.blocks.0.attn.k_norm.weight", vec![head_dim], &ref_kn),
                ("token_refiner.blocks.0.attn.out_proj.weight", vec![hidden, attn_dim], &ref_o),
                ("token_refiner.blocks.0.norm2.weight", vec![hidden], &ref_n2),
                ("token_refiner.blocks.0.mlp.fc1.weight", vec![2 * ffn_dim, hidden], &ref_fc1),
                ("token_refiner.blocks.0.mlp.fc2.weight", vec![hidden, ffn_dim], &ref_fc2),
                ("token_refiner.final_norm.weight", vec![hidden], &ref_fn),
            ],
        );
        write_safetensors_file(
            &off_tr.join("model-00002-of-00002.safetensors"),
            &[
                ("blocks.0.adaln_proj.linear.weight", vec![18 * hidden, adaln_rank], &b0_ad_w),
                ("blocks.0.adaln_proj.linear.bias", vec![18 * hidden], &b0_ad_b),
                ("blocks.0.norm1.weight", vec![hidden], &b0_n1),
                ("blocks.0.attn.qkv_proj.weight", vec![3 * attn_dim, hidden], &b0_qkv),
                ("blocks.0.attn.q_norm.weight", vec![head_dim], &b0_qn),
                ("blocks.0.attn.k_norm.weight", vec![head_dim], &b0_kn),
                ("blocks.0.attn.out_proj.weight", vec![hidden, attn_dim], &b0_o),
                ("blocks.0.norm2.weight", vec![hidden], &b0_n2),
                ("blocks.0.mlp.fc1.weight", vec![2 * ffn_dim, hidden], &b0_fc1),
                ("blocks.0.mlp.fc2.weight", vec![hidden, ffn_dim], &b0_fc2),
                ("final_layer.adaln_proj.linear.weight", vec![2 * hidden, adaln_rank], &fl_ad_w),
                ("final_layer.adaln_proj.linear.bias", vec![2 * hidden], &fl_ad_b),
                ("final_layer.norm.weight", vec![hidden], &fl_n),
                ("final_layer.video_out.weight", vec![96, hidden], &heads_w[0]),
                ("final_layer.video_out.bias", vec![96], &heads_b[0]),
            ],
        );
        std::fs::write(
            off_tr.join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({
                "weight_map": {
                    "condition_proj.weight": "model-00001-of-00002.safetensors",
                    "blocks.0.norm1.weight": "model-00002-of-00002.safetensors",
                }
            }))
            .unwrap(),
        )
        .unwrap();

        // 3. Official transformer_diffusers layout (swapped SwiGLU, split to_q/to_k/to_v, pdd_proj_out.0..5, no rope.inv_freq)
        let diff_tr = off_root.join("transformer_diffusers");
        let ref_fc1_diff = swap_halves_f32(&ref_fc1);
        let b0_fc1_diff = swap_halves_f32(&b0_fc1);
        write_safetensors_file(
            &diff_tr.join("diffusion_pytorch_model-00001-of-00001.safetensors"),
            &[
                ("context_embedder.weight", vec![hidden, text_dim], &cond_w),
                ("context_embedder.bias", vec![hidden], &cond_b),
                ("proj_in.weight", vec![hidden, 96], &vp_w),
                ("proj_in.bias", vec![hidden], &vp_b),
                ("time_embedder.linear_1.weight", vec![te_hidden, freq_dim], &te_in_w),
                ("time_embedder.linear_1.bias", vec![te_hidden], &te_in_b),
                ("time_embedder.linear_2.weight", vec![adaln_rank, te_hidden], &te_out_w),
                ("time_embedder.linear_2.bias", vec![adaln_rank], &te_out_b),
                ("token_refiner.refiner_blocks.0.norm1.weight", vec![hidden], &ref_n1),
                ("token_refiner.refiner_blocks.0.attn.to_q.weight", vec![attn_dim, hidden], &ref_q),
                ("token_refiner.refiner_blocks.0.attn.to_k.weight", vec![attn_dim, hidden], &ref_k),
                ("token_refiner.refiner_blocks.0.attn.to_v.weight", vec![attn_dim, hidden], &ref_v),
                ("token_refiner.refiner_blocks.0.attn.norm_q.weight", vec![head_dim], &ref_qn),
                ("token_refiner.refiner_blocks.0.attn.norm_k.weight", vec![head_dim], &ref_kn),
                ("token_refiner.refiner_blocks.0.attn.to_out.0.weight", vec![hidden, attn_dim], &ref_o),
                ("token_refiner.refiner_blocks.0.norm2.weight", vec![hidden], &ref_n2),
                ("token_refiner.refiner_blocks.0.ff.net.0.proj.weight", vec![2 * ffn_dim, hidden], &ref_fc1_diff),
                ("token_refiner.refiner_blocks.0.ff.net.2.weight", vec![hidden, ffn_dim], &ref_fc2),
                ("token_refiner.final_norm.weight", vec![hidden], &ref_fn),
                ("transformer_blocks.0.adaln_proj.linear.weight", vec![18 * hidden, adaln_rank], &b0_ad_w),
                ("transformer_blocks.0.adaln_proj.linear.bias", vec![18 * hidden], &b0_ad_b),
                ("transformer_blocks.0.norm1.weight", vec![hidden], &b0_n1),
                ("transformer_blocks.0.attn.to_q.weight", vec![attn_dim, hidden], &b0_q),
                ("transformer_blocks.0.attn.to_k.weight", vec![attn_dim, hidden], &b0_k),
                ("transformer_blocks.0.attn.to_v.weight", vec![attn_dim, hidden], &b0_v),
                ("transformer_blocks.0.attn.norm_q.weight", vec![head_dim], &b0_qn),
                ("transformer_blocks.0.attn.norm_k.weight", vec![head_dim], &b0_kn),
                ("transformer_blocks.0.attn.to_out.0.weight", vec![hidden, attn_dim], &b0_o),
                ("transformer_blocks.0.norm2.weight", vec![hidden], &b0_n2),
                ("transformer_blocks.0.ff.net.0.proj.weight", vec![2 * ffn_dim, hidden], &b0_fc1_diff),
                ("transformer_blocks.0.ff.net.2.weight", vec![hidden, ffn_dim], &b0_fc2),
                ("norm_out.linear.weight", vec![2 * hidden, adaln_rank], &fl_ad_w),
                ("norm_out.linear.bias", vec![2 * hidden], &fl_ad_b),
                ("norm_out.norm.weight", vec![hidden], &fl_n),
                ("pdd_proj_out.0.weight", vec![96, hidden], &heads_w[0]),
                ("pdd_proj_out.0.bias", vec![96], &heads_b[0]),
                ("pdd_proj_out.1.weight", vec![96, hidden], &heads_w[1]),
                ("pdd_proj_out.1.bias", vec![96], &heads_b[1]),
                ("pdd_proj_out.2.weight", vec![96, hidden], &heads_w[2]),
                ("pdd_proj_out.2.bias", vec![96], &heads_b[2]),
                ("pdd_proj_out.3.weight", vec![96, hidden], &heads_w[3]),
                ("pdd_proj_out.3.bias", vec![96], &heads_b[3]),
                ("pdd_proj_out.4.weight", vec![96, hidden], &heads_w[4]),
                ("pdd_proj_out.4.bias", vec![96], &heads_b[4]),
                ("pdd_proj_out.5.weight", vec![96, hidden], &heads_w[5]),
                ("pdd_proj_out.5.bias", vec![96], &heads_b[5]),
            ],
        );
        std::fs::write(
            diff_tr.join("diffusion_pytorch_model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({
                "weight_map": {
                    "context_embedder.weight": "diffusion_pytorch_model-00001-of-00001.safetensors"
                }
            }))
            .unwrap(),
        )
        .unwrap();
        std::fs::write(
            diff_tr.join("config.json"),
            serde_json::to_vec(&serde_json::json!({
                "num_layers": 1,
                "rope_inv_freq_len": rope_dim,
            }))
            .unwrap(),
        )
        .unwrap();

        let text = Tensor::<2>::from_data(TensorData::new(det_vec(5 * text_dim, 90, 0.5), [5, text_dim]), &dev);
        let img = Tensor::<5>::from_data(TensorData::new(det_vec(24 * 4 * 4, 91, 0.5), [1, 24, 1, 4, 4]), &dev);
        let layout = Layout::new_image(5, 4, 4, &[]).unwrap();
        let tags = vec![1usize; 5];

        let mut r_comfy = DitRunner::load(&comfy_path, DType::F32, false, &dev).unwrap();
        let mut r_off_res = DitRunner::load(&off_root, DType::F32, false, &dev).unwrap();
        let mut r_diff_res = DitRunner::load(&diff_tr, DType::F32, false, &dev).unwrap();
        let mut r_diff_str = DitRunner::load(&diff_tr, DType::F32, true, &dev).unwrap();

        // Exact knot `sigma = 0.75` (`t = 0.25 = 256 / 1024`) has zero curve-table interpolation error!
        let y_comfy = r_comfy
            .forward_image(
                img.clone(),
                text.clone(),
                &layout,
                DEFAULT_PDD_SIGMAS[3],
                DEFAULT_PDD_SIGMAS[5],
                &DEFAULT_PDD_SIGMAS,
                None,
                Some(&tags),
            )
            .unwrap();
        let y_off = r_off_res
            .forward_image(
                img.clone(),
                text.clone(),
                &layout,
                DEFAULT_PDD_SIGMAS[3],
                DEFAULT_PDD_SIGMAS[5],
                &DEFAULT_PDD_SIGMAS,
                None,
                Some(&tags),
            )
            .unwrap();
        let y_diff_res = r_diff_res
            .forward_image(
                img.clone(),
                text.clone(),
                &layout,
                DEFAULT_PDD_SIGMAS[3],
                DEFAULT_PDD_SIGMAS[5],
                &DEFAULT_PDD_SIGMAS,
                None,
                Some(&tags),
            )
            .unwrap();
        let y_diff_str = r_diff_str
            .forward_image(
                img,
                text,
                &layout,
                DEFAULT_PDD_SIGMAS[3],
                DEFAULT_PDD_SIGMAS[5],
                &DEFAULT_PDD_SIGMAS,
                None,
                Some(&tags),
            )
            .unwrap();

        let m_off = crate::io::compare(&y_off, &y_comfy).unwrap();
        let m_diff = crate::io::compare(&y_diff_res, &y_comfy).unwrap();
        let m_str = crate::io::compare(&y_diff_str, &y_diff_res).unwrap();
        assert!(m_off.max_abs < 1e-4 && m_off.cosine > 0.999999, "official vs comfy: {m_off:?}");
        assert!(m_diff.max_abs < 1e-4 && m_diff.cosine > 0.999999, "diffusers vs comfy: {m_diff:?}");
        assert!(m_str.max_abs < 1e-5, "diffusers stream vs resident: {m_str:?}");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn hyperflow_h3_flash_diffusers_lowrank_two_time_matches_gguf_resident_and_streamed() {
        let dev = device();
        let tmp = std::env::temp_dir().join(format!("neptune_hyperflow_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let text_dim = 256usize;
        let hidden = 256usize;
        let attn_dim = 256usize;
        let head_dim = 128usize;
        let ffn_dim = 512usize;
        let rank = 256usize;
        let rope_dim = 16usize;
        let adaln_rank = 16usize;
        let freq_dim = 256usize;
        let te_hidden = 128usize;

        let cond_w = det_vec(hidden * text_dim, 101, 0.08);
        let cond_b = det_vec(hidden, 102, 0.03);
        let vp_w = det_vec(hidden * 96, 103, 0.08);
        let vp_b = det_vec(hidden, 104, 0.03);
        let ap_w = det_vec(hidden * 32, 105, 0.08);
        let ap_b = det_vec(hidden, 106, 0.03);
        let inv_freq: Vec<f32> = (0..rope_dim)
            .map(|j| 10_000.0f32.powf(-((2 * j) as f32) / (2 * rope_dim) as f32))
            .collect();

        let te_in_w = det_vec(te_hidden * freq_dim, 107, 0.1);
        let te_in_b = det_vec(te_hidden, 108, 0.04);
        let te_out_w = det_vec(adaln_rank * te_hidden, 109, 0.1);
        let te_out_b = det_vec(adaln_rank, 110, 0.04);
        let ete_in_w = det_vec(te_hidden * freq_dim, 111, 0.1);
        let ete_in_b = det_vec(te_hidden, 112, 0.04);
        let ete_out_w = det_vec(adaln_rank * te_hidden, 113, 0.1);
        let ete_out_b = det_vec(adaln_rank, 114, 0.04);

        let ref_n1 = det_vec(hidden, 120, 1.0);
        let ref_q = det_vec(attn_dim * hidden, 121, 0.06);
        let ref_k = det_vec(attn_dim * hidden, 122, 0.06);
        let ref_v = det_vec(attn_dim * hidden, 123, 0.06);
        let ref_qkv = [ref_q.as_slice(), ref_k.as_slice(), ref_v.as_slice()].concat();
        let ref_qn = det_vec(head_dim, 124, 1.0);
        let ref_kn = det_vec(head_dim, 125, 1.0);
        let ref_o = det_vec(hidden * attn_dim, 126, 0.06);
        let ref_n2 = det_vec(hidden, 127, 1.0);
        let ref_fc1 = det_vec(2 * ffn_dim * hidden, 128, 0.06);
        let ref_fc2 = det_vec(hidden * ffn_dim, 129, 0.06);
        let ref_fn = det_vec(hidden, 130, 1.0);

        // Active block 0 (dense)
        let b0_ad_w = det_vec(18 * hidden * adaln_rank, 140, 0.05);
        let b0_ad_b = det_vec(18 * hidden, 141, 0.02);
        let b0_n1 = det_vec(hidden, 142, 1.0);
        let b0_q = det_vec(attn_dim * hidden, 143, 0.06);
        let b0_k = det_vec(attn_dim * hidden, 144, 0.06);
        let b0_v = det_vec(attn_dim * hidden, 145, 0.06);
        let b0_qkv = [b0_q.as_slice(), b0_k.as_slice(), b0_v.as_slice()].concat();
        let b0_qn = det_vec(head_dim, 146, 1.0);
        let b0_kn = det_vec(head_dim, 147, 1.0);
        let b0_o = det_vec(hidden * attn_dim, 148, 0.06);
        let b0_n2 = det_vec(hidden, 149, 1.0);
        let b0_fc1 = det_vec(2 * ffn_dim * hidden, 150, 0.06);
        let b0_fc2 = det_vec(hidden * ffn_dim, 151, 0.06);

        // Raw block 1 is DROPPED; raw block 2 -> compact block 1 (low-rank factorized!)
        let b2_ad_w = det_vec(18 * hidden * adaln_rank, 160, 0.05);
        let b2_ad_b = det_vec(18 * hidden, 161, 0.02);
        let b2_n1 = det_vec(hidden, 162, 1.0);
        let b2_qd = det_vec(rank * hidden, 163, 0.06);
        let b2_qu = det_vec(attn_dim * rank, 164, 0.06);
        let b2_kd = det_vec(rank * hidden, 165, 0.06);
        let b2_ku = det_vec(attn_dim * rank, 166, 0.06);
        let b2_vd = det_vec(rank * hidden, 167, 0.06);
        let b2_vu = det_vec(attn_dim * rank, 168, 0.06);
        let b2_qn = det_vec(head_dim, 169, 1.0);
        let b2_kn = det_vec(head_dim, 170, 1.0);
        let b2_od = det_vec(rank * attn_dim, 171, 0.06);
        let b2_ou = det_vec(hidden * rank, 172, 0.06);
        let b2_n2 = det_vec(hidden, 173, 1.0);
        let b2_f1d = det_vec(rank * hidden, 174, 0.06);
        let b2_f1u = det_vec(2 * ffn_dim * rank, 175, 0.06);
        let b2_f2d = det_vec(rank * ffn_dim, 176, 0.06);
        let b2_f2u = det_vec(hidden * rank, 177, 0.06);

        let fl_ad_w = det_vec(2 * hidden * adaln_rank, 180, 0.05);
        let fl_ad_b = det_vec(2 * hidden, 181, 0.02);
        let fl_n = det_vec(hidden, 182, 1.0);
        let vo_w = det_vec(96 * hidden, 183, 0.06);
        let vo_b = det_vec(96, 184, 0.03);
        let ao_w = det_vec(32 * hidden, 185, 0.06);
        let ao_b = det_vec(32, 186, 0.03);

        // 1. Diffusers HyperFlow directory (`dropped_blocks: [1]`)
        let hf_diff_dir = tmp.join("fl2va_bf16");
        let ref_fc1_diff = swap_halves_f32(&ref_fc1);
        let b0_fc1_diff = swap_halves_f32(&b0_fc1);
        let b2_f1u_diff = swap_halves_f32(&b2_f1u);
        write_safetensors_file(
            &hf_diff_dir.join("diffusion_pytorch_model-00001-of-00001.safetensors"),
            &[
                ("context_embedder.weight", vec![hidden, text_dim], &cond_w),
                ("context_embedder.bias", vec![hidden], &cond_b),
                ("proj_in.weight", vec![hidden, 96], &vp_w),
                ("proj_in.bias", vec![hidden], &vp_b),
                ("audio_proj_in.weight", vec![hidden, 32], &ap_w),
                ("audio_proj_in.bias", vec![hidden], &ap_b),
                ("time_embedder.linear_1.weight", vec![te_hidden, freq_dim], &te_in_w),
                ("time_embedder.linear_1.bias", vec![te_hidden], &te_in_b),
                ("time_embedder.linear_2.weight", vec![adaln_rank, te_hidden], &te_out_w),
                ("time_embedder.linear_2.bias", vec![adaln_rank], &te_out_b),
                ("endpoint_time_embedder.linear_1.weight", vec![te_hidden, freq_dim], &ete_in_w),
                ("endpoint_time_embedder.linear_1.bias", vec![te_hidden], &ete_in_b),
                ("endpoint_time_embedder.linear_2.weight", vec![adaln_rank, te_hidden], &ete_out_w),
                ("endpoint_time_embedder.linear_2.bias", vec![adaln_rank], &ete_out_b),
                ("token_refiner.refiner_blocks.0.norm1.weight", vec![hidden], &ref_n1),
                ("token_refiner.refiner_blocks.0.attn.to_q.weight", vec![attn_dim, hidden], &ref_q),
                ("token_refiner.refiner_blocks.0.attn.to_k.weight", vec![attn_dim, hidden], &ref_k),
                ("token_refiner.refiner_blocks.0.attn.to_v.weight", vec![attn_dim, hidden], &ref_v),
                ("token_refiner.refiner_blocks.0.attn.norm_q.weight", vec![head_dim], &ref_qn),
                ("token_refiner.refiner_blocks.0.attn.norm_k.weight", vec![head_dim], &ref_kn),
                ("token_refiner.refiner_blocks.0.attn.to_out.0.weight", vec![hidden, attn_dim], &ref_o),
                ("token_refiner.refiner_blocks.0.norm2.weight", vec![hidden], &ref_n2),
                ("token_refiner.refiner_blocks.0.ff.net.0.proj.weight", vec![2 * ffn_dim, hidden], &ref_fc1_diff),
                ("token_refiner.refiner_blocks.0.ff.net.2.weight", vec![hidden, ffn_dim], &ref_fc2),
                ("token_refiner.final_norm.weight", vec![hidden], &ref_fn),
                ("transformer_blocks.0.adaln_proj.linear.weight", vec![18 * hidden, adaln_rank], &b0_ad_w),
                ("transformer_blocks.0.adaln_proj.linear.bias", vec![18 * hidden], &b0_ad_b),
                ("transformer_blocks.0.norm1.weight", vec![hidden], &b0_n1),
                ("transformer_blocks.0.attn.to_q.weight", vec![attn_dim, hidden], &b0_q),
                ("transformer_blocks.0.attn.to_k.weight", vec![attn_dim, hidden], &b0_k),
                ("transformer_blocks.0.attn.to_v.weight", vec![attn_dim, hidden], &b0_v),
                ("transformer_blocks.0.attn.norm_q.weight", vec![head_dim], &b0_qn),
                ("transformer_blocks.0.attn.norm_k.weight", vec![head_dim], &b0_kn),
                ("transformer_blocks.0.attn.to_out.0.weight", vec![hidden, attn_dim], &b0_o),
                ("transformer_blocks.0.norm2.weight", vec![hidden], &b0_n2),
                ("transformer_blocks.0.ff.net.0.proj.weight", vec![2 * ffn_dim, hidden], &b0_fc1_diff),
                ("transformer_blocks.0.ff.net.2.weight", vec![hidden, ffn_dim], &b0_fc2),
                // Dropped block 1 stub (must be ignored)
                ("transformer_blocks.1.norm1.weight", vec![hidden], &b0_n1),
                // Active block 2 (low-rank, compacted to blocks.1)
                ("transformer_blocks.2.adaln_proj.linear.weight", vec![18 * hidden, adaln_rank], &b2_ad_w),
                ("transformer_blocks.2.adaln_proj.linear.bias", vec![18 * hidden], &b2_ad_b),
                ("transformer_blocks.2.norm1.weight", vec![hidden], &b2_n1),
                ("transformer_blocks.2.attn.to_q.down.weight", vec![rank, hidden], &b2_qd),
                ("transformer_blocks.2.attn.to_q.up.weight", vec![attn_dim, rank], &b2_qu),
                ("transformer_blocks.2.attn.to_k.down.weight", vec![rank, hidden], &b2_kd),
                ("transformer_blocks.2.attn.to_k.up.weight", vec![attn_dim, rank], &b2_ku),
                ("transformer_blocks.2.attn.to_v.down.weight", vec![rank, hidden], &b2_vd),
                ("transformer_blocks.2.attn.to_v.up.weight", vec![attn_dim, rank], &b2_vu),
                ("transformer_blocks.2.attn.norm_q.weight", vec![head_dim], &b2_qn),
                ("transformer_blocks.2.attn.norm_k.weight", vec![head_dim], &b2_kn),
                ("transformer_blocks.2.attn.to_out.0.down.weight", vec![rank, attn_dim], &b2_od),
                ("transformer_blocks.2.attn.to_out.0.up.weight", vec![hidden, rank], &b2_ou),
                ("transformer_blocks.2.norm2.weight", vec![hidden], &b2_n2),
                ("transformer_blocks.2.ff.net.0.proj.down.weight", vec![rank, hidden], &b2_f1d),
                ("transformer_blocks.2.ff.net.0.proj.up.weight", vec![2 * ffn_dim, rank], &b2_f1u_diff),
                ("transformer_blocks.2.ff.net.2.down.weight", vec![rank, ffn_dim], &b2_f2d),
                ("transformer_blocks.2.ff.net.2.up.weight", vec![hidden, rank], &b2_f2u),
                ("norm_out.linear.weight", vec![2 * hidden, adaln_rank], &fl_ad_w),
                ("norm_out.linear.bias", vec![2 * hidden], &fl_ad_b),
                ("norm_out.norm.weight", vec![hidden], &fl_n),
                ("proj_out.weight", vec![96, hidden], &vo_w),
                ("proj_out.bias", vec![96], &vo_b),
                ("audio_proj_out.weight", vec![32, hidden], &ao_w),
                ("audio_proj_out.bias", vec![32], &ao_b),
            ],
        );
        std::fs::write(
            hf_diff_dir.join("diffusion_pytorch_model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({
                "weight_map": {
                    "context_embedder.weight": "diffusion_pytorch_model-00001-of-00001.safetensors"
                }
            }))
            .unwrap(),
        )
        .unwrap();
        std::fs::write(
            hf_diff_dir.join("config.json"),
            serde_json::to_vec(&serde_json::json!({
                "num_layers": 3,
                "dropped_blocks": [1],
                "rope_inv_freq_len": rope_dim,
                "hyperflow_gate": 0.25,
            }))
            .unwrap(),
        )
        .unwrap();

        // 2. GGUF v3 HyperFlow file (Q8_0 quantized projections + F32 norms/time_embedders)
        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let gguf_path = tmp.join("hyperflow_flash.gguf");
        write_gguf_v3_file(
            &gguf_path,
            &[
                ("condition_proj.weight", vec![hidden, text_dim], 8, quantize_q8_0(&cond_w)),
                ("condition_proj.bias", vec![hidden], 0, f32_bytes(&cond_b)),
                ("video_patch_proj.weight", vec![hidden, 96], 0, f32_bytes(&vp_w)),
                ("video_patch_proj.bias", vec![hidden], 0, f32_bytes(&vp_b)),
                ("audio_patch_proj.weight", vec![hidden, 32], 0, f32_bytes(&ap_w)),
                ("audio_patch_proj.bias", vec![hidden], 0, f32_bytes(&ap_b)),
                ("rope.inv_freq", vec![rope_dim], 0, f32_bytes(&inv_freq)),
                ("hyperflow_gate", vec![1], 0, f32_bytes(&[0.25f32])),
                ("hyperflow_sigmas", vec![7], 0, f32_bytes(&HYPERFLOW_SIGMAS_6)),
                ("time_embedder.proj_in.weight", vec![te_hidden, freq_dim], 0, f32_bytes(&te_in_w)),
                ("time_embedder.proj_in.bias", vec![te_hidden], 0, f32_bytes(&te_in_b)),
                ("time_embedder.proj_out.weight", vec![adaln_rank, te_hidden], 0, f32_bytes(&te_out_w)),
                ("time_embedder.proj_out.bias", vec![adaln_rank], 0, f32_bytes(&te_out_b)),
                ("endpoint_time_embedder.proj_in.weight", vec![te_hidden, freq_dim], 0, f32_bytes(&ete_in_w)),
                ("endpoint_time_embedder.proj_in.bias", vec![te_hidden], 0, f32_bytes(&ete_in_b)),
                ("endpoint_time_embedder.proj_out.weight", vec![adaln_rank, te_hidden], 0, f32_bytes(&ete_out_w)),
                ("endpoint_time_embedder.proj_out.bias", vec![adaln_rank], 0, f32_bytes(&ete_out_b)),
                ("token_refiner.blocks.0.norm1.weight", vec![hidden], 0, f32_bytes(&ref_n1)),
                ("token_refiner.blocks.0.attn.qkv_proj.weight", vec![3 * attn_dim, hidden], 8, quantize_q8_0(&ref_qkv)),
                ("token_refiner.blocks.0.attn.q_norm.weight", vec![head_dim], 0, f32_bytes(&ref_qn)),
                ("token_refiner.blocks.0.attn.k_norm.weight", vec![head_dim], 0, f32_bytes(&ref_kn)),
                ("token_refiner.blocks.0.attn.out_proj.weight", vec![hidden, attn_dim], 8, quantize_q8_0(&ref_o)),
                ("token_refiner.blocks.0.norm2.weight", vec![hidden], 0, f32_bytes(&ref_n2)),
                ("token_refiner.blocks.0.mlp.fc1.weight", vec![2 * ffn_dim, hidden], 8, quantize_q8_0(&ref_fc1)),
                ("token_refiner.blocks.0.mlp.fc2.weight", vec![hidden, ffn_dim], 8, quantize_q8_0(&ref_fc2)),
                ("token_refiner.final_norm.weight", vec![hidden], 0, f32_bytes(&ref_fn)),
                ("blocks.0.adaln_proj.linear.weight", vec![18 * hidden, adaln_rank], 0, f32_bytes(&b0_ad_w)),
                ("blocks.0.adaln_proj.linear.bias", vec![18 * hidden], 0, f32_bytes(&b0_ad_b)),
                ("blocks.0.norm1.weight", vec![hidden], 0, f32_bytes(&b0_n1)),
                ("blocks.0.attn.qkv_proj.weight", vec![3 * attn_dim, hidden], 8, quantize_q8_0(&b0_qkv)),
                ("blocks.0.attn.q_norm.weight", vec![head_dim], 0, f32_bytes(&b0_qn)),
                ("blocks.0.attn.k_norm.weight", vec![head_dim], 0, f32_bytes(&b0_kn)),
                ("blocks.0.attn.out_proj.weight", vec![hidden, attn_dim], 8, quantize_q8_0(&b0_o)),
                ("blocks.0.norm2.weight", vec![hidden], 0, f32_bytes(&b0_n2)),
                ("blocks.0.mlp.fc1.weight", vec![2 * ffn_dim, hidden], 8, quantize_q8_0(&b0_fc1)),
                ("blocks.0.mlp.fc2.weight", vec![hidden, ffn_dim], 8, quantize_q8_0(&b0_fc2)),
                ("blocks.1.adaln_proj.linear.weight", vec![18 * hidden, adaln_rank], 0, f32_bytes(&b2_ad_w)),
                ("blocks.1.adaln_proj.linear.bias", vec![18 * hidden], 0, f32_bytes(&b2_ad_b)),
                ("blocks.1.norm1.weight", vec![hidden], 0, f32_bytes(&b2_n1)),
                ("blocks.1.attn.q_proj.down.weight", vec![rank, hidden], 8, quantize_q8_0(&b2_qd)),
                ("blocks.1.attn.q_proj.up.weight", vec![attn_dim, rank], 8, quantize_q8_0(&b2_qu)),
                ("blocks.1.attn.k_proj.down.weight", vec![rank, hidden], 8, quantize_q8_0(&b2_kd)),
                ("blocks.1.attn.k_proj.up.weight", vec![attn_dim, rank], 8, quantize_q8_0(&b2_ku)),
                ("blocks.1.attn.v_proj.down.weight", vec![rank, hidden], 8, quantize_q8_0(&b2_vd)),
                ("blocks.1.attn.v_proj.up.weight", vec![attn_dim, rank], 8, quantize_q8_0(&b2_vu)),
                ("blocks.1.attn.q_norm.weight", vec![head_dim], 0, f32_bytes(&b2_qn)),
                ("blocks.1.attn.k_norm.weight", vec![head_dim], 0, f32_bytes(&b2_kn)),
                ("blocks.1.attn.out_proj.down.weight", vec![rank, attn_dim], 8, quantize_q8_0(&b2_od)),
                ("blocks.1.attn.out_proj.up.weight", vec![hidden, rank], 8, quantize_q8_0(&b2_ou)),
                ("blocks.1.norm2.weight", vec![hidden], 0, f32_bytes(&b2_n2)),
                ("blocks.1.mlp.fc1.down.weight", vec![rank, hidden], 8, quantize_q8_0(&b2_f1d)),
                ("blocks.1.mlp.fc1.up.weight", vec![2 * ffn_dim, rank], 8, quantize_q8_0(&b2_f1u)),
                ("blocks.1.mlp.fc2.down.weight", vec![rank, ffn_dim], 8, quantize_q8_0(&b2_f2d)),
                ("blocks.1.mlp.fc2.up.weight", vec![hidden, rank], 8, quantize_q8_0(&b2_f2u)),
                ("final_layer.adaln_proj.linear.weight", vec![2 * hidden, adaln_rank], 0, f32_bytes(&fl_ad_w)),
                ("final_layer.adaln_proj.linear.bias", vec![2 * hidden], 0, f32_bytes(&fl_ad_b)),
                ("final_layer.norm.weight", vec![hidden], 0, f32_bytes(&fl_n)),
                ("final_layer.video_out.weight", vec![96, hidden], 0, f32_bytes(&vo_w)),
                ("final_layer.video_out.bias", vec![96], 0, f32_bytes(&vo_b)),
                ("final_layer.audio_out.weight", vec![32, hidden], 0, f32_bytes(&ao_w)),
                ("final_layer.audio_out.bias", vec![32], 0, f32_bytes(&ao_b)),
            ],
        );

        let text = Tensor::<2>::from_data(TensorData::new(det_vec(6 * text_dim, 201, 0.5), [6, text_dim]), &dev);
        let video = Tensor::<5>::from_data(TensorData::new(det_vec(24 * 2 * 4 * 4, 202, 0.5), [1, 24, 2, 4, 4]), &dev);
        let audio = Tensor::<4>::from_data(TensorData::new(det_vec(32 * 2 * 8, 203, 0.5), [1, 32, 2, 8]), &dev);
        let layout = Layout::new(6, 2, 4, 4, 8, &[Condition::FirstFrame]).unwrap();
        let v_cond = Tensor::<2>::from_data(TensorData::new(det_vec(4 * 96, 204, 0.5), [4, 96]), &dev);
        let tags = vec![1usize; 6];

        let mut r_diff = DitRunner::load(&hf_diff_dir, DType::F32, false, &dev).unwrap();
        assert_eq!(r_diff.config.dit_layers, 2);
        assert!(r_diff.config.two_time);
        let (_, vs, as_) = r_diff.config.av_schedules(0).unwrap();
        assert_eq!(vs.len(), 7);
        // Step 0 check: tv == ta == 0.0, yet rv != ra so video and audio get distinct rows!
        let (pairs0, _, vr0, ar0) = layout
            .timesteps_two_time(vs[0], as_[0], vs[1], as_[1], Some(&tags))
            .unwrap();
        assert_ne!(vr0, ar0, "step 0 (tv=ta=0, rv!=ra) must keep separate rows: {pairs0:?}");

        let (v_diff, a_diff) = r_diff
            .forward_step(
                video.clone(),
                audio.clone(),
                text.clone(),
                &layout,
                [vs[2], as_[2]],
                [vs[3], as_[3]],
                Some(v_cond.clone()),
                None,
                Some(&tags),
            )
            .unwrap();

        // Confirm endpoint `sigmas_next` genuinely affects output!
        let (v_same_end, _) = r_diff
            .forward_step(
                video.clone(),
                audio.clone(),
                text.clone(),
                &layout,
                [vs[2], as_[2]],
                [vs[2], as_[2]],
                Some(v_cond.clone()),
                None,
                Some(&tags),
            )
            .unwrap();
        assert!(crate::io::compare(&v_diff, &v_same_end).unwrap().max_abs > 1e-5);

        let mut r_gguf_res = DitRunner::load(&gguf_path, DType::BF16, false, &dev).unwrap();
        let mut r_gguf_str = DitRunner::load(&gguf_path, DType::BF16, true, &dev).unwrap();
        let (v_gg_res, a_gg_res) = r_gguf_res
            .forward_step(
                video.clone(),
                audio.clone(),
                text.clone(),
                &layout,
                [vs[2], as_[2]],
                [vs[3], as_[3]],
                Some(v_cond.clone()),
                None,
                Some(&tags),
            )
            .unwrap();
        let (v_gg_str, a_gg_str) = r_gguf_str
            .forward_step(
                video,
                audio,
                text,
                &layout,
                [vs[2], as_[2]],
                [vs[3], as_[3]],
                Some(v_cond),
                None,
                Some(&tags),
            )
            .unwrap();

        let m_gg_mode = crate::io::compare(&v_gg_res, &v_gg_str).unwrap();
        let m_gg_v = crate::io::compare(&v_gg_res, &v_diff).unwrap();
        let m_gg_a = crate::io::compare(&a_gg_res, &a_diff).unwrap();
        let m_gg_a_mode = crate::io::compare(&a_gg_res, &a_gg_str).unwrap();
        assert!(m_gg_mode.max_abs < 1e-4 && m_gg_a_mode.max_abs < 1e-4);
        assert!(m_gg_v.cosine > 0.999 && m_gg_v.relative_l2 < 0.03, "gguf vs f32 video: {m_gg_v:?}");
        assert!(m_gg_a.cosine > 0.999 && m_gg_a.relative_l2 < 0.03, "gguf vs f32 audio: {m_gg_a:?}");

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
