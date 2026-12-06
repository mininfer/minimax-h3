//! MiniMax H3 joint audio-video and image generation runtime on Burn and Apple Metal.
//!
//! `minimax_h3` implements end-to-end multimodal conditioning, Diffusion Transformer (DiT)
//! flow-matching inference, visual/audio variational autoencoders, CLI tooling, and the native
//! Slint desktop Studio application on top of Burn, [`custom_linear`] Metal 4 kernels, and
//! optional `mini-neptune` algebraic `Fusion` compilation.
//!
//! # 1. Supported Model Families & Checkpoint Formats
//!
//! ## Model Families
//!
//! | `family` value | Model Architecture | Modalities & Conditioning | Sampler / Schedule |
//! | :--- | :--- | :--- | :--- |
//! | `"fl2va"` *(default)* | **MiniMax H3 FL2VA** (14B pruned or 27B full) & **HyperFlow H3 Flash 14B** | Text-to-video+audio, optional `first_frame` and/or `last_frame` keyframes | Official dual-schedule Euler (`1-time`), or `HyperFlow` two-time `(t_cur, r_end)` dual-schedule Euler (`4`/`6`/`8` steps) |
//! | `"ref2va"` | **MiniMax H3 Ref2VA** (14B pruned or 27B full) & **HyperFlow H3 Flash 14B** | Up to 12 references: `<= 9` images, `<= 3` audio streams, `<= 3` videos + prompt | Official dual-schedule Euler or `HyperFlow` two-time `(t_cur, r_end)` Euler |
//! | `"image"` | **MiniMax-H3-Image** | Single-stream text-to-image and multi-reference image editing (`<= 16` reference images) | Piecewise-Defined Denoising (PDD) multi-head delta Euler ([`dit::pdd_sample_sigmas`]) |
//!
//! All families share the **Qwen3-VL 32B** multimodal prompt encoder ([`qwen3_vl_dense`]); video
//! modes pair the causal 3D [`visual_vae::VideoVae`] (`16x16` spatial, `17 -> 5` causal temporal)
//! with the 32 kHz stereo DAC + BigVGAN [`audio_vae::AudioVae`] (40 Hz latent rate), while image
//! mode uses the 2D [`visual_vae::ImageVae`] (with fallback to `video_vae` when `image_vae` is
//! unset).
//!
//! ## Checkpoint Formats
//!
//! [`dit::DitRunner`], [`qwen3_vl_dense`], and [`model_store`] load weights directly without prior
//! offline conversion:
//! - **Single-file SafeTensors (`.safetensors`)**: Memory-mapped via
//!   [`model_store::MmapSafetensorsStore`] (`BF16`, `F16`, or `F32`), supporting optional sidecar
//!   `<stem>.config.json` Burn [`dit::DitConfig`] overrides.
//! - **Multi-shard & Diffusers SafeTensors directories**: Resolves `model.safetensors.index.json`,
//!   `diffusion_pytorch_model.safetensors.index.json`, `transformer/`, and
//!   `transformer_diffusers/` layouts. Automatically compacts `dropped_blocks`, swaps Diffusers
//!   `[value; gate]` SwiGLU weights into `[gate; up]` order, synthesizes `rope.inv_freq` /
//!   `hyperflow_gate` from `config.json`, and converts `pdd_proj_out.{0..P-1}` or official
//!   `pdd_fused_heads.safetensors` (`+ pdd_config.json`) into stacked delta weights
//!   `[H_0, H_1 - H_0, ...]`.
//! - **Quantized GGUF v3 (`.gguf`)**: Memory-mapped via [`gguf::GgufStore`] supporting `F32`,
//!   `F16`, `BF16`, legacy quants (`Q5_0`, `Q8_0`), and K-quants (`Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`,
//!   `Q6_K`), including Comfy-GGUF `comfy.gguf.orig_shape.*` metadata and `"model.diffusion_model."`
//!   prefix stripping.
//!
//! # 2. Cargo Feature Flags & Environment Variables
//!
//! ## Cargo Features
//!
//! Both features are enabled in `default = ["ui", "neptune"]`:
//! - **`ui`**: Compiles the native Slint desktop Studio UI ([`studio`]) and native file dialogs.
//!   Build headless CLI binaries with `cargo build --release -p minimax_h3 --no-default-features --features neptune`.
//! - **`neptune`**: Links `mini-neptune` and registers its cross-reduction algebraic fuser on
//!   Burn's `Fusion` backend during the first call to [`device()`].
//!
//! ## Environment Variables
//!
//! | Variable | Read By | Behavior |
//! | :--- | :--- | :--- |
//! | `MINIMAX_NO_NEPTUNE` | [`device()`] | When set to any value, skips `mini_neptune::install()` even if compiled with the `neptune` feature. |
//! | `MINIMAX_H3_FFMPEG` | [`media::ffmpeg`] | Explicit path to the `ffmpeg` binary used for image/video/audio decoding, PNG output, and MP4 muxing. |
//! | `NEPTUNE_H3_FFMPEG` | [`media::ffmpeg`] | Secondary fallback `ffmpeg` binary path checked when `MINIMAX_H3_FFMPEG` is unset. |
//! | `MINIMAX_RESIDENCY_BLOCKS` | [`dit::DitRunner`] | Maximum number of leading DiT transformer block slabs wired into the Metal `MTLResidencySet` when `stream_weights` is `false` (defaults to `36` for SafeTensors and `50` for GGUF). |
//! | `HOME` | [`studio`], [`pipeline::Generate::read_json`] | Base directory for `~/` model path expansion, Studio state (`~/.local/share/minimax-h3-studio`), and checkpoint discovery (`~/ComfyUI/models`). |
//!
//! The Python benchmark runner reads model and asset paths from each fixed case JSON.
//! `COMFYUI_ROOT` selects the checkout used to prepare ComfyUI references.
//!
//! # 3. Generation JSON Request Reference
//!
//! [`pipeline::Generate::read_json`] deserializes a JSON file and expands leading `~/` prefixes on
//! the six checkpoint/tokenizer path fields (`dit`, `video_vae`, `image_vae`, `audio_vae`,
//! `text_encoder`, and `tokenizer`). Other path fields (`output`, `text`, `noise`, and
//! `conditions[*].path`) are resolved as standard relative or absolute filesystem paths.
//!
//! ## Request Fields ([`pipeline::Generate`])
//!
//! - `family`: `"fl2va"` (default), `"ref2va"`, or `"image"`.
//! - `dit`: Path to the DiT `.safetensors` file, sharded directory / `.index.json`, or `.gguf` file.
//! - `video_vae` / `audio_vae`: SafeTensors paths for [`visual_vae::VideoVae`] and [`audio_vae::AudioVae`].
//! - `image_vae`: Optional SafeTensors path/directory for [`visual_vae::ImageVae`] (falls back to `video_vae` in `"image"` mode).
//! - `text_encoder` & `tokenizer`: Qwen3-VL 32B weights (`.gguf` or `.safetensors`) and `tokenizer.json` (required unless `text` is supplied).
//! - `text`: Optional pre-encoded `[seq_len, 5120]` `F32` `.safetensors` file (`"output"` tensor) for text-only requests (`conditions` must be empty).
//! - `prompt`: Prompt string describing the scene; reference conditions are addressed inline via tags (see below).
//! - `conditions`: Array of tagged [`conditioning::Input`] objects (`first_frame`, `last_frame`, `image`, `audio`, `video`).
//! - `width`, `height`: Output pixel dimensions, both positive multiples of `32` (`0` in `"image"` mode inherits `default_canvas`: the first reference image's VAE canvas, or `2048x2048`).
//! - `frames`: Target video frame count at 24 fps, snapped up to `17k + 5` (`>= 5`, e.g. `5`, `22`, `39`, `56`, `73`, `90`, `107`, `124`) via [`pipeline::align_frames`].
//! - `steps`: Number of sigma grid points (`steps - 1` denoiser evaluations; `0` uses the checkpoint's built-in default schedule, otherwise `>= 2`).
//! - `seed`: `u64` seed for initial latent noise and reference visual latent augmentation.
//! - `dtype`: DiT compute dtype, `"f32"` (default) or `"bf16"` (AdaLN modulation I/O and all VAEs remain `F32`).
//! - `stream_weights`: `true` (default) streams DiT block weights per step to minimize peak memory; `false` stages blocks into resident [`custom_linear::SharedWeightSlab`]s wired via [`custom_linear::WeightResidencyGroup`] and prefetched across 4 CPU threads via [`custom_linear::SlabPrefetcher`].
//! - `save_intermediates`: Export noise, conditioning, final latents and decoded FP32 tensors for numerical comparison (default `false`).
//! - `trace_steps`: When `true`, writes per-step intermediate latents under `<output>/steps/`.
//! - `noise`: Optional directory providing deterministic `video.safetensors` + `audio.safetensors` (or `image.safetensors`) `"input"` latents.
//! - `output`: Destination directory receiving `request.json`, `output.mp4` (plus `preview.png`) or `output.png`, and `run.json`.
//!
//! ## Multimodal Prompt Tags & Media Invariants
//!
//! - **`"fl2va"`**: Up to one `{"kind": "first_frame", "path": "..."}` and/or one
//!   `{"kind": "last_frame", "path": "..."}` image, scaled to target `width x height` and bound in
//!   order to `` `<Picture 1>` ``, `` `<Picture 2>` ``.
//! - **`"ref2va"`**: At most 12 conditions total:
//!   - `{"kind": "image", "path": "...", "width": W, "height": H}`: Up to 9 images (`W`, `H` positive multiples of `32`), bound to `` `<Picture N>` `` (`1`-indexed across images).
//!   - `{"kind": "audio", "path": "..."}`: Up to 3 stereo 32 kHz audio streams (including video soundtracks), each at least **2 seconds** (`>= 64,000` samples, truncated at 15 seconds), bound to `` `<Audio N>` ``.
//!   - `{"kind": "video", "path": "...", "width": W, "height": H, "soundtrack": "..."}`: Up to 3 videos (`W`, `H` positive multiples of `32`), at least **48 frames** (2.0 s at 24 fps), capped at 360 frames and trimmed down to `17k + 5`, bound to `` `<Video N>` `` (with optional `soundtrack` bound to the next `` `<Audio N>` ``).
//! - **`"image"` (`H3-Image`)**: Up to 16 `{"kind": "image", "path": "...", "width": 0, "height": 0}`
//!   entries (`0` auto-clamps short edge to `[1024, 2048]` mod `32` for `ImageVae` and `1024` for
//!   Qwen3-VL), referenced in prompt text as `Picture 1`, `Picture 2`, etc.
//!
//! ```json
//! {
//!   "family": "ref2va",
//!   "dit": "~/ComfyUI/models/diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors",
//!   "video_vae": "~/ComfyUI/models/vae/minimax_h3_video_vae_fp16.safetensors",
//!   "audio_vae": "~/ComfyUI/models/vae/minimax_h3_audio_vae_fp32.safetensors",
//!   "text_encoder": "~/ComfyUI/models/text_encoders/qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
//!   "tokenizer": "~/ComfyUI/models/text_encoders/qwen3vl_tokenizer/tokenizer.json",
//!   "prompt": "The red toy car from <Picture 1> rolls across oak wood to the rhythm of <Audio 1>.",
//!   "conditions": [
//!     { "kind": "image", "path": "assets/car.png", "width": 512, "height": 288 },
//!     { "kind": "audio", "path": "assets/rhythm.wav" }
//!   ],
//!   "width": 512,
//!   "height": 288,
//!   "frames": 73,
//!   "steps": 10,
//!   "seed": 42,
//!   "dtype": "bf16",
//!   "stream_weights": false,
//!   "output": "runs/ref_demo"
//! }
//! ```
//!
//! # 4. CLI Subcommands & Neptune Studio Reference
//!
//! Running `minimax_h3` with no arguments (or `minimax_h3 ui`) launches the **Neptune Studio**
//! Slint desktop app when built with the `ui` feature, persisting model slot settings and job
//! history in `~/.local/share/minimax-h3-studio`.
//!
//! | Subcommand | Purpose & Key Flags |
//! | :--- | :--- |
//! | `ui` | Launches the interactive Slint desktop Studio UI (`#[cfg(feature = "ui")]`, default when no subcommand is given). |
//! | `generate <request.json>` / `cli <request.json>` | Executes [`pipeline::generate`] from a JSON request file (`cli` is an exact alias of `generate`). |
//! | `test-load <path> [--hold]` | Loads a `.safetensors` DiT checkpoint via [`dit::Dit::load`], prints applied/unused/missing key counts, and optionally waits on stdin (`--hold`) for memory inspection. |
//! | `inspect <weights>` | Lists every tensor name, shape, and dtype (for `.safetensors`) in a `.safetensors` or `.gguf` checkpoint. |
//! | `check-kernels` | Runs a quick Metal sanity check over [`ops::softmax`], [`norm::RmsNorm`], `matmul`, and causal chunked [`ops::attention`]. |
//! | `encode-text` | Tokenizes `--prompt` with `--tokenizer` and encodes via `--weights` (`--dtype f32\|bf16\|f16`) into `--output` SafeTensors. |
//! | `refine` | Runs [`dit::DitRunner::refine`] (`--weights`, `--dtype`) on `--input` text SafeTensors, saves `--output`, and optionally checks parity against `--reference`. |
//! | `decode-audio` | Decodes `[1, 32, 2, T]` `"input"` latents via [`audio_vae::AudioVae::load_decoder`] into `[1, 2, samples]` `"output"` SafeTensors (optional `--reference` check). |
//! | `decode-video` | Decodes `[1, 24, T, H, W]` `"input"` latents via [`visual_vae::VideoVae::load_decoder`] into `[1, 3, frames, 16H, 16W]` `"output"` SafeTensors (optional `--reference` check). |
//! | `decode-image` | Decodes `[1, 24, 1, H, W]` `"input"` latents via [`visual_vae::ImageVae::load`] into `"output"` SafeTensors, optional `--png <file.png>`, and optional `--reference` check. |
//! | `component` | Runs an isolated `--kind <qwen\|vision\|audio-encode\|video-encode\|image-encode\|image-decode>` fixture pass from `--input` + `--weights` into `--output/` directory. |
//! | `mux` | Muxes `--pixels <pixels.safetensors>` and `--audio <audio.safetensors>` `"output"` tensors into `--output <file.mp4>` via [`pipeline::mux`]. |
//!
//! # 5. Module Architecture
//!
//! - [`pipeline`]: End-to-end `fl2va`, `ref2va`, and `H3-Image` request configuration ([`pipeline::Generate`]), Euler stepping, staged memory cleanup, and MP4 muxing.
//! - [`conditioning`]: Multimodal prompt & reference media preparation ([`conditioning::Input`], [`conditioning::prepare`], [`conditioning::prepare_image`]).
//! - [`layout`]: 1D multimodal sequence packing, 3D RoPE coordinates, alternating `5/3` vs `20/3` video temporal spans, and 1-time / 2-time AdaLN row deduplication ([`layout::Layout`]).
//! - [`dit`]: MiniMax H3 / HyperFlow / H3-Image Diffusion Transformer, `TokenRefiner`, PDD multi-head output layer, and streaming vs resident [`dit::DitRunner`].
//! - [`qwen3_vl_dense`]: Qwen3-VL 32B vision ViT (`DeepStack` + 2x2 merger) and GQA M-RoPE language model (`SafeTensors` & `GGUF`).
//! - [`visual_vae`]: Causal 3D [`visual_vae::VideoVae`] and 2D [`visual_vae::ImageVae`] (`Encoder3d`/`Encoder2d` + `VitDecoder` with spatial/temporal tiling).
//! - [`audio_vae`]: 32 kHz stereo DAC encoder, transformer bottleneck, and BigVGAN `Snake1d` / `AntiAlias1d` decoder ([`audio_vae::AudioVae`]).
//! - [`model_store`]: Single- and multi-shard memory-mapped SafeTensors [`model_store::MmapSafetensorsStore`], Diffusers/PDD key and weight adapters, and [`model_store::StoreProbe`].
//! - [`gguf`]: Memory-mapped GGUF v3 parser, parallel CPU block dequantizer, and Burn `ModuleStore` ([`gguf::GgufStore`]).
//! - [`norm`] & [`ops`]: Mixed-precision [`norm::RmsNorm`], [`norm::GroupNorm`], `LinearLayout::Col` helpers, RoPE, SwiGLU, and standard Burn attention.
//! - [`io`] & [`media`]: Finite-checked `F32` SafeTensors interchange, parity [`io::Metrics`], PNG `IHDR` probing, and `ffmpeg` media I/O.
//! - [`studio`]: Native Slint desktop Studio UI controller (`#[cfg(feature = "ui")]`).
//!
//! # Examples
//!
//! Pure-CPU sequence layout, frame grid alignment, and two-time `(t, r)` AdaLN row deduplication:
//!
//! ```
//! use minimax_h3::layout::{Condition, Layout};
//! use minimax_h3::pipeline::{align_frames, sigmas};
//!
//! // 49 requested frames snap up to 56 on the 17k + 5 VideoVAE grid (vt = 17 latent frames).
//! let frames = align_frames(49);
//! assert_eq!(frames, 56);
//! let vt = (frames - 5) / 17 * 5 + 2;
//! assert_eq!(vt, 17);
//!
//! let layout = Layout::new(12, vt, 18, 32, 93, &[Condition::FirstFrame]).unwrap();
//! let vs = sigmas(5, 3.0).unwrap();
//! let as_ = sigmas(5, 1.0).unwrap();
//!
//! // At Step 0 (vs[0] == as_[0] == 1.0, vs[1] != as_[1]), 2-time deduplication keeps
//! // video and audio on distinct AdaLN modulation rows.
//! let (pairs, segs, video_row, audio_row) =
//!     layout.timesteps_two_time(vs[0], as_[0], vs[1], as_[1], None).unwrap();
//! assert_ne!(video_row, audio_row);
//! assert_eq!(pairs.len(), 3); // video, audio, and clamped visual condition
//! assert_eq!(segs.len(), 4);  // Text, FirstFrame, Audio, Video
//! ```
//!
//! Running an end-to-end JSON generation request on Apple Metal:
//!
//! ```no_run
//! use minimax_h3::{device, pipeline};
//! use std::path::Path;
//!
//! let dev = device();
//! let req = pipeline::Generate::read_json(Path::new("request.json")).unwrap();
//! pipeline::generate(&req, &dev).unwrap();
//! ```

pub mod audio_vae;
pub mod conditioning;
pub mod dit;
pub mod gguf;
pub mod io;
pub mod kernels;
pub mod layout;
pub mod media;
pub mod model_store;
pub mod norm;
pub mod ops;
pub mod pipeline;
pub mod qwen3_vl_dense;
pub mod sampling;
#[cfg(feature = "ui")]
pub mod studio;
pub mod visual_vae;

pub use burn::module::{Module, Param};
pub use burn::tensor::{DType, Tensor, TensorData};

/// Burn dispatch device for the selected CubeCL runtime.
pub type Device = burn::tensor::Device;

/// Backend versions and the device actually selected for an inference report.
pub fn backend_name(device: &Device) -> String {
    format!("Burn 0.23.0-pre.3 / CubeCL 0.12.0-pre.3 {device:?}")
}

/// Checks softmax, RMSNorm, matrix multiplication and causal attention on the selected device.
///
/// # Errors
///
/// Returns an error if a readback fails or an output exceeds its tolerance.
pub fn check_kernels() -> anyhow::Result<String> {
    let dev = device();
    let x = Tensor::<2>::from_data([[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0]], &dev);
    let y = ops::softmax(x.clone());
    let v = y.try_into_data()?.try_to_vec::<f32>()?;
    anyhow::ensure!((v[2] - 0.66524096).abs() < 1e-5, "softmax mismatch: {v:?}");

    let norm = norm::RmsNorm::new(3, 1e-5, &dev);
    let n = norm.forward(x);
    let v = n.try_into_data()?.try_to_vec::<f32>()?;
    anyhow::ensure!(
        (v[0] - 1.0 / (14.0f32 / 3.0 + 1e-5).sqrt()).abs() < 1e-5,
        "RmsNorm mismatch: {v:?}"
    );

    let a = Tensor::<2>::from_data(TensorData::new(vec![1.0f32; 64], [8, 8]), &dev);
    anyhow::ensure!(
        (a.clone().matmul(a).try_into_data()?.try_to_vec::<f32>()?[0] - 8.0).abs() < 1e-5,
        "matmul mismatch"
    );

    let q = Tensor::<3>::zeros([2, 65, 8], &dev);
    let val = Tensor::<3>::ones([2, 65, 8], &dev);
    let attn = ops::attention(q.clone(), q, val, true)
        .try_into_data()?
        .try_to_vec::<f32>()?;
    anyhow::ensure!(
        attn.iter()
            .all(|x| x.is_finite() && (*x - 1.0).abs() < 1e-5),
        "causal chunked attention mismatch"
    );
    Ok(format!(
        "{} tensor operations verified.",
        backend_name(&dev)
    ))
}

/// Ensures the `mini-neptune` algebraic `Fusion` provider is registered for this process
/// (unless `MINIMAX_NO_NEPTUNE` is set), panicking on registration failure so dependency
/// mismatches never degrade silently, and returns whether `mini-neptune` is active.
pub fn ensure_neptune_installed() -> bool {
    #[cfg(feature = "neptune")]
    {
        static INSTALLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *INSTALLED.get_or_init(|| {
            if std::env::var_os("MINIMAX_NO_NEPTUNE").is_some() {
                return false;
            }
            mini_neptune::install()
                .expect("failed to register mini-neptune fusion provider with Burn");
            true
        })
    }
    #[cfg(not(feature = "neptune"))]
    {
        false
    }
}

/// Process-wide Burn fusion counters at the time the benchmark report is written.
pub fn neptune_stats() -> serde_json::Value {
    #[cfg(feature = "neptune")]
    {
        let stats = mini_neptune::stats();
        serde_json::json!({"installed": ensure_neptune_installed(), "fused_regions": stats.fused_regions, "fallback": stats.fallback, "loop_dispatches": stats.loop_dispatches, "matmul_calls": stats.matmul_calls, "reduce_calls": stats.reduce_calls})
    }
    #[cfg(not(feature = "neptune"))]
    serde_json::json!({"installed": false, "fused_regions": 0, "fallback": 0, "loop_dispatches": 0, "matmul_calls": 0, "reduce_calls": 0})
}

/// Returns the default CubeCL Burn [`Device`], installing the `mini-neptune` algebraic
/// `Fusion` fuser once per process unless `MINIMAX_NO_NEPTUNE` is set.
pub fn device() -> Device {
    let _ = ensure_neptune_installed();
    burn_dispatch::DispatchDevice::Cube(cubecl::Device::default()).into()
}

/// Synchronizes device execution (flushing any pending `Fusion` queue) without releasing CubeCL's memory pool.
///
/// # Errors
///
/// Returns an error if the underlying device queue fails to synchronize.
pub fn sync_only(dev: &Device) -> anyhow::Result<()> {
    dev.sync().map_err(|e| anyhow::anyhow!("{e}"))
}

/// Synchronizes device execution (flushing any pending `Fusion` queue) and releases unused device pool allocations.
///
/// # Errors
///
/// Returns an error if the underlying device queue fails to synchronize.
pub fn sync_and_cleanup(dev: &Device) -> anyhow::Result<()> {
    sync_only(dev)?;
    dev.memory_cleanup();
    Ok(())
}
