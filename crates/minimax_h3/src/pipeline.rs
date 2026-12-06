//! End-to-end MiniMax H3 generation pipeline (`fl2va`, `ref2va`, and `H3-Image`).
//!
//! Coordinates sequential model residency on Apple Silicon unified memory so Qwen3-VL 32B, the
//! 14B/27B DiT backbone, and the visual/audio VAEs never compete for GPU allocations simultaneously:
//! 1. **Conditioning (`H3_STAGE conditioning`)**: Runs [`crate::conditioning::prepare`] or
//!    [`crate::conditioning::prepare_image`] (or loads pre-computed `text.safetensors`), then drops
//!    all encoder weights and calls [`crate::sync_and_cleanup`].
//! 2. **Token Refinement (`H3_STAGE refiner`)**: Loads [`DitRunner`], refines prompt hidden states,
//!    and releases the refiner blocks via [`DitRunner::release_refiner`].
//! 3. **Euler Denoising (`H3_STAGE denoise`)**: Steps latent tensors along official dual schedules,
//!    two-time `HyperFlow-H3-Flash` schedules, or `H3-Image` PDD schedules via [`euler_step`],
//!    verifying finite outputs after every step before dropping the DiT runner.
//! 4. **VAE Decode & Mux (`H3_STAGE video_decode` / `image_decode`, `H3_STAGE audio_decode`,
//!    `H3_STAGE mux`)**: Decodes visual and stereo audio latents sequentially, writes `output.mp4`
//!    (plus `preview.png`) or `output.png`, and records timing breakdown in `run.json`.

use crate::audio_vae::AudioVae;
use crate::conditioning::Input;
use crate::dit::DitRunner;
use crate::sampling::{self, SamplingOptions, SamplingProgress};
use crate::visual_vae::{ImageVae, VideoVae};
use crate::{DType, Device, Tensor, io, media, sync_and_cleanup};
use anyhow::{Context, Result, bail, ensure};
use std::{
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Instant,
};

/// Deserializable JSON request configuring an end-to-end [`generate`] run.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Generate {
    /// Path to the DiT checkpoint (`.safetensors` file, sharded `.safetensors.index.json` or
    /// directory, or `.gguf` file).
    pub dit: PathBuf,
    /// Path to the 3D VideoVAE `.safetensors` checkpoint (required for `fl2va`/`ref2va`; also acts
    /// as fallback VAE for `image` when [`Self::image_vae`] is omitted).
    #[serde(default)]
    pub video_vae: PathBuf,
    /// Optional path to the 2D `H3-Image` VAE `.safetensors` checkpoint or directory.
    #[serde(default)]
    pub image_vae: Option<PathBuf>,
    /// Path to the stereo AudioVAE `.safetensors` checkpoint (required for `fl2va`/`ref2va`).
    #[serde(default)]
    pub audio_vae: PathBuf,
    /// Optional pre-encoded `[seq_len, 5120]` `F32` SafeTensors file (`"output"` tensor) bypassing
    /// Qwen3-VL for text-only requests.
    pub text: Option<PathBuf>,
    /// Path to the Qwen3-VL 32B weights (`.gguf` or `.safetensors`) when [`Self::text`] is `None`.
    pub text_encoder: Option<PathBuf>,
    /// Path to the Hugging Face `tokenizer.json` for Qwen3-VL when [`Self::text`] is `None`.
    pub tokenizer: Option<PathBuf>,
    /// Text prompt describing the target scene, motion, dialogue, or image edit.
    pub prompt: Option<String>,
    /// Model family selector: `"fl2va"` (default), `"ref2va"`, or `"image"`.
    #[serde(default = "default_family")]
    pub family: String,
    /// Optional multimodal keyframe or reference media inputs (see [`Input`]).
    #[serde(default)]
    pub conditions: Vec<Input>,
    /// Output width in pixels (positive multiple of `32`; `0` uses `default_canvas` in `"image"` mode).
    #[serde(default)]
    pub width: usize,
    /// Output height in pixels (positive multiple of `32`; `0` uses `default_canvas` in `"image"` mode).
    #[serde(default)]
    pub height: usize,
    /// Target video frame count at 24 fps (snapped up to `17k + 5` via [`align_frames`] in video modes).
    #[serde(default)]
    pub frames: usize,
    /// Number of sigma grid points (`steps - 1` model evaluations; `0` selects the checkpoint's default schedule).
    #[serde(default)]
    pub steps: usize,
    /// Deterministic RNG seed for initial Gaussian noise and reference visual augmentation.
    pub seed: u64,
    /// Output directory for media, request and run metadata, and any requested diagnostics.
    pub output: PathBuf,
    /// Optional directory containing pre-sampled `video.safetensors` + `audio.safetensors` (or `image.safetensors`) `"input"` tensors.
    pub noise: Option<PathBuf>,
    /// When `true` (default), streams DiT block weights per step instead of keeping all slabs wired/resident in unified memory.
    #[serde(default = "default_true")]
    pub stream_weights: bool,
    /// When `true`, writes intermediate denoised latents after each Euler step under `<output>/steps/`.
    #[serde(default)]
    pub trace_steps: bool,
    /// Export FP32 tensors and conditioning metadata for replay and numerical comparison.
    #[serde(default)]
    pub save_intermediates: bool,
    /// DiT compute precision: `"f32"` (default) or `"bf16"` (AdaLN I/O and VAEs always run in `F32`).
    #[serde(default = "default_dtype")]
    pub dtype: String,
}

impl Generate {
    /// Parses a [`Generate`] JSON request from `path` and expands leading `~/` prefixes against the
    /// current user's home directory across all model and tokenizer path fields (`dit`,
    /// `video_vae`, `image_vae`, `audio_vae`, `text_encoder`, and `tokenizer`).
    ///
    /// # Errors
    ///
    /// Returns an error if `path` cannot be read, JSON deserialization fails, or `~` is present
    /// when no home directory can be determined.
    pub fn read_json(path: &Path) -> Result<Self> {
        let req: Self = serde_json::from_slice(&std::fs::read(path)?)?;
        req.expand_model_paths()
    }

    /// Read a benchmark case and bind it to a specific run's output directory.
    pub fn from_case(path: &Path, output: PathBuf) -> Result<Self> {
        let mut case: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        case.as_object_mut()
            .context("benchmark case must be a JSON object")?
            .insert("output".into(), serde_json::to_value(output)?);
        let req: Self = serde_json::from_value(case)?;
        req.expand_model_paths()
    }

    fn write_request(&self) -> Result<()> {
        // Studio can import this run from a different working directory.
        let mut recorded = self.clone();
        for condition in &mut recorded.conditions {
            let path = match condition {
                Input::FirstFrame { path }
                | Input::LastFrame { path }
                | Input::Image { path, .. }
                | Input::Audio { path } => path,
                Input::Video {
                    path, soundtrack, ..
                } => {
                    if let Some(audio) = soundtrack {
                        *audio = std::path::absolute(&*audio)?;
                    }
                    path
                }
            };
            *path = std::path::absolute(&*path)?;
        }
        std::fs::write(
            self.output.join("request.json"),
            serde_json::to_vec_pretty(&recorded)?,
        )?;
        Ok(())
    }

    fn conditioning_prompt(&self) -> Result<crate::conditioning::Prompt<'_>> {
        Ok(crate::conditioning::Prompt {
            text: self.prompt.as_deref().context("missing prompt")?,
            encoder: self
                .text_encoder
                .as_deref()
                .context("missing text_encoder")?,
            tokenizer: self.tokenizer.as_deref().context("missing tokenizer")?,
            conditions: &self.conditions,
            seed: self.seed,
        })
    }

    fn expand_model_paths(mut self) -> Result<Self> {
        for model in [
            Some(&mut self.dit),
            Some(&mut self.video_vae),
            self.image_vae.as_mut(),
            Some(&mut self.audio_vae),
            self.text_encoder.as_mut(),
            self.tokenizer.as_mut(),
        ].into_iter().flatten() {
            if let Ok(rest) = model.strip_prefix("~") {
                *model = std::env::home_dir().context("cannot expand ~ in model path")?.join(rest);
            }
        }
        Ok(self)
    }
}

fn default_family() -> String {
    "fl2va".to_owned()
}

fn default_dtype() -> String {
    "f32".to_owned()
}

fn default_true() -> bool {
    true
}

pub use crate::sampling::{align_frames, euler_step, sigmas};

fn log_sampling_progress(
    args: &Generate,
    event: SamplingProgress<'_>,
    timings: &mut Vec<f64>,
) -> Result<()> {
    match event {
        SamplingProgress::Refiner { .. } => {}
        SamplingProgress::Denoise => eprintln!("H3_STAGE denoise"),
        SamplingProgress::Step {
            completed,
            total,
            seconds,
            visual,
            audio,
        } => {
            timings.push(seconds);
            eprintln!("denoise {completed}/{total}: {seconds:.3}s");
            if args.trace_steps {
                let i = completed - 1;
                let trace = args.output.join("steps");
                std::fs::create_dir_all(&trace)?;
                if let Some(audio) = audio {
                    io::save(
                        &trace.join(format!("{i}-video.safetensors")),
                        "output",
                        visual,
                    )?;
                    io::save(
                        &trace.join(format!("{i}-audio.safetensors")),
                        "output",
                        audio,
                    )?;
                } else {
                    io::save(
                        &trace.join(format!("{i}-image.safetensors")),
                        "output",
                        visual,
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn generate_image(args: &Generate, dtype: DType, device: &Device) -> Result<()> {
    media::preflight()?;
    let vae_path = args
        .image_vae
        .as_deref()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(&args.video_vae);
    ensure!(
        !vae_path.as_os_str().is_empty(),
        "H3-Image requires `image_vae` (or `video_vae`) path"
    );

    let dir = &args.output;
    std::fs::create_dir_all(dir)?;
    args.write_request()?;
    let started = Instant::now();

    eprintln!("H3_STAGE conditioning");
    let conditioning_started = Instant::now();
    let prepared = if let Some(text_path) = &args.text {
        ensure!(
            args.conditions.is_empty(),
            "cached text is only accepted for text-only requests"
        );
        let text = io::load::<2>(text_path, "output", device)?;
        let tags = vec![1; text.dims()[0]];
        crate::conditioning::ImagePrepared {
            text,
            tags,
            ref_latents: vec![],
            visual: None,
            default_canvas: (2048, 2048),
        }
    } else {
        crate::conditioning::prepare_image(
            &args.conditioning_prompt()?,
            Some(vae_path),
            args.save_intermediates.then_some(dir.as_path()),
            device,
        )?
    };
    let conditioning_seconds = conditioning_started.elapsed().as_secs_f64();

    let (width, height) = if args.width == 0 && args.height == 0 {
        prepared.default_canvas
    } else {
        (args.width, args.height)
    };
    ensure!(
        width > 0 && height > 0 && width.is_multiple_of(32) && height.is_multiple_of(32),
        "canvas ({width}x{height}) must be positive multiples of 32"
    );

    let initial = args
        .noise
        .as_ref()
        .map(|p| {
            let image = p.join("image.safetensors");
            let source = if image.exists() {
                image
            } else {
                p.join("video.safetensors")
            };
            io::load::<5>(&source, "input", device)
        })
        .transpose()?;
    let image = sampling::initial_image(width, height, args.seed, initial, device)?;
    if args.save_intermediates {
        let noise_dir = dir.join("noise");
        std::fs::create_dir_all(&noise_dir)?;
        io::save(&noise_dir.join("image.safetensors"), "input", &image)?;

        io::save(&dir.join("text.safetensors"), "output", &prepared.text)?;
        if let Some(x) = &prepared.visual {
            io::save(&dir.join("visual-condition.safetensors"), "input", x)?;
        }
        std::fs::write(
            dir.join("conditioning.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "ref_latents": prepared.ref_latents,
                "tags": prepared.tags,
                "canvas": [width, height],
            }))?,
        )?;
    }
    let mut timings = Vec::new();
    eprintln!("H3_STAGE refiner");
    let sampling::ImageSample {
        image,
        pdd_steps,
        pdd_grid,
        sigmas: schedule,
        weight_load_seconds: upload_seconds,
        refiner_seconds,
    } = sampling::sample_image(
        SamplingOptions {
            dit: &args.dit,
            dtype,
            stream_weights: args.stream_weights,
            steps: args.steps,
        },
        prepared,
        image,
        device,
        |event| log_sampling_progress(args, event, &mut timings),
    )?;
    let grid_points = schedule.len();
    if args.save_intermediates {
        io::save(&dir.join("image-latent.safetensors"), "input", &image)?;
    }
    sync_and_cleanup(device)?;

    eprintln!("H3_STAGE image_decode");
    let ivw = ImageVae::load(vae_path, device)?;
    let decode_start = Instant::now();
    let pixels = ivw.decode(image)?;
    sync_and_cleanup(device)?;
    let image_decode_seconds = decode_start.elapsed().as_secs_f64();
    if args.save_intermediates {
        io::save(&dir.join("pixels.safetensors"), "output", &pixels)?;
    }
    drop(ivw);
    media::save_png(&dir.join("output.png"), pixels)?;

    let report = serde_json::json!({
        "neptune": crate::neptune_stats(),
        "backend": crate::backend_name(device),
        "family": "image",
        "output_file": "output.png",
        "canvas": [width, height],
        "reference_images": args.conditions.len(),
        "stream_weights": args.stream_weights,
        "sampler": "MiniMax-H3-Image PDD Euler",
        "pdd_steps": pdd_steps,
        "pdd_sigmas": pdd_grid,
        "sample_sigmas": schedule,
        "grid_points": grid_points,
        "model_evaluations": grid_points - 1,
        "denoise_seconds": timings,
        "conditioning_seconds": conditioning_seconds,
        "cached_text": args.text.is_some(),
        "refiner_seconds": refiner_seconds,
        "weight_load_seconds": upload_seconds,
        "image_decode_seconds": image_decode_seconds,
        "total_seconds": started.elapsed().as_secs_f64(),
        "precision": { "dit": args.dtype, "adaln_input_output": "f32", "vae": "f32" },
    });
    std::fs::write(dir.join("run.json"), serde_json::to_vec_pretty(&report)?)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

/// Executes an end-to-end MiniMax H3 generation request (`"fl2va"`, `"ref2va"`, or `"image"`).
///
/// Writes `request.json`, optional `save_intermediates` artifacts, the final media file
/// (`output.mp4` + `preview.png` for video modes, or `output.png` for `"image"` mode), and timing
/// summary `run.json` into `args.output`, printing the JSON summary to stdout.
///
/// # Errors
///
/// Returns an error if `args.dtype` is not `"f32"` or `"bf16"`, `args.family` is unsupported,
/// canvas/step/frame invariants fail, `ffmpeg` is unavailable, any denoiser step produces a
/// non-finite value, or model loading/inference/I/O fails.
pub fn generate(args: &Generate, device: &Device) -> Result<()> {
    let dtype = match args.dtype.as_str() {
        "f32" => DType::F32,
        "bf16" => DType::BF16,
        _ => bail!("dtype must be f32 or bf16"),
    };
    ensure!(
        device.supports_dtype(dtype),
        "{device:?} does not support {dtype:?} inference"
    );
    if args.family == "image" {
        return generate_image(args, dtype, device);
    }

    media::preflight()?;
    ensure!(
        matches!(args.family.as_str(), "fl2va" | "ref2va"),
        "family must be fl2va, ref2va, or image"
    );
    ensure!(
        args.steps == 0 || args.steps >= 2,
        "steps must be 0 (model default) or >= 2"
    );
    ensure!(
        args.width > 0
            && args.height > 0
            && args.width.is_multiple_of(32)
            && args.height.is_multiple_of(32),
        "canvas must be positive multiples of 32"
    );
    ensure!(args.frames > 0, "frame count must be positive");
    let requested_frames = args.frames;
    let frames = align_frames(requested_frames);
    if frames != requested_frames {
        eprintln!("H3_NOTE snapped frames {requested_frames} -> {frames} (17k+5 grid)");
    }
    let mut normalized_args = args.clone();
    normalized_args.frames = frames;

    let dir = &args.output;
    std::fs::create_dir_all(dir)?;
    normalized_args.write_request()?;
    let started = Instant::now();
    let dit_prestage = if args.text.is_none() {
        DitRunner::spawn_head_prestage(&args.dit, dtype, args.stream_weights, device)
    } else {
        None
    };

    let video = args
        .noise
        .as_ref()
        .map(|p| io::load::<5>(&p.join("video.safetensors"), "input", device))
        .transpose()?;
    let audio = args
        .noise
        .as_ref()
        .map(|p| io::load::<4>(&p.join("audio.safetensors"), "input", device))
        .transpose()?;
    let (video, audio) = sampling::initial_av(
        args.width,
        args.height,
        frames,
        args.seed,
        video,
        audio,
        device,
    )?;
    if args.save_intermediates {
        let noise_dir = dir.join("noise");
        std::fs::create_dir_all(&noise_dir)?;
        io::save(&noise_dir.join("video.safetensors"), "input", &video)?;
        io::save(&noise_dir.join("audio.safetensors"), "input", &audio)?;
    }

    eprintln!("H3_STAGE conditioning");
    let conditioning_started = Instant::now();
    let prepared = if let Some(text_path) = &args.text {
        ensure!(
            args.conditions.is_empty(),
            "cached text is only accepted for text-only requests"
        );
        let text = io::load::<2>(text_path, "output", device)?;
        let tags = vec![1; text.dims()[0]];
        crate::conditioning::Prepared {
            text,
            tags,
            conditions: vec![],
            visual: None,
            audio: None,
        }
    } else {
        crate::conditioning::prepare(
            &normalized_args.conditioning_prompt()?,
            &args.family,
            [args.width, args.height],
            Some(&args.video_vae),
            Some(&args.audio_vae),
            args.save_intermediates.then_some(dir.as_path()),
            device,
        )?
    };
    let conditioning_seconds = conditioning_started.elapsed().as_secs_f64();

    if args.save_intermediates {
        io::save(&dir.join("text.safetensors"), "output", &prepared.text)?;
        if let Some(x) = &prepared.visual {
            io::save(&dir.join("visual-condition.safetensors"), "input", x)?;
        }
        if let Some(x) = &prepared.audio {
            io::save(&dir.join("audio-condition.safetensors"), "input", x)?;
        }
        std::fs::write(
            dir.join("conditioning.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "conditions": prepared.conditions,
                "tags": prepared.tags,
            }))?,
        )?;
    }
    let mut timings = Vec::new();
    let mut sdpa_steps = Vec::new();
    let mut sdpa_previous = 0;
    let mut before_denoise = serde_json::Value::Null;
    let mut after_each_step = Vec::new();
    eprintln!("H3_STAGE refiner");
    let sampling::AvSample {
        video,
        audio,
        video_sigmas: vs,
        audio_sigmas: as_,
        two_time,
        weight_load_seconds: upload_seconds,
        refiner_seconds,
    } = sampling::sample_av(
        SamplingOptions {
            dit: &args.dit,
            dtype,
            stream_weights: args.stream_weights,
            steps: args.steps,
        },
        prepared,
        video,
        audio,
        dit_prestage,
        device,
        |event| {
            match &event {
                SamplingProgress::Denoise => {
                    before_denoise = crate::neptune_stats();
                    sdpa_previous = crate::kernels::metal_sdpa_launches();
                }
                SamplingProgress::Step { .. } => {
                    after_each_step.push(crate::neptune_stats());
                    let submitted = crate::kernels::metal_sdpa_launches();
                    sdpa_steps.push(submitted - sdpa_previous);
                    sdpa_previous = submitted;
                }
                SamplingProgress::Refiner { .. } => {}
            }
            log_sampling_progress(args, event, &mut timings)
        },
    )?;
    let grid_points = vs.len();
    if args.save_intermediates {
        io::save(&dir.join("video-latent.safetensors"), "input", &video)?;
        io::save(&dir.join("audio-latent.safetensors"), "input", &audio)?;
    }
    sync_and_cleanup(device)?;

    eprintln!("H3_STAGE video_decode");
    let vw = VideoVae::load_decoder(&args.video_vae, device)?;
    let v_start = Instant::now();
    let pixels = vw.decode(video)?;
    sync_and_cleanup(device)?;
    let video_seconds = v_start.elapsed().as_secs_f64();
    let decoder_sdpa = crate::kernels::metal_sdpa_launches() - sdpa_previous;
    let pixel_dims = pixels.dims();
    let [_, _, _, h, w] = pixel_dims;
    let pixels_host = pixels
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    ensure!(
        pixels_host.iter().all(|v| v.is_finite()),
        "non-finite decoded video"
    );
    drop(vw);
    sync_and_cleanup(device)?;

    let (rgb_frames, (sound_host, sound_dims, audio_seconds)) = std::thread::scope(|s| -> Result<_> {
        let dir_ref = &dir;
        let pix_ref = &pixels_host;
        let pix_task = s.spawn(move || -> Result<Vec<u8>> {
            let rgb = planar_pixels_to_rgb24(pix_ref, frames, h, w);
            media::save_png_rgb24(&dir_ref.join("preview.png"), &rgb[..h * w * 3], w, h)?;
            Ok(rgb)
        });

            eprintln!("H3_STAGE audio_decode");
            let aw = AudioVae::load_decoder(&args.audio_vae, device)?;
            let a_start = Instant::now();
            let sound = aw.decode(audio)?;
            sync_and_cleanup(device)?;
            let audio_seconds = a_start.elapsed().as_secs_f64();
            let sound_dims = sound.dims();
            let sound_host = sound
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|e| anyhow::anyhow!("{e:?}"))?;
            ensure!(
                sound_host.iter().all(|v| v.is_finite()),
                "non-finite decoded audio"
            );
            drop(aw);
            sync_and_cleanup(device)?;

        let rgb = pix_task
            .join()
            .map_err(|_| anyhow::anyhow!("pixel export worker panicked"))??;
        Ok((rgb, (sound_host, sound_dims, audio_seconds)))
    })?;

    eprintln!("H3_STAGE mux");
    std::thread::scope(|s| -> Result<()> {
        let dir_ref = &dir;
        let sound_ref = &sound_host;
        let save_task = args.save_intermediates.then(|| {
            s.spawn(move || -> Result<()> {
                io::save_host_f32(
                    &dir_ref.join("pixels.safetensors"),
                    "output",
                    &pixels_host,
                    &pixel_dims,
                )?;
                drop(pixels_host);
                io::save_host_f32(
                    &dir_ref.join("audio.safetensors"),
                    "output",
                    sound_ref,
                    &sound_dims,
                )?;
                Ok(())
            })
        });

        let mux_res = mux_host_rgb_and_stereo(
            &dir.join("output.mp4"),
            &rgb_frames,
            frames,
            h,
            w,
            &sound_host,
            sound_dims[2],
        );
        if let Some(task) = save_task {
            task.join()
                .map_err(|_| anyhow::anyhow!("safetensors export worker panicked"))??;
        }
        mux_res
    })?;

    let report = serde_json::json!({
        "neptune": crate::neptune_stats(),
        "backend": crate::backend_name(device),
        "family": args.family,
        "output_file": "output.mp4",
        "metal_sdpa": {"denoise_per_step":sdpa_steps, "video_decode":decoder_sdpa},
        "canvas": [args.width, args.height],
        "frames": frames,
        "requested_frames": requested_frames,
        "stream_weights": args.stream_weights,
        "sampler": if two_time {
            "HyperFlow two-time dual-schedule Euler"
        } else {
            "official dual-schedule Euler"
        },
        "two_time": two_time,
        "video_sigmas": vs,
        "audio_sigmas": as_,
        "grid_points": grid_points,
        "model_evaluations": grid_points - 1,
        "denoise_seconds": timings,
        "neptune_denoise": {"before":before_denoise, "after_step":after_each_step},
        "conditioning_seconds": conditioning_seconds,
        "cached_text": args.text.is_some(),
        "refiner_seconds": refiner_seconds,
        "weight_load_seconds": upload_seconds,
        "video_decode_seconds": video_seconds,
        "audio_decode_seconds": audio_seconds,
        "total_seconds": started.elapsed().as_secs_f64(),
        "precision": { "dit": args.dtype, "adaln_input_output": "f32", "vae": "f32" },
    });
    std::fs::write(dir.join("run.json"), serde_json::to_vec_pretty(&report)?)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn planar_pixels_to_rgb24(planar: &[f32], frames: usize, h: usize, w: usize) -> Vec<u8> {
    let hw = h * w;
    let plane = frames * hw;
    let mut rgb = vec![0u8; plane * 3];
    if frames == 0 || hw == 0 {
        return rgb;
    }
    let chunk_frames = frames.div_ceil(8).max(1);
    std::thread::scope(|s| {
        for (ci, dst_chunk) in rgb.chunks_mut(chunk_frames * hw * 3).enumerate() {
            let f_start = ci * chunk_frames;
            let f_cnt = dst_chunk.len() / (hw * 3);
            s.spawn(move || {
                for lf in 0..f_cnt {
                    let f_off = (f_start + lf) * hw;
                    let r_plane = &planar[f_off..f_off + hw];
                    let g_plane = &planar[plane + f_off..plane + f_off + hw];
                    let b_plane = &planar[2 * plane + f_off..2 * plane + f_off + hw];
                    let dst_frame = &mut dst_chunk[lf * hw * 3..(lf + 1) * hw * 3];
                    for p in 0..hw {
                        dst_frame[p * 3] = (r_plane[p].clamp(0.0, 1.0) * 255.0).round() as u8;
                        dst_frame[p * 3 + 1] = (g_plane[p].clamp(0.0, 1.0) * 255.0).round() as u8;
                        dst_frame[p * 3 + 2] = (b_plane[p].clamp(0.0, 1.0) * 255.0).round() as u8;
                    }
                }
            });
        }
    });
    rgb
}

fn mux_host_rgb_and_stereo(
    path: &Path,
    rgb_frames: &[u8],
    frames: usize,
    h: usize,
    w: usize,
    planar_stereo: &[f32],
    samples: usize,
) -> Result<()> {
    let mut pcm_bytes = Vec::with_capacity(samples * 8);
    let ch0 = &planar_stereo[..samples];
    let ch1 = &planar_stereo[samples..2 * samples];
    for s in 0..samples {
        pcm_bytes.extend_from_slice(&ch0[s].to_le_bytes());
        pcm_bytes.extend_from_slice(&ch1[s].to_le_bytes());
    }
    let raw_audio = path.with_extension("f32le");
    std::fs::write(&raw_audio, &pcm_bytes)?;

    let mut child = Command::new(media::ffmpeg())
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            &format!("{w}x{h}"),
            "-framerate",
            "24",
            "-i",
            "pipe:0",
            "-f",
            "f32le",
            "-ar",
            "32000",
            "-ac",
            "2",
            "-i",
        ])
        .arg(&raw_audio)
        .args([
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-t",
            &format!("{}", frames as f64 / 24.0),
        ])
        .arg(path)
        .stdin(Stdio::piped())
        .spawn()
        .context("ffmpeg is required for MP4 output")?;

    let write_res = if let Some(mut stdin) = child.stdin.take() {
        std::io::Write::write_all(&mut stdin, rgb_frames)
    } else {
        Ok(())
    };
    let status = child.wait().context("failed waiting on ffmpeg")?;
    let _ = std::fs::remove_file(&raw_audio);
    write_res.context("failed piping rawvideo frames to ffmpeg")?;
    ensure!(status.success(), "ffmpeg muxing failed");
    Ok(())
}

/// Muxes decoded `[1, 3, frames, H, W]` RGB video frames (24 fps) and `[1, 2, samples]` 32 kHz
/// stereo audio into an H.264 (`crf = 18`, `yuv420p`) + AAC (`192k`) `.mp4` file at `path`.
///
/// Temporary `.rgb` and `.f32le` sibling files are removed before returning.
///
/// # Errors
///
/// Returns an error if tensor readback fails, temporary raw files cannot be written, or `ffmpeg`
/// exits with a non-zero status.
pub fn mux(path: &Path, pixels: Tensor<5>, audio: Tensor<3>) -> Result<()> {
    let [_, _, frames, h, w] = pixels.dims();
    let planar_v = pixels
        .to_data_as::<f32>()
        .try_to_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let rgb = planar_pixels_to_rgb24(&planar_v, frames, h, w);
    drop(planar_v);

    let samples = audio.dims()[2];
    let planar_a = audio
        .to_data_as::<f32>()
        .try_to_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    mux_host_rgb_and_stereo(path, &rgb, frames, h, w, &planar_a, samples)
}

#[cfg(test)]
mod tests {
    use super::align_frames;

    #[test]
    fn snaps_frames_up_to_17k_plus_5_grid() {
        for f in 1..=5 {
            assert_eq!(align_frames(f), 5);
        }
        assert_eq!(align_frames(6), 22);
        assert_eq!(align_frames(22), 22);
        assert_eq!(align_frames(23), 39);
        assert_eq!(align_frames(39), 39);
        assert_eq!(align_frames(49), 56);
        assert_eq!(align_frames(56), 56);
        assert_eq!(align_frames(73), 73);
        assert_eq!(align_frames(107), 107);
        assert_eq!(align_frames(124), 124);
    }

    #[test]
    fn parses_all_bench_case_templates() {
        let cases_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../bench/cases");
        let mut count = 0usize;
        for entry in std::fs::read_dir(&cases_dir).expect("missing bench/cases directory") {
            let path = entry.unwrap().path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            let error = super::Generate::read_json(&path).unwrap_err();
            assert!(error.to_string().contains("missing field `output`"), "{error}");
            let output = std::env::temp_dir().join("h3-parse-case").join(path.file_stem().unwrap());
            let parsed = super::Generate::from_case(&path, output.clone())
                .unwrap_or_else(|e| panic!("failed to load {}: {e}", path.display()));
            assert_eq!(parsed.output, output);
            assert!(parsed.dit.starts_with(std::env::home_dir().unwrap()));
            assert!(parsed.tokenizer.as_ref().unwrap().is_absolute());
            assert!(parsed.width > 0 && parsed.width.is_multiple_of(32));
            assert!(parsed.height > 0 && parsed.height.is_multiple_of(32));
            assert!(parsed.frames > 0);
            assert!(parsed.steps >= 2);
            count += 1;
        }
        assert!(count >= 9, "expected the 9 benchmark capability cases");
    }
}
