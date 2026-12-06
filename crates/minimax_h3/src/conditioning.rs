//! Multimodal prompt and reference media conditioning for `fl2va`, `ref2va`, and `H3-Image`.
//!
//! Assembles an interleaved Qwen3-VL 32B sequence combining reference media headers, vision ViT
//! embeddings (wrapped in vision-start `151652` and vision-end `151653` tokens with 3D M-RoPE
//! coordinates and DeepStack features), and user prompt text:
//! - **`fl2va`**: Accepts optional [`Input::FirstFrame`] and/or [`Input::LastFrame`] keyframes
//!   encoded through [`VideoVae`] and presented to Qwen3-VL under `` `<Picture N>: ` `` headers.
//! - **`ref2va`**: Accepts up to 12 total reference items (`<= 9` images with mod-32 dimensions as
//!   `` `<Picture N>: ` ``, `<= 3` audio streams `>= 2` seconds as `` `<Audio N>: ` ``, and `<= 3`
//!   videos `>= 48` frames trimmed down to `17k + 5` as `` `<Video N>: ` `` with paired 12-frame
//!   stride `` `<T.T seconds>` `` visual snapshots).
//! - **`image` (`H3-Image`)**: Accepts up to 16 [`Input::Image`] references presented as
//!   `Picture N: `, encoding short-edge `1024` pixels for Qwen3-VL and short-edge `[1024, 2048]`
//!   (or explicit mod-32 dimensions) for [`ImageVae`].
//!
//! Reference visual latents are noise-augmented via `0.999 * z + 0.001 * N(0, I)` seeded from the
//! request's `seed` before DiT sequence packing, and per-token modality `tags` (`0` for vision
//! spans, `1` for text tokens) are recorded for DiT AdaLN row selection.

use crate::audio_vae::AudioVae;
use crate::dit::{pack_audio, patchify};
use crate::gguf::GgufStore;
use crate::layout::Condition;
use crate::qwen3_vl_dense::{TextModel, VisionModel, VisualSpan, encode_gguf_states};
use crate::visual_vae::{ImageVae, VideoVae};
use crate::{DType, Device, Tensor, TensorData, io, media, sync_and_cleanup};
use anyhow::{Context, Result, anyhow, bail, ensure};
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, StandardNormal};
use std::path::{Path, PathBuf};

/// Reference media item supplied in [`crate::pipeline::Generate::conditions`].
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Input {
    /// First-frame keyframe image for `fl2va` (at most one per request, scaled to canvas size).
    FirstFrame {
        /// Filesystem path to the keyframe image.
        path: PathBuf,
    },
    /// Last-frame keyframe image for `fl2va` (at most one per request, scaled to canvas size).
    LastFrame {
        /// Filesystem path to the keyframe image.
        path: PathBuf,
    },
    /// Reference image for `ref2va` (up to 9, explicit mod-32 `width`/`height`) or `image`
    /// (`H3-Image`, up to 16; `0` auto-scales short edge into `[1024, 2048]`).
    Image {
        /// Filesystem path to the reference image.
        path: PathBuf,
        /// Target VAE width in pixels (multiple of `32`; `0` auto-sizes in `image` mode).
        #[serde(default)]
        width: usize,
        /// Target VAE height in pixels (multiple of `32`; `0` auto-sizes in `image` mode).
        #[serde(default)]
        height: usize,
    },
    /// Reference audio clip for `ref2va` (up to 3 total audio streams, at least 2 seconds at 32 kHz,
    /// truncated at 15 seconds).
    Audio {
        /// Filesystem path to the audio file.
        path: PathBuf,
    },
    /// Reference video clip for `ref2va` (up to 3 videos, at least 2 seconds / 48 frames at 24 fps,
    /// capped at 360 frames and trimmed down to `17k + 5`).
    Video {
        /// Filesystem path to the video file.
        path: PathBuf,
        /// Target VAE width in pixels (positive multiple of `32`).
        width: usize,
        /// Target VAE height in pixels (positive multiple of `32`).
        height: usize,
        /// Optional audio track path (may point to `path` itself to extract embedded audio).
        #[serde(default)]
        soundtrack: Option<PathBuf>,
    },
}

/// Text encoder inputs shared by video/audio and image conditioning.
pub struct Prompt<'a> {
    pub text: &'a str,
    pub encoder: &'a Path,
    pub tokenizer: &'a Path,
    pub conditions: &'a [Input],
    pub seed: u64,
}

/// Encoded multimodal conditioning bundle ready for `fl2va` or `ref2va` DiT denoising.
pub struct Prepared {
    /// Qwen3-VL hidden states `[seq_len, 5120]` in `F32`.
    pub text: Tensor<2>,
    /// Per-token modality tags (`0` for embedded vision tokens/delimiters, `1` for text tokens).
    pub tags: Vec<usize>,
    /// Latent geometry descriptors for [`crate::layout::Layout::new`].
    pub conditions: Vec<Condition>,
    /// Concatenated noise-augmented visual reference patch tokens `[vis_tokens, 96]`, if any.
    pub visual: Option<Tensor<2>>,
    /// Concatenated packed stereo audio reference tokens `[aud_tokens, 32]`, if any.
    pub audio: Option<Tensor<2>>,
}

/// Encoded multimodal conditioning bundle ready for `MiniMax-H3-Image` DiT denoising.
pub struct ImagePrepared {
    /// Qwen3-VL hidden states `[seq_len, 5120]` in `F32`.
    pub text: Tensor<2>,
    /// Per-token modality tags (`0` for embedded vision tokens/delimiters, `1` for text tokens).
    pub tags: Vec<usize>,
    /// Per-reference-image latent spatial dimensions `[latent_h, latent_w]`.
    pub ref_latents: Vec<[usize; 2]>,
    /// Concatenated noise-augmented reference image patch tokens `[vis_tokens, 96]`, if any.
    pub visual: Option<Tensor<2>>,
    /// Default output `(width, height)` in pixels (first reference image's VAE canvas, or `(2048, 2048)`).
    pub default_canvas: (usize, usize),
}

enum Presentation {
    Text(String),
    Vision(Box<Tensor<4>>),
}

fn pair(x: Tensor<5>, index: usize, second: usize) -> Tensor<4> {
    let [_, _, _, h, w] = x.dims();
    let a = x.clone().slice([0..1, 0..3, index..index + 1, 0..h, 0..w]);
    let b = x.slice([0..1, 0..3, second..second + 1, 0..h, 0..w]);
    Tensor::cat(vec![a, b], 2)
        .reshape([3, 2, h, w])
        .permute([1, 2, 3, 0])
}

fn encode_presentation(
    presentation: Vec<Presentation>,
    prompt: &Prompt<'_>,
    capture_dir: Option<&Path>,
    visual: Vec<Tensor<2>>,
    device: &Device,
) -> Result<(Tensor<2>, Vec<usize>, Option<Tensor<2>>)> {
    let encoder = prompt.encoder;
    let tok = tokenizers::Tokenizer::from_file(prompt.tokenizer).map_err(|e| anyhow!("{e}"))?;
    let has_vision = presentation
        .iter()
        .any(|p| matches!(p, Presentation::Vision(_)));

    let is_safetensors = encoder.extension().and_then(|e| e.to_str()) == Some("safetensors");
    let mut gguf_opt = if is_safetensors {
        None
    } else {
        Some(GgufStore::open(encoder, DType::F32)?)
    };

    let vision_model = if has_vision {
        if let Some(ref g) = gguf_opt {
            Some(VisionModel::load_from_gguf(g, device)?)
        } else {
            Some(VisionModel::load(encoder, device)?)
        }
    } else {
        None
    };

    let text_safetensors_model = if is_safetensors {
        Some(TextModel::load_safetensors(encoder, device)?)
    } else {
        None
    };

    let embed_ids = |ids: &[u32]| -> Result<Tensor<2>> {
        if let Some(ref g) = gguf_opt {
            g.embedding(ids, device)
        } else {
            let tm = text_safetensors_model.as_ref().unwrap();
            let hidden = tm.model.embed_tokens.weight.shape().dims::<2>()[1];
            let idx = Tensor::<1, burn::tensor::Int>::from_data(
                TensorData::new(ids.iter().map(|&x| x as i32).collect(), [ids.len()]),
                device,
            )
            .unsqueeze::<2>();
            Ok(tm
                .model
                .embed_tokens
                .forward(idx)
                .reshape([ids.len(), hidden])
                .cast(DType::F32))
        }
    };

    let mut parts = Vec::new();
    let mut spans = Vec::new();
    let mut positions = Vec::new();
    let mut tags = Vec::new();
    let mut offset = 0usize;

    for item in presentation {
        match item {
            Presentation::Text(text) => {
                let ids = tok
                    .encode(text, false)
                    .map_err(|e| anyhow!("{e}"))?
                    .get_ids()
                    .to_vec();
                if !ids.is_empty() {
                    parts.push(embed_ids(&ids)?);
                    positions.extend((offset..offset + ids.len()).map(|i| [i as f32; 3]));
                    tags.extend(std::iter::repeat_n(1, ids.len()));
                    offset += ids.len();
                }
            }
            Presentation::Vision(pixels) => {
                parts.push(embed_ids(&[151652])?);
                positions.push([offset as f32; 3]);
                tags.push(0);
                offset += 1;

                let vm = vision_model
                    .as_ref()
                    .ok_or_else(|| anyhow!("missing VisionModel"))?;
                let features = vm.encode(*pixels)?;
                let [gt, gh, gw] = features.grid;
                let start = tags.len();
                for _ in 0..gt {
                    for h in 0..gh / 2 {
                        for w in 0..gw / 2 {
                            positions.push([
                                offset as f32,
                                (offset + h) as f32,
                                (offset + w) as f32,
                            ]);
                            tags.push(0);
                        }
                    }
                }
                parts.push(features.embedding.clone());
                offset += gh.max(gw) / 2;
                spans.push(VisualSpan { start, features });

                parts.push(embed_ids(&[151653])?);
                positions.push([offset as f32; 3]);
                tags.push(0);
                offset += 1;
            }
        }
    }

    drop(vision_model);
    sync_and_cleanup(device)?;

    ensure!(!parts.is_empty(), "empty multimodal presentation");
    let embeddings = Tensor::cat(parts, 0).cast(DType::F32);
    if let Some(output_dir) = capture_dir {
        io::save(
            &output_dir.join("presentation-input.safetensors"),
            "input",
            &embeddings,
        )?;

        let mut span_info = Vec::with_capacity(spans.len());
        for (i, span) in spans.iter().enumerate() {
            span_info.push(serde_json::json!({
                "start": span.start,
                "size": span.features.embedding.dims()[0],
                "grid": span.features.grid,
            }));
            for (j, z) in span.features.deepstack.iter().enumerate() {
                io::save(
                    &output_dir.join(format!("presentation-{i}-deepstack-{j}.safetensors")),
                    "input",
                    z,
                )?;
            }
        }
        std::fs::write(
            output_dir.join("presentation.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "positions": positions,
                "spans": span_info,
            }))?,
        )?;
    }

    let text = if let Some(ref mut g) = gguf_opt {
        encode_gguf_states(g, embeddings, &positions, &spans, DType::F32, device)?
    } else {
        text_safetensors_model
            .unwrap()
            .encode_states(embeddings, &positions, &spans, DType::F32)?
    };
    drop(gguf_opt);
    sync_and_cleanup(device)?;

    let augment = |z: Tensor<2>| {
        let shape = z.dims();
        let mut rng = StdRng::seed_from_u64(prompt.seed);
        let values = (0..shape.iter().product())
            .map(|_| StandardNormal.sample(&mut rng))
            .collect::<Vec<f32>>();
        z * 0.999 + Tensor::<2>::from_data(TensorData::new(values, shape), device) * 0.001
    };
    let visual = if visual.is_empty() {
        None
    } else {
        Some(Tensor::cat(visual.into_iter().map(augment).collect(), 0))
    };
    ensure!(
        tags.len() == text.dims()[0],
        "text presentation/tag length mismatch"
    );
    Ok((text, tags, visual))
}

/// Encodes prompt text and optional keyframe/reference media for `fl2va` or `ref2va` generation.
///
/// Loads [`VideoVae`] and/or [`AudioVae`] on demand when reference media are present, releases
/// them prior to running Qwen3-VL 32B (`.gguf` or `.safetensors`), and saves diagnostic
/// `presentation-input.safetensors` and `presentation.json` artifacts when `capture_dir` is supplied.
///
/// # Errors
///
/// Returns an error if referenced files cannot be loaded, if
/// `family` is not `"fl2va"` or `"ref2va"`, if condition counts, durations (`>= 2s`), or
/// mod-32 spatial dimensions violate model invariants, or if media/model execution fails.
pub fn prepare(
    prompt: &Prompt<'_>,
    family: &str,
    [width, height]: [usize; 2],
    video_vae: Option<&Path>,
    audio_vae: Option<&Path>,
    capture_dir: Option<&Path>,
    device: &Device,
) -> Result<Prepared> {
    let inputs = prompt.conditions;
    ensure!(
        matches!(family, "fl2va" | "ref2va"),
        "family must be fl2va or ref2va"
    );
    ensure!(inputs.len() <= 12, "at most 12 condition files");

    let needs_video_vae = inputs.iter().any(|i| {
        matches!(
            i,
            Input::FirstFrame { .. }
                | Input::LastFrame { .. }
                | Input::Image { .. }
                | Input::Video { .. }
        )
    });
    let needs_audio_vae = inputs.iter().any(|i| match i {
        Input::Audio { .. } => true,
        Input::Video { soundtrack, .. } => soundtrack.is_some(),
        _ => false,
    });

    let video_vae = if needs_video_vae {
        Some(VideoVae::load_encoder(
            video_vae.context("missing video_vae for visual conditioning")?,
            device,
        )?)
    } else {
        None
    };
    let audio_vae = if needs_audio_vae {
        Some(AudioVae::load_encoder(
            audio_vae.context("missing audio_vae for audio conditioning")?,
            device,
        )?)
    } else {
        None
    };

    let (mut ni, mut na, mut nv) = (0usize, 0usize, 0usize);
    let (mut first, mut last) = (false, false);
    let mut conditions = Vec::new();
    let mut visual = Vec::new();
    let mut audio = Vec::new();
    let mut presentation = Vec::new();

    for input in inputs {
        match input {
            Input::FirstFrame { path } | Input::LastFrame { path } => {
                ensure!(family == "fl2va", "keyframes require FL2VA weights");
                let is_first = matches!(input, Input::FirstFrame { .. });
                if is_first {
                    ensure!(!first, "duplicate first frame");
                    first = true;
                } else {
                    ensure!(!last, "duplicate last frame");
                    last = true;
                }
                let pixels = media::frames(path, width, height, 1, device)?;
                let z = video_vae.as_ref().unwrap().encode(pixels.clone())?;
                visual.push(patchify(z));
                conditions.push(if is_first {
                    Condition::FirstFrame
                } else {
                    Condition::LastFrame
                });
                ni += 1;
                presentation.push(Presentation::Text(format!("<Picture {ni}>: ")));
                presentation.push(Presentation::Vision(Box::new(pair(pixels, 0, 0))));
            }
            Input::Image {
                path,
                width,
                height,
            } => {
                ensure!(
                    family == "ref2va"
                        && *width > 0
                        && *height > 0
                        && width.is_multiple_of(32)
                        && height.is_multiple_of(32),
                    "reference image requires Ref2VA and dimensions divisible by 32"
                );
                ni += 1;
                ensure!(ni <= 9, "at most 9 reference images");
                let pixels = media::frames(path, *width, *height, 1, device)?;
                let z = video_vae.as_ref().unwrap().encode(pixels.clone())?;
                visual.push(patchify(z));
                conditions.push(Condition::Image {
                    height: height / 16,
                    width: width / 16,
                });
                presentation.push(Presentation::Text(format!("<Picture {ni}>: ")));
                presentation.push(Presentation::Vision(Box::new(pair(pixels, 0, 0))));
            }
            Input::Audio { path } => {
                ensure!(family == "ref2va", "reference audio requires Ref2VA weights");
                na += 1;
                ensure!(na <= 3, "at most 3 reference audio files");
                let wave = media::audio(path, 15.0, device)?;
                ensure!(
                    wave.dims()[2] >= 64000,
                    "reference audio must be at least 2 seconds"
                );
                let z = audio_vae.as_ref().unwrap().encode(wave)?;
                conditions.push(Condition::Audio {
                    frames: z.dims()[3],
                });
                audio.push(pack_audio(z));
                presentation.push(Presentation::Text(format!("<Audio {na}>: ")));
            }
            Input::Video {
                path,
                width,
                height,
                soundtrack,
            } => {
                ensure!(
                    family == "ref2va"
                        && *width > 0
                        && *height > 0
                        && width.is_multiple_of(32)
                        && height.is_multiple_of(32),
                    "reference video requires Ref2VA and dimensions divisible by 32"
                );
                nv += 1;
                ensure!(nv <= 3, "at most 3 reference videos");
                let mut pixels = media::frames(path, *width, *height, 360, device)?;
                let mut n = pixels.dims()[2];
                ensure!(n >= 48, "reference video must be at least 2 seconds");
                while n % 17 != 5 {
                    n -= 1;
                }
                pixels = pixels.slice([0..1, 0..3, 0..n, 0..*height, 0..*width]);
                let z = video_vae.as_ref().unwrap().encode(pixels.clone())?;
                let mut at = 0;
                if let Some(st_path) = soundtrack {
                    let wave = media::audio(st_path, 15.0, device)?;
                    let a = audio_vae.as_ref().unwrap().encode(wave)?;
                    at = a.dims()[3];
                    audio.push(pack_audio(a));
                    na += 1;
                    ensure!(
                        na <= 3,
                        "at most 3 reference audio streams including video soundtracks"
                    );
                    presentation.push(Presentation::Text(format!("<Audio {na}>: ")));
                }
                conditions.push(Condition::Video {
                    frames: z.dims()[2],
                    height: height / 16,
                    width: width / 16,
                    audio_frames: at,
                });
                visual.push(patchify(z));
                presentation.push(Presentation::Text(format!("<Video {nv}>: ")));
                let sample: Vec<usize> = (0..n).step_by(12).collect();
                for i in (0..sample.len()).step_by(2) {
                    let a = sample[i];
                    let b = sample[(i + 1).min(sample.len() - 1)];
                    let timestamp = (a + b) as f64 / 48.0;
                    presentation.push(Presentation::Text(format!("<{timestamp:.1} seconds>")));
                    presentation.push(Presentation::Vision(Box::new(pair(pixels.clone(), a, b))));
                }
            }
        }
    }

    drop(video_vae);
    drop(audio_vae);
    sync_and_cleanup(device)?;

    presentation.push(Presentation::Text(prompt.text.to_owned()));
    let (text, tags, visual) =
        encode_presentation(presentation, prompt, capture_dir, visual, device)?;
    let audio = if audio.is_empty() {
        None
    } else {
        Some(Tensor::cat(audio, 0))
    };

    Ok(Prepared {
        text,
        tags,
        conditions,
        visual,
        audio,
    })
}

/// Encodes prompt text and up to 16 reference images for `MiniMax-H3-Image` generation.
///
/// Each [`Input::Image`] is encoded at short-edge `1024` for Qwen3-VL vision understanding and at
/// short-edge `[1024, 2048]` (or explicit mod-32 `width x height`) through [`ImageVae`] at
/// `vae_path`, releasing [`ImageVae`] before running Qwen3-VL.
///
/// # Errors
///
/// Returns an error if required encoder/tokenizer paths are missing,
/// more than 16 conditions or non-`image` conditions are supplied, or image decoding/encoding fails.
pub fn prepare_image(
    prompt: &Prompt<'_>,
    vae_path: Option<&Path>,
    capture_dir: Option<&Path>,
    device: &Device,
) -> Result<ImagePrepared> {
    ensure!(
        prompt.conditions.len() <= 16,
        "MiniMax-H3-Image accepts at most 16 reference images"
    );

    let mut ref_latents = Vec::with_capacity(prompt.conditions.len());
    let mut visual = Vec::with_capacity(prompt.conditions.len());
    let mut presentation = Vec::new();
    let mut first_vae_canvas: Option<(usize, usize)> = None;

    if !prompt.conditions.is_empty() {
        let ivw = ImageVae::load(
            vae_path.context("missing image_vae for reference images")?,
            device,
        )?;
        for (idx, input) in prompt.conditions.iter().enumerate() {
            let Input::Image {
                path,
                width,
                height,
            } = input
            else {
                bail!("MiniMax-H3-Image only accepts `image` reference conditions");
            };
            let (orig_w, orig_h) = media::image_dimensions(path)?;
            let (qw, qh) = media::size_short_edge(orig_w, orig_h, 1024, 1024)?;
            let (vw_px, vh_px) = if *width > 0 || *height > 0 {
                ensure!(
                    *width > 0
                        && *height > 0
                        && width.is_multiple_of(32)
                        && height.is_multiple_of(32),
                    "explicit reference image dimensions must both be positive multiples of 32"
                );
                (*width, *height)
            } else {
                media::size_short_edge(orig_w, orig_h, 1024, 2048)?
            };
            first_vae_canvas.get_or_insert((vw_px, vh_px));
            let vae_pixels = media::image_frame(path, vw_px, vh_px, device)?;
            let qwen_pixels = if (qw, qh) == (vw_px, vh_px) {
                vae_pixels.clone()
            } else {
                media::image_frame(path, qw, qh, device)?
            };
            let z = ivw.encode(vae_pixels)?;
            ref_latents.push([vh_px / 16, vw_px / 16]);
            visual.push(patchify(z));
            let ni = idx + 1;
            presentation.push(Presentation::Text(format!("Picture {ni}: ")));
            presentation.push(Presentation::Vision(Box::new(pair(qwen_pixels, 0, 0))));
        }
        drop(ivw);
        sync_and_cleanup(device)?;
    }

    presentation.push(Presentation::Text(prompt.text.to_owned()));
    let (text, tags, visual) =
        encode_presentation(presentation, prompt, capture_dir, visual, device)?;

    Ok(ImagePrepared {
        text,
        tags,
        ref_latents,
        visual,
        default_canvas: first_vae_canvas.unwrap_or((2048, 2048)),
    })
}
