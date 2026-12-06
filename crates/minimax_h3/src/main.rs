//! Command-line and Slint desktop Studio binary entrypoint for `minimax_h3`.
//!
//! Launches [`minimax_h3::studio::run`] when invoked without arguments (with the default `ui`
//! feature enabled) or dispatches generation, checkpoint inspection, kernel verification, and
//! isolated encoder/refiner/VAE/mux subcommands.

use anyhow::{Result, bail, ensure};
use burn::store::ModuleStore;
use clap::{Parser, Subcommand};
use minimax_h3::{
    DType,
    audio_vae::AudioVae,
    device,
    dit::{Dit, DitRunner},
    gguf::GgufStore,
    io, media,
    model_store::{StoreProbe, pytorch_store},
    pipeline,
    qwen3_vl_dense::{VisionModel, encode_text, tokenize},
    sync_and_cleanup,
    visual_vae::{ImageVae, VideoVae},
};
use std::{path::PathBuf, time::Instant};

#[derive(Parser)]
#[command(about = "MiniMax H3 on Burn (CLI + Slint Desktop Studio)")]
struct Args {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Launch the Slint desktop Studio UI
    #[cfg(feature = "ui")]
    Ui,
    /// Run generation from a JSON request file (alias of `generate`)
    Cli { request: PathBuf },
    /// Run generation from a JSON request file
    Generate { request: PathBuf },
    /// Load a full DiT .safetensors checkpoint onto Metal to verify loading and inspect memory
    TestLoad {
        path: PathBuf,
        #[arg(long)]
        hold: bool,
    },
    /// Inspect all tensor names, shapes, and dtypes in a .safetensors or .gguf checkpoint
    Inspect { weights: PathBuf },
    /// Run a quick Metal sanity check on Burn norms, matmul, and chunked attention
    CheckKernels,
    /// Encode a text prompt through Qwen3-VL 32B
    EncodeText {
        #[arg(long)]
        weights: PathBuf,
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long)]
        prompt: String,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value = "f32")]
        dtype: String,
    },
    /// Run the DiT TokenRefiner on saved text features
    Refine {
        #[arg(long)]
        weights: PathBuf,
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        reference: Option<PathBuf>,
        #[arg(long, default_value = "f32")]
        dtype: String,
    },
    /// Decode audio latents to stereo 32 kHz waveform safetensors
    DecodeAudio {
        #[arg(long)]
        weights: PathBuf,
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        reference: Option<PathBuf>,
    },
    /// Decode video latents to RGB frames safetensors
    DecodeVideo {
        #[arg(long)]
        weights: PathBuf,
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        reference: Option<PathBuf>,
    },
    /// Decode H3-Image latents to RGB safetensors (and optional PNG)
    DecodeImage {
        #[arg(long)]
        weights: PathBuf,
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        png: Option<PathBuf>,
        #[arg(long)]
        reference: Option<PathBuf>,
    },
    /// Run an isolated model component on FP32 safetensors fixtures
    Component {
        #[arg(long)]
        kind: String,
        #[arg(long)]
        weights: PathBuf,
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    /// Mux decoded RGB frames and stereo waveform safetensors into an MP4 file
    Mux {
        #[arg(long)]
        pixels: PathBuf,
        #[arg(long)]
        audio: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
}

fn parse_dtype(s: &str) -> Result<DType> {
    match s {
        "f32" => Ok(DType::F32),
        "bf16" => Ok(DType::BF16),
        "f16" => Ok(DType::F16),
        _ => bail!("unsupported dtype '{s}' (expected f32, bf16, or f16)"),
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    match args.command {
        #[cfg(feature = "ui")]
        None | Some(Command::Ui) => minimax_h3::studio::run(),
        #[cfg(not(feature = "ui"))]
        None => bail!("compiled without `ui` feature; pass a CLI subcommand (e.g. `generate`)"),

        Some(Command::Cli { request }) | Some(Command::Generate { request }) => {
            let dev = device();
            let gen_args = pipeline::Generate::read_json(&request)?;
            pipeline::generate(&gen_args, &dev)
        }

        Some(Command::TestLoad { path, hold }) => {
            let dev = device();
            let t0 = Instant::now();
            let (dit, report) = Dit::load(&path, &dev)?;
            sync_and_cleanup(&dev)?;
            let elapsed = t0.elapsed();

            let vp = dit.video_patch_proj.weight.val();
            let vo = dit.final_layer.video_out.weight.val();
            println!(
                "Loaded DiT in {:.2}s | applied={} unused={} missing={} errors={}",
                elapsed.as_secs_f64(),
                report.applied.len(),
                report.unused.len(),
                report.missing.len(),
                report.errors.len(),
            );
            println!(
                "  refiner_blocks={} dit_blocks={} audio_stream={} vp={:?} ({:?}) vo={:?} ({:?})",
                dit.token_refiner.blocks.len(),
                dit.blocks.len(),
                dit.audio_patch_proj.is_some(),
                vp.dims(),
                vp.dtype(),
                vo.dims(),
                vo.dtype(),
            );
            if !report.unused.is_empty() {
                println!("  unused keys: {:?}", report.unused);
            }
            if hold {
                println!("Model resident on Metal. Press Enter to exit...");
                let mut line = String::new();
                std::io::stdin().read_line(&mut line)?;
            }
            Ok(())
        }

        Some(Command::Inspect { weights }) => {
            if weights.extension().and_then(|e| e.to_str()) == Some("gguf") {
                let mut g = GgufStore::open(&weights, DType::F32)?;
                for k in g.keys().map_err(|e| anyhow::anyhow!(e))? {
                    println!("{k} {:?}", g.shape(&k)?);
                }
            } else {
                let mut st = pytorch_store(&weights)?;
                for k in st.keys().map_err(|e| anyhow::anyhow!(e))? {
                    println!("{k} {:?} ({:?})", st.shape(&k)?, st.dtype(&k)?);
                }
            }
            Ok(())
        }

        Some(Command::CheckKernels) => {
            println!("{}", minimax_h3::check_kernels()?);
            Ok(())
        }

        Some(Command::EncodeText {
            weights,
            tokenizer,
            prompt,
            output,
            dtype,
        }) => {
            let dev = device();
            let ids = tokenize(&tokenizer, &prompt)?;
            let dt = parse_dtype(&dtype)?;
            let t0 = Instant::now();
            let y = encode_text(&weights, &ids, dt, &dev)?;
            io::save(&output, "output", &y)?;
            println!("Qwen encoded {} tokens in {:.3}s", ids.len(), t0.elapsed().as_secs_f64());
            Ok(())
        }

        Some(Command::Refine {
            weights,
            input,
            output,
            reference,
            dtype,
        }) => {
            let dev = device();
            let dt = parse_dtype(&dtype)?;
            let runner = DitRunner::load(&weights, dt, true, &dev)?;
            let x = io::load::<2>(&input, "input", &dev)?;
            let t0 = Instant::now();
            let y = runner.refine(x);
            sync_and_cleanup(&dev)?;
            println!("TokenRefiner finished in {:.3}s", t0.elapsed().as_secs_f64());
            io::save(&output, "output", &y)?;
            if let Some(ref_path) = reference {
                let expected = io::load::<2>(&ref_path, "output", &dev)?;
                let m = io::compare(&y, &expected)?;
                println!("{}", serde_json::to_string_pretty(&m)?);
                ensure!(
                    m.relative_l2 < if dt == DType::F32 { 1e-3 } else { 0.03 },
                    "TokenRefiner relative L2 exceeded tolerance"
                );
            }
            Ok(())
        }

        Some(Command::DecodeAudio {
            weights,
            input,
            output,
            reference,
        }) => {
            let dev = device();
            let vae = AudioVae::load_decoder(&weights, &dev)?;
            let z = io::load::<4>(&input, "input", &dev)?;
            let t0 = Instant::now();
            let y = vae.decode(z)?;
            sync_and_cleanup(&dev)?;
            let decode_secs = t0.elapsed().as_secs_f64();
            io::save(&output, "output", &y)?;
            println!("Decoded audio {:?} in {:.3}s", y.dims(), decode_secs);
            if let Some(p) = reference {
                let r = io::load::<3>(&p, "output", &dev)?;
                let m = io::compare(&y, &r)?;
                println!("{}", serde_json::to_string_pretty(&m)?);
                ensure!(m.relative_l2 < 0.01, "audio decode tolerance exceeded");
            }
            Ok(())
        }

        Some(Command::DecodeVideo {
            weights,
            input,
            output,
            reference,
        }) => {
            let dev = device();
            let vae = VideoVae::load_decoder(&weights, &dev)?;
            let z = io::load::<5>(&input, "input", &dev)?;
            let t0 = Instant::now();
            let y = vae.decode(z)?;
            sync_and_cleanup(&dev)?;
            let decode_secs = t0.elapsed().as_secs_f64();
            io::save(&output, "output", &y)?;
            println!("Decoded video {:?} in {:.3}s", y.dims(), decode_secs);
            if let Some(p) = reference {
                let r = io::load::<5>(&p, "output", &dev)?;
                let m = io::compare(&y, &r)?;
                println!("{}", serde_json::to_string_pretty(&m)?);
                ensure!(m.relative_l2 < 0.01, "video decode tolerance exceeded");
            }
            Ok(())
        }

        Some(Command::DecodeImage {
            weights,
            input,
            output,
            png,
            reference,
        }) => {
            let dev = device();
            let vae = ImageVae::load(&weights, &dev)?;
            let z = io::load::<5>(&input, "input", &dev)?;
            let t0 = Instant::now();
            let y = vae.decode(z)?;
            sync_and_cleanup(&dev)?;
            io::save(&output, "output", &y)?;
            if let Some(png_path) = png {
                media::save_png(&png_path, y.clone())?;
            }
            println!("Decoded image {:?} in {:.3}s", y.dims(), t0.elapsed().as_secs_f64());
            if let Some(p) = reference {
                let r = io::load::<5>(&p, "output", &dev)?;
                let m = io::compare(&y, &r)?;
                println!("{}", serde_json::to_string_pretty(&m)?);
                ensure!(m.relative_l2 < 0.01, "image decode tolerance exceeded");
            }
            Ok(())
        }

        Some(Command::Component {
            kind,
            weights,
            input,
            output,
        }) => {
            let dev = device();
            std::fs::create_dir_all(&output)?;
            match kind.as_str() {
                "qwen" => {
                    let ids: Vec<u32> = io::load::<1>(&input, "input", &dev)?
                        .to_data()
                        .try_to_vec::<f32>()
                        .unwrap()
                        .into_iter()
                        .map(|x| x as u32)
                        .collect();
                    let y = encode_text(&weights, &ids, DType::F32, &dev)?;
                    io::save(&output.join("output.safetensors"), "output", &y)?;
                }
                "vision" => {
                    let vm = VisionModel::load(&weights, &dev)?;
                    let y = vm.encode(io::load::<4>(&input, "input", &dev)?)?;
                    io::save(&output.join("output.safetensors"), "output", &y.embedding)?;
                    for (i, z) in y.deepstack.iter().enumerate() {
                        io::save(
                            &output.join(format!("deepstack-{i}.safetensors")),
                            "output",
                            z,
                        )?;
                    }
                }
                "audio-encode" => {
                    let vae = AudioVae::load(&weights, &dev)?;
                    let y = vae.encode(io::load::<3>(&input, "input", &dev)?)?;
                    io::save(&output.join("output.safetensors"), "output", &y)?;
                }
                "video-encode" => {
                    let vae = VideoVae::load(&weights, &dev)?;
                    let y = vae.encode(io::load::<5>(&input, "input", &dev)?)?;
                    io::save(&output.join("output.safetensors"), "output", &y)?;
                }
                "image-encode" => {
                    let vae = ImageVae::load(&weights, &dev)?;
                    let noise_path = input
                        .parent()
                        .map(|d| d.join("posterior_noise.safetensors"))
                        .filter(|p| p.exists());
                    let posterior_noise = noise_path
                        .as_deref()
                        .map(|p| io::load::<5>(p, "input", &dev))
                        .transpose()?;
                    let y = vae.encode_with_noise(
                        io::load::<5>(&input, "input", &dev)?,
                        true,
                        posterior_noise,
                    )?;
                    io::save(&output.join("output.safetensors"), "output", &y)?;
                }
                "image-decode" => {
                    let vae = ImageVae::load(&weights, &dev)?;
                    let y = vae.decode(io::load::<5>(&input, "input", &dev)?)?;
                    io::save(&output.join("output.safetensors"), "output", &y)?;
                }
                _ => bail!(
                    "component kind must be: qwen, vision, audio-encode, video-encode, image-encode, or image-decode"
                ),
            }
            Ok(())
        }

        Some(Command::Mux {
            pixels,
            audio,
            output,
        }) => {
            let dev = device();
            pipeline::mux(
                &output,
                io::load::<5>(&pixels, "output", &dev)?,
                io::load::<3>(&audio, "output", &dev)?,
            )
        }
    }
}
