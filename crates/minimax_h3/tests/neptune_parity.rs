//! Opt-in, real-checkpoint test: `cargo test -p minimax_h3 --test neptune_parity -- --ignored --nocapture --test-threads=1`.
#![cfg(feature = "neptune")]

use anyhow::{Context, Result, ensure};
use minimax_h3::{Device, Tensor, TensorData, device, dit::DitConfig, io, pipeline};
use std::{env, fs, path::Path, process::Command, sync::Mutex};

const WORKER_REQUEST: &str = "MINIMAX_H3_PARITY_WORKER_REQUEST";
static SERIAL_GATE: Mutex<()> = Mutex::new(());

fn run_worker_if_requested() -> Result<bool> {
    let Some(path) = env::var_os(WORKER_REQUEST) else {
        return Ok(false);
    };
    let req = pipeline::Generate::read_json(Path::new(&path))?;
    let enabled = env::var_os("MINIMAX_NO_NEPTUNE").is_none();
    let dev = device();
    ensure!(
        minimax_h3::ensure_neptune_installed() == enabled,
        "wrong Neptune installation state"
    );
    pipeline::generate(&req, &dev)?;
    let s = mini_neptune::stats();
    let fused = s.fused_regions;
    ensure!(
        (fused > 0) == enabled,
        "Neptune enabled={enabled}, fused calls={fused}"
    );
    Ok(true)
}

fn compare<const D: usize>(
    dir: &Path,
    name: &str,
    key: &str,
    shape: [usize; D],
    dev: &Device,
) -> Result<io::Metrics> {
    let read = |mode: &str| {
        io::load::<D>(
            &dir.join(mode).join(format!("{name}.safetensors")),
            key,
            dev,
        )
    };
    let reference = read("off")?;
    ensure!(
        reference.dims() == shape,
        "{name}: expected {shape:?}, got {:?}",
        reference.dims()
    );
    io::compare(&read("on")?, &reference).with_context(|| format!("comparing {name}"))
}

#[test]
#[ignore = "requires Metal, ffmpeg, and local FL2VA DiT, video VAE and audio VAE checkpoints"]
fn tiny_av_matches_without_neptune() -> Result<()> {
    // device() installs the provider once per process. Never toggle it in a shared test process.
    if run_worker_if_requested()? {
        return Ok(());
    }
    let _guard = SERIAL_GATE.lock().unwrap_or_else(|e| e.into_inner());

    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("h3-parity-{:016x}", rand::random::<u64>()));
    let template = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/cases/01_t2va.json");
    let mut req = pipeline::Generate {
        save_intermediates: true,
        width: 64,
        height: 64,
        frames: 5,
        steps: 2,
        seed: 42,
        stream_weights: true,
        dtype: "f32".into(),
        noise: None,
        text_encoder: None,
        tokenizer: None,
        ..pipeline::Generate::from_case(&template, dir.join("off"))?
    };
    for (var, path) in [
        ("MINIMAX_H3_FL2VA_DIT", &mut req.dit),
        ("MINIMAX_H3_VIDEO_VAE", &mut req.video_vae),
        ("MINIMAX_H3_AUDIO_VAE", &mut req.audio_vae),
    ] {
        if let Some(p) = env::var_os(var) {
            *path = p.into();
        }
        ensure!(
            path.exists(),
            "missing {}; set {var} to the checkpoint path",
            path.display()
        );
    }

    fs::create_dir(&dir)?;
    eprintln!("Parity artifacts (retained on failure): {}", dir.display());
    let dev = device();
    let width = DitConfig::resolve_path(&req.dit)?.text_dim;
    let values: Vec<f32> = (0..8 * width)
        .map(|i| ((i * 73 % 251) as f32 - 125.0) / 125.0)
        .collect();
    let text = dir.join("text.safetensors");
    io::save(
        &text,
        "output",
        &Tensor::<2>::from_data(TensorData::new(values, [8, width]), &dev),
    )?;
    req.text = Some(text);

    for mode in ["off", "on"] {
        let mut child = Command::new(env::current_exe()?);
        if mode == "off" {
            child.env("MINIMAX_NO_NEPTUNE", "1");
        } else {
            child.env_remove("MINIMAX_NO_NEPTUNE");
            req.noise = Some(dir.join("off/noise"));
        }
        req.output = dir.join(mode);
        let request = dir.join(format!("{mode}.json"));
        fs::write(&request, serde_json::to_vec(&req)?)?;
        let out = child
            .env(WORKER_REQUEST, request)
            .args([
                "--ignored",
                "--exact",
                stringify!(tiny_av_matches_without_neptune),
                "--nocapture",
            ])
            .output()?;
        ensure!(
            out.status.success(),
            "{mode} worker: {}\n{}\n{}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    for input in [
        "text.safetensors",
        "noise/video.safetensors",
        "noise/audio.safetensors",
    ] {
        ensure!(
            fs::read(dir.join("off").join(input))? == fs::read(dir.join("on").join(input))?,
            "different input: {input}"
        );
    }
    let outputs = [
        (
            "video-latent",
            compare(&dir, "video-latent", "input", [1, 24, 2, 4, 4], &dev)?,
        ),
        (
            "audio-latent",
            compare(&dir, "audio-latent", "input", [1, 32, 2, 8], &dev)?,
        ),
        (
            "pixels",
            compare(&dir, "pixels", "output", [1, 3, 5, 64, 64], &dev)?,
        ),
        (
            "audio",
            compare(&dir, "audio", "output", [1, 2, 6400], &dev)?,
        ),
    ];
    for (name, m) in &outputs {
        eprintln!(
            "{name}: cosine={:.6}, relative_l2={:.6}",
            m.cosine, m.relative_l2
        );
    }
    for (name, m) in outputs {
        ensure!(
            m.cosine >= 0.99999 && m.relative_l2 <= 2e-3,
            "{name} differs with Neptune: {m:?}"
        );
    }
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
#[ignore = "requires Metal, ffmpeg, and local H3-Image DiT and image/video VAE checkpoints"]
fn bf16_tiny_image_matches_without_neptune() -> Result<()> {
    if run_worker_if_requested()? {
        return Ok(());
    }
    let _guard = SERIAL_GATE.lock().unwrap_or_else(|e| e.into_inner());

    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("h3-parity-img-{:016x}", rand::random::<u64>()));
    let template = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/cases/08_t2i.json");
    let mut req = pipeline::Generate {
        save_intermediates: true,
        width: 64,
        height: 64,
        frames: 1,
        steps: 2,
        seed: 42,
        stream_weights: true,
        dtype: "bf16".into(),
        noise: None,
        text_encoder: None,
        tokenizer: None,
        ..pipeline::Generate::from_case(&template, dir.join("off"))?
    };
    if let Some(p) = env::var_os("MINIMAX_H3_IMAGE_DIT") {
        req.dit = p.into();
    }
    if let Some(p) = env::var_os("MINIMAX_H3_IMAGE_VAE") {
        req.image_vae = Some(p.into());
    }
    if let Some(p) = env::var_os("MINIMAX_H3_VIDEO_VAE") {
        req.video_vae = p.into();
    }
    ensure!(
        req.dit.exists(),
        "missing {}; set MINIMAX_H3_IMAGE_DIT to the checkpoint path",
        req.dit.display()
    );

    fs::create_dir(&dir)?;
    eprintln!(
        "Image BF16 parity artifacts (retained on failure): {}",
        dir.display()
    );
    let dev = device();
    let width = DitConfig::resolve_path(&req.dit)?.text_dim;
    let values: Vec<f32> = (0..8 * width)
        .map(|i| ((i * 73 % 251) as f32 - 125.0) / 125.0)
        .collect();
    let text = dir.join("text.safetensors");
    io::save(
        &text,
        "output",
        &Tensor::<2>::from_data(TensorData::new(values, [8, width]), &dev),
    )?;
    req.text = Some(text);

    for mode in ["off", "on"] {
        let mut child = Command::new(env::current_exe()?);
        if mode == "off" {
            child.env("MINIMAX_NO_NEPTUNE", "1");
        } else {
            child.env_remove("MINIMAX_NO_NEPTUNE");
            req.noise = Some(dir.join("off/noise"));
        }
        req.output = dir.join(mode);
        let request = dir.join(format!("{mode}.json"));
        fs::write(&request, serde_json::to_vec(&req)?)?;
        let out = child
            .env(WORKER_REQUEST, request)
            .args([
                "--ignored",
                "--exact",
                stringify!(bf16_tiny_image_matches_without_neptune),
                "--nocapture",
            ])
            .output()?;
        ensure!(
            out.status.success(),
            "{mode} worker: {}\n{}\n{}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    for input in ["text.safetensors", "noise/image.safetensors"] {
        ensure!(
            fs::read(dir.join("off").join(input))? == fs::read(dir.join("on").join(input))?,
            "different input: {input}"
        );
    }
    let outputs = [
        (
            "image-latent",
            compare(&dir, "image-latent", "input", [1, 24, 1, 4, 4], &dev)?,
        ),
        (
            "pixels",
            compare(&dir, "pixels", "output", [1, 3, 1, 64, 64], &dev)?,
        ),
    ];
    for (name, m) in &outputs {
        eprintln!(
            "[image bf16] {name}: cosine={:.6}, relative_l2={:.6}",
            m.cosine, m.relative_l2
        );
    }
    for (name, m) in outputs {
        ensure!(
            m.cosine >= 0.995 && m.relative_l2 <= 0.08,
            "{name} BF16 differs with Neptune: {m:?}"
        );
    }
    fs::remove_dir_all(dir)?;
    Ok(())
}
