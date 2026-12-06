//! Opt-in, real-checkpoint fast-path parity tests:
//! `cargo test --release -p minimax_h3 --no-default-features --features neptune --test fast_path_parity -- --ignored --nocapture --test-threads=1`
//!
//! Verifies:
//! 1. Exact (`F32`, `cosine >= 0.99999`, `relative_l2 <= 1e-3`) end-to-end parity between resident
//!    slab execution (`stream_weights = false`, including `VideoVae` fused `VitBlock` kernels and
//!    `AudioVae` 1D convs) and per-block streamed execution (`stream_weights = true`) on `FL2VA`.
//! 2. Multi-step `BF16` parity (`cosine >= 0.995`, `relative_l2 <= 0.08`) between resident
//!    private-GPU slab execution (`stream_weights = false`) and streamed Burn + `mini-neptune`
//!    execution (`stream_weights = true`) on `H3-Image` PDD + `ImageVae`.
#![cfg(feature = "neptune")]

use anyhow::{Context, Result, ensure};
use minimax_h3::{
    Device, Tensor, TensorData, device, dit::DitConfig, io, pipeline, sync_and_cleanup,
};
use std::{
    env, fs,
    path::{Path, PathBuf},
    sync::Mutex,
};

static SERIAL_GATE: Mutex<()> = Mutex::new(());

fn compare_dirs<const D: usize>(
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
    let reference = read("stream")?;
    ensure!(
        reference.dims() == shape,
        "{name}: expected {shape:?}, got {:?}",
        reference.dims()
    );
    io::compare(&read("resident")?, &reference).with_context(|| format!("comparing {name}"))
}

fn write_synthetic_text(dir: &Path, dit_path: &Path, rows: usize, dev: &Device) -> Result<PathBuf> {
    let width = DitConfig::resolve_path(dit_path)?.text_dim;
    let values: Vec<f32> = (0..rows * width)
        .map(|i| ((i * 73 % 251) as f32 - 125.0) / 125.0)
        .collect();
    let text = dir.join("text.safetensors");
    io::save(
        &text,
        "output",
        &Tensor::<2>::from_data(TensorData::new(values, [rows, width]), dev),
    )?;
    Ok(text)
}

#[test]
#[ignore = "requires Metal, ffmpeg, and local FL2VA DiT, video VAE, and audio VAE checkpoints"]
fn f32_av_resident_and_vae_fast_path_matches_streamed() -> Result<()> {
    let _guard = SERIAL_GATE.lock().unwrap_or_else(|e| e.into_inner());
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("h3-fast-av-f32-{:016x}", rand::random::<u64>()));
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
        ..pipeline::Generate::from_case(&template, dir.join("stream"))?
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

    fs::create_dir_all(&dir)?;
    eprintln!(
        "F32 AV resident/stream parity artifacts (retained on failure): {}",
        dir.display()
    );

    let dev = device();
    req.text = Some(write_synthetic_text(&dir, &req.dit, 8, &dev)?);

    req.stream_weights = true;
    pipeline::generate(&req, &dev)?;
    sync_and_cleanup(&dev)?;

    req.stream_weights = false;
    req.noise = Some(dir.join("stream/noise"));
    req.output = dir.join("resident");
    pipeline::generate(&req, &dev)?;
    sync_and_cleanup(&dev)?;

    for input in [
        "text.safetensors",
        "noise/video.safetensors",
        "noise/audio.safetensors",
    ] {
        ensure!(
            fs::read(dir.join("stream").join(input))?
                == fs::read(dir.join("resident").join(input))?,
            "different input: {input}"
        );
    }

    let outputs = [
        (
            "video-latent",
            compare_dirs(&dir, "video-latent", "input", [1, 24, 2, 4, 4], &dev)?,
        ),
        (
            "audio-latent",
            compare_dirs(&dir, "audio-latent", "input", [1, 32, 2, 8], &dev)?,
        ),
        (
            "pixels",
            compare_dirs(&dir, "pixels", "output", [1, 3, 5, 64, 64], &dev)?,
        ),
        (
            "audio",
            compare_dirs(&dir, "audio", "output", [1, 2, 6400], &dev)?,
        ),
    ];

    for (name, m) in &outputs {
        eprintln!(
            "[av f32 resident vs stream] {name}: cosine={:.6}, relative_l2={:.6}, max_abs={:.6}",
            m.cosine, m.relative_l2, m.max_abs
        );
    }
    for (name, m) in outputs {
        ensure!(
            m.cosine >= 0.99999 && m.relative_l2 <= 1e-3,
            "{name} F32 resident drifted from streamed reference: {m:?}"
        );
    }

    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
#[ignore = "requires Metal, ffmpeg, and local H3-Image DiT and image/video VAE checkpoints"]
fn bf16_image_pdd_resident_matches_streamed() -> Result<()> {
    let _guard = SERIAL_GATE.lock().unwrap_or_else(|e| e.into_inner());
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("h3-fast-img-{:016x}", rand::random::<u64>()));
    let template = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/cases/08_t2i.json");
    let mut req = pipeline::Generate {
        save_intermediates: true,
        width: 64,
        height: 64,
        frames: 1,
        steps: 3,
        seed: 42,
        stream_weights: true,
        dtype: "bf16".into(),
        noise: None,
        text_encoder: None,
        tokenizer: None,
        ..pipeline::Generate::from_case(&template, dir.join("stream"))?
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
    let vae_ok = req
        .image_vae
        .as_deref()
        .is_some_and(|p| !p.as_os_str().is_empty() && p.exists())
        || (!req.video_vae.as_os_str().is_empty() && req.video_vae.exists());
    ensure!(
        vae_ok,
        "missing H3-Image VAE; set MINIMAX_H3_IMAGE_VAE or MINIMAX_H3_VIDEO_VAE"
    );

    fs::create_dir_all(&dir)?;
    eprintln!(
        "H3-Image BF16 fast-path parity artifacts (retained on failure): {}",
        dir.display()
    );

    let dev = device();
    req.text = Some(write_synthetic_text(&dir, &req.dit, 8, &dev)?);

    req.stream_weights = true;
    pipeline::generate(&req, &dev)?;
    sync_and_cleanup(&dev)?;

    req.stream_weights = false;
    req.noise = Some(dir.join("stream/noise"));
    req.output = dir.join("resident");
    pipeline::generate(&req, &dev)?;
    sync_and_cleanup(&dev)?;

    for input in ["text.safetensors", "noise/image.safetensors"] {
        ensure!(
            fs::read(dir.join("stream").join(input))?
                == fs::read(dir.join("resident").join(input))?,
            "different input: {input}"
        );
    }

    let img_lat = compare_dirs(&dir, "image-latent", "input", [1, 24, 1, 4, 4], &dev)?;
    let pixels = compare_dirs(&dir, "pixels", "output", [1, 3, 1, 64, 64], &dev)?;
    eprintln!(
        "[image bf16 fast-path] image-latent: cosine={:.6}, relative_l2={:.6}, max_abs={:.6}",
        img_lat.cosine, img_lat.relative_l2, img_lat.max_abs
    );
    eprintln!(
        "[image bf16 fast-path] pixels: cosine={:.6}, relative_l2={:.6}, max_abs={:.6}",
        pixels.cosine, pixels.relative_l2, pixels.max_abs
    );
    ensure!(
        img_lat.cosine >= 0.995 && img_lat.relative_l2 <= 0.08,
        "image-latent BF16 resident fast-path drifted from streamed reference: {img_lat:?}"
    );
    ensure!(
        pixels.cosine >= 0.995 && pixels.relative_l2 <= 0.08,
        "image pixels BF16 resident fast-path drifted from streamed reference: {pixels:?}"
    );

    fs::remove_dir_all(dir)?;
    Ok(())
}
