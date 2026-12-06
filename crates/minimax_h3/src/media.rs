//! FFmpeg-backed image, video, and stereo audio decoding, probing, and encoding utilities.
//!
//! External media I/O shells out to an `ffmpeg` subprocess resolved by [`ffmpeg`]:
//! 1. `MINIMAX_H3_FFMPEG` (or fallback `NEPTUNE_H3_FFMPEG`) environment variable if set.
//! 2. Standard system locations (`/opt/homebrew/bin/ffmpeg`, `/usr/local/bin/ffmpeg`,
//!    `/usr/bin/ffmpeg`).
//! 3. `"ffmpeg"` on `PATH`.
//!
//! Image dimension probing ([`image_dimensions`]) reads the 24-byte PNG signature and big-endian
//! `IHDR` header directly before falling back to `ffmpeg -i` stream metadata parsing for other
//! container formats. Visual decoders normalize `rgb24` frames to `[0.0, 1.0]` `F32` in
//! `[1, 3, T, H, W]` layout using Lanczos rescaling when dimensions change, and [`audio`] resamples
//! waveforms to 32 kHz stereo `f32le` in `[1, 2, samples]` layout.

use crate::{Device, Tensor, TensorData};
use anyhow::{Context, Result, ensure};
use std::{
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

/// Resolves the `ffmpeg` executable path used for media decoding, PNG encoding, and MP4 muxing.
///
/// Checks `MINIMAX_H3_FFMPEG`, then `NEPTUNE_H3_FFMPEG`, then `/opt/homebrew/bin/ffmpeg`,
/// `/usr/local/bin/ffmpeg`, and `/usr/bin/ffmpeg`, before falling back to `"ffmpeg"` on `PATH`.
pub fn ffmpeg() -> PathBuf {
    if let Some(p) = std::env::var_os("MINIMAX_H3_FFMPEG")
        .or_else(|| std::env::var_os("NEPTUNE_H3_FFMPEG"))
    {
        return p.into();
    }
    for candidate in [
        "/opt/homebrew/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
        "/usr/bin/ffmpeg",
    ] {
        let p = Path::new(candidate);
        if p.is_file() {
            return p.to_path_buf();
        }
    }
    "ffmpeg".into()
}

/// Verifies that [`ffmpeg`] can be invoked (`ffmpeg -version`).
///
/// # Errors
///
/// Returns an error if `ffmpeg` is missing or exits with a non-zero status.
pub fn preflight() -> Result<()> {
    ensure!(
        Command::new(ffmpeg())
            .arg("-version")
            .output()
            .context("install ffmpeg or set MINIMAX_H3_FFMPEG")?
            .status
            .success(),
        "ffmpeg unavailable"
    );
    Ok(())
}

/// Clamps the short edge of `(width, height)` into `[low, high]` while preserving aspect ratio,
/// then rounds both sides to positive multiples of `32`.
///
/// # Errors
///
/// Returns an error if `width == 0`, `height == 0`, `low == 0`, or `low > high`.
///
/// # Examples
///
/// ```
/// use minimax_h3::media::size_short_edge;
///
/// assert_eq!(size_short_edge(1536, 1024, 1024, 2048).unwrap(), (1536, 1024));
/// assert_eq!(size_short_edge(600, 400, 1024, 1024).unwrap(), (1536, 1024));
/// ```
pub fn size_short_edge(
    width: usize,
    height: usize,
    low: usize,
    high: usize,
) -> Result<(usize, usize)> {
    ensure!(
        width > 0 && height > 0 && low > 0 && low <= high,
        "invalid dimensions ({width}x{height}) or short-edge bounds [{low}, {high}]"
    );
    let short = width.min(height) as f64;
    let scale = if short < low as f64 {
        low as f64 / short
    } else if short > high as f64 {
        high as f64 / short
    } else {
        1.0
    };
    let round32 = |v: f64| (((v / 32.0).round() as usize).max(1)) * 32;
    Ok((
        round32(width as f64 * scale),
        round32(height as f64 * scale),
    ))
}

fn parse_ffmpeg_video_dims(stderr: &str) -> Option<(usize, usize)> {
    for line in stderr.lines() {
        if !line.contains("Stream #") || !line.contains("Video:") {
            continue;
        }
        for part in line.split(',') {
            for tok in part.split_whitespace() {
                if let Some((w_str, h_str)) = tok.split_once('x')
                    && let (Ok(w), Ok(h)) = (w_str.parse::<usize>(), h_str.parse::<usize>())
                    && w > 0
                    && h > 0
                {
                    return Some((w, h));
                }
            }
        }
    }
    None
}

/// Probes pixel `(width, height)` of an image or video file.
///
/// Inspects the 24-byte PNG signature and big-endian `IHDR` header directly when `path` is a PNG
/// file; otherwise runs `ffmpeg -i` and parses the first `Video:` stream line from stderr.
///
/// # Errors
///
/// Returns an error if `path` cannot be opened, reports zero width or height, or has no parseable
/// video/image stream.
pub fn image_dimensions(path: &Path) -> Result<(usize, usize)> {
    let mut f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut hdr = [0u8; 24];
    if f.read_exact(&mut hdr).is_ok()
        && &hdr[0..8] == b"\x89PNG\r\n\x1a\n"
        && &hdr[12..16] == b"IHDR"
    {
        let w = u32::from_be_bytes(hdr[16..20].try_into().unwrap()) as usize;
        let h = u32::from_be_bytes(hdr[20..24].try_into().unwrap()) as usize;
        ensure!(w > 0 && h > 0, "invalid PNG dimensions in {}", path.display());
        return Ok((w, h));
    }
    drop(f);
    let out = Command::new(ffmpeg())
        .args(["-hide_banner", "-i"])
        .arg(path)
        .output()
        .with_context(|| format!("probe {}", path.display()))?;
    let stderr = String::from_utf8_lossy(&out.stderr);
    parse_ffmpeg_video_dims(&stderr).with_context(|| {
        format!(
            "could not determine image dimensions for {}: {stderr}",
            path.display()
        )
    })
}

/// Decodes a single image into a `[1, 3, 1, height, width]` RGB `F32` tensor normalized to `[0.0, 1.0]`.
///
/// Applies Lanczos rescaling (`scale=width:height:flags=lanczos`) only when [`image_dimensions`]
/// differs from `(width, height)`.
///
/// # Errors
///
/// Returns an error if `ffmpeg` fails to decode `path` or produces a byte count other than
/// `width * height * 3`.
pub fn image_frame(path: &Path, width: usize, height: usize, device: &Device) -> Result<Tensor<5>> {
    let native = image_dimensions(path).ok();
    let mut cmd = Command::new(ffmpeg());
    cmd.args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .arg("-an");
    if native != Some((width, height)) {
        cmd.args(["-vf", &format!("scale={width}:{height}:flags=lanczos")]);
    }
    let out = cmd
        .args([
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ])
        .output()?;
    ensure!(
        out.status.success(),
        "decode image {}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    let expected = width * height * 3;
    ensure!(
        out.stdout.len() == expected,
        "decoded image byte count {} != expected {expected}",
        out.stdout.len()
    );
    let values = out
        .stdout
        .into_iter()
        .map(|b| b as f32 / 255.0)
        .collect::<Vec<_>>();
    Ok(
        Tensor::<4>::from_data(TensorData::new(values, [1, height, width, 3]), device)
            .permute([3, 0, 1, 2])
            .reshape([1, 3, 1, height, width]),
    )
}

/// Encodes a pre-packed `rgb24` (`width * height * 3` bytes) frame buffer to a PNG file via `ffmpeg`.
///
/// # Errors
///
/// Returns an error if `rgb.len() != width * height * 3` or if `ffmpeg` fails to write `path`.
pub fn save_png_rgb24(path: &Path, rgb: &[u8], width: usize, height: usize) -> Result<()> {
    ensure!(
        rgb.len() == width * height * 3,
        "save_png_rgb24 expects {} bytes for {}x{}, got {}",
        width * height * 3,
        width,
        height,
        rgb.len()
    );
    let mut child = Command::new(ffmpeg())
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
            &format!("{width}x{height}"),
            "-i",
            "pipe:0",
            "-frames:v",
            "1",
            "-c:v",
            "png",
        ])
        .arg(path)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("ffmpeg is required for PNG output")?;
    child
        .stdin
        .take()
        .context("missing ffmpeg stdin")?
        .write_all(rgb)?;
    let out = child.wait_with_output()?;
    ensure!(
        out.status.success(),
        "ffmpeg PNG encode failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    Ok(())
}

/// Encodes a `[1, 3, 1, H, W]` RGB `F32` tensor (`[0.0, 1.0]`) to a PNG file via `ffmpeg`.
///
/// Pixel values are clamped to `[0.0, 1.0]`, scaled by `255.0`, and rounded to `u8`.
///
/// # Errors
///
/// Returns an error if `pixels` does not have leading dimensions `[1, 3, 1, ..]`, tensor readback
/// fails, or `ffmpeg` fails to write `path`.
pub fn save_png(path: &Path, pixels: Tensor<5>) -> Result<()> {
    let [b, c, t, h, w] = pixels.dims();
    ensure!(
        b == 1 && c == 3 && t == 1,
        "save_png expects [1, 3, 1, H, W], got {:?}",
        pixels.dims()
    );
    let planar = pixels
        .to_data_as::<f32>()
        .try_to_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    ensure!(planar.iter().all(|v| v.is_finite()), "non-finite decoded image");
    let hw = h * w;
    let mut rgb = vec![0u8; hw * 3];
    for p in 0..hw {
        rgb[p * 3] = (planar[p].clamp(0.0, 1.0) * 255.0).round() as u8;
        rgb[p * 3 + 1] = (planar[hw + p].clamp(0.0, 1.0) * 255.0).round() as u8;
        rgb[p * 3 + 2] = (planar[2 * hw + p].clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    save_png_rgb24(path, &rgb, w, h)
}

/// Decodes up to `count` frames from an image or video at 24 fps and `width x height` Lanczos scale.
///
/// Returns a `[1, 3, N, height, width]` RGB `F32` tensor normalized to `[0.0, 1.0]`, where
/// `1 <= N <= count` is the number of decoded frames.
///
/// # Errors
///
/// Returns an error if `ffmpeg` fails or returns an empty or partial frame buffer.
pub fn frames(
    path: &Path,
    width: usize,
    height: usize,
    count: usize,
    device: &Device,
) -> Result<Tensor<5>> {
    let out = Command::new(ffmpeg())
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .args([
            "-an",
            "-vf",
            &format!("fps=24,scale={width}:{height}:flags=lanczos"),
            "-frames:v",
            &count.to_string(),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ])
        .output()?;
    ensure!(
        out.status.success(),
        "decode {}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    let frame = width * height * 3;
    ensure!(
        !out.stdout.is_empty() && out.stdout.len().is_multiple_of(frame),
        "invalid decoded image/video"
    );
    let n = out.stdout.len() / frame;
    let values = out
        .stdout
        .into_iter()
        .map(|b| b as f32 / 255.0)
        .collect::<Vec<_>>();
    Ok(
        Tensor::<4>::from_data(TensorData::new(values, [n, height, width, 3]), device)
            .permute([3, 0, 1, 2])
            .reshape([1, 3, n, height, width]),
    )
}

/// Decodes up to `max_seconds` of audio resampled to 32 kHz stereo (`[1, 2, samples]` `F32`).
///
/// # Errors
///
/// Returns an error if `ffmpeg` fails or outputs zero or unaligned stereo `f32le` bytes.
pub fn audio(path: &Path, max_seconds: f64, device: &Device) -> Result<Tensor<3>> {
    let out = Command::new(ffmpeg())
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .args([
            "-vn",
            "-t",
            &max_seconds.to_string(),
            "-ar",
            "32000",
            "-ac",
            "2",
            "-f",
            "f32le",
            "pipe:1",
        ])
        .output()?;
    ensure!(
        out.status.success(),
        "decode audio {}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    ensure!(
        !out.stdout.is_empty() && out.stdout.len().is_multiple_of(8),
        "empty or malformed stereo waveform"
    );
    let samples = out.stdout.len() / 8;
    let values = out
        .stdout
        .chunks_exact(4)
        .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
        .collect::<Vec<_>>();
    Ok(Tensor::<3>::from_data(TensorData::new(values, [1, samples, 2]), device).swap_dims(1, 2))
}

/// Extracts the first video frame from `video_path` as a PNG image at `png_path` for Studio UI thumbnails.
///
/// # Errors
///
/// Returns an error if `ffmpeg` cannot be spawned or exits with a non-zero status.
pub fn extract_video_preview(video_path: &Path, png_path: &Path) -> Result<()> {
    let status = Command::new(ffmpeg())
        .args(["-hide_banner", "-loglevel", "error", "-y", "-i"])
        .arg(video_path)
        .args(["-frames:v", "1", "-c:v", "png"])
        .arg(png_path)
        .stdin(Stdio::null())
        .status()
        .context("ffmpeg failed to extract preview frame")?;
    ensure!(status.success(), "ffmpeg preview frame extraction failed");
    Ok(())
}
