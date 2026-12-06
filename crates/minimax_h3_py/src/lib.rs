//! PyO3 `abi3-py310` native extension exposing `minimax_h3` + `mini-neptune` to Python and ComfyUI.
//!
//! Exports `_minimax_h3` for in-process execution inside ComfyUI on Apple Silicon (`Metal` +
//! `mini-neptune` algebraic fusion). All heavy GPU stages release the Python GIL via
//! [`Python::detach`], invoke optional per-step Python callbacks (`callback(stage, step, total)`)
//! so ComfyUI can drive live progress bars and raise `InterruptProcessingException`, and call
//! [`minimax_h3::sync_and_cleanup`] before returning or unwinding so Burn's Metal pool never holds
//! stale unified-memory pages alongside PyTorch MPS.

use anyhow::{Context, Result, bail, ensure};
use minimax_h3::{
    DType, Device, Tensor, TensorData,
    audio_vae::AudioVae,
    conditioning::{self, Input},
    device,
    layout::Condition,
    media,
    pipeline::{self, align_frames as align_frames_inner},
    sampling::{self, SamplingOptions, SamplingProgress},
    sync_and_cleanup,
    visual_vae::{ImageVae, VideoVae},
};
use pyo3::{
    exceptions::PyRuntimeError,
    prelude::*,
    types::{PyBytes, PyDict},
};
use std::path::{Path, PathBuf};

fn to_py_err(err: anyhow::Error) -> PyErr {
    PyRuntimeError::new_err(format!("{err:#}"))
}

fn expand_tilde(raw: &str) -> Result<PathBuf> {
    let p = Path::new(raw);
    if let Ok(rest) = p.strip_prefix("~") {
        let home = std::env::home_dir().context("cannot expand ~: HOME directory unset")?;
        Ok(home.join(rest))
    } else {
        Ok(p.to_path_buf())
    }
}

fn parse_dtype(s: &str) -> Result<DType> {
    match s {
        "f32" => Ok(DType::F32),
        "bf16" => Ok(DType::BF16),
        "f16" => Ok(DType::F16),
        _ => bail!("unsupported dtype '{s}' (expected 'f32', 'bf16', or 'f16')"),
    }
}

fn bytes_to_f32_vec(bytes: &[u8], expected_elems: usize, label: &str) -> Result<Vec<f32>> {
    ensure!(
        bytes.len() == expected_elems.saturating_mul(4),
        "{label}: byte length {} != expected {} ({expected_elems} f32 elements)",
        bytes.len(),
        expected_elems.saturating_mul(4),
    );
    let mut out = Vec::with_capacity(expected_elems);
    for chunk in bytes.chunks_exact(4) {
        let v = f32::from_le_bytes(chunk.try_into().unwrap());
        ensure!(v.is_finite(), "{label} contains non-finite value ({v})");
        out.push(v);
    }
    Ok(out)
}

fn tensor_from_bytes<const D: usize>(
    bytes: &[u8],
    shape_slice: &[usize],
    label: &str,
    dev: &Device,
) -> Result<Tensor<D>> {
    ensure!(
        shape_slice.len() == D,
        "{label}: expected rank-{D} shape, got {:?}",
        shape_slice
    );
    let mut shape = [0usize; D];
    shape.copy_from_slice(shape_slice);
    let elems: usize = shape.iter().product();
    let values = bytes_to_f32_vec(bytes, elems, label)?;
    Ok(Tensor::from_data(TensorData::new(values, shape), dev))
}

fn tensor_to_raw_f32<const D: usize>(x: &Tensor<D>, label: &str) -> Result<(Vec<u8>, Vec<usize>)> {
    let values = x
        .to_data_as::<f32>()
        .try_to_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("{label} device readback failed: {e:?}"))?;
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "{label} produced non-finite values"
    );
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Ok((bytes, x.dims().to_vec()))
}

fn notify_callback(
    cb: Option<&Py<PyAny>>,
    stage: &str,
    step: usize,
    total: usize,
) -> PyResult<()> {
    if let Some(func) = cb {
        Python::attach(|py| func.call1(py, (stage, step, total)).map(|_| ()))
    } else {
        Ok(())
    }
}

struct CleanupGuard<'a>(&'a Device);

impl Drop for CleanupGuard<'_> {
    fn drop(&mut self) {
        let _ = sync_and_cleanup(self.0);
    }
}

/// Returns static and runtime metadata about the loaded `_minimax_h3` Metal extension.
#[pyfunction]
fn runtime_info(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("version", env!("CARGO_PKG_VERSION"))?;
    d.set_item("backend", minimax_h3::backend_name(&minimax_h3::device()))?;
    d.set_item(
        "neptune_enabled",
        minimax_h3::ensure_neptune_installed(),
    )?;
    Ok(d.unbind())
}

/// Rounds `frames` up to the valid 3D VideoVAE frame grid `17k + 5` (`frames >= 5`).
#[pyfunction]
fn align_frames(frames: usize) -> usize {
    align_frames_inner(frames)
}

/// Flushes Metal command queues and releases unused Burn/CubeCL scratch buffers.
#[pyfunction]
fn cleanup_memory(py: Python<'_>) -> PyResult<()> {
    py.detach(|| sync_and_cleanup(&device())).map_err(to_py_err)
}

/// Runs a quick Metal sanity test over `softmax`, `RmsNorm`, `matmul`, and causal attention.
#[pyfunction]
fn check_kernels(py: Python<'_>) -> PyResult<String> {
    py.detach(|| {
        let dev = device();
        let _guard = CleanupGuard(&dev);
        minimax_h3::check_kernels()
    })
    .map_err(to_py_err)
}

/// Encodes multimodal prompt + optional keyframe/reference media for `fl2va` or `ref2va`.
#[pyfunction]
#[pyo3(signature = (
    family,
    prompt,
    text_encoder,
    tokenizer,
    width,
    height,
    seed=42,
    video_vae="",
    audio_vae="",
    conditions_json="[]",
    callback=None
))]
#[allow(clippy::too_many_arguments)]
fn encode_conditioning(
    py: Python<'_>,
    family: &str,
    prompt: &str,
    text_encoder: &str,
    tokenizer: &str,
    width: usize,
    height: usize,
    seed: u64,
    video_vae: &str,
    audio_vae: &str,
    conditions_json: &str,
    callback: Option<Py<PyAny>>,
) -> PyResult<Py<PyDict>> {
    notify_callback(callback.as_ref(), "conditioning", 0, 1)?;
    let family_owned = family.to_owned();
    let prompt_owned = prompt.to_owned();
    let te_path = expand_tilde(text_encoder).map_err(to_py_err)?;
    let tok_path = expand_tilde(tokenizer).map_err(to_py_err)?;
    let vv_path = (!video_vae.is_empty())
        .then(|| expand_tilde(video_vae))
        .transpose()
        .map_err(to_py_err)?;
    let av_path = (!audio_vae.is_empty())
        .then(|| expand_tilde(audio_vae))
        .transpose()
        .map_err(to_py_err)?;
    let inputs: Vec<Input> = serde_json::from_str(conditions_json)
        .context("invalid conditions_json")
        .map_err(to_py_err)?;

    let raw = py
        .detach(|| -> Result<_> {
            if !inputs.is_empty() {
                media::preflight()?;
            }
            let dev = device();
            let _guard = CleanupGuard(&dev);
            let prompt = conditioning::Prompt {
                text: &prompt_owned,
                encoder: &te_path,
                tokenizer: &tok_path,
                conditions: &inputs,
                seed,
            };
            let prepared = conditioning::prepare(
                &prompt,
                &family_owned,
                [width, height],
                vv_path.as_deref(),
                av_path.as_deref(),
                None,
                &dev,
            )?;
            let text = tensor_to_raw_f32(&prepared.text, "conditioning.text")?;
            let visual = match &prepared.visual {
                Some(v) => Some(tensor_to_raw_f32(v, "conditioning.visual")?),
                None => None,
            };
            let audio = match &prepared.audio {
                Some(a) => Some(tensor_to_raw_f32(a, "conditioning.audio")?),
                None => None,
            };
            let conds_json = serde_json::to_string(&prepared.conditions)?;
            Ok((text, prepared.tags, conds_json, visual, audio))
        })
        .map_err(to_py_err)?;

    notify_callback(callback.as_ref(), "conditioning", 1, 1)?;

    let out = PyDict::new(py);
    out.set_item("family", family)?;
    out.set_item("text_bytes", PyBytes::new(py, &raw.0.0))?;
    out.set_item("text_shape", raw.0.1)?;
    out.set_item("tags", raw.1)?;
    out.set_item("conditions_json", raw.2)?;
    if let Some((vb, vs)) = raw.3 {
        out.set_item("visual_bytes", PyBytes::new(py, &vb))?;
        out.set_item("visual_shape", vs)?;
    } else {
        out.set_item("visual_bytes", py.None())?;
        out.set_item("visual_shape", py.None())?;
    }
    if let Some((ab, as_)) = raw.4 {
        out.set_item("audio_bytes", PyBytes::new(py, &ab))?;
        out.set_item("audio_shape", as_)?;
    } else {
        out.set_item("audio_bytes", py.None())?;
        out.set_item("audio_shape", py.None())?;
    }
    out.set_item("width", width)?;
    out.set_item("height", height)?;
    out.set_item("seed", seed)?;
    Ok(out.unbind())
}

/// Encodes prompt + up to 16 reference images for `MiniMax-H3-Image`.
#[pyfunction]
#[pyo3(signature = (
    prompt,
    text_encoder,
    tokenizer,
    image_vae="",
    seed=42,
    conditions_json="[]",
    callback=None
))]
fn encode_image_conditioning(
    py: Python<'_>,
    prompt: &str,
    text_encoder: &str,
    tokenizer: &str,
    image_vae: &str,
    seed: u64,
    conditions_json: &str,
    callback: Option<Py<PyAny>>,
) -> PyResult<Py<PyDict>> {
    notify_callback(callback.as_ref(), "conditioning", 0, 1)?;
    let prompt_owned = prompt.to_owned();
    let te_path = expand_tilde(text_encoder).map_err(to_py_err)?;
    let tok_path = expand_tilde(tokenizer).map_err(to_py_err)?;
    let iv_path = (!image_vae.is_empty())
        .then(|| expand_tilde(image_vae))
        .transpose()
        .map_err(to_py_err)?;
    let inputs: Vec<Input> = serde_json::from_str(conditions_json)
        .context("invalid conditions_json")
        .map_err(to_py_err)?;

    let raw = py
        .detach(|| -> Result<_> {
            if !inputs.is_empty() {
                media::preflight()?;
                ensure!(
                    iv_path.is_some(),
                    "image_vae path is required when reference images are supplied"
                );
            }
            let dev = device();
            let _guard = CleanupGuard(&dev);
            let prompt = conditioning::Prompt {
                text: &prompt_owned,
                encoder: &te_path,
                tokenizer: &tok_path,
                conditions: &inputs,
                seed,
            };
            let prepared = conditioning::prepare_image(&prompt, iv_path.as_deref(), None, &dev)?;
            let text = tensor_to_raw_f32(&prepared.text, "image_conditioning.text")?;
            let visual = match &prepared.visual {
                Some(v) => Some(tensor_to_raw_f32(v, "image_conditioning.visual")?),
                None => None,
            };
            Ok((text, prepared.tags, prepared.ref_latents, visual, prepared.default_canvas))
        })
        .map_err(to_py_err)?;

    notify_callback(callback.as_ref(), "conditioning", 1, 1)?;

    let out = PyDict::new(py);
    out.set_item("family", "image")?;
    out.set_item("text_bytes", PyBytes::new(py, &raw.0.0))?;
    out.set_item("text_shape", raw.0.1)?;
    out.set_item("tags", raw.1)?;
    out.set_item("ref_latents", raw.2)?;
    if let Some((vb, vs)) = raw.3 {
        out.set_item("visual_bytes", PyBytes::new(py, &vb))?;
        out.set_item("visual_shape", vs)?;
    } else {
        out.set_item("visual_bytes", py.None())?;
        out.set_item("visual_shape", py.None())?;
    }
    out.set_item("default_canvas", raw.4)?;
    out.set_item("seed", seed)?;
    Ok(out.unbind())
}

fn sampling_callback(callback: Option<&Py<PyAny>>, event: SamplingProgress<'_>) -> Result<()> {
    match event {
        SamplingProgress::Refiner { steps } => notify_callback(callback, "refiner", 0, steps)?,
        SamplingProgress::Step {
            completed, total, ..
        } => notify_callback(callback, "denoise", completed, total)?,
        SamplingProgress::Denoise => {}
    }
    Ok(())
}

// A Python interrupt raised by the callback must reach ComfyUI with its original type.
fn sampling_error(error: anyhow::Error) -> PyErr {
    error.downcast::<PyErr>().unwrap_or_else(to_py_err)
}

/// Runs `TokenRefiner` and dual-schedule Euler denoising for `fl2va`, `ref2va`, or `HyperFlow`.
#[pyfunction]
#[pyo3(signature = (
    dit_path,
    cond,
    width,
    height,
    frames,
    steps=0,
    seed=42,
    dtype="bf16",
    stream_weights=true,
    video_latent=None,
    audio_latent=None,
    callback=None
))]
#[allow(clippy::too_many_arguments)]
fn sample_av(
    py: Python<'_>,
    dit_path: &str,
    cond: &Bound<'_, PyDict>,
    width: usize,
    height: usize,
    frames: usize,
    steps: usize,
    seed: u64,
    dtype: &str,
    stream_weights: bool,
    video_latent: Option<(Vec<u8>, Vec<usize>)>,
    audio_latent: Option<(Vec<u8>, Vec<usize>)>,
    callback: Option<Py<PyAny>>,
) -> PyResult<Py<PyDict>> {
    let dit_resolved = expand_tilde(dit_path).map_err(to_py_err)?;
    let dt = parse_dtype(dtype).map_err(to_py_err)?;
    let cond_family: String = cond
        .get_item("family")?
        .and_then(|v| v.extract().ok())
        .unwrap_or_else(|| "fl2va".to_owned());
    if cond_family == "image" {
        return Err(PyRuntimeError::new_err(
            "sample_av received H3-Image conditioning; use sample_image instead",
        ));
    }
    let text_bytes: Vec<u8> = cond
        .get_item("text_bytes")?
        .context("cond missing 'text_bytes'")
        .map_err(to_py_err)?
        .extract()?;
    let text_shape: Vec<usize> = cond
        .get_item("text_shape")?
        .context("cond missing 'text_shape'")
        .map_err(to_py_err)?
        .extract()?;
    let tags: Vec<usize> = cond
        .get_item("tags")?
        .context("cond missing 'tags'")
        .map_err(to_py_err)?
        .extract()?;
    let conds_json: String = cond
        .get_item("conditions_json")?
        .context("cond missing 'conditions_json'")
        .map_err(to_py_err)?
        .extract()?;
    let conditions: Vec<Condition> = serde_json::from_str(&conds_json)
        .context("invalid cond['conditions_json']")
        .map_err(to_py_err)?;

    let visual_opt: Option<(Vec<u8>, Vec<usize>)> = match (
        cond.get_item("visual_bytes")?,
        cond.get_item("visual_shape")?,
    ) {
        (Some(vb), Some(vs)) if !vb.is_none() && !vs.is_none() => {
            Some((vb.extract()?, vs.extract()?))
        }
        _ => None,
    };
    let audio_opt: Option<(Vec<u8>, Vec<usize>)> = match (
        cond.get_item("audio_bytes")?,
        cond.get_item("audio_shape")?,
    ) {
        (Some(ab), Some(as_)) if !ab.is_none() && !as_.is_none() => {
            Some((ab.extract()?, as_.extract()?))
        }
        _ => None,
    };

    let raw = py.detach(|| -> PyResult<_> {
        if steps == 1 {
            return Err(PyRuntimeError::new_err("steps must be 0 (checkpoint default) or >= 2"));
        }
        let dev = device();
        let _guard = CleanupGuard(&dev);
        let initial_video = video_latent
            .map(|(b, shape)| tensor_from_bytes::<5>(&b, &shape, "video_latent", &dev))
            .transpose()
            .map_err(to_py_err)?;
        let initial_audio = audio_latent
            .map(|(b, shape)| tensor_from_bytes::<4>(&b, &shape, "audio_latent", &dev))
            .transpose()
            .map_err(to_py_err)?;
        let (video, audio) = sampling::initial_av(
            width, height, frames, seed, initial_video, initial_audio, &dev,
        ).map_err(to_py_err)?;
        let aligned_frames = align_frames_inner(frames);
        let text_raw = tensor_from_bytes::<2>(&text_bytes, &text_shape, "cond.text", &dev)
            .map_err(to_py_err)?;
        let visual_cond = visual_opt
            .map(|(b, s)| tensor_from_bytes::<2>(&b, &s, "cond.visual", &dev))
            .transpose()
            .map_err(to_py_err)?;
        let audio_cond = audio_opt
            .map(|(b, s)| tensor_from_bytes::<2>(&b, &s, "cond.audio", &dev))
            .transpose()
            .map_err(to_py_err)?;

        let prepared = conditioning::Prepared {
            text: text_raw,
            tags,
            conditions,
            visual: visual_cond,
            audio: audio_cond,
        };
        let result = sampling::sample_av(
            SamplingOptions {
                dit: &dit_resolved,
                dtype: dt,
                stream_weights,
                steps,
            },
            prepared,
            video,
            audio,
            None,
            &dev,
            |event| sampling_callback(callback.as_ref(), event),
        )
        .map_err(sampling_error)?;
        let v_out = tensor_to_raw_f32(&result.video, "video_latent").map_err(to_py_err)?;
        let a_out = tensor_to_raw_f32(&result.audio, "audio_latent").map_err(to_py_err)?;
        Ok((v_out, a_out, aligned_frames))
    })?;

    let out = PyDict::new(py);
    out.set_item("video_bytes", PyBytes::new(py, &raw.0.0))?;
    out.set_item("video_shape", raw.0.1)?;
    out.set_item("audio_bytes", PyBytes::new(py, &raw.1.0))?;
    out.set_item("audio_shape", raw.1.1)?;
    out.set_item("frames", raw.2)?;
    out.set_item("width", width)?;
    out.set_item("height", height)?;
    Ok(out.unbind())
}

/// Runs `TokenRefiner` and PDD multi-head Euler denoising for `MiniMax-H3-Image`.
#[pyfunction]
#[pyo3(signature = (
    dit_path,
    cond,
    width=0,
    height=0,
    steps=0,
    seed=42,
    dtype="f32",
    stream_weights=true,
    image_latent=None,
    callback=None
))]
#[allow(clippy::too_many_arguments)]
fn sample_image(
    py: Python<'_>,
    dit_path: &str,
    cond: &Bound<'_, PyDict>,
    width: usize,
    height: usize,
    steps: usize,
    seed: u64,
    dtype: &str,
    stream_weights: bool,
    image_latent: Option<(Vec<u8>, Vec<usize>)>,
    callback: Option<Py<PyAny>>,
) -> PyResult<Py<PyDict>> {
    let dit_resolved = expand_tilde(dit_path).map_err(to_py_err)?;
    let dt = parse_dtype(dtype).map_err(to_py_err)?;
    let text_bytes: Vec<u8> = cond
        .get_item("text_bytes")?
        .context("cond missing 'text_bytes'")
        .map_err(to_py_err)?
        .extract()?;
    let text_shape: Vec<usize> = cond
        .get_item("text_shape")?
        .context("cond missing 'text_shape'")
        .map_err(to_py_err)?
        .extract()?;
    let tags: Vec<usize> = cond
        .get_item("tags")?
        .context("cond missing 'tags'")
        .map_err(to_py_err)?
        .extract()?;
    let ref_latents: Vec<[usize; 2]> = cond
        .get_item("ref_latents")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or_default();
    let default_canvas: (usize, usize) = cond
        .get_item("default_canvas")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or((2048, 2048));
    let visual_opt: Option<(Vec<u8>, Vec<usize>)> = match (
        cond.get_item("visual_bytes")?,
        cond.get_item("visual_shape")?,
    ) {
        (Some(vb), Some(vs)) if !vb.is_none() && !vs.is_none() => {
            Some((vb.extract()?, vs.extract()?))
        }
        _ => None,
    };

    let (target_w, target_h) = if width == 0 && height == 0 {
        default_canvas
    } else {
        (width, height)
    };

    let raw = py.detach(|| -> std::result::Result<_, PyErr> {
        if steps != 0 && steps < 2 {
            return Err(PyRuntimeError::new_err(
                "steps must be 0 (PDD default) or >= 2",
            ));
        }

        let dev = device();
        let _guard = CleanupGuard(&dev);
        let initial = image_latent
            .map(|(b, s)| tensor_from_bytes::<5>(&b, &s, "image_latent", &dev))
            .transpose()
            .map_err(to_py_err)?;
        let image =
            sampling::initial_image(target_w, target_h, seed, initial, &dev).map_err(to_py_err)?;
        let text_raw = tensor_from_bytes::<2>(&text_bytes, &text_shape, "cond.text", &dev)
            .map_err(to_py_err)?;
        let visual_cond = visual_opt
            .map(|(b, s)| tensor_from_bytes::<2>(&b, &s, "cond.visual", &dev))
            .transpose()
            .map_err(to_py_err)?;

        let prepared = conditioning::ImagePrepared {
            text: text_raw,
            tags,
            ref_latents,
            visual: visual_cond,
            default_canvas,
        };
        let result = sampling::sample_image(
            SamplingOptions {
                dit: &dit_resolved,
                dtype: dt,
                stream_weights,
                steps,
            },
            prepared,
            image,
            &dev,
            |event| sampling_callback(callback.as_ref(), event),
        )
        .map_err(sampling_error)?;
        let i_out = tensor_to_raw_f32(&result.image, "image_latent").map_err(to_py_err)?;
        Ok(i_out)
    })?;

    let out = PyDict::new(py);
    out.set_item("image_bytes", PyBytes::new(py, &raw.0))?;
    out.set_item("image_shape", raw.1)?;
    out.set_item("width", target_w)?;
    out.set_item("height", target_h)?;
    Ok(out.unbind())
}

/// Run one host batch with one set of VAE weights and one sample's activations at a time.
#[allow(clippy::too_many_arguments)]
fn vae_batch<Model, const IN: usize, const OUT: usize>(
    py: Python<'_>,
    path: &str,
    bytes: &[u8],
    shape: Vec<usize>,
    stage: &'static str,
    callback: Option<Py<PyAny>>,
    load: fn(&Path, &Device) -> Result<Model>,
    apply: fn(&Model, Tensor<IN>) -> Result<Tensor<OUT>>,
) -> PyResult<(Py<PyBytes>, Vec<usize>)> {
    let mut sample_shape: [usize; IN] = shape
        .try_into()
        .map_err(|_| PyRuntimeError::new_err(format!("{stage}: expected rank {IN}")))?;
    let batch = sample_shape[0];
    let sample_bytes = sample_shape[1..]
        .iter()
        .try_fold(4usize, |bytes, &dim| bytes.checked_mul(dim));
    let sample_bytes = sample_bytes
        .filter(|&n| batch > 0 && n > 0 && n.checked_mul(batch) == Some(bytes.len()))
        .ok_or_else(|| {
            PyRuntimeError::new_err(format!("{stage}: invalid batch shape or byte length"))
        })?;
    sample_shape[0] = 1;
    let path = expand_tilde(path).map_err(to_py_err)?;

    notify_callback(callback.as_ref(), stage, 0, batch)?;
    let (output, shape) = py.detach(|| -> PyResult<_> {
        let dev = device();
        let _guard = CleanupGuard(&dev);
        let vae = load(&path, &dev).map_err(to_py_err)?;
        let mut output = Vec::new();
        let mut shape = Vec::new();
        for (i, sample) in bytes.chunks_exact(sample_bytes).enumerate() {
            let input =
                tensor_from_bytes::<IN>(sample, &sample_shape, stage, &dev).map_err(to_py_err)?;
            let tensor = apply(&vae, input).map_err(to_py_err)?;
            let (data, dims) = tensor_to_raw_f32(&tensor, stage).map_err(to_py_err)?;
            if i == 0 {
                shape = dims;
                output = data;
                let remaining = output
                    .len()
                    .checked_mul(batch - 1)
                    .ok_or_else(|| PyRuntimeError::new_err("VAE batch output size overflow"))?;
                output.try_reserve_exact(remaining).map_err(|err| {
                    PyRuntimeError::new_err(format!("cannot allocate VAE batch output: {err}"))
                })?;
            } else {
                if dims != shape {
                    return Err(PyRuntimeError::new_err(
                        "VAE samples have different output shapes",
                    ));
                }
                output.extend_from_slice(&data);
            }
            notify_callback(callback.as_ref(), stage, i + 1, batch)?;
        }
        shape[0] = batch;
        Ok((output, shape))
    })?;
    Ok((PyBytes::new(py, &output).unbind(), shape))
}

/// Decodes `[B, 24, T_lat, H_lat, W_lat]` to `[B, 3, frames, H, W]` with a single checkpoint load.
#[pyfunction]
#[pyo3(signature = (vae_path, latent_bytes, latent_shape, callback=None))]
fn decode_video(
    py: Python<'_>,
    vae_path: &str,
    latent_bytes: &[u8],
    latent_shape: Vec<usize>,
    callback: Option<Py<PyAny>>,
) -> PyResult<(Py<PyBytes>, Vec<usize>)> {
    vae_batch(
        py,
        vae_path,
        latent_bytes,
        latent_shape,
        "video_decode",
        callback,
        VideoVae::load_decoder,
        VideoVae::decode,
    )
}

/// Encodes `[B, 3, frames, H, W]` to `[B, 24, T_lat, H_lat, W_lat]` with a single checkpoint load.
#[pyfunction]
#[pyo3(signature = (vae_path, pixels_bytes, pixels_shape, callback=None))]
fn encode_video(
    py: Python<'_>,
    vae_path: &str,
    pixels_bytes: &[u8],
    pixels_shape: Vec<usize>,
    callback: Option<Py<PyAny>>,
) -> PyResult<(Py<PyBytes>, Vec<usize>)> {
    vae_batch(
        py,
        vae_path,
        pixels_bytes,
        pixels_shape,
        "video_encode",
        callback,
        VideoVae::load_encoder,
        VideoVae::encode,
    )
}

/// Decodes `[B, 32, 2, T_lat]` to `[B, 2, samples]` with a single checkpoint load.
#[pyfunction]
#[pyo3(signature = (vae_path, latent_bytes, latent_shape, callback=None))]
fn decode_audio(
    py: Python<'_>,
    vae_path: &str,
    latent_bytes: &[u8],
    latent_shape: Vec<usize>,
    callback: Option<Py<PyAny>>,
) -> PyResult<(Py<PyBytes>, Vec<usize>)> {
    vae_batch(
        py,
        vae_path,
        latent_bytes,
        latent_shape,
        "audio_decode",
        callback,
        AudioVae::load_decoder,
        AudioVae::decode,
    )
}

/// Encodes `[B, 2, samples]` to `[B, 32, 2, T_lat]` with a single checkpoint load.
#[pyfunction]
#[pyo3(signature = (vae_path, wave_bytes, wave_shape, callback=None))]
fn encode_audio(
    py: Python<'_>,
    vae_path: &str,
    wave_bytes: &[u8],
    wave_shape: Vec<usize>,
    callback: Option<Py<PyAny>>,
) -> PyResult<(Py<PyBytes>, Vec<usize>)> {
    vae_batch(
        py,
        vae_path,
        wave_bytes,
        wave_shape,
        "audio_encode",
        callback,
        AudioVae::load_encoder,
        AudioVae::encode,
    )
}

/// Decodes `[1, 24, 1, H_lat, W_lat]` H3-Image latents into `[1, 3, 1, H, W]` RGB pixels in `[0, 1]`.
#[pyfunction]
#[pyo3(signature = (vae_path, latent_bytes, latent_shape, callback=None))]
fn decode_image(
    py: Python<'_>,
    vae_path: &str,
    latent_bytes: &[u8],
    latent_shape: Vec<usize>,
    callback: Option<Py<PyAny>>,
) -> PyResult<(Py<PyBytes>, Vec<usize>)> {
    notify_callback(callback.as_ref(), "image_decode", 0, 1)?;
    let path = expand_tilde(vae_path).map_err(to_py_err)?;
    let (bytes, shape) = py
        .detach(|| -> Result<_> {
            let dev = device();
            let _guard = CleanupGuard(&dev);
            let z = tensor_from_bytes::<5>(latent_bytes, &latent_shape, "image_latent", &dev)?;
            let vae = ImageVae::load(&path, &dev)?;
            let pixels = vae.decode(z)?;
            tensor_to_raw_f32(&pixels, "decoded_image")
        })
        .map_err(to_py_err)?;
    notify_callback(callback.as_ref(), "image_decode", 1, 1)?;
    Ok((PyBytes::new(py, &bytes).unbind(), shape))
}

/// Encodes `[1, 3, 1, H, W]` RGB pixels in `[0, 1]` into `[1, 24, 1, H/16, W/16]` H3-Image latents.
#[pyfunction]
#[pyo3(signature = (vae_path, pixels_bytes, pixels_shape, sample=true))]
fn encode_image(
    py: Python<'_>,
    vae_path: &str,
    pixels_bytes: &[u8],
    pixels_shape: Vec<usize>,
    sample: bool,
) -> PyResult<(Py<PyBytes>, Vec<usize>)> {
    let path = expand_tilde(vae_path).map_err(to_py_err)?;
    let (bytes, shape) = py
        .detach(|| -> Result<_> {
            let dev = device();
            let _guard = CleanupGuard(&dev);
            let pix = tensor_from_bytes::<5>(pixels_bytes, &pixels_shape, "image_pixels", &dev)?;
            let vae = ImageVae::load(&path, &dev)?;
            let z = vae.encode_with_noise(pix, sample, None)?;
            tensor_to_raw_f32(&z, "encoded_image")
        })
        .map_err(to_py_err)?;
    Ok((PyBytes::new(py, &bytes).unbind(), shape))
}

/// Muxes `[1, 3, frames, H, W]` RGB video frames (24 fps) and `[1, 2, samples]` 32 kHz stereo audio
/// into an H.264 + AAC `.mp4` file via `ffmpeg`.
#[pyfunction]
fn mux_mp4(
    py: Python<'_>,
    output_path: &str,
    pixels_bytes: &[u8],
    pixels_shape: Vec<usize>,
    audio_bytes: &[u8],
    audio_shape: Vec<usize>,
) -> PyResult<String> {
    let out = expand_tilde(output_path).map_err(to_py_err)?;
    py.detach(|| -> Result<String> {
        media::preflight()?;
        if let Some(parent) = out.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let dev = device();
        let _guard = CleanupGuard(&dev);
        let pixels = tensor_from_bytes::<5>(pixels_bytes, &pixels_shape, "mux.pixels", &dev)?;
        let audio = tensor_from_bytes::<3>(audio_bytes, &audio_shape, "mux.audio", &dev)?;
        pipeline::mux(&out, pixels, audio)?;
        Ok(out.to_string_lossy().into_owned())
    })
    .map_err(to_py_err)
}

mod comfy_dit;
mod comfy_text;

#[pymodule]
fn _minimax_h3(m: &Bound<'_, PyModule>) -> PyResult<()> {
    comfy_dit::register(m)?;
    comfy_text::register(m)?;
    m.add_function(wrap_pyfunction!(runtime_info, m)?)?;
    m.add_function(wrap_pyfunction!(align_frames, m)?)?;
    m.add_function(wrap_pyfunction!(cleanup_memory, m)?)?;
    m.add_function(wrap_pyfunction!(check_kernels, m)?)?;
    m.add_function(wrap_pyfunction!(encode_conditioning, m)?)?;
    m.add_function(wrap_pyfunction!(encode_image_conditioning, m)?)?;
    m.add_function(wrap_pyfunction!(sample_av, m)?)?;
    m.add_function(wrap_pyfunction!(sample_image, m)?)?;
    m.add_function(wrap_pyfunction!(decode_video, m)?)?;
    m.add_function(wrap_pyfunction!(encode_video, m)?)?;
    m.add_function(wrap_pyfunction!(decode_audio, m)?)?;
    m.add_function(wrap_pyfunction!(encode_audio, m)?)?;
    m.add_function(wrap_pyfunction!(decode_image, m)?)?;
    m.add_function(wrap_pyfunction!(encode_image, m)?)?;
    m.add_function(wrap_pyfunction!(mux_mp4, m)?)?;
    Ok(())
}
