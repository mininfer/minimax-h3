//! Inference session for ComfyUI's H3 diffusion-model wrapper.
use super::{device, expand_tilde, parse_dtype, tensor_from_bytes, tensor_to_raw_f32, to_py_err};
use anyhow::{Result, ensure};
use minimax_h3::{
    dit::DitRunner,
    layout::{Condition, Layout},
    sync_and_cleanup,
};
use pyo3::{prelude::*, types::PyBytes};
use std::sync::Mutex;

type Input<'a> = (&'a [u8], Vec<usize>);

#[pyclass]
struct ComfyDit {
    runner: Mutex<DitRunner>,
}

#[pymethods]
impl ComfyDit {
    #[new]
    fn new(py: Python<'_>, path: &str, dtype: &str) -> PyResult<Self> {
        let path = expand_tilde(path).map_err(to_py_err)?;
        let dtype = parse_dtype(dtype).map_err(to_py_err)?;
        py.detach(|| -> Result<Self> {
            let dev = device();
            let mut runner = DitRunner::load(&path, dtype, false, &dev)?;
            ensure!(
                !runner.config.two_time && runner.config.audio_out_dim == Some(32),
                "expected a single-time H3 audio-video checkpoint"
            );
            runner.release_refiner();
            sync_and_cleanup(&dev)?;
            Ok(Self {
                runner: Mutex::new(runner),
            })
        })
        .map_err(to_py_err)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(video, audio, context, sigmas, conditions_json, tags=None, visual=None, audio_condition=None))]
    fn forward<'py>(
        &self,
        py: Python<'py>,
        video: Input<'_>,
        audio: Input<'_>,
        context: Input<'_>,
        sigmas: [f32; 2],
        conditions_json: &str,
        tags: Option<Vec<usize>>,
        visual: Option<Input<'_>>,
        audio_condition: Option<Input<'_>>,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let (v, a) = py
            .detach(|| -> Result<_> {
                let mut runner = self
                    .runner
                    .lock()
                    .map_err(|_| anyhow::anyhow!("DiT session is poisoned"))?;
                let conditions: Vec<Condition> = serde_json::from_str(conditions_json)?;
                let dev = runner.device().clone();
                let video = tensor_from_bytes::<5>(video.0, &video.1, "video", &dev)?;
                let audio = tensor_from_bytes::<4>(audio.0, &audio.1, "audio", &dev)?;
                let text = tensor_from_bytes::<2>(context.0, &context.1, "refined context", &dev)?;
                let [b, c, t, h, w] = video.dims();
                let [ba, ca, ch, ta] = audio.dims();
                ensure!(
                    (b, c, ba, ca, ch) == (1, 24, 1, 32, 2)
                        && text.dims()[1] == runner.config.hidden_size,
                    "invalid H3 AV input shape"
                );
                ensure!(sigmas.iter().all(|s| s.is_finite()), "non-finite sigma");
                let layout = Layout::new(text.dims()[0], t, h, w, ta, &conditions)?;
                let visual = visual
                    .map(|(b, s)| tensor_from_bytes::<2>(b, &s, "visual condition", &dev))
                    .transpose()?;
                let ac = audio_condition
                    .map(|(b, s)| tensor_from_bytes::<2>(b, &s, "audio condition", &dev))
                    .transpose()?;
                use minimax_h3::layout::Kind;
                for (kind, shape, width) in [
                    (Kind::VisualCondition, visual.as_ref().map(|x| x.dims()), 96),
                    (Kind::AudioCondition, ac.as_ref().map(|x| x.dims()), 32),
                ] {
                    let rows: usize = layout
                        .segments
                        .iter()
                        .filter(|s| s.kind == kind)
                        .map(|s| s.end - s.start)
                        .sum();
                    ensure!(
                        shape.unwrap_or([0, width]) == [rows, width],
                        "condition rows disagree with layout"
                    );
                }
                let (v, a) = runner.forward(
                    video,
                    audio,
                    text,
                    &layout,
                    sigmas,
                    visual,
                    ac,
                    tags.as_deref(),
                )?;
                // Comfy's model_sampling.calculate_denoised consumes the negative flow velocity.
                Ok((
                    tensor_to_raw_f32(&(-v), "video velocity")?.0,
                    tensor_to_raw_f32(&(-a), "audio velocity")?.0,
                ))
            })
            .map_err(to_py_err)?;
        Ok((PyBytes::new(py, &v), PyBytes::new(py, &a)))
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ComfyDit>()
}
