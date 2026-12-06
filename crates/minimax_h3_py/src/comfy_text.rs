//! H3 conditioning from ComfyUI's token embeddings, normalized visual patches and MRoPE positions.
use super::*;
use minimax_h3::{
    gguf::GgufStore,
    qwen3_vl_dense::{VisionModel, VisualSpan, encode_gguf_states},
};

type ImageBlock = (usize, [usize; 3], Vec<u8>);

#[pyfunction]
#[pyo3(signature = (gguf, embeddings, tokens, images, positions=None))]
fn comfy_encode_text<'py>(
    py: Python<'py>,
    gguf: &str,
    embeddings: &[u8],
    tokens: usize,
    images: Vec<ImageBlock>,
    positions: Option<Vec<[f32; 3]>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let raw = py
        .detach(|| -> Result<_> {
            ensure!(tokens > 0, "expected at least one H3 text token");
            let dev = device();
            let _guard = CleanupGuard(&dev);
            let rows =
                tensor_from_bytes::<2>(embeddings, &[tokens, 5120], "H3 text embedding", &dev)?;
            let mut store = GgufStore::open(Path::new(gguf), DType::F32)?;
            let mut spans = Vec::with_capacity(images.len());
            let input = if images.is_empty() {
                rows
            } else {
                let vision = VisionModel::load_from_gguf(&store, &dev)?;
                let mut parts = Vec::new();
                let mut used = 0;
                let mut image_tokens = 0;
                for (before, grid, bytes) in images {
                    ensure!(
                        used <= before && before <= tokens,
                        "invalid text offset for image"
                    );
                    let n = grid
                        .into_iter()
                        .try_fold(1usize, |a, b| a.checked_mul(b))
                        .context("image grid overflow")?;
                    let patches =
                        tensor_from_bytes::<2>(&bytes, &[n, 1536], "vision patches", &dev)?;
                    let features = vision.encode_patches(patches, grid)?;
                    if used < before {
                        parts.push(rows.clone().slice([used..before, 0..5120]));
                    }
                    parts.push(features.embedding.clone());
                    let start = before + image_tokens;
                    image_tokens += features.embedding.dims()[0];
                    spans.push(VisualSpan { start, features });
                    used = before;
                }
                if used < tokens {
                    parts.push(rows.slice([used..tokens, 0..5120]));
                }
                Tensor::cat(parts, 0)
            };
            let positions =
                positions.unwrap_or_else(|| (0..tokens).map(|i| [i as f32; 3]).collect());
            let hidden =
                encode_gguf_states(&mut store, input, &positions, &spans, DType::F32, &dev)?;
            Ok(tensor_to_raw_f32(&hidden, "H3 text conditioning")?.0)
        })
        .map_err(to_py_err)?;
    Ok(PyBytes::new(py, &raw))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(comfy_encode_text, m)?)
}
