//! Single-tensor `F32` SafeTensors interchange and numerical parity metrics.
//!
//! Used across the generation pipeline and CLI component commands to persist intermediate
//! activations, deterministic noise fixtures, and decoded outputs:
//! - [`load`] enforces both static tensor rank `D` and `safetensors::Dtype::F32` before uploading
//!   to a Burn [`Device`].
//! - [`save`] converts tensors to `f32` host values and rejects any `NaN` or infinite element prior
//!   to writing disk files.
//! - [`compare`] accumulates error and similarity [`Metrics`] in `f64` with `1e-30` denominator
//!   floors so zero-norm references never produce `NaN`.

use crate::{Device, Tensor, TensorData};
use anyhow::{Result, ensure};
use std::path::Path;

#[inline]
fn f32_slice_to_le_cow(values: &[f32]) -> std::borrow::Cow<'_, [u8]> {
    #[cfg(target_endian = "little")]
    {
        let byte_len = std::mem::size_of_val(values);
        // SAFETY: `f32` has plain IEEE-754 bit patterns on little-endian targets and `u8` has alignment 1.
        let slice = unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), byte_len) };
        std::borrow::Cow::Borrowed(slice)
    }
    #[cfg(not(target_endian = "little"))]
    {
        std::borrow::Cow::Owned(values.iter().flat_map(|v| v.to_le_bytes()).collect())
    }
}

/// Loads a named rank-`D` `F32` tensor from a `.safetensors` file onto `device`.
///
/// # Errors
///
/// Returns an error if `path` cannot be read, is not a valid SafeTensors container, does not
/// contain `name`, or stores `name` with a dtype other than `F32` or a rank other than `D`.
pub fn load<const D: usize>(path: &Path, name: &str, device: &Device) -> Result<Tensor<D>> {
    let bytes = std::fs::read(path)?;
    let st = safetensors::SafeTensors::deserialize(&bytes)?;
    let v = st.tensor(name)?;
    ensure!(
        v.dtype() == safetensors::Dtype::F32 && v.shape().len() == D,
        "expected rank-{D} F32 tensor '{name}'"
    );
    let raw = v.data();
    let mut data = vec![0.0f32; raw.len() / 4];
    #[cfg(target_endian = "little")]
    unsafe {
        std::ptr::copy_nonoverlapping(raw.as_ptr(), data.as_mut_ptr().cast::<u8>(), data.len() * 4);
    }
    #[cfg(not(target_endian = "little"))]
    for (dst, b) in data.iter_mut().zip(raw.chunks_exact(4)) {
        *dst = f32::from_le_bytes(b.try_into().unwrap());
    }
    Ok(Tensor::from_data(TensorData::new(data, v.shape()), device))
}

/// Serializes an existing host `f32` slice `values` of shape `dims` into a `.safetensors` file at `path`.
///
/// Verifies that every element is finite before writing little-endian IEEE-754 bytes with zero
/// intermediate heap copies on little-endian hosts.
///
/// # Errors
///
/// Returns an error if `values.len()` does not match `dims`, any element is `NaN` or infinite, or
/// `path` cannot be written.
pub fn save_host_f32(path: &Path, name: &str, values: &[f32], dims: &[usize]) -> Result<()> {
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "refusing to save non-finite tensor '{name}'"
    );
    let bytes = f32_slice_to_le_cow(values);
    let view = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, dims.to_vec(), &bytes)?;
    safetensors::serialize_to_file([(name, view)], None, path)?;
    Ok(())
}

/// Serializes `x` as a single `F32` tensor named `name` into a `.safetensors` file at `path`.
///
/// Reads `x` back as `f32` and verifies that every element is finite before writing little-endian
/// IEEE-754 bytes.
///
/// # Errors
///
/// Returns an error if device readback fails, any element is `NaN` or infinite, or `path` cannot
/// be written.
pub fn save<const D: usize>(path: &Path, name: &str, x: &Tensor<D>) -> Result<()> {
    let values = x
        .to_data_as::<f32>()
        .try_to_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    save_host_f32(path, name, &values, &x.dims())
}

/// Double-precision numerical parity statistics between two tensors of identical shape.
#[derive(Debug, serde::Serialize)]
pub struct Metrics {
    /// Maximum elementwise absolute difference (`max_i |actual_i - expected_i|`).
    pub max_abs: f64,
    /// Root-mean-square error across all elements.
    pub rmse: f64,
    /// Relative L2 error (`||actual - expected||_2 / max(||expected||_2, sqrt(1e-30))`).
    pub relative_l2: f64,
    /// Cosine similarity (`dot(actual, expected) / max(||actual||_2 * ||expected||_2, 1e-30)`).
    pub cosine: f64,
    /// Total number of scalar elements compared.
    pub elements: usize,
}

/// Computes elementwise parity [`Metrics`] between `actual` and `expected`.
///
/// Both tensors are converted to `f32` host vectors and accumulated in `f64`.
///
/// # Errors
///
/// Returns an error if `actual` and `expected` have different shapes, device readback fails, or
/// either tensor contains a non-finite (`NaN` or infinite) element.
pub fn compare<const D: usize>(actual: &Tensor<D>, expected: &Tensor<D>) -> Result<Metrics> {
    ensure!(
        actual.dims() == expected.dims(),
        "comparison shape mismatch: {:?} vs {:?}",
        actual.dims(),
        expected.dims()
    );
    let a = actual
        .to_data_as::<f32>()
        .try_to_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let b = expected
        .to_data_as::<f32>()
        .try_to_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let (mut max_abs, mut sq_err, mut aa, mut bb, mut ab) = (0.0f64, 0.0, 0.0, 0.0, 0.0);
    for (&x, &y) in a.iter().zip(&b) {
        ensure!(x.is_finite() && y.is_finite(), "non-finite value in comparison");
        let (x, y) = (x as f64, y as f64);
        max_abs = max_abs.max((x - y).abs());
        sq_err += (x - y).powi(2);
        aa += x * x;
        bb += y * y;
        ab += x * y;
    }
    Ok(Metrics {
        max_abs,
        rmse: (sq_err / a.len() as f64).sqrt(),
        relative_l2: (sq_err / bb.max(1e-30)).sqrt(),
        cosine: ab / (aa * bb).sqrt().max(1e-30),
        elements: a.len(),
    })
}
