//! Burn backend extensions for linear projections and weight management. The extensions participate in the lazy Fusion stream.
//!
//! # Architecture
//!
//! - **Unified `MetalStream` & Lazy `Fusion` Preservation**: Every trait method on
//!   [`CustomLinearBackend`] declares `#[fusion(dtype = ..., shape = ...)]` backed by pure
//!   host-side shape derivation functions ([`linear_out_shape`], [`linear_swiglu_out_shape`],
//!   [`qlinear_out_shape`], [`upload_2d_shape`], and [`slab_2d_shape`]). On Apple Silicon, precompiled linear pipelines dispatch
//!   directly onto `cubecl-metal`'s command stream with zero cross-queue barriers.
//! - **Metal 4 `MetalPerformancePrimitives` (`MTLGPUFamily::Metal4`)**: [`apply_linear`],
//!   [`apply_linear_swiglu`], [`apply_linear_residual_gated`], and
//!   [`apply_linear_layerscale_residual`] dispatch `mpp::tensor_ops::matmul2d` kernels with FP32
//!   cooperative accumulation, fused bias / SwiGLU / gated-residual epilogues, mixed-precision
//!   `BF16`/`F16`-weight + `F32`-input paths, and 3-pass Ozaki `F32 -> BF16` splitting.
//! - **Zero-Copy GGUF Quantized Projections**: [`QuantWeightSource`] and [`gguf_qlinear_optional`]
//!   project `F32`/`BF16` activations directly against packed GGUF blocks (`F32`, `F16`, `BF16`,
//!   `Q5_0`, `Q8_0`, `Q2_K`..`Q6_K`), selecting QMV, QMM, or on-GPU dequantize + `matmul2d`.
//! - **Resident Slabs, `MTLResidencySet`, & Prefetching**: [`SlabBuilder`] packs 256-byte-aligned
//!   parameter slices (including zero-copy `[value; gate] -> [gate; up]` half-swapping via
//!   [`SlabBuilder::push_swapped_halves`] and `MTLResourceStorageModePrivate` GPU DMA via
//!   [`SlabBuilder::with_private_gpu`]) into a [`SharedWeightSlab`] wired via
//!   [`WeightResidencyGroup`].
//!
//! # Examples
//!
//! ```
//! use burn::tensor::Shape;
//! use custom_linear::{SlabBuilder, linear_out_shape, linear_swiglu_out_shape};
//! use std::sync::Arc;
//!
//! assert_eq!(
//!     linear_out_shape(&Shape::new([2, 16, 64]), &Shape::new([64, 128])),
//!     Shape::new([2, 16, 128]),
//! );
//! assert_eq!(
//!     linear_swiglu_out_shape(&Shape::new([32, 256]), &Shape::new([256, 512])),
//!     Shape::new([32, 256]),
//! );
//!
//! let backing: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(vec![0u8; 1024]);
//! let mut builder = SlabBuilder::new(None, backing);
//! let off0 = builder.push(0, 300);
//! let off1 = builder.push_swapped_halves(300, 400);
//! assert_eq!(off0, 0);
//! assert_eq!(off1, 512); // rounded up to 256-byte Metal buffer alignment
//! let _slab = builder.finish();
//! ```

mod fallback;
pub mod gguf;
#[cfg(all(target_vendor = "apple", feature = "metal"))]
mod metal;
#[cfg(all(target_vendor = "apple", feature = "metal"))]
pub use metal::sdpa as metal_sdpa;
mod slab;
#[cfg(test)]
mod tests;
mod types;

pub use slab::{
    MetalDeviceSeed, SharedWeightSlab, SlabBuilder, SlabPrefetcher, WeightResidencyGroup,
    load_col_linear_from_arc, metal4_working_set_budget, upload_1d_from_arc,
};
pub use types::{
    AdaLnSpec, GgufStaging, QuantWeightSource, SlabSegment, SlabSliceSpec, Upload2dSpec, linear_out_shape,
    linear_swiglu_out_shape, qlinear_out_shape, slab_2d_shape, upload_2d_shape,
};

#[cfg(all(target_vendor = "apple", feature = "metal"))]
pub(crate) use slab::{SharedWeightSlabInner, SlabInitSource};
pub(crate) use types::is_packed_contiguous;

use crate::fallback::{
    fallback_backend_linear, fallback_backend_linear_residual_gated, fallback_backend_qlinear,
    fallback_backend_slab_2d, fallback_backend_swiglu_2d, fallback_backend_upload_2d,
};
#[cfg(all(target_vendor = "apple", feature = "metal"))]
use burn::backend::TensorMetadata;
use burn::{
    backend::{Backend, Dispatch, backend_extension, tensor::FloatTensor},
    nn::Linear,
    tensor::Tensor,
};
use burn_cubecl::{
    CubeBackend, kernel::into_contiguous as cube_into_contiguous, tensor::CubeTensor,
};

/// Backend extension trait registering linear and GGUF projections and unified-memory slab slices into Burn's `Dispatch` router and `Fusion` stream.
#[backend_extension(
    Autodiff: cfg(feature = "autodiff"),
    Cube,
    Fusion,
)]
pub trait CustomLinearBackend: Backend {
    /// Affine projection `y = input @ weight + bias` (`weight: [d_in, d_out]`, `bias: [d_out]`).
    #[fusion(dtype = input, shape = linear_out_shape(input, weight))]
    fn custom_linear(
        input: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    /// Bias-free linear projection `y = input @ weight` (`weight: [d_in, d_out]`).
    #[fusion(dtype = input, shape = linear_out_shape(input, weight))]
    fn custom_linear_no_bias(
        input: FloatTensor<Self>,
        weight: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    /// Fused `SwiGLU(input @ weight + bias)` (`input: [M, K]`, `weight: [K, 2 * width] -> [M, width]`).
    #[fusion(dtype = input, shape = linear_swiglu_out_shape(input, weight))]
    fn custom_linear_swiglu(
        input: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    /// Bias-free fused `SwiGLU(input @ weight)` (`input: [M, K]`, `weight: [K, 2 * width] -> [M, width]`).
    #[fusion(dtype = input, shape = linear_swiglu_out_shape(input, weight))]
    fn custom_linear_swiglu_no_bias(
        input: FloatTensor<Self>,
        weight: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    /// Fused `residual + (input @ weight + bias) * gate` epilogue (`[M, K] x [K, N] -> [M, N]`).
    #[fusion(dtype = residual, shape = residual)]
    fn custom_linear_residual_gated(
        input: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        residual: FloatTensor<Self>,
        gate: FloatTensor<Self>,
        spec: AdaLnSpec,
    ) -> FloatTensor<Self>;

    /// Bias-free fused `residual + (input @ weight) * gate` epilogue (`[M, K] x [K, N] -> [M, N]`).
    #[fusion(dtype = residual, shape = residual)]
    fn custom_linear_residual_gated_no_bias(
        input: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        residual: FloatTensor<Self>,
        gate: FloatTensor<Self>,
        spec: AdaLnSpec,
    ) -> FloatTensor<Self>;

    /// Quantized GGUF affine projection `y = input @ W^T + bias` (`W: [out_features, in_features]`).
    #[fusion(dtype = input, shape = qlinear_out_shape(input, weight))]
    fn custom_gguf_qlinear(
        input: FloatTensor<Self>,
        weight: QuantWeightSource,
        bias: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    /// Bias-free quantized GGUF linear projection `y = input @ W^T` (`W: [out_features, in_features]`).
    #[fusion(dtype = input, shape = qlinear_out_shape(input, weight))]
    fn custom_gguf_qlinear_no_bias(
        input: FloatTensor<Self>,
        weight: QuantWeightSource,
    ) -> FloatTensor<Self>;

    /// Materializes a strided view into a packed contiguous tensor (no-op when already contiguous).
    #[fusion(dtype = x, shape = x)]
    fn custom_contiguous(x: FloatTensor<Self>) -> FloatTensor<Self>;

    /// Direct unified-memory 2D byte upload (`[rows, cols]`, zero intermediate CPU buffers).
    #[fusion(dtype = seed, shape = upload_2d_shape(seed, spec))]
    fn custom_upload_2d(seed: FloatTensor<Self>, spec: Upload2dSpec) -> FloatTensor<Self>;

    /// Zero-copy 2D sub-tensor materialized from a shared [`SharedWeightSlab`] allocation.
    #[fusion(dtype = seed, shape = slab_2d_shape(seed, spec))]
    fn custom_slab_2d(seed: FloatTensor<Self>, spec: SlabSliceSpec) -> FloatTensor<Self>;
}

fn cube_linear_exec(input: CubeTensor, weight: CubeTensor, bias: Option<CubeTensor>) -> CubeTensor {
    #[cfg(all(target_vendor = "apple", feature = "metal"))]
    {
        if std::env::var_os("MINIMAX_FORCE_LINEAR_FALLBACK").is_none() {
            let out_shape = linear_out_shape(&input.shape(), &weight.shape());
            if let Some(out) =
                metal::try_launch_metal4_linear(&input, &weight, bias.as_ref(), out_shape)
            {
                return out;
            }
        }
        let weight = metal::materialize_external_weight_if_needed(weight);
        fallback_backend_linear::<CubeBackend>(input, weight, bias)
    }

    #[cfg(not(all(target_vendor = "apple", feature = "metal")))]
    fallback_backend_linear::<CubeBackend>(input, weight, bias)
}

fn cube_linear_swiglu_exec(
    input: CubeTensor,
    weight: CubeTensor,
    bias: Option<CubeTensor>,
) -> CubeTensor {
    #[cfg(all(target_vendor = "apple", feature = "metal"))]
    {
        if std::env::var_os("MINIMAX_FORCE_LINEAR_FALLBACK").is_none()
            && let Some(out) =
                metal::try_launch_metal4_linear_swiglu(&input, &weight, bias.as_ref())
        {
            return out;
        }
        let h = cube_linear_exec(input, weight, bias);
        fallback_backend_swiglu_2d::<CubeBackend>(h)
    }

    #[cfg(not(all(target_vendor = "apple", feature = "metal")))]
    {
        let h = fallback_backend_linear::<CubeBackend>(input, weight, bias);
        fallback_backend_swiglu_2d::<CubeBackend>(h)
    }
}

fn cube_linear_residual_gated_exec(
    input: CubeTensor,
    weight: CubeTensor,
    bias: Option<CubeTensor>,
    residual: CubeTensor,
    gate: CubeTensor,
    spec: AdaLnSpec,
) -> CubeTensor {
    #[cfg(all(target_vendor = "apple", feature = "metal"))]
    {
        if std::env::var_os("MINIMAX_FORCE_LINEAR_FALLBACK").is_none()
            && let Some(out) = metal::try_launch_metal4_linear_residual_gated(
                &input,
                &weight,
                bias.as_ref(),
                &residual,
                &gate,
                &spec,
            )
        {
            return out;
        }
        let weight = metal::materialize_external_weight_if_needed(weight);
        fallback_backend_linear_residual_gated::<CubeBackend>(
            input, weight, bias, residual, gate, spec,
        )
    }

    #[cfg(not(all(target_vendor = "apple", feature = "metal")))]
    fallback_backend_linear_residual_gated::<CubeBackend>(input, weight, bias, residual, gate, spec)
}

fn cube_qlinear_exec(
    input: CubeTensor,
    weight: QuantWeightSource,
    bias: Option<CubeTensor>,
) -> CubeTensor {
    #[cfg(all(target_vendor = "apple", feature = "metal"))]
    {
        let out_shape = qlinear_out_shape(&input.shape(), &weight);
        if let Some(out) = metal::try_launch_gguf_qlinear(&input, &weight, bias.as_ref(), out_shape)
        {
            return out;
        }
    }

    fallback_backend_qlinear::<CubeBackend>(input, &weight, bias)
}

fn cube_contiguous_exec(x: CubeTensor) -> CubeTensor {
    if is_packed_contiguous(x.meta.shape(), x.meta.strides()) {
        x
    } else {
        cube_into_contiguous(x)
    }
}

fn cube_upload_2d_exec(seed: CubeTensor, spec: Upload2dSpec) -> CubeTensor {
    #[cfg(all(target_vendor = "apple", feature = "metal"))]
    {
        if let Some(out) = metal::try_upload_2d(&seed, &spec) {
            return out;
        }
    }

    fallback_backend_upload_2d::<CubeBackend>(seed, spec)
}

fn cube_slab_2d_exec(seed: CubeTensor, spec: SlabSliceSpec) -> CubeTensor {
    #[cfg(all(target_vendor = "apple", feature = "metal"))]
    {
        if let Some(out) = metal::try_slab_2d(&seed, &spec) {
            return out;
        }
    }

    fallback_backend_slab_2d::<CubeBackend>(seed, spec)
}

impl CustomLinearBackend for CubeBackend {
    fn custom_linear(
        input: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        cube_linear_exec(input, weight, Some(bias))
    }

    fn custom_linear_no_bias(
        input: FloatTensor<Self>,
        weight: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        cube_linear_exec(input, weight, None)
    }

    fn custom_linear_swiglu(
        input: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        cube_linear_swiglu_exec(input, weight, Some(bias))
    }

    fn custom_linear_swiglu_no_bias(
        input: FloatTensor<Self>,
        weight: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        cube_linear_swiglu_exec(input, weight, None)
    }

    fn custom_linear_residual_gated(
        input: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        residual: FloatTensor<Self>,
        gate: FloatTensor<Self>,
        spec: AdaLnSpec,
    ) -> FloatTensor<Self> {
        cube_linear_residual_gated_exec(input, weight, Some(bias), residual, gate, spec)
    }

    fn custom_linear_residual_gated_no_bias(
        input: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        residual: FloatTensor<Self>,
        gate: FloatTensor<Self>,
        spec: AdaLnSpec,
    ) -> FloatTensor<Self> {
        cube_linear_residual_gated_exec(input, weight, None, residual, gate, spec)
    }

    fn custom_gguf_qlinear(
        input: FloatTensor<Self>,
        weight: QuantWeightSource,
        bias: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        cube_qlinear_exec(input, weight, Some(bias))
    }

    fn custom_gguf_qlinear_no_bias(
        input: FloatTensor<Self>,
        weight: QuantWeightSource,
    ) -> FloatTensor<Self> {
        cube_qlinear_exec(input, weight, None)
    }

    fn custom_contiguous(x: FloatTensor<Self>) -> FloatTensor<Self> {
        cube_contiguous_exec(x)
    }

    fn custom_upload_2d(seed: FloatTensor<Self>, spec: Upload2dSpec) -> FloatTensor<Self> {
        cube_upload_2d_exec(seed, spec)
    }

    fn custom_slab_2d(seed: FloatTensor<Self>, spec: SlabSliceSpec) -> FloatTensor<Self> {
        cube_slab_2d_exec(seed, spec)
    }
}

#[cfg(feature = "autodiff")]
impl<B, C> CustomLinearBackend for burn::backend::Autodiff<B, C>
where
    B: CustomLinearBackend,
    C: burn::backend::autodiff::checkpoint::strategy::CheckpointStrategy,
{
    fn custom_linear(
        input: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        fallback_backend_linear::<Self>(input, weight, Some(bias))
    }

    fn custom_linear_no_bias(
        input: FloatTensor<Self>,
        weight: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        fallback_backend_linear::<Self>(input, weight, None)
    }

    fn custom_linear_swiglu(
        input: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        let h = fallback_backend_linear::<Self>(input, weight, Some(bias));
        fallback_backend_swiglu_2d::<Self>(h)
    }

    fn custom_linear_swiglu_no_bias(
        input: FloatTensor<Self>,
        weight: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        let h = fallback_backend_linear::<Self>(input, weight, None);
        fallback_backend_swiglu_2d::<Self>(h)
    }

    fn custom_linear_residual_gated(
        input: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        residual: FloatTensor<Self>,
        gate: FloatTensor<Self>,
        spec: AdaLnSpec,
    ) -> FloatTensor<Self> {
        fallback_backend_linear_residual_gated::<Self>(
            input,
            weight,
            Some(bias),
            residual,
            gate,
            spec,
        )
    }

    fn custom_linear_residual_gated_no_bias(
        input: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        residual: FloatTensor<Self>,
        gate: FloatTensor<Self>,
        spec: AdaLnSpec,
    ) -> FloatTensor<Self> {
        fallback_backend_linear_residual_gated::<Self>(input, weight, None, residual, gate, spec)
    }

    fn custom_gguf_qlinear(
        input: FloatTensor<Self>,
        weight: QuantWeightSource,
        bias: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        fallback_backend_qlinear::<Self>(input, &weight, Some(bias))
    }

    fn custom_gguf_qlinear_no_bias(
        input: FloatTensor<Self>,
        weight: QuantWeightSource,
    ) -> FloatTensor<Self> {
        fallback_backend_qlinear::<Self>(input, &weight, None)
    }

    fn custom_contiguous(x: FloatTensor<Self>) -> FloatTensor<Self> {
        x
    }

    fn custom_upload_2d(seed: FloatTensor<Self>, spec: Upload2dSpec) -> FloatTensor<Self> {
        fallback_backend_upload_2d::<Self>(seed, spec)
    }

    fn custom_slab_2d(seed: FloatTensor<Self>, spec: SlabSliceSpec) -> FloatTensor<Self> {
        fallback_backend_slab_2d::<Self>(seed, spec)
    }
}

/// High-level tensor operation `y = input @ weight + bias` routed via [`Dispatch`].
pub fn custom_linear<const D: usize>(
    input: Tensor<D>,
    weight: Tensor<2>,
    bias: Tensor<1>,
) -> Tensor<D> {
    Tensor::from_dispatch(Dispatch::custom_linear(
        input.into_dispatch(),
        weight.into_dispatch(),
        bias.into_dispatch(),
    ))
}

/// High-level bias-free tensor operation `y = input @ weight` routed via [`Dispatch`].
pub fn custom_linear_no_bias<const D: usize>(input: Tensor<D>, weight: Tensor<2>) -> Tensor<D> {
    Tensor::from_dispatch(Dispatch::custom_linear_no_bias(
        input.into_dispatch(),
        weight.into_dispatch(),
    ))
}

/// Drop-in replacement for `burn::tensor::module::linear(input, weight, bias)`.
pub fn custom_linear_optional<const D: usize>(
    input: Tensor<D>,
    weight: Tensor<2>,
    bias: Option<Tensor<1>>,
) -> Tensor<D> {
    match bias {
        Some(b) => custom_linear(input, weight, b),
        None => custom_linear_no_bias(input, weight),
    }
}

/// High-level quantized GGUF linear projection `y = input @ W^T (+ bias)` routed via [`Dispatch`].
pub fn gguf_qlinear_optional<const D: usize>(
    input: Tensor<D>,
    weight: QuantWeightSource,
    bias: Option<Tensor<1>>,
) -> Tensor<D> {
    match bias {
        Some(b) => Tensor::from_dispatch(Dispatch::custom_gguf_qlinear(
            input.into_dispatch(),
            weight,
            b.into_dispatch(),
        )),
        None => Tensor::from_dispatch(Dispatch::custom_gguf_qlinear_no_bias(
            input.into_dispatch(),
            weight,
        )),
    }
}

/// Materializes a strided view into a packed contiguous tensor (no-op when already contiguous).
pub fn into_contiguous<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    Tensor::from_dispatch(Dispatch::custom_contiguous(x.into_dispatch()))
}

/// Mixed-precision helper for existing [`burn::nn::Linear`] modules (`weight`/`bias` cast on GPU
/// only when their dtype differs from `input.dtype()`, preserving native `F16` and `BF16` weights
/// for `F32` inputs so Metal 4 executes zero-weight-copy `F16/BF16 -> FP32` accumulation).
pub fn apply_linear<const D: usize>(layer: &Linear, input: Tensor<D>) -> Tensor<D> {
    let dtype = input.dtype();
    let w_raw = layer.weight.val();
    let w = if w_raw.dtype() == dtype
        || (dtype == burn::tensor::DType::F32
            && matches!(
                w_raw.dtype(),
                burn::tensor::DType::F16 | burn::tensor::DType::BF16
            )) {
        w_raw
    } else {
        w_raw.cast(dtype)
    };
    let b = layer.bias.as_ref().map(|b| {
        let bv = b.val();
        if bv.dtype() == dtype {
            bv
        } else {
            bv.cast(dtype)
        }
    });
    custom_linear_optional(input, w, b)
}

/// Evaluates `SwiGLU(input @ layer.weight (+ layer.bias))` in a single fused Metal 4 `MPP` GEMM
/// epilogue when supported (homogeneous bias-free `{BF16, F16, F32}` or `F32` input × `F16`
/// `ColLayout` weight + optional `F32` bias), falling back cleanly to `Linear + SwiGLU`.
pub fn apply_linear_swiglu(layer: &Linear, input: Tensor<2>) -> Tensor<2> {
    let dtype = input.dtype();
    let w_raw = layer.weight.val();
    let w = if w_raw.dtype() == dtype
        || (dtype == burn::tensor::DType::F32 && w_raw.dtype() == burn::tensor::DType::F16)
    {
        w_raw
    } else {
        w_raw.cast(dtype)
    };
    match &layer.bias {
        Some(b) => {
            let bv = b.val();
            let b_eff = if bv.dtype() == dtype {
                bv
            } else {
                bv.cast(dtype)
            };
            Tensor::from_dispatch(Dispatch::custom_linear_swiglu(
                input.into_dispatch(),
                w.into_dispatch(),
                b_eff.into_dispatch(),
            ))
        }
        None => Tensor::from_dispatch(Dispatch::custom_linear_swiglu_no_bias(
            input.into_dispatch(),
            w.into_dispatch(),
        )),
    }
}

/// Alias for [`apply_linear_swiglu`] on bias-free `Linear` layers.
pub fn apply_linear_swiglu_no_bias(layer: &Linear, input: Tensor<2>) -> Tensor<2> {
    apply_linear_swiglu(layer, input)
}

/// Evaluates `residual + (input @ layer.weight (+ bias)) * m[seg_row(r), gate_slot, c]` in a single
/// fused Metal 4 `MPP` GEMM epilogue (`<= 16` coalesced modality segments).
pub fn apply_linear_residual_gated(
    layer: &Linear,
    input: Tensor<2>,
    residual: Tensor<2>,
    m: &Tensor<3>,
    segments: &[(usize, usize, usize)],
    gate_slot: usize,
) -> Tensor<2> {
    let mut seg_starts = [0u32; 16];
    let mut seg_ends = [0u32; 16];
    let mut seg_rows = [0u32; 16];
    for (i, &(st, en, rw)) in segments.iter().enumerate() {
        seg_starts[i] = st as u32;
        seg_ends[i] = en as u32;
        seg_rows[i] = rw as u32;
    }
    let spec = AdaLnSpec {
        num_segs: segments.len(),
        seg_starts,
        seg_ends,
        seg_rows,
        slot_a: gate_slot,
        slot_b: 0,
    };
    let dtype = input.dtype();
    let w_raw = layer.weight.val();
    let w = if w_raw.dtype() == dtype
        || (dtype == burn::tensor::DType::F32
            && matches!(
                w_raw.dtype(),
                burn::tensor::DType::F16 | burn::tensor::DType::BF16
            )) {
        w_raw
    } else {
        w_raw.cast(dtype)
    };
    let m_eff = if m.dtype() == dtype {
        m.clone()
    } else {
        m.clone().cast(dtype)
    };
    match &layer.bias {
        Some(b) => {
            let bv = b.val();
            let b_eff = if bv.dtype() == dtype {
                bv
            } else {
                bv.cast(dtype)
            };
            Tensor::from_dispatch(Dispatch::custom_linear_residual_gated(
                input.into_dispatch(),
                w.into_dispatch(),
                b_eff.into_dispatch(),
                residual.into_dispatch(),
                m_eff.into_dispatch(),
                spec,
            ))
        }
        None => Tensor::from_dispatch(Dispatch::custom_linear_residual_gated_no_bias(
            input.into_dispatch(),
            w.into_dispatch(),
            residual.into_dispatch(),
            m_eff.into_dispatch(),
            spec,
        )),
    }
}

/// Evaluates `residual + (input @ layer.weight (+ bias)) * scale` (`scale: [N]`) in a single fused
/// Metal 4 `MPP` GEMM epilogue (`mpp_f16w_f32_col_*_ls_res` for `F32` input × `F16` weights).
pub fn apply_linear_layerscale_residual(
    layer: &Linear,
    input: Tensor<2>,
    residual: Tensor<2>,
    scale: Tensor<1>,
) -> Tensor<2> {
    let rows = input.dims()[0];
    let mut seg_ends = [0u32; 16];
    seg_ends[0] = rows as u32;
    let spec = AdaLnSpec {
        num_segs: 1,
        seg_starts: [0; 16],
        seg_ends,
        seg_rows: [0; 16],
        slot_a: 0,
        slot_b: 0,
    };
    let dtype = input.dtype();
    let w_raw = layer.weight.val();
    let w = if w_raw.dtype() == dtype
        || (dtype == burn::tensor::DType::F32
            && matches!(
                w_raw.dtype(),
                burn::tensor::DType::F16 | burn::tensor::DType::BF16
            )) {
        w_raw
    } else {
        w_raw.cast(dtype)
    };
    match &layer.bias {
        Some(b) => {
            let bv = b.val();
            let b_eff = if bv.dtype() == dtype {
                bv
            } else {
                bv.cast(dtype)
            };
            Tensor::from_dispatch(Dispatch::custom_linear_residual_gated(
                input.into_dispatch(),
                w.into_dispatch(),
                b_eff.into_dispatch(),
                residual.into_dispatch(),
                scale.into_dispatch(),
                spec,
            ))
        }
        None => Tensor::from_dispatch(Dispatch::custom_linear_residual_gated_no_bias(
            input.into_dispatch(),
            w.into_dispatch(),
            residual.into_dispatch(),
            scale.into_dispatch(),
            spec,
        )),
    }
}
