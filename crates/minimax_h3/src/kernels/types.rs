#[cfg(doc)]
use super::H3KernelBackend;
use burn::tensor::Shape;

/// 1D convolution layout parameters (`groups = 1`) for [`H3KernelBackend::custom_conv1d_f32`].
#[derive(Clone, Copy, Debug)]
pub struct Conv1dSpec {
    /// Step size between consecutive kernel windows along the temporal axis.
    pub stride: usize,
    /// Symmetric zero-padding added to both ends of the input temporal axis.
    pub pad: usize,
    /// Spacing between kernel tap positions (`>= 1`).
    pub dilation: usize,
}

/// 1D transposed convolution parameters (`groups = 1, dilation = 1, output_padding = 0`).
#[derive(Clone, Copy, Debug)]
pub struct ConvTranspose1dSpec {
    /// Upsampling stride factor along the temporal axis.
    pub stride: usize,
    /// Symmetric trim applied to both ends of the full transposed convolution output.
    pub pad: usize,
}

/// Fused QKV split + unit-RMSNorm + partial RoPE parameters (`D = 64`).
#[derive(Clone, Copy, Debug)]
pub struct VaeQkvSpec {
    /// Batch size `B` (`qkv` has leading row count `b * s`).
    pub b: usize,
    /// Sequence length `S` per batch item.
    pub s: usize,
    /// Number of attention heads `H` (head dimension fixed at `64`, so `qkv` has `heads * 192` columns).
    pub heads: usize,
    /// IEEE-754 `f32::to_bits()` representation of the RMSNorm epsilon.
    pub eps_bits: u32,
    /// Storage type for Q/K and scaled V before FP32 VAE attention.
    pub storage: burn::tensor::DType,
}

/// Fused `[S, 3 * H * 128]` QKV split + `RmsNorm(Q, K)` + optional partial RoPE parameters for preparing BHSD tensors.
#[derive(Clone, Copy, Debug)]
pub struct DitQkvSpec {
    /// Sequence length `S`.
    pub s: usize,
    /// Number of attention heads `H` (head dimension fixed at `128`, so `qkv` has `3 * heads * 128` columns).
    pub heads: usize,
    /// Active rotary half-dimension `R` (`0` disables RoPE; `2 * R <= 128`).
    pub rope_half_dim: usize,
    /// IEEE-754 `f32::to_bits()` representation of the RMSNorm epsilon.
    pub eps_bits: u32,
    /// When `true`, keeps `RmsNorm` outputs and RoPE products in `F32` before final `BF16`/`F16` rounding.
    pub fp32_rope: bool,
}

/// Host-side output shape derivation for 1D convolution (`[B, C_in, T_in] -> [B, C_out, T_out]`).
pub fn conv1d_out_shape(x: &Shape, weight: &Shape, spec: &Conv1dSpec) -> Shape {
    let b = x[0];
    let c_out = weight[0];
    let k = weight[2];
    let t_in = x[2];
    let eff_k = spec.dilation * (k.saturating_sub(1)) + 1;
    let t_out = (t_in + 2 * spec.pad - eff_k) / spec.stride.max(1) + 1;
    Shape::new([b, c_out, t_out])
}

/// Host-side output shape derivation for 1D transposed convolution (`[B, C_in, T_in] -> [B, C_out, T_out]`).
pub fn conv_transpose1d_out_shape(x: &Shape, weight: &Shape, spec: &ConvTranspose1dSpec) -> Shape {
    let b = x[0];
    let c_out = weight[1];
    let k = weight[2];
    let t_in = x[2];
    let t_out = (t_in.saturating_sub(1)) * spec.stride + k - 2 * spec.pad;
    Shape::new([b, c_out, t_out])
}
