//! Mixed-precision normalization layers with `F32` internal accumulation and input-dtype preservation.
//!
//! All layers in this module upcast incoming activations (`BF16`, `F16`, or `F32`) and affine
//! parameters to `F32` before computing variance or mean-and-variance statistics, then cast the
//! normalized result back to the input's original [`DType`]. This avoids half-precision square
//! overflow and variance underflow across deep residual stacks while keeping downstream GEMMs and
//! attention kernels in narrow floating-point formats.
//!
//! # Provided Layers
//!
//! - [`RmsNorm`]: Trailing-dimension root-mean-square normalization used throughout
//!   [`crate::dit`], [`crate::qwen3_vl_dense`], and [`crate::visual_vae::VitBlock`].
//! - [`GroupNorm`]: Channel group normalization offering both standard spatial 2D normalization
//!   ([`GroupNorm::forward_2d`]) for [`crate::visual_vae::ImageVae`] and temporally isolated
//!   per-frame causal 3D normalization ([`GroupNorm::forward_causal_3d`]) for
//!   [`crate::visual_vae::VideoVae`].
//!
//! # Causal 3D Layout and Compiler Fusion
//!
//! [`GroupNorm::forward_causal_3d`] permutes `[B, C, T, H, W]` to `[B, T, C, H, W]` and reshapes
//! to `[B * T, G, (C / G) * H * W]` before reducing along axis `2`. Statistics are therefore
//! isolated to each individual temporal frame `t` rather than pooled across `T`, preserving
//! causal video encoding semantics while exposing a contiguous trailing-axis reduction that
//! `mini-neptune` fuses into a single-pass Welford kernel.
//!
//! When loading PyTorch checkpoints whose normalization tensors are stored as `weight` and `bias`,
//! [`crate::model_store::PyTorchNormAdapter`] remaps parameter names to `gamma` and `beta`.
use crate::{DType, Device};
use burn::module::{Initializer, Module, Param};
use burn::tensor::Tensor;
use contracts::debug_requires;

/// Root-mean-square normalization computed in `F32` and cast back to the input [`DType`].
///
/// Normalizes the trailing feature dimension of a rank-`D` tensor (`D >= 1`) without centering,
/// scaling the result by a learnable per-channel gain vector `gamma`.
///
/// # Examples
///
/// ```no_run
/// use minimax_h3::norm::RmsNorm;
/// use minimax_h3::{DType, Tensor};
///
/// let dev = minimax_h3::device();
/// let norm = RmsNorm::new(128, 1e-6, &dev);
/// let x = Tensor::<2>::zeros([4, 128], &dev).cast(DType::BF16);
/// let y = norm.forward(x);
/// assert_eq!(y.dims(), [4, 128]);
/// assert_eq!(y.dtype(), DType::BF16);
/// ```
#[derive(Module, Debug)]
pub struct RmsNorm {
    /// Learnable per-channel multiplicative gain of shape `[C]`.
    pub gamma: Param<Tensor<1>>,
    /// Positive variance floor added inside the square root for numerical stability.
    pub eps: f64,
}

impl RmsNorm {
    /// Creates an [`RmsNorm`] layer of width `size` initialized with unit gain (`gamma = 1`).
    pub fn new(size: usize, eps: f64, device: &Device) -> Self {
        Self {
            gamma: Initializer::Ones.init([size], device),
            eps,
        }
    }

    /// Applies root-mean-square normalization over the trailing feature dimension (`D - 1`).
    ///
    /// Computes `RMSNorm(x) = (x / sqrt(mean(x^2) + eps)) * gamma` in `F32` and casts the output
    /// back to `x.dtype()`.
    ///
    /// $$\operatorname{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{C}\sum_{i=1}^{C} x_i^2 + \varepsilon}} \odot \gamma$$
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `D == 0`, if `x.dims()[D - 1] != self.gamma.dims()[0]`, or if
    /// `self.eps <= 0.0`.
    #[debug_requires(D >= 1, "RmsNorm requires tensor rank D >= 1")]
    #[debug_requires(
        x.dims()[D - 1] == self.gamma.dims()[0],
        "RmsNorm feature dimension mismatch"
    )]
    #[debug_requires(self.eps > 0.0, "RmsNorm epsilon must be positive")]
    #[debug_ensures(ret.dtype() == old(x.dtype()) && ret.dims() == old(x.dims()))]
    pub fn forward<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        let dtype = x.dtype();
        let x = x.cast(DType::F32);
        let rms = (x.clone().square().mean_dim(D - 1) + self.eps).sqrt();
        let g = self.gamma.val();
        let g_f32 = if dtype != DType::F32 && g.dtype() == DType::F32 {
            g
        } else {
            g.cast(DType::F32)
        };
        let out = (x / rms) * g_f32.unsqueeze::<D>();
        out.cast(dtype)
    }
}

/// Channel group normalization computed in `F32` and cast back to the input [`DType`].
///
/// Divides `C` channels into `G = num_groups.min(C)` equal groups and normalizes each group in
/// `F32` before applying per-channel scale `gamma` and shift `beta`. Supports both 2D spatial
/// tensors (`[B, C, H, W]`) and temporally isolated 3D video tensors (`[B, C, T, H, W]`).
///
/// # Examples
///
/// ```no_run
/// use minimax_h3::norm::GroupNorm;
/// use minimax_h3::Tensor;
///
/// let dev = minimax_h3::device();
/// let gn = GroupNorm::new(32, 128, 1e-6, &dev);
/// let video = Tensor::<5>::zeros([1, 128, 4, 16, 16], &dev);
/// let y = gn.forward_causal_3d(video);
/// assert_eq!(y.dims(), [1, 128, 4, 16, 16]);
/// ```
#[derive(Module, Debug)]
pub struct GroupNorm {
    /// Learnable per-channel affine scale vector of shape `[C]`.
    pub gamma: Param<Tensor<1>>,
    /// Learnable per-channel affine bias vector of shape `[C]`.
    pub beta: Param<Tensor<1>>,
    /// Requested number of channel groups `G` (clamped to `C` when `num_groups > C`).
    pub num_groups: usize,
    /// Positive variance floor added before the reciprocal square root.
    pub eps: f64,
}

impl GroupNorm {
    /// Creates a [`GroupNorm`] layer over `num_channels` channels with `gamma = 1` and `beta = 0`.
    pub fn new(num_groups: usize, num_channels: usize, eps: f64, device: &Device) -> Self {
        Self {
            gamma: Initializer::Ones.init([num_channels], device),
            beta: Initializer::Zeros.init([num_channels], device),
            num_groups,
            eps,
        }
    }

    /// Applies spatial 2D group normalization over `[B, C, H, W]`.
    ///
    /// Reshapes the upcast `F32` input into `[B, G, (C / G) * H * W]` with
    /// `G = self.num_groups.min(C)`, normalizes along axis `2`, applies `gamma` and `beta`, and
    /// casts the output back to `x.dtype()`.
    ///
    /// $$\operatorname{GN}_{2\text{D}}(x) = \frac{x - \mu_g}{\sqrt{\sigma_g^2 + \varepsilon}} \odot \gamma + \beta$$
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `C == 0`, if `C` does not match `gamma`/`beta`, if `C` is not
    /// divisible by `num_groups.min(C)`, or if `self.eps <= 0.0`.
    #[debug_requires(
        x.dims()[1] == self.gamma.dims()[0] && x.dims()[1] == self.beta.dims()[0],
        "GroupNorm::forward_2d channel mismatch"
    )]
    #[debug_requires(
        x.dims()[1] > 0 && x.dims()[1] % self.num_groups.min(x.dims()[1]) == 0,
        "GroupNorm::forward_2d channels must be divisible by num_groups"
    )]
    #[debug_requires(self.eps > 0.0, "GroupNorm epsilon must be positive")]
    #[debug_ensures(ret.dtype() == old(x.dtype()) && ret.dims() == old(x.dims()))]
    pub fn forward_2d(&self, x: Tensor<4>) -> Tensor<4> {
        let [b, c, h, w] = x.dims();
        let dtype = x.dtype();
        let g = self.num_groups.min(c);
        let x = x.cast(DType::F32).reshape([b, g, c / g * h * w]);
        let mean = x.clone().mean_dim(2);
        let centered = x - mean;
        let var = centered.clone().square().mean_dim(2);
        let x = (centered / (var + self.eps).sqrt()).reshape([b, c, h, w]);
        let gamma = self.gamma.val().cast(DType::F32).reshape([1, c, 1, 1]);
        let beta = self.beta.val().cast(DType::F32).reshape([1, c, 1, 1]);
        (x * gamma + beta).cast(dtype)
    }

    /// Applies temporally isolated (per-frame causal) 3D group normalization over `[B, C, T, H, W]`.
    ///
    /// Permutes `[B, C, T, H, W]` to `[B, T, C, H, W]` and reshapes to
    /// `[B * T, G, (C / G) * H * W]` (`G = self.num_groups.min(C)`) so mean and variance are
    /// computed strictly within each `(b, t, g)` slice without leaking information across frames.
    /// When `mini-neptune` is active, the trailing-dimension mean and variance reductions fuse
    /// into a single-pass Welford kernel.
    ///
    /// $$\operatorname{GN}_{\text{causal}}(x)_{b, \cdot, t} = \frac{x_{b, \cdot, t} - \mu_{b, g, t}}{\sqrt{\sigma_{b, g, t}^2 + \varepsilon}} \odot \gamma + \beta$$
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `C == 0`, if `C` does not match `gamma`/`beta`, if `C` is not
    /// divisible by `num_groups.min(C)`, or if `self.eps <= 0.0`.
    #[debug_requires(
        x.dims()[1] == self.gamma.dims()[0] && x.dims()[1] == self.beta.dims()[0],
        "GroupNorm::forward_causal_3d channel mismatch"
    )]
    #[debug_requires(
        x.dims()[1] > 0 && x.dims()[1] % self.num_groups.min(x.dims()[1]) == 0,
        "GroupNorm::forward_causal_3d channels must be divisible by num_groups"
    )]
    #[debug_requires(self.eps > 0.0, "GroupNorm epsilon must be positive")]
    #[debug_ensures(ret.dtype() == old(x.dtype()) && ret.dims() == old(x.dims()))]
    pub fn forward_causal_3d(&self, x: Tensor<5>) -> Tensor<5> {
        let [b, c, t, h, w] = x.dims();
        let dtype = x.dtype();
        let g = self.num_groups.min(c);
        let x = x
            .cast(DType::F32)
            .permute([0, 2, 1, 3, 4])
            .reshape([b * t, g, c / g * h * w]);
        let mean = x.clone().mean_dim(2);
        let centered = x - mean;
        let var = centered.clone().square().mean_dim(2);
        let x = (centered / (var + self.eps).sqrt())
            .reshape([b, t, c, h, w])
            .permute([0, 2, 1, 3, 4]);
        let gamma = self.gamma.val().cast(DType::F32).reshape([1, c, 1, 1, 1]);
        let beta = self.beta.val().cast(DType::F32).reshape([1, c, 1, 1, 1]);
        (x * gamma + beta).cast(dtype)
    }
}
