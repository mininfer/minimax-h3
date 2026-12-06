//! 3D video VAE ([`VideoVae`]) and 2D image VAE ([`ImageVae`]) sharing a ViT synthesis decoder.
//!
//! Both autoencoders map RGB frames in `[0.0, 1.0]` to `24`-channel `16x` spatially compressed
//! latents in `F32`, applying ImageNet RGB normalization (`mean = [0.485, 0.456, 0.406]`,
//! `std = [0.229, 0.224, 0.225]`) at pixel boundaries and per-channel latent standardization at
//! bottleneck boundaries.
//!
//! # Temporal Chunking in [`VideoVae`]
//!
//! - **Causal encoding (`17`-frame windows)**: Multi-frame inputs (`T > 1`) are right-padded by
//!   repeating the final frame to a multiple of `17`, encoded in independent `17`-frame chunks
//!   through causal [`Encoder3d`] (`4x` temporal, `16x` spatial compression), concatenated, and
//!   trimmed by `3` trailing latent frames. Single-frame inputs (`T == 1`) encode in one pass.
//! - **Sliding-window decoding (`5 + 2` latent windows)**: Multi-frame latents (`T_lat > 1`) are
//!   tail-padded and decoded in `7`-frame windows (`5` stride frames + `2` lookahead frames),
//!   dropping `3` warm-up pixel frames per window and linearly blending `5`-frame overlaps across
//!   adjacent chunks. Single-frame latents (`T_lat == 1`) extract pixel frame index `3`.
//!
//! # Spatial Tiling and Batched ViT Decoding
//!
//! Spatial axes exceeding `256 px` (`16` latent cells) are split by [`tiles`] into `256 px`
//! windows with `>= 64 px` (`16 px`-quantized) overlap and linearly ramp-blended across row and
//! column seams. During [`VideoVae::decode`], uniform multi-tile grids are grouped into batches of
//! `<= 6` tiles (`[B * S, dim]`) and evaluated via [`VitBlock::forward_batched`], which executes
//! `crate::kernels::prepare_vae_qkv` alongside fused Welford [`RmsNorm`], SwiGLU, and Metal 4
//! MPP GEMMs.
//!
//! # Checkpoint Variants and Decode-Only Loading
//!
//! [`VitDecoderConfig::from_store`] probes checkpoint shapes to configure both the 36-block
//! [`VideoVae`] decoder (`out_dim = 3072 = 3 * 4 * 16 * 16`) and the 24-block [`ImageVae`] decoder
//! (`out_dim = 768 = 3 * 16 * 16`). [`VideoVae::load_decoder`] skips `encoder.*`, `quant_conv.*`,
//! and `decoder.mask_token` tensors on disk when only latent-to-pixel synthesis is required.
use crate::model_store::{StoreProbe, f32_pytorch_store, image_vae_store, pytorch_store};
use crate::norm::{GroupNorm, RmsNorm};
use crate::ops::{apply_layer_norm, apply_linear, col_linear};
use crate::{DType, Device, Tensor, TensorData};
use anyhow::{Result, anyhow, ensure};
use burn::module::{Initializer, Module, Param};
use burn::nn::{
    LayerNorm, LayerNormConfig, Linear,
    conv::{Conv2d, Conv2dConfig, Conv3d, Conv3dConfig},
};
use burn::store::ModuleSnapshot;
use burn::tensor::{
    activation::silu,
    module::{conv2d, conv3d},
    ops::{ConvOptions, PadMode},
};
use contracts::debug_requires;
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, StandardNormal};
use std::path::Path;

/// Default deterministic RNG seed used when sampling [`ImageVae`] diagonal-Gaussian posteriors.
pub const IMAGE_ENCODE_SEED: u64 = 42;

/// Fallback 24-channel latent mean vector used when an [`ImageVae`] checkpoint omits `latents_mean`.
pub const DEFAULT_LATENTS_MEAN: [f32; 24] = [
    0.858_090_34,
    -0.960_659_15,
    1.066_164,
    -0.509_032_55,
    -0.272_758_2,
    -1.367_541_4,
    -0.255_325_5,
    -0.269_075_54,
    -0.537_684_1,
    -0.046_409_73,
    0.665_737_03,
    0.196_901_28,
    -0.546_060_8,
    -0.403_534_2,
    -0.236_830_25,
    0.259_284_53,
    -0.301_339_45,
    0.211_341_99,
    -1.120_684_9,
    0.358_193_34,
    -0.042_251_438,
    0.260_483,
    0.228_640_93,
    0.705_603_2,
];

/// Fallback 24-channel latent standard-deviation vector used when an [`ImageVae`] checkpoint omits `latents_std`.
pub const DEFAULT_LATENTS_STD: [f32; 24] = [
    1.222_377_4,
    1.276_726_4,
    1.683_177_5,
    1.754_945_5,
    1.563_621_6,
    2.194_143_5,
    0.965_313_8,
    1.056_988_6,
    0.841_948_9,
    0.772_995_3,
    1.895_593_8,
    0.946_841_84,
    0.799_680_95,
    0.449_889,
    0.719_74,
    0.693_629_3,
    2.961_095,
    2.769_42,
    3.049_618_5,
    2.108_805_4,
    3.276_226_3,
    3.162_735_7,
    2.281_681_3,
    2.612_784_4,
];

// --- Shared Tiling Helpers ---

/// Computes `(starts, lengths, overlaps)` in pixel coordinates for `256 px` spatial tiling along an
/// axis of length `len`.
///
/// Axes with `len <= 256` return a single `[0..len]` tile with no overlap. Larger axes use `256 px`
/// tiles separated by `>= 64 px` overlaps quantized in multiples of `16 px` (`1` latent cell) so
/// tile boundaries align cleanly in both pixel and `1/16` latent coordinates.
///
/// # Examples
///
/// ```
/// use minimax_h3::visual_vae::tiles;
///
/// assert_eq!(tiles(256), (vec![0], vec![256], vec![]));
/// let (starts, lengths, overlaps) = tiles(512);
/// assert_eq!(lengths, vec![256, 256, 256]);
/// assert!(overlaps.iter().all(|&o| o >= 64 && o % 16 == 0));
/// assert_eq!(starts.last().unwrap() + 256, 512);
/// ```
pub fn tiles(len: usize) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    if len <= 256 {
        return (vec![0], vec![len], vec![]);
    }
    let mut n = len.div_ceil(256);
    while n * 256 - (n - 1) * 64 < len {
        n += 1;
    }
    let mut overlap = vec![64; n - 1];
    for i in 0..(n * 256 - (n - 1) * 64 - len) / 16 {
        overlap[i % (n - 1)] += 16;
    }
    let mut starts = vec![0];
    for &o in &overlap {
        starts.push(starts.last().unwrap() + 256 - o);
    }
    (starts, vec![256; n], overlap)
}

fn region(x: Tensor<5>, dim: usize, start: usize, end: usize) -> Tensor<5> {
    let d = x.dims();
    let mut r = d.map(|n| 0..n);
    r[dim] = start..end;
    x.slice(r)
}

fn blend(a: Tensor<5>, b: Tensor<5>, extent: usize, dim: usize) -> Tensor<5> {
    let ad = a.dims();
    let bd = b.dims();
    let n = extent.min(ad[dim]).min(bd[dim]);
    if n == 0 {
        return b;
    }
    let values = (0..n).map(|i| i as f32 / n as f32).collect::<Vec<_>>();
    let mut shape = [1; 5];
    shape[dim] = n;
    let weight =
        Tensor::<5>::from_data(TensorData::new(values, shape), &b.device()).cast(b.dtype());
    let head = region(a, dim, ad[dim] - n, ad[dim]) * (1.0 - weight.clone())
        + region(b.clone(), dim, 0, n) * weight;
    if n == bd[dim] {
        head
    } else {
        Tensor::cat(vec![head, region(b, dim, n, bd[dim])], dim)
    }
}

// --- Shared ViT Decoder (36 blocks for Video VAE, 24 blocks for Image VAE) ---

/// Structural configuration for [`VitDecoder`], inferred from a [`VideoVae`] or [`ImageVae`] checkpoint.
#[derive(Debug, Clone)]
pub struct VitDecoderConfig {
    /// Post-quantization latent channel width entering `x_embedder` (`24`).
    pub in_dim: usize,
    /// Transformer hidden width (`divisible by 64`, with `dim / 64` attention heads).
    pub dim: usize,
    /// SwiGLU intermediate width (`w2` input width; `w1` projects to `2 * ffn_dim`).
    pub ffn_dim: usize,
    /// Unpatchified output width per token (`3072` for 3D video, `768` for 2D image).
    pub out_dim: usize,
    /// Number of learnable register tokens appended before the trailing zero token.
    pub num_reg: usize,
    /// Number of [`VitBlock`] layers (`36` for [`VideoVae`], `24` for [`ImageVae`]).
    pub num_layers: usize,
    /// Whether `decoder.x_embedder` includes an additive bias.
    pub x_embedder_bias: bool,
    /// Whether attention and MLP projections inside [`VitBlock`] include additive biases.
    pub block_bias: bool,
    /// Whether `decoder.proj_out` includes an additive bias.
    pub proj_out_bias: bool,
}

impl VitDecoderConfig {
    /// Probes `decoder.*` tensor shapes and bias flags from `store` to build a [`VitDecoderConfig`].
    ///
    /// # Errors
    ///
    /// Returns an error if required `decoder.*` tensors are missing or if `num_layers == 0`.
    pub fn from_store<S: StoreProbe>(store: &mut S) -> Result<Self> {
        let xe = store.shape("decoder.x_embedder.weight")?;
        let reg = store.shape("decoder.register_tokens")?;
        let w2 = store.shape("decoder.transformer_blocks.0.ff.w2.weight")?;
        let po = store.shape("decoder.proj_out.weight")?;
        let num_layers =
            store.count_layers("decoder.transformer_blocks", "attn.to_qkv.weight")?;
        ensure!(num_layers > 0, "missing decoder.transformer_blocks.*");
        let dim = xe[0];
        let num_reg = reg.iter().product::<usize>() / dim;
        Ok(Self {
            in_dim: xe[1],
            dim,
            ffn_dim: w2[1],
            out_dim: po[0],
            num_reg,
            num_layers,
            x_embedder_bias: store.has("decoder.x_embedder.bias")?,
            block_bias: store.has("decoder.transformer_blocks.0.attn.to_qkv.bias")?,
            proj_out_bias: store.has("decoder.proj_out.bias")?,
        })
    }

    /// Allocates an uninitialized [`VitDecoder`] matching `self` on `dev`.
    pub fn init(&self, dev: &Device) -> VitDecoder {
        VitDecoder {
            x_embedder: col_linear(self.in_dim, self.dim, self.x_embedder_bias, dev),
            register_tokens: Initializer::Zeros.init([1, self.num_reg, self.dim], dev),
            transformer_blocks: (0..self.num_layers)
                .map(|_| VitBlock::new(self, dev))
                .collect(),
            norm_out: LayerNormConfig::new(self.dim).with_epsilon(1e-5).init(dev),
            proj_out: col_linear(self.dim, self.out_dim, self.proj_out_bias, dev),
        }
    }
}

/// Fused-QKV multi-head self-attention projections (`head_dim = 64`) inside [`VitBlock`].
#[derive(Module, Debug)]
pub struct VitAttention {
    /// Fused query/key/value projection (`dim -> 3 * dim`).
    pub to_qkv: Linear,
    /// Output projection (`dim -> dim`).
    pub to_out: Linear,
}

/// SwiGLU feed-forward projections (`dim -> 2 * ffn_dim -> dim`) inside [`VitBlock`].
#[derive(Module, Debug)]
pub struct VitMlp {
    /// Gate-and-up projection (`dim -> 2 * ffn_dim`).
    pub w1: Linear,
    /// Down projection (`ffn_dim -> dim`).
    pub w2: Linear,
}

fn video_projection(layer: &Linear, input: Tensor<2>, dtype: DType) -> Tensor<2> {
    // Keep the projection output, bias and the rest of the block in FP32.
    let weight = layer.weight.val().cast(dtype);
    let projected = crate::kernels::video_projection_matmul(input.cast(dtype), weight);
    match &layer.bias {
        Some(bias) => projected + bias.val().cast(DType::F32).unsqueeze_dim(0),
        None => projected,
    }
}

/// Layer-scaled Vision Transformer block with QK unit-RMSNorm, axial RoPE, and SwiGLU FFN.
#[derive(Module, Debug)]
pub struct VitBlock {
    /// Pre-attention [`RmsNorm`] (`eps = 1e-5`).
    pub norm1: RmsNorm,
    /// Self-attention projections (`head_dim = 64`).
    pub attn: VitAttention,
    /// Per-channel LayerScale gain `[dim]` multiplying the attention residual update.
    pub scale1: Param<Tensor<1>>,
    /// Pre-MLP [`RmsNorm`] (`eps = 1e-5`).
    pub norm2: RmsNorm,
    /// SwiGLU feed-forward network.
    pub ff: VitMlp,
    /// Per-channel LayerScale gain `[dim]` multiplying the FFN residual update.
    pub scale2: Param<Tensor<1>>,
}

impl VitBlock {
    /// Creates an uninitialized [`VitBlock`] configured from `cfg` on `dev`.
    pub fn new(cfg: &VitDecoderConfig, dev: &Device) -> Self {
        Self {
            norm1: RmsNorm::new(cfg.dim, 1e-5, dev),
            attn: VitAttention {
                to_qkv: col_linear(cfg.dim, cfg.dim * 3, cfg.block_bias, dev),
                to_out: col_linear(cfg.dim, cfg.dim, cfg.block_bias, dev),
            },
            scale1: Initializer::Ones.init([cfg.dim], dev),
            norm2: RmsNorm::new(cfg.dim, 1e-5, dev),
            ff: VitMlp {
                w1: col_linear(cfg.dim, cfg.ffn_dim * 2, cfg.block_bias, dev),
                w2: col_linear(cfg.ffn_dim, cfg.dim, cfg.block_bias, dev),
            },
            scale2: Initializer::Ones.init([cfg.dim], dev),
        }
    }

    /// Evaluates a single spatial tile (`x: [S, dim]`) with fused QKV preparation and Burn attention and LayerScale.
    ///
    /// - `x' = x + alpha_1 * (W_out * Attn(RoPE(RMS_1(Q)), RoPE(RMS_1(K)), V))`
    /// - `y = x' + alpha_2 * (W_2 * SwiGLU(W_1 * RMS_2(x')))`
    ///
    /// $$x' = x + \alpha_1 \odot W_{\text{out}}\operatorname{Attn}\!\left(\operatorname{RoPE}(\operatorname{RMS}_1(Q)), \operatorname{RoPE}(\operatorname{RMS}_1(K)), V\right)$$
    /// $$y = x' + \alpha_2 \odot W_2 \operatorname{SwiGLU}\!\left(W_1 \operatorname{RMS}_2(x')\right)$$
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `dim` does not match `norm1` or is not divisible by `64`, or if
    /// `cos`/`sin` shapes are incompatible with `[S, <= 32]`.
    #[debug_requires(
        x.dims()[1] == self.norm1.gamma.dims()[0] && x.dims()[1] % 64 == 0,
        "VitBlock feature width must match norm1 and be divisible by 64"
    )]
    #[debug_requires(
        cos.dims()[0] == x.dims()[0] && sin.dims() == cos.dims() && cos.dims()[1] * 2 <= 64,
        "VitBlock RoPE cos/sin shape mismatch"
    )]
    #[debug_ensures(ret.dtype() == old(x.dtype()) && ret.dims() == old(x.dims()))]
    pub fn forward(&self, x: Tensor<2>, cos: &Tensor<2>, sin: &Tensor<2>) -> Tensor<2> {
        let s = x.dims()[0];
        self.forward_batched(x, cos, sin, 1, s)
    }

    /// Evaluates `b` spatial tiles packed into 2D (`x: [b * s, dim]`, `cos_b/sin_b: [b * s, 24]`).
    ///
    /// Preserves a rank-2 `[b * s, dim]` layout across `norm1`, `to_qkv`,
    /// `crate::kernels::prepare_vae_qkv`, `to_out`, `norm2`, and SwiGLU so multi-tile video
    /// decoding hits fused Welford normalization and Metal 4 MPP GEMMs without per-tile launches.
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `x.dims()[0] != b * s`.
    pub fn forward_batched(
        &self,
        x: Tensor<2>,
        cos_b: &Tensor<2>,
        sin_b: &Tensor<2>,
        b: usize,
        s: usize,
    ) -> Tensor<2> {
        self.forward_batched_with_projection_dtype(x, cos_b, sin_b, b, s, DType::F32)
    }

    fn forward_batched_with_projection_dtype(
        &self,
        x: Tensor<2>,
        cos_b: &Tensor<2>,
        sin_b: &Tensor<2>,
        b: usize,
        s: usize,
        projection_dtype: DType,
    ) -> Tensor<2> {
        let [bs, dim] = x.dims();
        debug_assert_eq!(bs, b * s);
        let heads = dim / 64;
        let y = self.norm1.forward(x.clone());
        let qkv = if projection_dtype == DType::F32 {
            apply_linear(&self.attn.to_qkv, y)
        } else {
            video_projection(&self.attn.to_qkv, y, projection_dtype)
        };
        let dtype = qkv.dtype();
        let (q, k, v) = crate::kernels::prepare_vae_qkv(
            qkv,
            cos_b.clone(),
            sin_b.clone(),
            b,
            s,
            heads,
            1e-5,
        );
        let a = crate::kernels::prepared_attention(q, k, v, DType::F32, 16.0)
            .cast(dtype).reshape([bs, dim]);
        if projection_dtype != DType::F32 {
            let x = x + video_projection(&self.attn.to_out, a, projection_dtype)
                * self.scale1.val().cast(DType::F32).unsqueeze_dim(0);
            let y = video_projection(&self.ff.w1, self.norm2.forward(x.clone()), projection_dtype);
            let width = y.dims()[1] / 2;
            let gate = y.clone().slice([0..bs, 0..width]);
            let up = y.slice([0..bs, width..2 * width]);
            let y = video_projection(&self.ff.w2, silu(gate) * up, projection_dtype);
            return x + y * self.scale2.val().cast(DType::F32).unsqueeze_dim(0);
        }
        let x = custom_linear::apply_linear_layerscale_residual(
            &self.attn.to_out,
            a,
            x,
            self.scale1.val(),
        );

        let y = self.norm2.forward(x.clone());
        let y = custom_linear::apply_linear_swiglu(&self.ff.w1, y);
        custom_linear::apply_linear_layerscale_residual(
            &self.ff.w2,
            y,
            x,
            self.scale2.val(),
        )
    }
}

/// Vision Transformer synthesis decoder shared by [`VideoVae`] and [`ImageVae`].
#[derive(Module, Debug)]
pub struct VitDecoder {
    /// Token embedding projection (`in_dim -> dim`).
    pub x_embedder: Linear,
    /// Learnable register tokens of shape `[1, num_reg, dim]` concatenated after spatial tokens.
    pub register_tokens: Param<Tensor<3>>,
    /// Stack of [`VitBlock`] layers (`36` for video, `24` for image).
    pub transformer_blocks: Vec<VitBlock>,
    /// Final `LayerNorm` (`eps = 1e-5`) preceding `proj_out`.
    pub norm_out: LayerNorm,
    /// Patch projection (`dim -> out_dim`) unpatchified into RGB pixels.
    pub proj_out: Linear,
}

// --- 3D Video VAE ---

fn causal_conv3d(conv: &Conv3d, x: Tensor<5>, stride: [usize; 3], pad: [usize; 3]) -> Tensor<5> {
    let dtype = x.dtype();
    let x = x
        .pad([(pad[1], pad[1]), (pad[2], pad[2])], PadMode::Reflect)
        .pad([(pad[0] * 2, 0), (0, 0), (0, 0)], PadMode::Constant(0.0));
    conv3d(
        x,
        conv.weight.val().cast(dtype),
        conv.bias.as_ref().map(|b| b.val().cast(dtype)),
        ConvOptions::new(stride, [0; 3], [1; 3], 1),
    )
}

/// Causal 3D residual block with temporally isolated [`GroupNorm`] and reflect spatial padding.
#[derive(Module, Debug)]
pub struct ResBlock3d {
    /// First 32-group causal [`GroupNorm`] (`eps = 1e-6`).
    pub norm1: GroupNorm,
    /// First `3x3x3` causal `Conv3d` (`in_ch -> out_ch`).
    pub conv1: Conv3d,
    /// Second 32-group causal [`GroupNorm`] (`eps = 1e-6`).
    pub norm2: GroupNorm,
    /// Second `3x3x3` causal `Conv3d` (`out_ch -> out_ch`).
    pub conv2: Conv3d,
    /// Optional `1x1x1` channel-matching shortcut `Conv3d` when `in_ch != out_ch`.
    pub nin_shortcut: Option<Conv3d>,
}

impl ResBlock3d {
    /// Creates an uninitialized [`ResBlock3d`] mapping `in_ch` to `out_ch` channels.
    pub fn new(in_ch: usize, out_ch: usize, dev: &Device) -> Self {
        Self {
            norm1: GroupNorm::new(32, in_ch, 1e-6, dev),
            conv1: Conv3dConfig::new([in_ch, out_ch], [3, 3, 3]).init(dev),
            norm2: GroupNorm::new(32, out_ch, 1e-6, dev),
            conv2: Conv3dConfig::new([out_ch, out_ch], [3, 3, 3]).init(dev),
            nin_shortcut: (in_ch != out_ch)
                .then(|| Conv3dConfig::new([in_ch, out_ch], [1, 1, 1]).init(dev)),
        }
    }

    /// Evaluates the causal 3D residual block over `[B, C, T, H, W]` without future-frame leakage.
    ///
    /// $$y = \mathcal{S}(x) + \operatorname{Conv3d}_2\!\left(\operatorname{SiLU}\!\left(\operatorname{GN}_2\!\left(\operatorname{Conv3d}_1(\operatorname{SiLU}(\operatorname{GN}_1(x)))\right)\right)\right)$$
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `x.dims()[1] != self.norm1.gamma.dims()[0]`.
    #[debug_requires(
        x.dims()[1] == self.norm1.gamma.dims()[0],
        "ResBlock3d input channel mismatch"
    )]
    #[debug_ensures(
        ret.dtype() == old(x.dtype())
            && ret.dims()
                == [
                    old(x.dims()[0]),
                    self.norm2.gamma.dims()[0],
                    old(x.dims()[2]),
                    old(x.dims()[3]),
                    old(x.dims()[4]),
                ]
    )]
    pub fn forward(&self, mut x: Tensor<5>) -> Tensor<5> {
        let h = silu(self.norm1.forward_causal_3d(x.clone()));
        let h = causal_conv3d(&self.conv1, h, [1; 3], [1; 3]);
        let h = silu(self.norm2.forward_causal_3d(h));
        let h = causal_conv3d(&self.conv2, h, [1; 3], [1; 3]);
        if let Some(sc) = &self.nin_shortcut {
            x = causal_conv3d(sc, x, [1; 3], [0; 3]);
        }
        x + h
    }
}

/// Strided `3x3x3` causal 3D downsampling wrapper inside [`DownStage3d`].
#[derive(Module, Debug)]
pub struct Downsample3d {
    /// Strided `3x3x3` `Conv3d` downsampling spatial axes by `2` (and time by `2` at levels `1` and `2`).
    pub conv: Conv3d,
}

/// Single resolution level of [`Encoder3d`] pairing two [`ResBlock3d`]s with optional downsampling.
#[derive(Module, Debug)]
pub struct DownStage3d {
    /// Residual blocks executed at the current spatial/temporal resolution.
    pub block: Vec<ResBlock3d>,
    /// Optional strided downsampler (`Some` for levels `0..4`, `None` for levels `4..6`).
    pub downsample: Option<Downsample3d>,
}

/// 6-level causal 3D convolutional encoder (`[B, 3, T, H, W] -> [B, 48, ceil(T / 4), H / 16, W / 16]`).
#[derive(Module, Debug)]
pub struct Encoder3d {
    /// Input `3x3x3` causal `Conv3d` (`3 -> 128`).
    pub conv_in: Conv3d,
    /// Six resolution levels with channel multipliers `[1, 2, 2, 4, 4, 8]` (`128 -> 1024`).
    pub down: Vec<DownStage3d>,
    /// Final 32-group causal [`GroupNorm`] (`1024` channels, `eps = 1e-6`).
    pub norm_out: GroupNorm,
    /// Output `3x3x3` causal `Conv3d` (`1024 -> 48` moment channels).
    pub conv_out: Conv3d,
}

impl Encoder3d {
    /// Creates an uninitialized 6-level [`Encoder3d`] on `dev`.
    pub fn new(dev: &Device) -> Self {
        let mults = [1usize, 2, 2, 4, 4, 8];
        let mut ch = 128usize;
        let mut down = Vec::with_capacity(mults.len());
        for (level, m) in mults.into_iter().enumerate() {
            let out_ch = 128 * m;
            let b0 = ResBlock3d::new(ch, out_ch, dev);
            let b1 = ResBlock3d::new(out_ch, out_ch, dev);
            ch = out_ch;
            let downsample = (level < 4).then(|| Downsample3d {
                conv: Conv3dConfig::new([ch, ch], [3, 3, 3]).init(dev),
            });
            down.push(DownStage3d {
                block: vec![b0, b1],
                downsample,
            });
        }
        Self {
            conv_in: Conv3dConfig::new([3, 128], [3, 3, 3]).init(dev),
            down,
            norm_out: GroupNorm::new(32, ch, 1e-6, dev),
            conv_out: Conv3dConfig::new([ch, 48], [3, 3, 3]).init(dev),
        }
    }

    /// Encodes a single spatial video tile `[B, 3, T, H, W]` into `[B, 48, ceil(T / 4), H / 16, W / 16]`.
    ///
    /// $$h = \operatorname{Conv}_{\text{out}}\!\left(\operatorname{SiLU}\!\left(\operatorname{GN}_{\text{out}}\!\left((\operatorname{Stage}_5 \circ \cdots \circ \operatorname{Stage}_0)(\operatorname{Conv}_{\text{in}}(x))\right)\right)\right)$$
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `x.dims()[1] != 3`, if `T == 0`, or if `H` or `W` is zero or not
    /// divisible by `16`.
    #[debug_requires(
        x.dims()[1] == 3
            && x.dims()[2] > 0
            && x.dims()[3] > 0
            && x.dims()[3] % 16 == 0
            && x.dims()[4] > 0
            && x.dims()[4] % 16 == 0,
        "Encoder3d::forward_tile expects [B, 3, T, H, W] with H, W divisible by 16"
    )]
    #[debug_ensures(
        ret.dtype() == old(x.dtype())
            && ret.dims()
                == [
                    old(x.dims()[0]),
                    48,
                    old(x.dims()[2]).div_ceil(4),
                    old(x.dims()[3]) / 16,
                    old(x.dims()[4]) / 16,
                ]
    )]
    pub fn forward_tile(&self, x: Tensor<5>) -> Tensor<5> {
        let mut x = causal_conv3d(&self.conv_in, x, [1; 3], [1; 3]);
        for (level, stage) in self.down.iter().enumerate() {
            for blk in &stage.block {
                x = blk.forward(x);
            }
            if let Some(ds) = &stage.downsample {
                let st = if level == 1 || level == 2 { 2 } else { 1 };
                x = x.pad([(0, 1), (0, 1)], PadMode::Reflect);
                x = causal_conv3d(&ds.conv, x, [st, 2, 2], [1, 0, 0]);
            }
        }
        let x = silu(self.norm_out.forward_causal_3d(x));
        causal_conv3d(&self.conv_out, x, [1; 3], [1; 3])
    }
}

/// 3D causal video variational autoencoder (`4x` temporal, `16x` spatial, `24` latent channels).
///
/// Pairs causal [`Encoder3d`] (`17`-frame chunked encoding) with a 36-block [`VitDecoder`]
/// (`5 + 2` sliding-window decoding and batched `256 px` spatial tiling).
///
/// # Examples
///
/// ```no_run
/// use minimax_h3::visual_vae::VideoVae;
/// use minimax_h3::Tensor;
/// use std::path::Path;
///
/// let dev = minimax_h3::device();
/// let vae = VideoVae::load_decoder(Path::new("video_vae.safetensors"), &dev)?;
/// let z = Tensor::<5>::zeros([1, 24, 1, 16, 16], &dev);
/// let rgb = vae.decode(z)?;
/// assert_eq!(rgb.dims(), [1, 3, 1, 256, 256]);
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Module, Debug)]
pub struct VideoVae {
    /// Per-channel latent mean of shape `[24]`.
    pub latents_mean: Param<Tensor<1>>,
    /// Per-channel latent standard deviation of shape `[24]`.
    pub latents_std: Param<Tensor<1>>,
    /// Pointwise `1x1x1` pre-bottleneck `Conv3d` (`48 -> 48`).
    pub quant_conv: Conv3d,
    /// Pointwise `1x1x1` post-bottleneck `Conv3d` (`24 -> 24`) preceding [`VitDecoder`].
    pub post_quant_conv: Conv3d,
    /// Causal 3D convolutional [`Encoder3d`].
    pub encoder: Encoder3d,
    /// 36-block 3D axial-RoPE [`VitDecoder`].
    pub decoder: VitDecoder,
}

type CachedVitRope = ((usize, usize, usize, usize), (Tensor<2>, Tensor<2>));

impl VideoVae {
    fn new(dec_cfg: &VitDecoderConfig, dev: &Device) -> Self {
        Self {
            latents_mean: Initializer::Zeros.init([24], dev),
            latents_std: Initializer::Ones.init([24], dev),
            quant_conv: Conv3dConfig::new([48, 48], [1, 1, 1]).init(dev),
            post_quant_conv: Conv3dConfig::new([24, 24], [1, 1, 1]).init(dev),
            encoder: Encoder3d::new(dev),
            decoder: dec_cfg.init(dev),
        }
    }

    fn try_load_decoder_via_slab(
        store: &crate::model_store::MmapSafetensorsStore,
        dec_cfg: &VitDecoderConfig,
        dev: &Device,
    ) -> Result<Option<Self>> {
        use crate::model_store::RawTensorEntry;

        let n_shards = store.shard_count();
        if n_shards == 0 {
            return Ok(None);
        }
        let mut sbs: Vec<custom_linear::SlabBuilder> = (0..n_shards)
            .map(|si| {
                custom_linear::SlabBuilder::new(
                    store.shard_nocache_file(si),
                    store.shard_mmap_bytes(si),
                )
            })
            .collect();

        let req_raw = |key: &str| -> Option<RawTensorEntry> {
            let e = store.raw_entry(key)?.clone();
            if e.swap_first_axis_halves || !matches!(e.dtype, DType::F16 | DType::BF16 | DType::F32) {
                return None;
            }
            Some(e)
        };
        let push_e = |sbs: &mut [custom_linear::SlabBuilder], e: &RawTensorEntry| -> usize {
            sbs[e.shard_idx].push(e.range.start, e.range.len())
        };

        let Some(lm_e) = req_raw("latents_mean") else { return Ok(None) };
        let Some(ls_e) = req_raw("latents_std") else { return Ok(None) };
        let Some(pq_w_e) = req_raw("post_quant_conv.weight") else { return Ok(None) };
        let Some(pq_b_e) = req_raw("post_quant_conv.bias") else { return Ok(None) };
        if lm_e.shape.as_slice() != [24]
            || ls_e.shape.as_slice() != [24]
            || pq_w_e.shape.as_slice() != [24, 24, 1, 1, 1]
            || pq_b_e.shape.as_slice() != [24]
        {
            return Ok(None);
        }
        let lm_dst = push_e(&mut sbs, &lm_e);
        let ls_dst = push_e(&mut sbs, &ls_e);
        let pq_w_dst = push_e(&mut sbs, &pq_w_e);
        let pq_b_dst = push_e(&mut sbs, &pq_b_e);

        let reg_lin = |sbs: &mut [custom_linear::SlabBuilder],
                       prefix: &str,
                       d_in: usize,
                       d_out: usize,
                       has_bias: bool|
         -> Option<((RawTensorEntry, usize), Option<(RawTensorEntry, usize)>)> {
            let we = req_raw(&format!("{prefix}.weight"))?;
            if we.shape.as_slice() != [d_out, d_in] {
                return None;
            }
            let w_dst = push_e(sbs, &we);
            let b_pair = if has_bias {
                let be = req_raw(&format!("{prefix}.bias"))?;
                if be.shape.as_slice() != [d_out] {
                    return None;
                }
                let b_dst = push_e(sbs, &be);
                Some((be, b_dst))
            } else {
                None
            };
            Some(((we, w_dst), b_pair))
        };

        let Some(xe_rec) = reg_lin(
            &mut sbs,
            "decoder.x_embedder",
            dec_cfg.in_dim,
            dec_cfg.dim,
            dec_cfg.x_embedder_bias,
        ) else {
            return Ok(None);
        };
        let Some(reg_e) = req_raw("decoder.register_tokens") else { return Ok(None) };
        if reg_e.shape.iter().product::<usize>() != dec_cfg.num_reg * dec_cfg.dim {
            return Ok(None);
        }
        let reg_dst = push_e(&mut sbs, &reg_e);

        let mut blk_recs = Vec::with_capacity(dec_cfg.num_layers);
        for i in 0..dec_cfg.num_layers {
            let p = format!("decoder.transformer_blocks.{i}");
            let Some(n1_e) = req_raw(&format!("{p}.norm1.weight")) else { return Ok(None) };
            let Some(s1_e) = req_raw(&format!("{p}.scale1")) else { return Ok(None) };
            let Some(n2_e) = req_raw(&format!("{p}.norm2.weight")) else { return Ok(None) };
            let Some(s2_e) = req_raw(&format!("{p}.scale2")) else { return Ok(None) };
            if n1_e.shape.as_slice() != [dec_cfg.dim]
                || s1_e.shape.as_slice() != [dec_cfg.dim]
                || n2_e.shape.as_slice() != [dec_cfg.dim]
                || s2_e.shape.as_slice() != [dec_cfg.dim]
            {
                return Ok(None);
            }
            let n1_dst = push_e(&mut sbs, &n1_e);
            let Some(qkv_r) = reg_lin(&mut sbs, &format!("{p}.attn.to_qkv"), dec_cfg.dim, dec_cfg.dim * 3, dec_cfg.block_bias) else {
                return Ok(None);
            };
            let Some(out_r) = reg_lin(&mut sbs, &format!("{p}.attn.to_out"), dec_cfg.dim, dec_cfg.dim, dec_cfg.block_bias) else {
                return Ok(None);
            };
            let s1_dst = push_e(&mut sbs, &s1_e);
            let n2_dst = push_e(&mut sbs, &n2_e);
            let Some(w1_r) = reg_lin(&mut sbs, &format!("{p}.ff.w1"), dec_cfg.dim, dec_cfg.ffn_dim * 2, dec_cfg.block_bias) else {
                return Ok(None);
            };
            let Some(w2_r) = reg_lin(&mut sbs, &format!("{p}.ff.w2"), dec_cfg.ffn_dim, dec_cfg.dim, dec_cfg.block_bias) else {
                return Ok(None);
            };
            let s2_dst = push_e(&mut sbs, &s2_e);
            blk_recs.push((
                (n1_e, n1_dst),
                qkv_r,
                out_r,
                (s1_e, s1_dst),
                (n2_e, n2_dst),
                w1_r,
                w2_r,
                (s2_e, s2_dst),
            ));
        }

        let Some(no_w_e) = req_raw("decoder.norm_out.weight") else { return Ok(None) };
        let Some(no_b_e) = req_raw("decoder.norm_out.bias") else { return Ok(None) };
        if no_w_e.shape.as_slice() != [dec_cfg.dim] || no_b_e.shape.as_slice() != [dec_cfg.dim] {
            return Ok(None);
        }
        let no_w_dst = push_e(&mut sbs, &no_w_e);
        let no_b_dst = push_e(&mut sbs, &no_b_e);
        let Some(po_rec) = reg_lin(
            &mut sbs,
            "decoder.proj_out",
            dec_cfg.dim,
            dec_cfg.out_dim,
            dec_cfg.proj_out_bias,
        ) else {
            return Ok(None);
        };

        let slabs: Vec<Option<custom_linear::SharedWeightSlab>> = sbs
            .into_iter()
            .map(|sb| (!sb.is_empty()).then(|| sb.finish()))
            .collect();

        let seed_f32 = Tensor::<1>::zeros([1], dev);
        let seed_f16 = Tensor::<1>::zeros([1], dev).cast(DType::F16);
        let seed_bf16 = Tensor::<1>::zeros([1], dev).cast(DType::BF16);
        let seed_for = |dt: DType| -> &Tensor<1> {
            match dt {
                DType::F16 => &seed_f16,
                DType::BF16 => &seed_bf16,
                _ => &seed_f32,
            }
        };
        let get_1d = |e: &RawTensorEntry, dst: usize, len: usize| -> Tensor<1> {
            let t = slabs[e.shard_idx].as_ref().unwrap().tensor_1d(
                seed_for(e.dtype),
                e.range.start,
                dst,
                e.range.len(),
                len,
            );
            if e.dtype == DType::F32 {
                t
            } else {
                t.cast(DType::F32)
            }
        };
        let get_lin = |rec: &((RawTensorEntry, usize), Option<(RawTensorEntry, usize)>),
                       d_in: usize,
                       d_out: usize|
         -> Linear {
            let (we, w_dst) = &rec.0;
            let w_2d = slabs[we.shard_idx].as_ref().unwrap().tensor_2d(
                seed_for(we.dtype),
                we.range.start,
                *w_dst,
                we.range.len(),
                d_out,
                d_in,
            );
            let weight = Param::from_tensor(w_2d.transpose())
                .save_mapper(|t| t.transpose())
                .load_mapper(|t| t.transpose());
            let bias = rec
                .1
                .as_ref()
                .map(|(be, b_dst)| Param::from_tensor(get_1d(be, *b_dst, d_out)));
            Linear { weight, bias }
        };

        let mut post_quant_conv = Conv3dConfig::new([24, 24], [1, 1, 1]).init(dev);
        let pq_w_2d = slabs[pq_w_e.shard_idx].as_ref().unwrap().tensor_2d(
            seed_for(pq_w_e.dtype),
            pq_w_e.range.start,
            pq_w_dst,
            pq_w_e.range.len(),
            24,
            24,
        );
        let pq_w_f32 = if pq_w_e.dtype == DType::F32 {
            pq_w_2d
        } else {
            pq_w_2d.cast(DType::F32)
        };
        post_quant_conv.weight = Param::from_tensor(pq_w_f32.reshape([24, 24, 1, 1, 1]));
        post_quant_conv.bias = Some(Param::from_tensor(get_1d(&pq_b_e, pq_b_dst, 24)));

        let reg_2d = slabs[reg_e.shard_idx].as_ref().unwrap().tensor_2d(
            seed_for(reg_e.dtype),
            reg_e.range.start,
            reg_dst,
            reg_e.range.len(),
            dec_cfg.num_reg,
            dec_cfg.dim,
        );
        let reg_f32 = if reg_e.dtype == DType::F32 {
            reg_2d
        } else {
            reg_2d.cast(DType::F32)
        };

        let mut transformer_blocks = Vec::with_capacity(dec_cfg.num_layers);
        for ((n1, n1_d), qkv_r, out_r, (s1, s1_d), (n2, n2_d), w1_r, w2_r, (s2, s2_d)) in &blk_recs
        {
            transformer_blocks.push(VitBlock {
                norm1: RmsNorm {
                    gamma: Param::from_tensor(get_1d(n1, *n1_d, dec_cfg.dim)),
                    eps: 1e-5,
                },
                attn: VitAttention {
                    to_qkv: get_lin(qkv_r, dec_cfg.dim, dec_cfg.dim * 3),
                    to_out: get_lin(out_r, dec_cfg.dim, dec_cfg.dim),
                },
                scale1: Param::from_tensor(get_1d(s1, *s1_d, dec_cfg.dim)),
                norm2: RmsNorm {
                    gamma: Param::from_tensor(get_1d(n2, *n2_d, dec_cfg.dim)),
                    eps: 1e-5,
                },
                ff: VitMlp {
                    w1: get_lin(w1_r, dec_cfg.dim, dec_cfg.ffn_dim * 2),
                    w2: get_lin(w2_r, dec_cfg.ffn_dim, dec_cfg.dim),
                },
                scale2: Param::from_tensor(get_1d(s2, *s2_d, dec_cfg.dim)),
            });
        }

        let mut norm_out = LayerNormConfig::new(dec_cfg.dim).with_epsilon(1e-5).init(dev);
        norm_out.gamma = Param::from_tensor(get_1d(&no_w_e, no_w_dst, dec_cfg.dim));
        norm_out.beta = Some(Param::from_tensor(get_1d(&no_b_e, no_b_dst, dec_cfg.dim)));

        let vae = Self {
            latents_mean: Param::from_tensor(get_1d(&lm_e, lm_dst, 24)),
            latents_std: Param::from_tensor(get_1d(&ls_e, ls_dst, 24)),
            quant_conv: Conv3dConfig::new([48, 48], [1, 1, 1]).init(dev),
            post_quant_conv,
            encoder: Encoder3d::new(dev),
            decoder: VitDecoder {
                x_embedder: get_lin(&xe_rec, dec_cfg.in_dim, dec_cfg.dim),
                register_tokens: Param::from_tensor(
                    reg_f32.reshape([1, dec_cfg.num_reg, dec_cfg.dim]),
                ),
                transformer_blocks,
                norm_out,
                proj_out: get_lin(&po_rec, dec_cfg.dim, dec_cfg.out_dim),
            },
        };
        let _ = vae.latents_mean.val().slice(0..1).into_data();
        let _ = vae.decoder.norm_out.gamma.val().slice(0..1).into_data();
        Ok(Some(vae))
    }

    /// Loads the full [`VideoVae`] (both [`Encoder3d`] and [`VitDecoder`]) in `F32` from `path`.
    ///
    /// # Errors
    ///
    /// Returns an error if `path` cannot be opened, if `VitDecoderConfig` probing fails, or if
    /// checkpoint weights fail validation.
    pub fn load(path: &Path, dev: &Device) -> Result<Self> {
        let mut store = f32_pytorch_store(path)?;
        let dec_cfg = VitDecoderConfig::from_store(&mut store)?;
        let mut vae = Self::new(&dec_cfg, dev);
        // `decoder.mask_token` is present in checkpoint but unused at inference.
        vae.load_from(&mut store).map_err(|e| anyhow!("{e}"))?;
        Ok(vae)
    }

    /// Loads only the weights used by video encoding into F32 tensors.
    pub fn load_encoder(path: &Path, dev: &Device) -> Result<Self> {
        let mut store = f32_pytorch_store(path)?;
        let mut dec_cfg = VitDecoderConfig::from_store(&mut store)?;
        dec_cfg.num_layers = 0;
        let mut store = store
            .without_prefix("decoder.")
            .without_prefix("post_quant_conv.")
            .allow_partial(true);
        let mut vae = Self::new(&dec_cfg, dev);
        let applied = vae.load_from(&mut store).map_err(|e| anyhow!("{e}"))?;
        ensure!(
            applied.errors.is_empty()
                && applied.missing.iter().all(|(name, _)|
                    name.starts_with("decoder.") || name.starts_with("post_quant_conv.")),
            "VideoVae encoder load failed: missing {:?}, errors {:?}",
            applied.missing, applied.errors
        );
        Ok(vae)
    }

    /// Loads only the [`VitDecoder`] weights (`decoder.*`, `post_quant_conv.*`, `latents_mean`,
    /// `latents_std`) in their native checkpoint `F16`/`F32` dtypes, skipping `encoder.*`,
    /// `quant_conv.*`, and `decoder.mask_token` tensors on disk.
    ///
    /// # Errors
    ///
    /// Returns an error if `path` cannot be opened or if any required decoder-side tensor is
    /// missing from the checkpoint.
    pub fn load_decoder(path: &Path, dev: &Device) -> Result<Self> {
        let mut store = pytorch_store(path)?
            .without_prefix("encoder.")
            .without_prefix("quant_conv.")
            .without_prefix("decoder.mask_token")
            .allow_partial(true);
        let dec_cfg = VitDecoderConfig::from_store(&mut store)?;
        if let Some(vae) = Self::try_load_decoder_via_slab(&store, &dec_cfg, dev)? {
            return Ok(vae);
        }
        let mut vae = Self::new(&dec_cfg, dev);
        let applied = vae.load_from(&mut store).map_err(|e| anyhow!("{e}"))?;
        ensure!(
            applied.errors.is_empty()
                && applied
                    .missing
                    .iter()
                    .all(|(m, _)| m.starts_with("encoder.") || m.starts_with("quant_conv.")),
            "VideoVae decoder load missing required tensors: {:?}",
            applied.missing
        );
        Ok(vae)
    }

    fn encode_tile(&self, x: Tensor<5>) -> Tensor<5> {
        let h = self.encoder.forward_tile(x);
        causal_conv3d(&self.quant_conv, h, [1; 3], [0; 3])
    }

    fn decode_tile(&self, z: Tensor<5>, projection_dtype: DType) -> Result<Tensor<5>> {
        let [b, c, t, h, wi] = z.dims();
        ensure!(b == 1, "VideoVae expects batch size 1");
        let n = t * h * wi;
        let dev = z.device();
        let dtype = z.dtype();

        let pq_w = self.post_quant_conv.weight.val().cast(dtype).reshape([24, 24]);
        let pq_b = self
            .post_quant_conv
            .bias
            .as_ref()
            .unwrap()
            .val()
            .cast(dtype)
            .reshape([1, 24]);
        let z = z.reshape([c, n]).transpose().matmul(pq_w.transpose()) + pq_b;
        let x = apply_linear(&self.decoder.x_embedder, z);
        let dim = x.dims()[1];
        let reg_dims = self.decoder.register_tokens.shape().dims::<3>();
        let num_reg = reg_dims[1];
        let registers = self
            .decoder
            .register_tokens
            .val()
            .cast(dtype)
            .reshape([num_reg, dim]);
        let zero = Tensor::<2>::zeros([1, dim], &dev).cast(dtype);
        let mut x = Tensor::cat(vec![x, registers, zero], 0);
        let s = n + num_reg + 1;

        let mut angles = Vec::with_capacity(s * 24);
        for k in 0..t {
            for i in 0..h {
                for j in 0..wi {
                    for (coord, size) in [(k, t), (i, h), (j, wi)] {
                        let id = (2.0 * (coord as f32 + 0.5) / size as f32 - 1.0)
                            * std::f32::consts::TAU;
                        for f in 0..8 {
                            angles.push(id * 100f32.powf(-(f as f32) / 8.0));
                        }
                    }
                }
            }
        }
        angles.resize(s * 24, 0.0);
        let a = Tensor::<2>::from_data(TensorData::new(angles, [s, 24]), &dev);
        let (cos, sin) = (a.clone().cos(), a.sin());

        for blk in &self.decoder.transformer_blocks {
            x = blk.forward_batched_with_projection_dtype(x, &cos, &sin, 1, s, projection_dtype);
        }
        let x = x.slice([0..n, 0..dim]);
        let y = apply_layer_norm(&self.decoder.norm_out, x, 1e-5);
        let y = apply_linear(&self.decoder.proj_out, y);
        Ok(y.reshape([t, h, wi, 3, 4, 16, 16])
            .permute([3, 0, 4, 1, 5, 2, 6])
            .reshape([1, 3, t * 4, h * 16, wi * 16]))
    }

    fn decode_tiles_batched(
        &self,
        tiles_in: Vec<Tensor<5>>,
        rope_cache: &mut Option<CachedVitRope>,
        projection_dtype: DType,
    ) -> Result<Vec<Tensor<5>>> {
        let b = tiles_in.len();
        if b == 0 {
            return Ok(Vec::new());
        }
        if b == 1 {
            return Ok(vec![self.decode_tile(
                tiles_in.into_iter().next().unwrap(),
                projection_dtype,
            )?]);
        }
        let [b0, c, t, h, wi] = tiles_in[0].dims();
        ensure!(b0 == 1, "VideoVae expects batch size 1 per spatial tile");
        let n = t * h * wi;
        let dev = tiles_in[0].device();
        let dtype = tiles_in[0].dtype();

        let z_batch = Tensor::cat(tiles_in, 0);
        let pq_w = self.post_quant_conv.weight.val().cast(dtype).reshape([24, 24]);
        let pq_b = self
            .post_quant_conv
            .bias
            .as_ref()
            .unwrap()
            .val()
            .cast(dtype)
            .reshape([1, 24]);
        let z_flat = z_batch
            .reshape([b, c, n])
            .swap_dims(1, 2)
            .reshape([b * n, c])
            .matmul(pq_w.transpose())
            + pq_b;
        let dim = self.decoder.x_embedder.weight.dims()[1];
        let x_tok = apply_linear(&self.decoder.x_embedder, z_flat).reshape([b, n, dim]);

        let reg_dims = self.decoder.register_tokens.shape().dims::<3>();
        let num_reg = reg_dims[1];
        let registers = self
            .decoder
            .register_tokens
            .val()
            .cast(dtype)
            .reshape([num_reg, dim]);
        let zero = Tensor::<2>::zeros([1, dim], &dev).cast(dtype);
        let reg_zero = Tensor::cat(vec![registers, zero], 0)
            .reshape([1, num_reg + 1, dim])
            .repeat_dim(0, b);
        let s = n + num_reg + 1;
        let mut x = Tensor::cat(vec![x_tok, reg_zero], 1).reshape([b * s, dim]);

        let key = (b, t, h, wi);
        let (cos_b, sin_b) = if let Some((cached_key, pair)) = rope_cache.as_ref()
            && *cached_key == key
        {
            pair.clone()
        } else {
            let mut angles_1 = Vec::with_capacity(s * 24);
            for k in 0..t {
                for i in 0..h {
                    for j in 0..wi {
                        for (coord, size) in [(k, t), (i, h), (j, wi)] {
                            let id = (2.0 * (coord as f32 + 0.5) / size as f32 - 1.0)
                                * std::f32::consts::TAU;
                            for f in 0..8 {
                                angles_1.push(id * 100f32.powf(-(f as f32) / 8.0));
                            }
                        }
                    }
                }
            }
            angles_1.resize(s * 24, 0.0);
            let mut angles_b = Vec::with_capacity(b * s * 24);
            for _ in 0..b {
                angles_b.extend_from_slice(&angles_1);
            }
            let a = Tensor::<2>::from_data(TensorData::new(angles_b, [b * s, 24]), &dev);
            let pair = (a.clone().cos(), a.sin());
            *rope_cache = Some((key, pair.clone()));
            pair
        };

        for blk in &self.decoder.transformer_blocks {
            x = blk.forward_batched_with_projection_dtype(x, &cos_b, &sin_b, b, s, projection_dtype);
        }
        let x = x
            .reshape([b, s, dim])
            .slice([0..b, 0..n, 0..dim])
            .reshape([b * n, dim]);
        let y = apply_layer_norm(&self.decoder.norm_out, x, 1e-5);
        let y = apply_linear(&self.decoder.proj_out, y).reshape([b, n, 3072]);

        let mut out = Vec::with_capacity(b);
        for bi in 0..b {
            out.push(
                y.clone()
                    .slice([bi..bi + 1, 0..n, 0..3072])
                    .reshape([t, h, wi, 3, 4, 16, 16])
                    .permute([3, 0, 4, 1, 5, 2, 6])
                    .reshape([1, 3, t * 4, h * 16, wi * 16]),
            );
        }
        Ok(out)
    }

    fn assemble_spatial_tiles<I>(
        decoded: &mut I,
        ys: &[usize],
        yl: &[usize],
        yo: &[usize],
        xs: &[usize],
        xl: &[usize],
        xo: &[usize],
        out_factor: usize,
    ) -> Tensor<5>
    where
        I: Iterator<Item = Tensor<5>>,
    {
        let mut prev_row_bottom: Vec<Option<Tensor<5>>> = vec![None; xs.len()];
        let mut rows = Vec::with_capacity(ys.len());

        for (i, _) in ys.iter().enumerate() {
            let mut next_row_bottom: Vec<Option<Tensor<5>>> = Vec::with_capacity(xs.len());
            let mut prev_raw_right: Option<Tensor<5>> = None;
            let mut row = Vec::with_capacity(xs.len());
            for (j, _) in xs.iter().enumerate() {
                let _ = (yl[i], xl[j]);
                let raw_tile = decoded
                    .next()
                    .expect("batched decoded tile count matches grid");
                let rd = raw_tile.dims();
                if i + 1 < ys.len() {
                    let ext_y = (yo[i] / out_factor).min(rd[3]);
                    next_row_bottom.push(
                        (ext_y > 0).then(|| region(raw_tile.clone(), 3, rd[3] - ext_y, rd[3])),
                    );
                } else {
                    next_row_bottom.push(None);
                }
                let next_raw_right = if j + 1 < xs.len() {
                    let ext_x = (xo[j] / out_factor).min(rd[4]);
                    (ext_x > 0).then(|| region(raw_tile.clone(), 4, rd[4] - ext_x, rd[4]))
                } else {
                    None
                };

                let mut tile = raw_tile;
                if i > 0
                    && let Some(top_strip) = prev_row_bottom[j].take()
                {
                    tile = blend(top_strip, tile, yo[i - 1] / out_factor, 3);
                }
                if j > 0
                    && let Some(left_strip) = prev_raw_right.take()
                {
                    tile = blend(left_strip, tile, xo[j - 1] / out_factor, 4);
                }
                prev_raw_right = next_raw_right;

                if i + 1 < ys.len() {
                    let end = tile.dims()[3] - yo[i] / out_factor;
                    tile = region(tile, 3, 0, end);
                }
                if j + 1 < xs.len() {
                    let end = tile.dims()[4] - xo[j] / out_factor;
                    tile = region(tile, 4, 0, end);
                }
                row.push(tile);
            }
            prev_row_bottom = next_row_bottom;
            rows.push(if row.len() == 1 {
                row.pop().unwrap()
            } else {
                Tensor::cat(row, 4)
            });
        }
        if rows.len() == 1 {
            rows.pop().unwrap()
        } else {
            Tensor::cat(rows, 3)
        }
    }

    fn spatial(
        &self,
        x: Tensor<5>,
        encode: bool,
        rope_cache: &mut Option<CachedVitRope>,
        projection_dtype: DType,
    ) -> Result<Tensor<5>> {
        let d = x.dims();
        let factor = if encode { 1 } else { 16 };
        let (ys, yl, yo) = tiles(d[3] * factor);
        let (xs, xl, xo) = tiles(d[4] * factor);
        let out_factor = if encode { 16 } else { 1 };

        if !encode
            && ys.len() * xs.len() > 1
            && yl.iter().all(|&v| v == yl[0])
            && xl.iter().all(|&v| v == xl[0])
        {
            let total_tiles = ys.len() * xs.len();
            let mut inputs = Vec::with_capacity(total_tiles);
            for (i, &y) in ys.iter().enumerate() {
                for (j, &xx) in xs.iter().enumerate() {
                    inputs.push(x.clone().slice([
                        0..d[0],
                        0..d[1],
                        0..d[2],
                        y / factor..(y + yl[i]) / factor,
                        xx / factor..(xx + xl[j]) / factor,
                    ]));
                }
            }
            let mut decoded = Vec::with_capacity(total_tiles);
            let mut iter = inputs.into_iter();
            loop {
                let chunk: Vec<Tensor<5>> = iter.by_ref().take(6).collect();
                if chunk.is_empty() {
                    break;
                }
                decoded.extend(self.decode_tiles_batched(chunk, rope_cache, projection_dtype)?);
            }
            let mut dec_it = decoded.into_iter();
            return Ok(Self::assemble_spatial_tiles(
                &mut dec_it,
                &ys,
                &yl,
                &yo,
                &xs,
                &xl,
                &xo,
                out_factor,
            ));
        }

        let mut raw_tiles = Vec::with_capacity(ys.len() * xs.len());
        for (i, &y) in ys.iter().enumerate() {
            for (j, &xx) in xs.iter().enumerate() {
                let tile_in = x.clone().slice([
                    0..d[0],
                    0..d[1],
                    0..d[2],
                    y / factor..(y + yl[i]) / factor,
                    xx / factor..(xx + xl[j]) / factor,
                ]);
                raw_tiles.push(if encode {
                    self.encode_tile(tile_in)
                } else {
                    self.decode_tile(tile_in, projection_dtype)?
                });
            }
        }
        let mut raw_it = raw_tiles.into_iter();
        Ok(Self::assemble_spatial_tiles(
            &mut raw_it,
            &ys,
            &yl,
            &yo,
            &xs,
            &xl,
            &xo,
            out_factor,
        ))
    }

    /// Decodes `[1, 24, T_lat, H_lat, W_lat]` latents into `[1, 3, T, H_lat * 16, W_lat * 16]`
    /// RGB pixels in `[0.0, 1.0]`.
    ///
    /// Denormalizes latents in `F32`, decodes `T_lat == 1` in one temporal step (taking pixel frame
    /// `3`) or `T_lat > 1` in `5 + 2` (`7`-frame) overlapping temporal windows with `5`-frame
    /// linear blending (and `<= 6`-tile spatial batching when `H` or `W` exceeds `256 px`), then
    /// undoes ImageNet RGB normalization and clamps to `[0.0, 1.0]`.
    /// `MINIMAX_H3_VIDEO_VAE_PROJECTION_DTYPE` selects `fp32` (default), `fp16` or `bf16`
    /// for the four transformer projections in each video decoder block.
    ///
    /// $$\hat{x} = \operatorname{clamp}\!\left(\operatorname{ViTDec}_{\text{tile}}(z \odot \sigma_z + \mu_z) \odot \sigma_{\text{rgb}} + \mu_{\text{rgb}}, \, 0, \, 1\right)$$
    ///
    /// # Errors
    ///
    /// Returns an error if tile batching encounters a batch dimension other than `1`.
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `z.dims()[0] != 1`, `z.dims()[1] != 24`, or any spatial/temporal
    /// dimension is zero.
    #[debug_requires(
        z.dims()[0] == 1 && z.dims()[1] == 24 && z.dims()[2] > 0 && z.dims()[3] > 0 && z.dims()[4] > 0,
        "VideoVae::decode expects [1, 24, T_lat, H_lat, W_lat]"
    )]
    #[debug_ensures(ret.as_ref().is_ok_and(|y| {
        y.dtype() == DType::F32
            && y.dims()[0] == 1
            && y.dims()[1] == 3
            && y.dims()[2] > 0
            && y.dims()[3] == old(z.dims()[3]) * 16
            && y.dims()[4] == old(z.dims()[4]) * 16
    }))]
    pub fn decode(&self, z: Tensor<5>) -> Result<Tensor<5>> {
        let projection_dtype = match std::env::var("MINIMAX_H3_VIDEO_VAE_PROJECTION_DTYPE") {
            Err(std::env::VarError::NotPresent) => DType::F32,
            Ok(value) => match value.as_str() {
                "fp32" => DType::F32,
                "fp16" => DType::F16,
                "bf16" => DType::BF16,
                _ => {
                    anyhow::bail!("MINIMAX_H3_VIDEO_VAE_PROJECTION_DTYPE must be fp32, fp16, or bf16")
                }
            },
            Err(err) => return Err(err.into()),
        };
        let dev = z.device();
        let mean = self
            .latents_mean
            .val()
            .cast(DType::F32)
            .reshape([1, 24, 1, 1, 1]);
        let std = self
            .latents_std
            .val()
            .cast(DType::F32)
            .reshape([1, 24, 1, 1, 1]);
        let mut z = z.cast(DType::F32) * std + mean;
        let t = z.dims()[2];
        let mut rope_cache: Option<CachedVitRope> = None;
        let out = if t == 1 {
            let x = self.spatial(z, false, &mut rope_cache, projection_dtype)?;
            region(x, 2, 3, 4)
        } else {
            let mut pad = (5 - (t + 3) % 5) % 5;
            let mut chunks = (t + 3 + pad) / 5 - 1;
            if chunks < 1 {
                chunks = 1;
                pad += 5;
            }
            if pad > 0 {
                let tail = region(z.clone(), 2, t - 1, t).repeat_dim(2, pad);
                z = Tensor::cat(vec![z, tail], 2);
            }
            let len = t + pad;
            let mut all = Vec::new();
            let mut pending = None;
            for i in 0..chunks {
                let end = (i * 5 + 7).min(len);
                let x = self.spatial(
                    region(z.clone(), 2, i * 5, end),
                    false,
                    &mut rope_cache,
                    projection_dtype,
                )?;
                let frames = x.dims()[2];
                let mut first = region(x.clone(), 2, 3, frames.min(20));
                if let Some(prev) = pending.take() {
                    first = blend(prev, first, 5, 2);
                }
                all.push(first);
                if frames > 23 {
                    pending = Some(region(x, 2, 23, frames));
                }
            }
            if let Some(tail) = pending {
                all.push(tail);
            }
            let x = Tensor::cat(all, 2);
            let drop: usize = (0..pad).map(|k| if (t + k) % 5 == 0 { 1 } else { 4 }).sum();
            let n = x.dims()[2] - drop;
            region(x, 2, 0, n)
        };
        let pm = Tensor::<5>::from_data(
            TensorData::new(vec![0.485f32, 0.456, 0.406], [1, 3, 1, 1, 1]),
            &dev,
        );
        let ps = Tensor::<5>::from_data(
            TensorData::new(vec![0.229f32, 0.224, 0.225], [1, 3, 1, 1, 1]),
            &dev,
        );
        Ok((out * ps + pm).clamp(0.0, 1.0))
    }

    /// Encodes `[1, 3, T, H, W]` RGB frames in `[0.0, 1.0]` into standardized `[1, 24, T_lat, H / 16, W / 16]` latents.
    ///
    /// Applies ImageNet RGB normalization in `F32`, encodes `T == 1` directly or `T > 1` in
    /// `17`-frame causal chunks (repeating the final frame for padding and dropping `3` trailing
    /// latent frames), slices the leading `24` mean channels from `quant_conv`, and standardizes
    /// by `(z - latents_mean) / latents_std`.
    ///
    /// $$z = \frac{\operatorname{Conv}_{\text{quant}}\!\left(\operatorname{Enc3d}_{\text{tile}}\!\left(\frac{x - \mu_{\text{rgb}}}{\sigma_{\text{rgb}}}\right)\right)_{0:24} - \mu_z}{\sigma_z}$$
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `pixels` does not have shape `[1, 3, T, H, W]` with `T > 0` and
    /// nonzero `H, W` divisible by `16`.
    #[debug_requires(
        pixels.dims()[0] == 1
            && pixels.dims()[1] == 3
            && pixels.dims()[2] > 0
            && pixels.dims()[3] > 0
            && pixels.dims()[3] % 16 == 0
            && pixels.dims()[4] > 0
            && pixels.dims()[4] % 16 == 0,
        "VideoVae::encode expects [1, 3, T, H, W] with H, W divisible by 16"
    )]
    #[debug_ensures(ret.as_ref().is_ok_and(|z| {
        z.dtype() == DType::F32
            && z.dims()[0] == 1
            && z.dims()[1] == 24
            && z.dims()[2] > 0
            && z.dims()[3] == old(pixels.dims()[3]) / 16
            && z.dims()[4] == old(pixels.dims()[4]) / 16
    }))]
    pub fn encode(&self, pixels: Tensor<5>) -> Result<Tensor<5>> {
        let dev = pixels.device();
        let pm = Tensor::<5>::from_data(
            TensorData::new(vec![0.485f32, 0.456, 0.406], [1, 3, 1, 1, 1]),
            &dev,
        );
        let ps = Tensor::<5>::from_data(
            TensorData::new(vec![0.229f32, 0.224, 0.225], [1, 3, 1, 1, 1]),
            &dev,
        );
        let mut x = (pixels.cast(DType::F32) - pm) / ps;
        let t = x.dims()[2];
        let mut rope_cache: Option<CachedVitRope> = None;
        let z = if t == 1 {
            self.spatial(x, true, &mut rope_cache, DType::F32)?
        } else {
            let pad = (17 - t % 17) % 17;
            if pad > 0 {
                let tail = region(x.clone(), 2, t - 1, t).repeat_dim(2, pad);
                x = Tensor::cat(vec![x, tail], 2);
            }
            let mut chunks = Vec::new();
            for i in 0..(t + pad) / 17 {
                chunks.push(self.spatial(
                    region(x.clone(), 2, i * 17, (i + 1) * 17),
                    true,
                    &mut rope_cache,
                    DType::F32,
                )?);
            }
            let z = Tensor::cat(chunks, 2);
            let len = z.dims()[2] - 3;
            region(z, 2, 0, len)
        };
        let z = region(z, 1, 0, 24);
        let mean = self
            .latents_mean
            .val()
            .cast(DType::F32)
            .reshape([1, 24, 1, 1, 1]);
        let std = self
            .latents_std
            .val()
            .cast(DType::F32)
            .reshape([1, 24, 1, 1, 1]);
        Ok((z - mean) / std)
    }
}

// --- 2D H3-Image VAE ---

fn reflect_conv2d(conv: &Conv2d, x: Tensor<4>, stride: [usize; 2], pad: [usize; 2]) -> Tensor<4> {
    let dtype = x.dtype();
    let x = if pad[0] > 0 || pad[1] > 0 {
        x.pad([(pad[0], pad[0]), (pad[1], pad[1])], PadMode::Reflect)
    } else {
        x
    };
    conv2d(
        x,
        conv.weight.val().cast(dtype),
        conv.bias.as_ref().map(|b| b.val().cast(dtype)),
        ConvOptions::new(stride, [0, 0], [1, 1], 1),
    )
}

/// Spatial 2D residual block with reflect-padded convolutions and 2D [`GroupNorm`].
#[derive(Module, Debug)]
pub struct ResBlock2d {
    /// First spatial [`GroupNorm`] (`eps = 1e-6`).
    pub norm1: GroupNorm,
    /// First reflect-padded `3x3` `Conv2d`.
    pub conv1: Conv2d,
    /// Second spatial [`GroupNorm`] (`eps = 1e-6`).
    pub norm2: GroupNorm,
    /// Second reflect-padded `3x3` `Conv2d`.
    pub conv2: Conv2d,
    /// Optional `1x1` channel-matching shortcut `Conv2d`.
    pub nin_shortcut: Option<Conv2d>,
}

impl ResBlock2d {
    /// Evaluates the 2D residual block over `[B, C, H, W]` using reflect boundary padding.
    ///
    /// $$y = \mathcal{S}(x) + \operatorname{Conv2d}_2\!\left(\operatorname{SiLU}\!\left(\operatorname{GN}_2\!\left(\operatorname{Conv2d}_1(\operatorname{SiLU}(\operatorname{GN}_1(x)))\right)\right)\right)$$
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `x.dims()[1] != self.norm1.gamma.dims()[0]`.
    #[debug_requires(
        x.dims()[1] == self.norm1.gamma.dims()[0],
        "ResBlock2d input channel mismatch"
    )]
    #[debug_ensures(
        ret.dtype() == old(x.dtype())
            && ret.dims()
                == [
                    old(x.dims()[0]),
                    self.norm2.gamma.dims()[0],
                    old(x.dims()[2]),
                    old(x.dims()[3]),
                ]
    )]
    pub fn forward(&self, mut x: Tensor<4>) -> Tensor<4> {
        let h = silu(self.norm1.forward_2d(x.clone()));
        let h = reflect_conv2d(&self.conv1, h, [1, 1], [1, 1]);
        let h = silu(self.norm2.forward_2d(h));
        let h = reflect_conv2d(&self.conv2, h, [1, 1], [1, 1]);
        if let Some(sc) = &self.nin_shortcut {
            x = reflect_conv2d(sc, x, [1, 1], [0, 0]);
        }
        x + h
    }
}

/// Strided `2x2` spatial downsampling wrapper inside [`DownStage2d`].
#[derive(Module, Debug)]
pub struct Downsample2d {
    /// Asymmetric-reflect-padded stride-`2` `Conv2d`.
    pub conv: Conv2d,
}

/// Single resolution stage of [`Encoder2d`] combining [`ResBlock2d`]s and optional `2x` downsampling.
#[derive(Module, Debug)]
pub struct DownStage2d {
    /// Residual blocks at the current spatial resolution.
    pub block: Vec<ResBlock2d>,
    /// Optional `2x` spatial downsampler.
    pub downsample: Option<Downsample2d>,
}

/// Spatial 2D convolutional encoder (`[B, 3, H, W] -> [B, 48, H / 16, W / 16]`) for [`ImageVae`].
#[derive(Module, Debug)]
pub struct Encoder2d {
    /// Reflect-padded stem `Conv2d` (`3 -> base_channels`).
    pub conv_in: Conv2d,
    /// Resolution stages probed dynamically from checkpoint shapes (`16x` total downsampling).
    pub down: Vec<DownStage2d>,
    /// Final 2D [`GroupNorm`] (`eps = 1e-6`).
    pub norm_out: GroupNorm,
    /// Reflect-padded output `Conv2d` producing `48` Gaussian moment channels (`mean` + `logvar`).
    pub conv_out: Conv2d,
}

impl Encoder2d {
    fn from_store<S: StoreProbe>(store: &mut S, dev: &Device) -> Result<Self> {
        let mk_conv = |s: &mut S, prefix: &str| -> Result<Conv2d> {
            let sh = s.shape(&format!("{prefix}.weight"))?;
            let [oc, ic, kh, kw] = match *sh.as_slice() {
                [oc, ic, _, kh, kw] => [oc, ic, kh, kw],
                [oc, ic, kh, kw] => [oc, ic, kh, kw],
                _ => anyhow::bail!("{prefix}.weight: unexpected conv shape {sh:?}"),
            };
            let has_bias = s.has(&format!("{prefix}.bias"))?;
            Ok(Conv2dConfig::new([ic, oc], [kh, kw])
                .with_bias(has_bias)
                .init(dev))
        };

        let conv_in = mk_conv(store, "encoder.conv_in")?;
        let mut levels = 0usize;
        while store.has(&format!("encoder.down.{levels}.block.0.conv1.weight"))? {
            levels += 1;
        }
        ensure!(levels > 0, "missing encoder.down.* stages in ImageVae");

        let mut down = Vec::with_capacity(levels);
        for level in 0..levels {
            let lp = format!("encoder.down.{level}");
            let mut b_idx = 0usize;
            let mut blocks = Vec::new();
            while store.has(&format!("{lp}.block.{b_idx}.conv1.weight"))? {
                let p = format!("{lp}.block.{b_idx}");
                let n1 = store.shape(&format!("{p}.norm1.weight"))?[0];
                let n2 = store.shape(&format!("{p}.norm2.weight"))?[0];
                let conv1 = mk_conv(store, &format!("{p}.conv1"))?;
                let conv2 = mk_conv(store, &format!("{p}.conv2"))?;
                let nin_shortcut = if store.has(&format!("{p}.nin_shortcut.weight"))? {
                    Some(mk_conv(store, &format!("{p}.nin_shortcut"))?)
                } else {
                    None
                };
                blocks.push(ResBlock2d {
                    norm1: GroupNorm::new(32.min(n1), n1, 1e-6, dev),
                    conv1,
                    norm2: GroupNorm::new(32.min(n2), n2, 1e-6, dev),
                    conv2,
                    nin_shortcut,
                });
                b_idx += 1;
            }
            let downsample = if store.has(&format!("{lp}.downsample.conv.weight"))? {
                Some(Downsample2d {
                    conv: mk_conv(store, &format!("{lp}.downsample.conv"))?,
                })
            } else {
                None
            };
            down.push(DownStage2d {
                block: blocks,
                downsample,
            });
        }

        let out_ch = store.shape("encoder.norm_out.weight")?[0];
        let conv_out = mk_conv(store, "encoder.conv_out")?;
        Ok(Self {
            conv_in,
            down,
            norm_out: GroupNorm::new(32.min(out_ch), out_ch, 1e-6, dev),
            conv_out,
        })
    }

    /// Encodes a single 2D spatial tile `[B, 3, H, W]` into `[B, 48, H / 16, W / 16]`.
    ///
    /// $$h = \operatorname{Conv}_{\text{out}}\!\left(\operatorname{SiLU}\!\left(\operatorname{GN}_{\text{out}}\!\left((\operatorname{Stage}_L \circ \cdots \circ \operatorname{Stage}_0)(\operatorname{Conv}_{\text{in}}(x))\right)\right)\right)$$
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `x.dims()[1] != 3` or if `H` or `W` is zero or not divisible by `16`.
    #[debug_requires(
        x.dims()[1] == 3
            && x.dims()[2] > 0
            && x.dims()[2] % 16 == 0
            && x.dims()[3] > 0
            && x.dims()[3] % 16 == 0,
        "Encoder2d::forward_tile expects [B, 3, H, W] with H, W divisible by 16"
    )]
    #[debug_ensures(
        ret.dtype() == old(x.dtype())
            && ret.dims()
                == [
                    old(x.dims()[0]),
                    48,
                    old(x.dims()[2]) / 16,
                    old(x.dims()[3]) / 16,
                ]
    )]
    pub fn forward_tile(&self, x: Tensor<4>) -> Tensor<4> {
        let mut x = reflect_conv2d(&self.conv_in, x, [1, 1], [1, 1]);
        for stage in &self.down {
            for blk in &stage.block {
                x = blk.forward(x);
            }
            if let Some(ds) = &stage.downsample {
                x = x.pad([(0, 1), (0, 1)], PadMode::Reflect);
                x = reflect_conv2d(&ds.conv, x, [2, 2], [0, 0]);
            }
        }
        let x = silu(self.norm_out.forward_2d(x));
        reflect_conv2d(&self.conv_out, x, [1, 1], [1, 1])
    }
}

/// 2D H3-Image variational autoencoder (`16x` spatial compression, `24` latent channels).
///
/// Combines [`Encoder2d`] with a 24-block 2D axial-RoPE [`VitDecoder`] (`out_dim = 768`),
/// falling back to [`DEFAULT_LATENTS_MEAN`] and [`DEFAULT_LATENTS_STD`] when latent statistics are
/// omitted from the checkpoint.
#[derive(Module, Debug)]
pub struct ImageVae {
    /// Optional checkpoint-loaded latent mean `[24]` (falls back to [`DEFAULT_LATENTS_MEAN`]).
    pub latents_mean: Option<Param<Tensor<1>>>,
    /// Optional checkpoint-loaded latent std `[24]` (falls back to [`DEFAULT_LATENTS_STD`]).
    pub latents_std: Option<Param<Tensor<1>>>,
    /// Pointwise `1x1` pre-bottleneck `Conv2d` (`48 -> 48`).
    pub quant_conv: Conv2d,
    /// Pointwise `1x1` post-bottleneck `Conv2d` (`24 -> 24`) preceding [`VitDecoder`].
    pub post_quant_conv: Conv2d,
    /// Reflect-padded 2D convolutional [`Encoder2d`].
    pub encoder: Encoder2d,
    /// 24-block 2D axial-RoPE [`VitDecoder`].
    pub decoder: VitDecoder,
}

impl ImageVae {
    /// Loads [`ImageVae`] from a SafeTensors file or directory at `path` (adapting 5D single-frame
    /// causal conv weights when present via [`crate::model_store::ImageVaeAdapter`]).
    ///
    /// # Errors
    ///
    /// Returns an error if `path` cannot be opened or if checkpoint tensor shapes fail validation.
    pub fn load(path: &Path, dev: &Device) -> Result<Self> {
        let mut store = image_vae_store(path)?;
        let dec_cfg = VitDecoderConfig::from_store(&mut store)?;
        let encoder = Encoder2d::from_store(&mut store, dev)?;

        let qc_bias = store.has("quant_conv.bias")?;
        let pqc_bias = store.has("post_quant_conv.bias")?;
        let latents_mean = store
            .has("latents_mean")?
            .then(|| Initializer::Zeros.init([24], dev));
        let latents_std = store
            .has("latents_std")?
            .then(|| Initializer::Ones.init([24], dev));

        let mut vae = Self {
            latents_mean,
            latents_std,
            quant_conv: Conv2dConfig::new([48, 48], [1, 1])
                .with_bias(qc_bias)
                .init(dev),
            post_quant_conv: Conv2dConfig::new([24, 24], [1, 1])
                .with_bias(pqc_bias)
                .init(dev),
            encoder,
            decoder: dec_cfg.init(dev),
        };
        vae.load_from(&mut store).map_err(|e| anyhow!("{e}"))?;
        Ok(vae)
    }

    fn latent_stats(&self, dev: &Device) -> (Tensor<5>, Tensor<5>) {
        let mean = match &self.latents_mean {
            Some(p) => p.val().cast(DType::F32),
            None => Tensor::<1>::from_data(TensorData::new(DEFAULT_LATENTS_MEAN.to_vec(), [24]), dev),
        };
        let std = match &self.latents_std {
            Some(p) => p.val().cast(DType::F32),
            None => Tensor::<1>::from_data(TensorData::new(DEFAULT_LATENTS_STD.to_vec(), [24]), dev),
        };
        (
            mean.reshape([1, 24, 1, 1, 1]),
            std.reshape([1, 24, 1, 1, 1]),
        )
    }

    fn encode_tile(&self, x: Tensor<5>) -> Result<Tensor<5>> {
        let [b, c, t, h, wi] = x.dims();
        ensure!(b == 1 && t == 1, "ImageVae expects [1, 3, 1, H, W] input");
        let h2d = self.encoder.forward_tile(x.reshape([1, c, h, wi]));
        let z = reflect_conv2d(&self.quant_conv, h2d, [1, 1], [0, 0]);
        let [_, zc, zh, zw] = z.dims();
        Ok(z.reshape([1, zc, 1, zh, zw]))
    }

    fn decode_tile(&self, z: Tensor<5>) -> Result<Tensor<5>> {
        let [b, c, t, h, wi] = z.dims();
        ensure!(
            b == 1 && c == 24 && t == 1,
            "ImageVae decode expects [1, 24, 1, H, W], got {:?}",
            z.dims()
        );
        let n = h * wi;
        let dev = z.device();
        let dtype = z.dtype();

        let pq_w = self.post_quant_conv.weight.val().cast(dtype).reshape([24, 24]);
        let mut z = z.reshape([c, n]).transpose().matmul(pq_w.transpose());
        if let Some(b_param) = &self.post_quant_conv.bias {
            z = z + b_param.val().cast(dtype).reshape([1, 24]);
        }

        let x = apply_linear(&self.decoder.x_embedder, z);
        let dim = x.dims()[1];
        ensure!(dim.is_multiple_of(64), "ImageVae decoder dim {dim} must be divisible by 64");
        let reg_dims = self.decoder.register_tokens.shape().dims::<3>();
        let num_reg = reg_dims[1];
        let registers = self
            .decoder
            .register_tokens
            .val()
            .cast(dtype)
            .reshape([num_reg, dim]);
        let zero = Tensor::<2>::zeros([1, dim], &dev).cast(dtype);
        let mut x = Tensor::cat(vec![x, registers, zero], 0);
        let s = n + num_reg + 1;

        let mut angles = Vec::with_capacity(s * 16);
        for i in 0..h {
            for j in 0..wi {
                for (coord, size) in [(i, h), (j, wi)] {
                    let id = (2.0 * (coord as f32 + 0.5) / size as f32 - 1.0)
                        * std::f32::consts::TAU;
                    for f in 0..8 {
                        angles.push(id * 100f32.powf(-(f as f32) / 8.0));
                    }
                }
            }
        }
        angles.resize(s * 16, 0.0);
        let a = Tensor::<2>::from_data(TensorData::new(angles, [s, 16]), &dev);
        let (cos, sin) = (a.clone().cos(), a.sin());

        for blk in &self.decoder.transformer_blocks {
            x = blk.forward(x, &cos, &sin);
        }
        let x = x.slice([0..n, 0..dim]);
        let y = apply_layer_norm(&self.decoder.norm_out, x, 1e-5);
        let y = apply_linear(&self.decoder.proj_out, y);
        ensure!(
            y.dims()[1] == 768,
            "ImageVae proj_out expected 768, got {}",
            y.dims()[1]
        );
        Ok(y.reshape([h, wi, 3, 1, 16, 16])
            .permute([2, 3, 0, 4, 1, 5])
            .reshape([1, 3, 1, h * 16, wi * 16]))
    }

    fn tiled_encode(&self, x: Tensor<5>) -> Result<Tensor<5>> {
        let d = x.dims();
        let (ys, yl, yo) = tiles(d[3]);
        let (xs, xl, xo) = tiles(d[4]);
        let mut raw = Vec::with_capacity(ys.len());
        for (i, &y) in ys.iter().enumerate() {
            let mut row = Vec::with_capacity(xs.len());
            for (j, &xx) in xs.iter().enumerate() {
                let tile = x
                    .clone()
                    .slice([0..d[0], 0..d[1], 0..d[2], y..y + yl[i], xx..xx + xl[j]]);
                row.push(self.encode_tile(tile)?);
            }
            raw.push(row);
        }
        let mut rows = Vec::with_capacity(ys.len());
        for i in 0..ys.len() {
            let mut row = Vec::with_capacity(xs.len());
            for j in 0..xs.len() {
                let mut tile = raw[i][j].clone();
                if i > 0 {
                    tile = blend(raw[i - 1][j].clone(), tile, yo[i - 1] / 16, 3);
                }
                if j > 0 {
                    tile = blend(raw[i][j - 1].clone(), tile, xo[j - 1] / 16, 4);
                }
                if i + 1 < ys.len() {
                    let end = tile.dims()[3] - yo[i] / 16;
                    tile = region(tile, 3, 0, end);
                }
                if j + 1 < xs.len() {
                    let end = tile.dims()[4] - xo[j] / 16;
                    tile = region(tile, 4, 0, end);
                }
                row.push(tile);
            }
            rows.push(Tensor::cat(row, 4));
        }
        Ok(Tensor::cat(rows, 3))
    }

    fn tiled_decode(&self, z: Tensor<5>) -> Result<Tensor<5>> {
        let d = z.dims();
        let (ys, yl, yo) = tiles(d[3] * 16);
        let (xs, xl, xo) = tiles(d[4] * 16);
        let mut strip: Option<Tensor<5>> = None;
        let mut out_rows = Vec::with_capacity(ys.len());

        for (i, &y) in ys.iter().enumerate() {
            let mut left_tail: Option<Tensor<5>> = None;
            let mut strip_parts = Vec::with_capacity(xs.len());
            let mut row_parts = Vec::with_capacity(xs.len());
            for (j, &xx) in xs.iter().enumerate() {
                let latent_tile = z.clone().slice([
                    0..d[0],
                    0..d[1],
                    0..d[2],
                    y / 16..(y + yl[i]) / 16,
                    xx / 16..(xx + xl[j]) / 16,
                ]);
                let mut tile = self.decode_tile(latent_tile)?;
                if i > 0 {
                    let prev_strip = strip
                        .as_ref()
                        .unwrap()
                        .clone()
                        .slice([0..1, 0..3, 0..1, 0..yo[i - 1], xx..xx + xl[j]]);
                    tile = blend(prev_strip, tile, yo[i - 1], 3);
                }
                if j > 0 {
                    let prev_left = left_tail.take().unwrap();
                    tile = blend(prev_left, tile, xo[j - 1], 4);
                }
                if j + 1 < xs.len() {
                    let tw = tile.dims()[4];
                    left_tail = Some(region(tile.clone(), 4, tw - xo[j], tw));
                    tile = region(tile, 4, 0, tw - xo[j]);
                }
                if i + 1 < ys.len() {
                    let th = tile.dims()[3];
                    strip_parts.push(region(tile.clone(), 3, th - yo[i], th));
                    tile = region(tile, 3, 0, th - yo[i]);
                }
                row_parts.push(tile);
            }
            strip = (i + 1 < ys.len()).then(|| Tensor::cat(strip_parts, 4));
            out_rows.push(Tensor::cat(row_parts, 4));
        }
        Ok(Tensor::cat(out_rows, 3))
    }

    /// Decodes `[1, 24, 1, H_lat, W_lat]` H3-Image latents into `[1, 3, 1, H_lat * 16, W_lat * 16]`
    /// RGB pixels in `[0.0, 1.0]`.
    ///
    /// Denormalizes latents in `F32`, runs `256 px` spatially tiled 2D [`VitDecoder`] synthesis
    /// with `>= 64 px` linear overlap blending, and applies inverse ImageNet normalization.
    ///
    /// $$\hat{x} = \operatorname{clamp}\!\left(\operatorname{ViTDec2d}_{\text{tile}}(z \odot \sigma_z + \mu_z) \odot \sigma_{\text{rgb}} + \mu_{\text{rgb}}, \, 0, \, 1\right)$$
    ///
    /// # Errors
    ///
    /// Returns an error if decoder width invariants (`dim % 64 == 0`, `proj_out == 768`) are violated.
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `z` does not have shape `[1, 24, 1, H_lat, W_lat]` with positive
    /// `H_lat` and `W_lat`.
    #[debug_requires(
        z.dims()[0] == 1 && z.dims()[1] == 24 && z.dims()[2] == 1 && z.dims()[3] > 0 && z.dims()[4] > 0,
        "ImageVae::decode expects [1, 24, 1, H_lat, W_lat]"
    )]
    #[debug_ensures(ret.as_ref().is_ok_and(|y| {
        y.dtype() == DType::F32
            && y.dims() == [1, 3, 1, old(z.dims()[3]) * 16, old(z.dims()[4]) * 16]
    }))]
    pub fn decode(&self, z: Tensor<5>) -> Result<Tensor<5>> {
        let dev = z.device();
        let (mean, std) = self.latent_stats(&dev);
        let z = z.cast(DType::F32) * std + mean;
        let out = self.tiled_decode(z)?;
        let pm = Tensor::<5>::from_data(
            TensorData::new(vec![0.485f32, 0.456, 0.406], [1, 3, 1, 1, 1]),
            &dev,
        );
        let ps = Tensor::<5>::from_data(
            TensorData::new(vec![0.229f32, 0.224, 0.225], [1, 3, 1, 1, 1]),
            &dev,
        );
        Ok((out * ps + pm).clamp(0.0, 1.0))
    }

    /// Encodes `[1, 3, 1, H, W]` RGB pixels in `[0.0, 1.0]` into standardized `[1, 24, 1, H / 16, W / 16]`
    /// diagonal-Gaussian latents.
    ///
    /// When `sample == true`, draws noise `eps` from `posterior_noise` (if provided) or a
    /// deterministic `StdRng` seeded with [`IMAGE_ENCODE_SEED`] and evaluates
    /// `mean + exp(0.5 * clamp(logvar, -30, 20)) * eps` before standardizing by latent statistics;
    /// when `sample == false`, uses the posterior `mean` directly.
    ///
    /// $$z = \frac{\left(\mu_q + \exp\!\left(\tfrac{1}{2}\operatorname{clamp}(\log\sigma_q^2, -30, 20)\right) \odot \varepsilon\right) - \mu_z}{\sigma_z}$$
    ///
    /// # Errors
    ///
    /// Returns an error if `moments.dims()[1] != 48` or if `posterior_noise` does not match
    /// `[1, 24, 1, H / 16, W / 16]`.
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `pixels` does not have shape `[1, 3, 1, H, W]` with positive
    /// `H, W` divisible by `16`.
    #[debug_requires(
        pixels.dims()[0] == 1
            && pixels.dims()[1] == 3
            && pixels.dims()[2] == 1
            && pixels.dims()[3] > 0
            && pixels.dims()[3] % 16 == 0
            && pixels.dims()[4] > 0
            && pixels.dims()[4] % 16 == 0,
        "ImageVae::encode_with_noise expects [1, 3, 1, H, W] with H, W divisible by 16"
    )]
    #[debug_ensures(ret.as_ref().is_ok_and(|z| {
        z.dtype() == DType::F32
            && z.dims() == [1, 24, 1, old(pixels.dims()[3]) / 16, old(pixels.dims()[4]) / 16]
    }))]
    pub fn encode_with_noise(
        &self,
        pixels: Tensor<5>,
        sample: bool,
        posterior_noise: Option<Tensor<5>>,
    ) -> Result<Tensor<5>> {
        let dev = pixels.device();
        let pm = Tensor::<5>::from_data(
            TensorData::new(vec![0.485f32, 0.456, 0.406], [1, 3, 1, 1, 1]),
            &dev,
        );
        let ps = Tensor::<5>::from_data(
            TensorData::new(vec![0.229f32, 0.224, 0.225], [1, 3, 1, 1, 1]),
            &dev,
        );
        let x = (pixels.cast(DType::F32) - pm) / ps;
        let moments = self.tiled_encode(x)?.cast(DType::F32);
        ensure!(
            moments.dims()[1] == 48,
            "ImageVae encoder expected 48 moment channels, got {:?}",
            moments.dims()
        );
        let mean = region(moments.clone(), 1, 0, 24);
        let z = if sample {
            let logvar = region(moments, 1, 24, 48).clamp(-30.0, 20.0);
            let shape = mean.dims();
            let eps = if let Some(eps) = posterior_noise {
                ensure!(eps.dims() == shape, "posterior noise shape mismatch");
                eps.cast(DType::F32)
            } else {
                let mut rng = StdRng::seed_from_u64(IMAGE_ENCODE_SEED);
                let values = (0..shape.iter().product())
                    .map(|_| StandardNormal.sample(&mut rng))
                    .collect::<Vec<f32>>();
                Tensor::<5>::from_data(TensorData::new(values, shape), &dev)
            };
            mean + (logvar * 0.5).exp() * eps
        } else {
            mean
        };
        let (l_mean, l_std) = self.latent_stats(&dev);
        Ok((z - l_mean) / l_std)
    }

    /// Encodes `[1, 3, 1, H, W]` RGB pixels in `[0.0, 1.0]` using posterior sampling seeded with
    /// [`IMAGE_ENCODE_SEED`].
    ///
    /// Equivalent to `self.encode_with_noise(pixels, true, None)`.
    ///
    /// # Errors
    ///
    /// Returns an error if [`ImageVae::encode_with_noise`] fails.
    pub fn encode(&self, pixels: Tensor<5>) -> Result<Tensor<5>> {
        self.encode_with_noise(pixels, true, None)
    }
}
