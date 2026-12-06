//! Stereo `32 kHz` waveform <-> `40 Hz` 32-channel latent (`800x` temporal compression) audio VAE.
//!
//! [`AudioVae`] pairs a Descript Audio Codec (DAC) convolutional [`Encoder`] and causal
//! self-attention [`Bottleneck`] with a 7-stage BigVGAN [`Decoder`]. All layers execute in `F32`
//! to preserve periodic-activation phase accuracy across high-upsampling synthesis stages.
//!
//! # Architecture Overview
//!
//! - **Encoding (`[B, 2, L] -> [B, 32, 2, ceil(L / 800)]`)**: Stereo channels are folded into the
//!   batch axis (`[B * 2, 1, L]`), zero-padded on the right to a multiple of `800` samples,
//!   downsampled `800x` (`2 * 4 * 4 * 5 * 5`) to `2048` channels by [`Encoder`] (using [`Snake1d`]
//!   activations and dilated [`ResidualUnit`]s), compressed to `32` channels by the causal-attention
//!   [`Bottleneck`] and `1x1` `mean_proj`, and standardized via `(z - latents_mean) / latents_std`.
//! - **Decoding (`[B, 32, 2, T_lat] -> [B, 2, T_lat * 800]`)**: Latents are denormalized by
//!   `z * latents_std + latents_mean`, projected from `32` to `2048` channels via `dec_in_proj`,
//!   and upsampled `800x` (`5 * 5 * 2 * 2 * 2 * 2 * 2`) per stereo channel through [`Decoder`],
//!   which fuses `k in {3, 7, 11}` multi-receptive-field [`DecoderBlock`]s equipped with `2x`
//!   oversampled [`AntiAlias1d`] ([`LogSnake1d`]) activations before clamping to `[-1.0, 1.0]`.
//! - **Decode-only weight loading**: [`AudioVae::load_decoder`] skips reading `encoder.*`,
//!   `pre_block.*`, and `mean_proj.*` tensors from checkpoint storage when only waveform synthesis
//!   is needed.
use crate::model_store::{audio_vae_decoder_store, audio_vae_store};
use crate::ops::{self, apply_layer_norm, apply_linear, col_linear};
use crate::{DType, Device, Tensor};
use anyhow::{Result, anyhow, ensure};
use burn::module::{Initializer, Module, Param};
use burn::nn::{
    LayerNorm, LayerNormConfig, Linear, PaddingConfig1d,
    conv::{Conv1d, Conv1dConfig, ConvTranspose1d, ConvTranspose1dConfig},
};
use burn::store::ModuleSnapshot;
use burn::tensor::{activation::gelu_approximate, ops::PadMode};
use contracts::debug_requires;
use std::path::Path;

/// Periodic `Snake` 1D activation (`x + sin^2(alpha * x) / (alpha + 1e-9)`) used in [`Encoder`].
#[derive(Module, Debug)]
pub struct Snake1d {
    /// Per-channel frequency parameter of shape `[1, C, 1]`.
    pub alpha: Param<Tensor<3>>,
}

impl Snake1d {
    /// Creates a [`Snake1d`] layer with `alpha` initialized to ones over `channels` channels.
    pub fn new(channels: usize, dev: &Device) -> Self {
        Self {
            alpha: Initializer::Ones.init([1, channels, 1], dev),
        }
    }

    /// Applies the periodic Snake activation `x + sin^2(alpha * x) / (alpha + 1e-9)` in `F32`.
    ///
    /// $$\text{Snake}(x) = x + \frac{\sin^2(\alpha x)}{\alpha + 10^{-9}}$$
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `x` or `alpha` is not `F32` or if channel counts differ.
    #[debug_requires(x.dtype() == DType::F32, "Snake1d requires F32 input")]
    #[debug_requires(self.alpha.dtype() == DType::F32, "Snake1d alpha must be F32")]
    #[debug_requires(self.alpha.dims()[1] == x.dims()[1], "Snake1d channel mismatch")]
    #[debug_ensures(ret.dtype() == DType::F32 && ret.dims() == old(x.dims()))]
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let a = self.alpha.val();
        let s = (x.clone() * a.clone()).sin().square();
        x + s / (a + 1e-9)
    }
}

/// Log-parameterized BigVGAN `SnakeBeta` activation (`x + sin^2(exp(alpha) * x) / (exp(beta) + 1e-9)`).
#[derive(Module, Debug)]
pub struct LogSnake1d {
    /// Log-frequency parameter per channel of shape `[1, C, 1]`.
    pub alpha: Param<Tensor<3>>,
    /// Log-inverse-magnitude parameter per channel of shape `[1, C, 1]`.
    pub beta: Param<Tensor<3>>,
}

impl LogSnake1d {
    /// Creates a [`LogSnake1d`] activation with `alpha` and `beta` initialized to zeros.
    pub fn new(channels: usize, dev: &Device) -> Self {
        Self {
            alpha: Initializer::Zeros.init([1, channels, 1], dev),
            beta: Initializer::Zeros.init([1, channels, 1], dev),
        }
    }

    /// Applies `x + sin^2(exp(alpha) * x) / (exp(beta) + 1e-9)` over `[B, C, T]` in `F32`.
    ///
    /// $$\text{LogSnake}(x) = x + \frac{\sin^2(e^{\alpha} x)}{e^{\beta} + 10^{-9}}$$
    ///
    /// # Panics
    ///
    /// In debug builds, panics if inputs/parameters are not `F32` or if channel counts differ.
    #[debug_requires(x.dtype() == DType::F32, "LogSnake1d requires F32 input")]
    #[debug_requires(
        self.alpha.dtype() == DType::F32 && self.beta.dtype() == DType::F32,
        "LogSnake1d params must be F32"
    )]
    #[debug_requires(
        self.alpha.dims()[1] == x.dims()[1] && self.beta.dims()[1] == x.dims()[1],
        "LogSnake1d channel mismatch"
    )]
    #[debug_ensures(ret.dtype() == DType::F32 && ret.dims() == old(x.dims()))]
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let a = self.alpha.val().exp();
        let b = self.beta.val().exp();
        let s = (x.clone() * a).sin().square();
        x + s / (b + 1e-9)
    }
}

/// Depthwise-shared 12-tap Kaiser-windowed FIR filter wrapper matching checkpoint hierarchy.
#[derive(Module, Debug)]
pub struct FirFilter1d {
    /// 1D FIR tap coefficients of shape `[1, 1, 12]`.
    pub filter: Param<Tensor<3>>,
}

/// Anti-aliasing low-pass FIR wrapper matching BigVGAN checkpoint parameter paths (`downsample.lowpass.filter`).
#[derive(Module, Debug)]
pub struct Lowpass1d {
    /// Underlying 12-tap low-pass FIR filter.
    pub lowpass: FirFilter1d,
}

/// Band-limited `2x`-oversampled [`LogSnake1d`] activation module used in BigVGAN [`Decoder`].
#[derive(Module, Debug)]
pub struct AntiAlias1d {
    /// 12-tap polyphase FIR interpolation filter applied during `2x` upsampling.
    pub upsample: FirFilter1d,
    /// Log-parameterized `SnakeBeta` nonlinearity evaluated at `2x` sample rate.
    pub act: LogSnake1d,
    /// 12-tap anti-aliasing low-pass filter applied prior to `2x` decimation.
    pub downsample: Lowpass1d,
}

impl AntiAlias1d {
    /// Creates an [`AntiAlias1d`] stage for `channels` channels with zero-initialized 12-tap FIRs.
    pub fn new(channels: usize, dev: &Device) -> Self {
        Self {
            upsample: FirFilter1d {
                filter: Initializer::Zeros.init([1, 1, 12], dev),
            },
            act: LogSnake1d::new(channels, dev),
            downsample: Lowpass1d {
                lowpass: FirFilter1d {
                    filter: Initializer::Zeros.init([1, 1, 12], dev),
                },
            },
        }
    }

    /// Evaluates fused `2x` FIR upsampling, [`LogSnake1d`], and `2x` FIR downsampling in `F32`.
    ///
    /// Delegates to `crate::kernels::antialias_1d` so oversampled intermediate buffers do not
    /// materialize in global memory.
    ///
    /// $$\operatorname{AA}(x) = \operatorname{Down}_2\!\left(h_{\text{down}} * \operatorname{LogSnake}\!\left(2 \, (h_{\text{up}} *_{\uparrow 2} x)\right)\right)$$
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `x` or the FIR filters are not `F32`, if the time axis is empty,
    /// or if channel dimensions mismatch.
    #[debug_requires(x.dtype() == DType::F32, "AntiAlias1d requires F32 input")]
    #[debug_requires(x.dims()[2] > 0, "AntiAlias1d requires non-empty time axis")]
    #[debug_requires(
        self.upsample.filter.dtype() == DType::F32
            && self.downsample.lowpass.filter.dtype() == DType::F32,
        "AntiAlias1d FIR filters must be F32"
    )]
    #[debug_requires(self.act.alpha.dims()[1] == x.dims()[1], "AntiAlias1d channel mismatch")]
    #[debug_ensures(ret.dtype() == DType::F32 && ret.dims() == old(x.dims()))]
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        crate::kernels::antialias_1d(
            x,
            self.upsample.filter.val(),
            self.act.alpha.val(),
            self.act.beta.val(),
            self.downsample.lowpass.filter.val(),
        )
    }
}

/// BigVGAN Anti-aliased Multi-Periodicity (AMP) residual block across dilations `(1, 3, 5)`.
#[derive(Module, Debug)]
pub struct DecoderBlock {
    /// Six [`AntiAlias1d`] activations (`2` per dilation branch).
    pub activations: Vec<AntiAlias1d>,
    /// Three dilated `Conv1d` layers with dilations `1`, `3`, and `5`.
    pub convs1: Vec<Conv1d>,
    /// Three unit-dilation `Conv1d` projection layers closing each residual branch.
    pub convs2: Vec<Conv1d>,
}

impl DecoderBlock {
    /// Creates a [`DecoderBlock`] with kernel size `kernel` and dilation branches `(1, 3, 5)`.
    pub fn new(channels: usize, kernel: usize, dev: &Device) -> Self {
        let activations = (0..6).map(|_| AntiAlias1d::new(channels, dev)).collect();
        let convs1 = [1usize, 3, 5]
            .into_iter()
            .map(|d| {
                let pad = (kernel * d - d) / 2;
                Conv1dConfig::new(channels, channels, kernel)
                    .with_dilation(d)
                    .with_padding(PaddingConfig1d::Explicit(pad, pad))
                    .init(dev)
            })
            .collect();
        let pad2 = (kernel - 1) / 2;
        let convs2 = (0..3)
            .map(|_| {
                Conv1dConfig::new(channels, channels, kernel)
                    .with_padding(PaddingConfig1d::Explicit(pad2, pad2))
                    .init(dev)
            })
            .collect();
        Self {
            activations,
            convs1,
            convs2,
        }
    }

    /// Runs the three sequential `(1, 3, 5)` dilated anti-aliased residual branches in `F32`.
    ///
    /// $$h_{a+1} = h_a + \operatorname{Conv}_{k, 1}\!\left(\operatorname{AA}_{2a+1}\!\left(\operatorname{Conv}_{k, d_a}\!\left(\operatorname{AA}_{2a}(h_a)\right)\right)\right), \quad d = (1, 3, 5)$$
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `h` is not `F32`, if branch vector lengths are invalid, or if
    /// channel counts mismatch.
    #[debug_requires(h.dtype() == DType::F32, "DecoderBlock requires F32 input")]
    #[debug_requires(
        self.activations.len() == 6 && self.convs1.len() == 3 && self.convs2.len() == 3,
        "DecoderBlock branch count mismatch"
    )]
    #[debug_requires(
        self.activations[0].act.alpha.dims()[1] == h.dims()[1],
        "DecoderBlock channel mismatch"
    )]
    #[debug_ensures(ret.dtype() == DType::F32 && ret.dims() == old(h.dims()))]
    pub fn forward(&self, mut h: Tensor<3>) -> Tensor<3> {
        const DILATIONS: [usize; 3] = [1, 3, 5];
        for a in 0..3 {
            let d = DILATIONS[a];
            let k1 = self.convs1[a].weight.dims()[2];
            let pad1 = (k1 * d - d) / 2;
            let k2 = self.convs2[a].weight.dims()[2];
            let pad2 = (k2 - 1) / 2;

            let y = self.activations[a * 2].forward(h.clone());
            let y = crate::kernels::apply_conv1d_f32(&self.convs1[a], y, 1, pad1, d);
            let y = self.activations[a * 2 + 1].forward(y);
            h = h + crate::kernels::apply_conv1d_f32(&self.convs2[a], y, 1, pad2, 1);
        }
        h
    }
}

/// 7-stage BigVGAN waveform synthesis tower (`[B, 2048, T] -> [B, 1, T * 800]`).
#[derive(Module, Debug)]
pub struct Decoder {
    /// Initial `7`-tap `Conv1d` reducing `[B, 2048, T]` to `[B, 1024, T]`.
    pub conv_pre: Conv1d,
    /// Seven transposed-convolution upsampling stages with strides `[5, 5, 2, 2, 2, 2, 2]`.
    pub ups: Vec<ConvTranspose1d>,
    /// Twenty-one AMP [`DecoderBlock`]s (`3` kernels `{3, 7, 11}` per upsampling stage).
    pub resblocks: Vec<DecoderBlock>,
    /// Final [`AntiAlias1d`] activation applied at `8` channels before waveform projection.
    pub activation_post: AntiAlias1d,
    /// Bias-free `7`-tap output `Conv1d` projecting `[B, 8, T * 800]` to mono `[B, 1, T * 800]`.
    pub conv_post: Conv1d,
}

impl Decoder {
    /// Constructs an uninitialized 7-stage [`Decoder`] (`800x` total temporal upsampling).
    pub fn new(dev: &Device) -> Self {
        let strides = [5usize, 5, 2, 2, 2, 2, 2];
        let mut ups = Vec::with_capacity(strides.len());
        let mut resblocks = Vec::with_capacity(strides.len() * 3);
        let mut ch = 1024usize;
        for s in strides {
            let next_ch = ch / 2;
            let k = if s == 5 { 9 } else { 4 };
            ups.push(
                ConvTranspose1dConfig::new([ch, next_ch], k)
                    .with_stride(s)
                    .with_padding((k - s) / 2)
                    .init(dev),
            );
            for kernel in [3usize, 7, 11] {
                resblocks.push(DecoderBlock::new(next_ch, kernel, dev));
            }
            ch = next_ch;
        }
        Self {
            conv_pre: Conv1dConfig::new(2048, 1024, 7)
                .with_padding(PaddingConfig1d::Explicit(3, 3))
                .init(dev),
            ups,
            resblocks,
            activation_post: AntiAlias1d::new(ch, dev),
            conv_post: Conv1dConfig::new(ch, 1, 7)
                .with_padding(PaddingConfig1d::Explicit(3, 3))
                .with_bias(false)
                .init(dev),
        }
    }

    /// Synthesizes `[B, 1, T * 800]` mono waveform samples in `[-1.0, 1.0]` from `[B, 2048, T]`.
    ///
    /// Averages the three `k in {3, 7, 11}` MRF [`DecoderBlock`] branches after each transposed
    /// convolution stage and clamps the final output to `[-1.0, 1.0]`.
    ///
    /// $$x_{i+1} = \frac{1}{3} \sum_{m=0}^{2} \operatorname{ResBlock}_{k_m}\!\left(\operatorname{ConvT}_i(x_i)\right), \quad \hat{y} = \operatorname{clamp}\!\left(\operatorname{Conv}_{\text{post}}(\operatorname{AA}_{\text{post}}(x_7)), -1, 1\right)$$
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `x` is not `F32`, if `x.dims()[1] != 2048`, or if `T == 0`.
    #[debug_requires(x.dtype() == DType::F32, "Decoder requires F32 input")]
    #[debug_requires(x.dims()[1] == 2048 && x.dims()[2] > 0, "Decoder expects [B, 2048, T] input")]
    #[debug_ensures(
        ret.dtype() == DType::F32
            && ret.dims() == [old(x.dims()[0]), 1, old(x.dims()[2]) * 800]
    )]
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let mut x = crate::kernels::apply_conv1d_f32(&self.conv_pre, x, 1, 3, 1);
        for (i, up) in self.ups.iter().enumerate() {
            let k = up.weight.dims()[2];
            let s = if k == 9 { 5 } else { 2 };
            let pad = (k - s) / 2;
            x = crate::kernels::apply_conv_transpose1d_f32(up, x, s, pad);
            let b0 = self.resblocks[i * 3].forward(x.clone());
            let b1 = self.resblocks[i * 3 + 1].forward(x.clone());
            let b2 = self.resblocks[i * 3 + 2].forward(x);
            x = (b0 + b1 + b2) / 3.0;
        }
        let x = self.activation_post.forward(x);
        crate::kernels::apply_conv1d_f32(&self.conv_post, x, 1, 3, 1).clamp(-1.0, 1.0)
    }
}

/// Dilated DAC residual unit (`7`-tap dilated `Conv1d` + `1`-tap `Conv1d` with [`Snake1d`]).
#[derive(Module, Debug)]
pub struct ResidualUnit {
    /// Pre-activation before the dilated `7`-tap convolution.
    pub act1: Snake1d,
    /// Same-padded `7`-tap dilated `Conv1d`.
    pub conv1: Conv1d,
    /// Pre-activation before the `1`-tap pointwise convolution.
    pub act2: Snake1d,
    /// Pointwise `1`-tap `Conv1d` closing the residual branch.
    pub conv2: Conv1d,
}

impl ResidualUnit {
    /// Creates a [`ResidualUnit`] with `channels` channels and dilation factor `dilation`.
    pub fn new(channels: usize, dilation: usize, dev: &Device) -> Self {
        let pad = 3 * dilation;
        Self {
            act1: Snake1d::new(channels, dev),
            conv1: Conv1dConfig::new(channels, channels, 7)
                .with_dilation(dilation)
                .with_padding(PaddingConfig1d::Explicit(pad, pad))
                .init(dev),
            act2: Snake1d::new(channels, dev),
            conv2: Conv1dConfig::new(channels, channels, 1).init(dev),
        }
    }

    /// Evaluates `x + conv2(act2(conv1(act1(x))))` over `[B, C, T]` in `F32`.
    ///
    /// $$\operatorname{RU}(x) = x + \operatorname{Conv}_{1}\!\left(\operatorname{Snake}_2\!\left(\operatorname{Conv}_{7, d}\!\left(\operatorname{Snake}_1(x)\right)\right)\right)$$
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `x` is not `F32` or if channel counts mismatch.
    #[debug_requires(x.dtype() == DType::F32, "ResidualUnit requires F32 input")]
    #[debug_requires(self.act1.alpha.dims()[1] == x.dims()[1], "ResidualUnit channel mismatch")]
    #[debug_ensures(ret.dtype() == DType::F32 && ret.dims() == old(x.dims()))]
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let h = self.conv1.forward(self.act1.forward(x.clone()));
        x + self.conv2.forward(self.act2.forward(h))
    }
}

/// Single DAC downsampling stage: dilations `(1, 3, 9)` followed by strided channel-doubling `Conv1d`.
#[derive(Module, Debug)]
pub struct EncoderStage {
    /// Three [`ResidualUnit`]s with dilations `1`, `3`, and `9`.
    pub units: Vec<ResidualUnit>,
    /// [`Snake1d`] activation preceding the downsampling convolution.
    pub act_down: Snake1d,
    /// Strided `Conv1d` (`kernel = 2 * stride`, `channels -> 2 * channels`).
    pub conv_down: Conv1d,
}

impl EncoderStage {
    /// Creates an [`EncoderStage`] doubling `channels` while downsampling time by `stride`.
    pub fn new(channels: usize, stride: usize, dev: &Device) -> Self {
        let units = [1usize, 3, 9]
            .into_iter()
            .map(|d| ResidualUnit::new(channels, d, dev))
            .collect();
        let pad = stride.div_ceil(2);
        Self {
            units,
            act_down: Snake1d::new(channels, dev),
            conv_down: Conv1dConfig::new(channels, channels * 2, stride * 2)
                .with_stride(stride)
                .with_padding(PaddingConfig1d::Explicit(pad, pad))
                .init(dev),
        }
    }

    /// Runs the three dilated [`ResidualUnit`]s and downsamples `[B, C, T]` to `[B, 2 * C, T / stride]`.
    ///
    /// $$\operatorname{Stage}(x) = \operatorname{Conv}_{2s, s}\!\left(\operatorname{Snake}_{\text{down}}\!\left((\operatorname{RU}_9 \circ \operatorname{RU}_3 \circ \operatorname{RU}_1)(x)\right)\right)$$
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `x` is not `F32` or if channel counts mismatch.
    #[debug_requires(x.dtype() == DType::F32, "EncoderStage requires F32 input")]
    #[debug_requires(self.act_down.alpha.dims()[1] == x.dims()[1], "EncoderStage channel mismatch")]
    #[debug_ensures(
        ret.dtype() == DType::F32
            && ret.dims()[0] == old(x.dims()[0])
            && ret.dims()[1] == old(x.dims()[1]) * 2
    )]
    pub fn forward(&self, mut x: Tensor<3>) -> Tensor<3> {
        for u in &self.units {
            x = u.forward(x);
        }
        self.conv_down.forward(self.act_down.forward(x))
    }
}

/// 5-stage DAC waveform encoder compressing mono `32 kHz` audio `800x` into `40 Hz` 2048-ch features.
#[derive(Module, Debug)]
pub struct Encoder {
    /// Stem `7`-tap `Conv1d` expanding `[B, 1, L]` to `[B, 64, L]`.
    pub conv_in: Conv1d,
    /// Five [`EncoderStage`]s with strides `[2, 4, 4, 5, 5]` (`64 -> 2048` channels).
    pub stages: Vec<EncoderStage>,
    /// Final [`Snake1d`] activation at `2048` channels.
    pub act_out: Snake1d,
    /// Output `3`-tap `Conv1d` preserving `2048` channels.
    pub conv_out: Conv1d,
}

impl Encoder {
    /// Creates an uninitialized 5-stage [`Encoder`] (`2 * 4 * 4 * 5 * 5 = 800x` compression).
    pub fn new(dev: &Device) -> Self {
        let strides = [2usize, 4, 4, 5, 5];
        let mut ch = 64usize;
        let mut stages = Vec::with_capacity(strides.len());
        for s in strides {
            stages.push(EncoderStage::new(ch, s, dev));
            ch *= 2;
        }
        Self {
            conv_in: Conv1dConfig::new(1, 64, 7)
                .with_padding(PaddingConfig1d::Explicit(3, 3))
                .init(dev),
            stages,
            act_out: Snake1d::new(ch, dev),
            conv_out: Conv1dConfig::new(ch, ch, 3)
                .with_padding(PaddingConfig1d::Explicit(1, 1))
                .init(dev),
        }
    }

    /// Encodes a mono `800`-aligned waveform `[B, 1, L]` into `[B, 2048, L / 800]` in `F32`.
    ///
    /// $$\operatorname{Enc}(x) = \operatorname{Conv}_{\text{out}}\!\left(\operatorname{Snake}_{\text{out}}\!\left((\operatorname{Stage}_5 \circ \cdots \circ \operatorname{Stage}_1)(\operatorname{Conv}_{\text{in}}(x))\right)\right)$$
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `x` is not `F32`, if `x.dims()[1] != 1`, if `L == 0`, or if
    /// `L % 800 != 0`.
    #[debug_requires(x.dtype() == DType::F32, "Encoder requires F32 input")]
    #[debug_requires(
        x.dims()[1] == 1 && x.dims()[2] > 0 && x.dims()[2] % 800 == 0,
        "Encoder expects mono [B, 1, L] waveform padded to a multiple of 800"
    )]
    #[debug_ensures(
        ret.dtype() == DType::F32
            && ret.dims() == [old(x.dims()[0]), 2048, old(x.dims()[2]) / 800]
    )]
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let mut x = self.conv_in.forward(x);
        for stage in &self.stages {
            x = stage.forward(x);
        }
        let x = self.act_out.forward(x);
        self.conv_out.forward(x)
    }
}

/// Multi-head (`8 x 256`) causal self-attention sublayer with `8x8` pooling inside [`Bottleneck`].
#[derive(Module, Debug)]
pub struct BottleneckAttention {
    /// Bias-free fused QKV projection (`2048 -> 6144`).
    pub qkv: Linear,
    /// Separate query bias parameter of shape `[2048]`.
    pub q_bias: Param<Tensor<1>>,
    /// Zero-initialized key bias parameter of shape `[2048]` retained for checkpoint compatibility.
    pub zero_k_bias: Param<Tensor<1>>,
    /// Separate value bias parameter of shape `[2048]`.
    pub v_bias: Param<Tensor<1>>,
    /// Post-pooling linear projection (`32 -> 32`).
    pub proj: Linear,
}

/// GeGLU feed-forward sublayer (`32 -> 64 -> 32`) inside [`Bottleneck`].
#[derive(Module, Debug)]
pub struct BottleneckMlp {
    /// Inner `LayerNorm` over `32` channels (`eps = 1e-5`).
    pub norm: LayerNorm,
    /// Gate branch projection (`32 -> 64`) activated with tanh-approximate GELU.
    pub w0: Linear,
    /// Up branch projection (`32 -> 64`).
    pub w1: Linear,
    /// Down projection (`64 -> 32`).
    pub w2: Linear,
}

/// Causal self-attention bottleneck compressing `[B, T, 2048]` encoder features to `[B, T, 32]`.
#[derive(Module, Debug)]
pub struct Bottleneck {
    /// Pre-attention `LayerNorm` over `2048` channels.
    pub norm1: LayerNorm,
    /// Causal 8-head attention with `8x8` head-and-feature mean pooling to `32` channels.
    pub attn: BottleneckAttention,
    /// `LayerNorm` over `2048` channels feeding the linear skip branch `proj`.
    pub norm3: LayerNorm,
    /// Linear skip projection (`2048 -> 32`) summed with pooled attention output.
    pub proj: Linear,
    /// Outer pre-MLP `LayerNorm` over `32` channels.
    pub norm2: LayerNorm,
    /// GeGLU feed-forward refinement block (`32 -> 32`).
    pub mlp: BottleneckMlp,
}

impl Bottleneck {
    /// Creates an uninitialized [`Bottleneck`] block (`2048 -> 32`).
    pub fn new(dev: &Device) -> Self {
        Self {
            norm1: LayerNormConfig::new(2048).with_epsilon(1e-5).init(dev),
            attn: BottleneckAttention {
                qkv: col_linear(2048, 6144, false, dev),
                q_bias: Initializer::Zeros.init([2048], dev),
                zero_k_bias: Initializer::Zeros.init([2048], dev),
                v_bias: Initializer::Zeros.init([2048], dev),
                proj: col_linear(32, 32, true, dev),
            },
            norm3: LayerNormConfig::new(2048).with_epsilon(1e-5).init(dev),
            proj: col_linear(2048, 32, true, dev),
            norm2: LayerNormConfig::new(32).with_epsilon(1e-5).init(dev),
            mlp: BottleneckMlp {
                norm: LayerNormConfig::new(32).with_epsilon(1e-5).init(dev),
                w0: col_linear(32, 64, true, dev),
                w1: col_linear(32, 64, true, dev),
                w2: col_linear(64, 32, true, dev),
            },
        }
    }

    /// Compresses `[B, T, 2048]` features to `[B, T, 32]` via causal attention, `8x8` mean
    /// pooling, skip projection, and GeGLU MLP in `F32`.
    ///
    /// - `h = W_skip(LN_3(x)) + W_attn(MeanPool_{8,8}(CausalAttn(LN_1(x))))`
    /// - `y = h + W_2(GELU(W_0 u) * (W_1 u)),  u = LN_mlp(LN_2(h))`
    ///
    /// $$h = W_{\text{skip}}\operatorname{LN}_3(x) + W_{\text{attn}}\operatorname{Pool}_{8\times 8}\!\left(\operatorname{CausalAttn}(\operatorname{LN}_1(x))\right)$$
    /// $$y = h + W_2\!\left(\operatorname{GELU}(W_0 u) \odot (W_1 u)\right), \quad u = \operatorname{LN}_{\text{mlp}}(\operatorname{LN}_2(h))$$
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `x` is not `F32`, if `x.dims()[2] != 2048`, or if `T == 0`.
    #[debug_requires(x.dtype() == DType::F32, "Bottleneck requires F32 input")]
    #[debug_requires(x.dims()[2] == 2048 && x.dims()[1] > 0, "Bottleneck expects [B, T, 2048] input")]
    #[debug_ensures(
        ret.dtype() == DType::F32
            && ret.dims() == [old(x.dims()[0]), old(x.dims()[1]), 32]
    )]
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [bs, n, _] = x.dims();
        let lin3 = |layer: &Linear, z: Tensor<3>| {
            let [b, seq, c] = z.dims();
            let y = apply_linear(layer, z.reshape([b * seq, c]));
            let out = y.dims()[1];
            y.reshape([b, seq, out])
        };

        let h = apply_layer_norm(&self.norm1, x.clone(), 1e-5);
        let qkv = lin3(&self.attn.qkv, h).reshape([bs, n, 3, 8, 256]);
        let q = qkv
            .clone()
            .slice([0..bs, 0..n, 0..1, 0..8, 0..256])
            .reshape([bs, n, 8, 256])
            + self.attn.q_bias.val().reshape([1, 1, 8, 256]);
        let k = qkv
            .clone()
            .slice([0..bs, 0..n, 1..2, 0..8, 0..256])
            .reshape([bs, n, 8, 256])
            + self.attn.zero_k_bias.val().reshape([1, 1, 8, 256]);
        let v = qkv
            .slice([0..bs, 0..n, 2..3, 0..8, 0..256])
            .reshape([bs, n, 8, 256])
            + self.attn.v_bias.val().reshape([1, 1, 8, 256]);

        let to_heads = |z: Tensor<4>| z.permute([0, 2, 1, 3]).reshape([bs * 8, n, 256]);
        let attn_out = ops::attention(to_heads(q), to_heads(k), to_heads(v), true)
            .reshape([bs, 8, n, 32, 8])
            .mean_dim(1)
            .mean_dim(4)
            .reshape([bs, n, 32]);
        let attn_out = lin3(&self.attn.proj, attn_out);

        let z = apply_layer_norm(&self.norm3, x, 1e-5);
        let mut x = lin3(&self.proj, z) + attn_out;

        let y = apply_layer_norm(&self.norm2, x.clone(), 1e-5);
        let y = apply_layer_norm(&self.mlp.norm, y, 1e-5);
        let a = lin3(&self.mlp.w0, y.clone());
        let v = lin3(&self.mlp.w1, y);
        x = x + lin3(&self.mlp.w2, gelu_approximate(a) * v);
        x
    }
}

/// Complete MiniMax H3 stereo audio variational autoencoder (`32 kHz` <-> `40 Hz`, `32` channels).
///
/// # Examples
///
/// ```no_run
/// use minimax_h3::audio_vae::AudioVae;
/// use minimax_h3::Tensor;
/// use std::path::Path;
///
/// let dev = minimax_h3::device();
/// let vae = AudioVae::load_decoder(Path::new("audio_vae.safetensors"), &dev)?;
/// let latents = Tensor::<4>::zeros([1, 32, 2, 40], &dev);
/// let stereo_pcm = vae.decode(latents)?;
/// assert_eq!(stereo_pcm.dims(), [1, 2, 32_000]);
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Module, Debug)]
pub struct AudioVae {
    /// Per-channel latent mean of shape `[32]` used for standardization and denormalization.
    pub latents_mean: Param<Tensor<1>>,
    /// Per-channel latent standard deviation of shape `[32]`.
    pub latents_std: Param<Tensor<1>>,
    /// Pointwise `1x1` `Conv1d` expanding `32`-channel latents to `2048` decoder channels.
    pub dec_in_proj: Conv1d,
    /// Pointwise `1x1` `Conv1d` projecting `32`-channel bottleneck outputs to posterior means.
    pub mean_proj: Conv1d,
    /// 5-stage DAC waveform [`Encoder`].
    pub encoder: Encoder,
    /// Causal self-attention [`Bottleneck`] between [`Encoder`] and `mean_proj`.
    pub pre_block: Bottleneck,
    /// 7-stage BigVGAN waveform [`Decoder`].
    pub decoder: Decoder,
}

impl AudioVae {
    /// Creates an [`AudioVae`] with initialized module structure prior to checkpoint loading.
    pub fn new(dev: &Device) -> Self {
        Self {
            latents_mean: Initializer::Zeros.init([32], dev),
            latents_std: Initializer::Ones.init([32], dev),
            dec_in_proj: Conv1dConfig::new(32, 2048, 1).init(dev),
            mean_proj: Conv1dConfig::new(32, 32, 1).init(dev),
            encoder: Encoder::new(dev),
            pre_block: Bottleneck::new(dev),
            decoder: Decoder::new(dev),
        }
    }

    /// Loads both encoder and decoder weights from a SafeTensors checkpoint at `path`.
    ///
    /// # Errors
    ///
    /// Returns an error if `path` cannot be opened or if checkpoint tensor shapes or keys do not
    /// match [`AudioVae`].
    pub fn load(path: &Path, dev: &Device) -> Result<Self> {
        let mut store = audio_vae_store(path)?;
        let mut vae = Self::new(dev);
        vae.load_from(&mut store).map_err(|e| anyhow!("{e}"))?;
        Ok(vae)
    }

    /// Loads only the DAC encoder, bottleneck, mean projection and latent statistics.
    pub fn load_encoder(path: &Path, dev: &Device) -> Result<Self> {
        let mut store = audio_vae_store(path)?
            .without_prefix("decoder.")
            .without_prefix("dec_in_proj.")
            .allow_partial(true);
        let mut vae = Self::new(dev);
        let applied = vae.load_from(&mut store).map_err(|e| anyhow!("{e}"))?;
        ensure!(
            applied.errors.is_empty()
                && applied.missing.iter().all(|(name, _)|
                    name.starts_with("decoder.") || name.starts_with("dec_in_proj.")),
            "AudioVae encoder load failed: missing {:?}, errors {:?}",
            applied.missing, applied.errors
        );
        Ok(vae)
    }

    /// Loads only the BigVGAN synthesis weights (`decoder.*`, `dec_in_proj.*`, `latents_mean`,
    /// `latents_std`), skipping `encoder.*`, `pre_block.*`, and `mean_proj.*` checkpoint tensors.
    ///
    /// # Errors
    ///
    /// Returns an error if `path` cannot be opened, if tensor adaptation fails, or if any required
    /// decoder-side parameter is missing from the checkpoint.
    pub fn load_decoder(path: &Path, dev: &Device) -> Result<Self> {
        let mut store = audio_vae_decoder_store(path)?;
        let mut vae = Self::new(dev);
        let applied = vae.load_from(&mut store).map_err(|e| anyhow!("{e}"))?;
        ensure!(
            applied.errors.is_empty()
                && applied.missing.iter().all(|(m, _)| {
                    m.starts_with("encoder.")
                        || m.starts_with("pre_block.")
                        || m.starts_with("mean_proj.")
                }),
            "AudioVae decoder load missing required tensors: {:?}",
            applied.missing
        );
        Ok(vae)
    }

    /// Decodes `[B, 32, 2, T_lat]` audio latents into `[B, 2, T_lat * 800]` `32 kHz` stereo PCM.
    ///
    /// Folds the stereo axis `2` into the batch dimension, casts to `F32`, denormalizes by
    /// `z * latents_std + latents_mean`, runs `dec_in_proj` and [`Decoder`], and reshapes back to
    /// `[B, 2, T_lat * 800]`.
    ///
    /// $$\hat{w} = \operatorname{Decoder}\!\left(\operatorname{Conv}_{\text{dec}}(z \odot \sigma + \mu)\right)$$
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `z` does not have `32` channels and `2` stereo streams, if
    /// `T_lat == 0`, or if `latents_mean`/`latents_std` are not `F32`.
    #[debug_requires(
        z.dims()[1] == 32 && z.dims()[2] == 2 && z.dims()[3] > 0,
        "AudioVae::decode expects [B, 32, 2, T_lat] latents"
    )]
    #[debug_requires(
        self.latents_mean.dtype() == DType::F32 && self.latents_std.dtype() == DType::F32,
        "AudioVae latent stats must be F32"
    )]
    #[debug_ensures(ret.as_ref().is_ok_and(|y| {
        y.dtype() == DType::F32 && y.dims() == [old(z.dims()[0]), 2, old(z.dims()[3]) * 800]
    }))]
    pub fn decode(&self, z: Tensor<4>) -> Result<Tensor<3>> {
        let [b, c, s, t] = z.dims();
        let z = z
            .permute([0, 2, 1, 3])
            .reshape([b * s, c, t])
            .cast(DType::F32);
        let mean = self.latents_mean.val().reshape([1, c, 1]);
        let std = self.latents_std.val().reshape([1, c, 1]);

        let x = crate::kernels::apply_conv1d_f32(&self.dec_in_proj, z * std + mean, 1, 0, 1);
        let x = self.decoder.forward(x);
        let n = x.dims()[2];
        Ok(x.reshape([b, s, n]))
    }

    /// Encodes `[B, 2, L]` `32 kHz` stereo waveform samples into `[B, 32, 2, ceil(L / 800)]`
    /// standardized latents.
    ///
    /// Right-pads each stereo channel with zeros to the next multiple of `800` samples before
    /// running [`Encoder`], [`Bottleneck`], `mean_proj`, and `(z - latents_mean) / latents_std`.
    ///
    /// $$z = \frac{\operatorname{Conv}_{\text{mean}}\!\left(\operatorname{Bottleneck}\!\left(\operatorname{Encoder}(\operatorname{pad}_{800}(w))\right)\right) - \mu}{\sigma}$$
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `wave.dims()[1] != 2`, if `L == 0`, or if latent statistics are
    /// not `F32`.
    #[debug_requires(
        wave.dims()[1] == 2 && wave.dims()[2] > 0,
        "AudioVae::encode expects stereo [B, 2, samples] waveform"
    )]
    #[debug_requires(
        self.latents_mean.dtype() == DType::F32 && self.latents_std.dtype() == DType::F32,
        "AudioVae latent stats must be F32"
    )]
    #[debug_ensures(ret.as_ref().is_ok_and(|z| {
        z.dtype() == DType::F32
            && z.dims() == [old(wave.dims()[0]), 32, 2, old(wave.dims()[2]).div_ceil(800)]
    }))]
    pub fn encode(&self, wave: Tensor<3>) -> Result<Tensor<4>> {
        let [b, s, len] = wave.dims();
        let x = wave
            .cast(DType::F32)
            .reshape([b * s, 1, len])
            .pad([(0, (800 - len % 800) % 800)], PadMode::Constant(0.0));
        let x = self.encoder.forward(x).swap_dims(1, 2);
        let x = self.pre_block.forward(x);
        let x = self.mean_proj.forward(x.swap_dims(1, 2));
        let n = x.dims()[2];
        let mean = self.latents_mean.val().reshape([1, 32, 1]);
        let std = self.latents_std.val().reshape([1, 32, 1]);
        Ok(((x - mean) / std)
            .reshape([b, s, 32, n])
            .permute([0, 2, 1, 3]))
    }
}
