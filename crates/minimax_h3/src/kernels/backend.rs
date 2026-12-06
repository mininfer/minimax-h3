#[cfg(feature = "autodiff")]
use super::fallback::{
    fallback_backend_antialias_1d, fallback_backend_conv_transpose1d, fallback_backend_conv1d,
    fallback_prepare_dit_qkv, fallback_prepare_vae_qkv,
};
use super::{
    Conv1dSpec, ConvTranspose1dSpec, DitQkvSpec, VaeQkvSpec, audio, conv_transpose1d_out_shape,
    conv1d_out_shape, prep,
};
use burn::backend::{Backend, backend_extension, fusion::custom::TensorSpec, tensor::FloatTensor};
use burn_cubecl::CubeBackend;

fn vae_meta(
    _: &TensorSpec,
    _: &TensorSpec,
    _: &TensorSpec,
    spec: &VaeQkvSpec,
) -> (TensorSpec, TensorSpec, TensorSpec) {
    let t = TensorSpec::new(
        burn::tensor::Shape::new([spec.b, spec.heads, spec.s, 64]),
        spec.storage,
    );
    (t.clone(), t.clone(), t)
}

fn dit_meta(
    qkv: &TensorSpec,
    _: &TensorSpec,
    _: &TensorSpec,
    _: &TensorSpec,
    _: &TensorSpec,
    spec: &DitQkvSpec,
) -> (TensorSpec, TensorSpec, TensorSpec) {
    let t = TensorSpec::new(
        burn::tensor::Shape::new([1, spec.heads, spec.s, 128]),
        qkv.dtype,
    );
    (t.clone(), t.clone(), t)
}

fn sdpa_meta(
    q: &TensorSpec,
    _: &TensorSpec,
    _: &TensorSpec,
    out: &burn::tensor::DType,
    _: &u32,
) -> TensorSpec {
    let [b, h, s, d] = q.shape.dims();
    TensorSpec::new(burn::tensor::Shape::new([b, s, h, d]), *out)
}

fn burn_sdpa<B: Backend>(
    q: FloatTensor<B>,
    k: FloatTensor<B>,
    v: FloatTensor<B>,
    out: burn::tensor::DType,
    scale: u32,
) -> FloatTensor<B> {
    let cast = |t| B::float_cast(t, out.into());
    let x = B::attention(cast(q), cast(k), cast(v), None, None, None, Default::default());
    let x = if scale == 1f32.to_bits() {
        x
    } else {
        B::float_mul_scalar(x, f32::from_bits(scale).into())
    };
    B::float_swap_dims(x, 1, 2)
}

fn packed_dit_meta(
    qkv: &TensorSpec,
    _: &TensorSpec,
    _: &TensorSpec,
    _: &TensorSpec,
    _: &TensorSpec,
    spec: &DitQkvSpec,
) -> TensorSpec {
    TensorSpec::new(
        burn::tensor::Shape::new([1, spec.s, spec.heads, 128]),
        qkv.dtype,
    )
}

fn video_projection_meta(lhs: &TensorSpec, rhs: &TensorSpec) -> TensorSpec {
    TensorSpec::new(
        burn::tensor::Shape::new([lhs.shape[0], rhs.shape[1]]),
        burn::tensor::DType::F32,
    )
}

/// Model operations dispatched by the DiT, text encoder and VAEs.
#[backend_extension(
    Autodiff: cfg(feature = "autodiff"),
    Cube,
    Fusion,
)]
pub trait H3KernelBackend: Backend {
    /// Video decoder projection with half-precision operands and FP32 output.
    #[fusion(meta = video_projection_meta)]
    fn video_projection_matmul(lhs: FloatTensor<Self>, rhs: FloatTensor<Self>) -> FloatTensor<Self>;

    /// Normalize and pack Q/K/V, then run the Metal SDPA kernel.
    #[fusion(meta = packed_dit_meta)]
    fn packed_dit_attention(
        qkv: FloatTensor<Self>,
        q_gamma: FloatTensor<Self>,
        k_gamma: FloatTensor<Self>,
        cos: FloatTensor<Self>,
        sin: FloatTensor<Self>,
        spec: DitQkvSpec,
    ) -> FloatTensor<Self>;
    /// Non-causal self-attention on prepared BHSD inputs, returning BSHD.
    #[fusion(meta = sdpa_meta)]
    fn prepared_sdpa(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        out: burn::tensor::DType,
        scale: u32,
    ) -> FloatTensor<Self>;
    /// Fused BigVGAN 2x oversampled `AntiAlias1d` (`[B, C, T] -> [B, C, T]` in `F32`).
    #[fusion(dtype = x, shape = x)]
    fn custom_antialias_1d(
        x: FloatTensor<Self>,
        up_filter: FloatTensor<Self>,
        alpha: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        down_filter: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    /// Direct/MMA 1D `F32` convolution with bias (`[B, C_in, T_in] -> [B, C_out, T_out]`).
    #[fusion(dtype = x, shape = conv1d_out_shape(x, weight, spec))]
    fn custom_conv1d_f32(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        spec: Conv1dSpec,
    ) -> FloatTensor<Self>;

    /// Bias-free direct/MMA 1D `F32` convolution (`[B, C_in, T_in] -> [B, C_out, T_out]`).
    #[fusion(dtype = x, shape = conv1d_out_shape(x, weight, spec))]
    fn custom_conv1d_f32_no_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        spec: Conv1dSpec,
    ) -> FloatTensor<Self>;

    /// Polyphase MMA 1D `F32` transposed convolution with bias (`[B, C_in, T_in] -> [B, C_out, T_out]`).
    #[fusion(dtype = x, shape = conv_transpose1d_out_shape(x, weight, spec))]
    fn custom_conv_transpose1d_f32(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        spec: ConvTranspose1dSpec,
    ) -> FloatTensor<Self>;

    /// Bias-free polyphase MMA 1D `F32` transposed convolution (`[B, C_in, T_in] -> [B, C_out, T_out]`).
    #[fusion(dtype = x, shape = conv_transpose1d_out_shape(x, weight, spec))]
    fn custom_conv_transpose1d_f32_no_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        spec: ConvTranspose1dSpec,
    ) -> FloatTensor<Self>;

    /// Fused `[B*S, H*192]` QKV split + unit-RMSNorm(Q,K) + partial RoPE into three BHSD tensors.
    #[fusion(meta = vae_meta)]
    fn prepare_vae_qkv(
        qkv: FloatTensor<Self>,
        cos: FloatTensor<Self>,
        sin: FloatTensor<Self>,
        spec: VaeQkvSpec,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);

    /// Fused `[S, 3*H*128]` QKV split + `RmsNorm(Q,K)` + optional partial RoPE into three BHSD tensors.
    #[fusion(meta = dit_meta)]
    fn prepare_dit_qkv(
        qkv: FloatTensor<Self>,
        q_gamma: FloatTensor<Self>,
        k_gamma: FloatTensor<Self>,
        cos: FloatTensor<Self>,
        sin: FloatTensor<Self>,
        spec: DitQkvSpec,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);
}

impl H3KernelBackend for CubeBackend {
    fn video_projection_matmul(lhs: FloatTensor<Self>, rhs: FloatTensor<Self>) -> FloatTensor<Self> {
        use burn_cubecl::kernel::matmul::{MatmulStrategy, matmul};
        matmul(lhs, rhs, None, MatmulStrategy::Cube, burn::tensor::DType::F32)
            .expect("video VAE projection matmul must support dense operands")
    }

    fn packed_dit_attention(
        qkv: FloatTensor<Self>,
        q_gamma: FloatTensor<Self>,
        k_gamma: FloatTensor<Self>,
        cos: FloatTensor<Self>,
        sin: FloatTensor<Self>,
        spec: DitQkvSpec,
    ) -> FloatTensor<Self> {
        #[cfg(target_vendor = "apple")]
        if !spec.fp32_rope
            && let Some(y) = custom_linear::metal_sdpa::try_dit_attention(
                &qkv,
                &q_gamma,
                &k_gamma,
                &cos,
                &sin,
                spec.s,
                spec.heads,
                spec.rope_half_dim,
                f32::from_bits(spec.eps_bits),
            )
        {
            return y;
        }
        let (q, k, v) = Self::prepare_dit_qkv(qkv, q_gamma, k_gamma, cos, sin, spec);
        use burn::backend::TensorMetadata;
        let out = q.dtype();
        burn_sdpa::<Self>(q, k, v, out, 1f32.to_bits())
    }
    fn prepared_sdpa(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        out: burn::tensor::DType,
        scale: u32,
    ) -> FloatTensor<Self> {
        #[cfg(target_vendor = "apple")]
        if let Some(y) =
            custom_linear::metal_sdpa::try_launch(&q, &k, &v, out, f32::from_bits(scale))
        {
            return y;
        }
        burn_sdpa::<Self>(q, k, v, out, scale)
    }
    fn custom_antialias_1d(
        x: FloatTensor<Self>,
        up_filter: FloatTensor<Self>,
        alpha: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        down_filter: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        audio::antialias(x, up_filter, alpha, beta, down_filter)
    }

    fn custom_conv1d_f32(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        spec: Conv1dSpec,
    ) -> FloatTensor<Self> {
        audio::conv1d(x, weight, Some(bias), spec)
    }

    fn custom_conv1d_f32_no_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        spec: Conv1dSpec,
    ) -> FloatTensor<Self> {
        audio::conv1d(x, weight, None, spec)
    }

    fn custom_conv_transpose1d_f32(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        spec: ConvTranspose1dSpec,
    ) -> FloatTensor<Self> {
        audio::conv_transpose1d(x, weight, Some(bias), spec)
    }

    fn custom_conv_transpose1d_f32_no_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        spec: ConvTranspose1dSpec,
    ) -> FloatTensor<Self> {
        audio::conv_transpose1d(x, weight, None, spec)
    }

    fn prepare_vae_qkv(
        qkv: FloatTensor<Self>,
        cos: FloatTensor<Self>,
        sin: FloatTensor<Self>,
        spec: VaeQkvSpec,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        #[cfg(target_vendor = "apple")]
        if spec.storage == burn::tensor::DType::F16
            && let Some([q, k, v]) = custom_linear::metal_sdpa::prepare_vae(
                &qkv,
                &cos,
                &sin,
                spec.b,
                spec.s,
                spec.heads,
                f32::from_bits(spec.eps_bits),
            )
        {
            return (q, k, v);
        }
        let spec_rope = cos.meta.shape()[1];
        let [q, k, v] = prep::prepare(
            qkv,
            None,
            cos,
            sin,
            [spec.b, spec.heads, spec.s, 64],
            spec_rope,
            true,
            f32::from_bits(spec.eps_bits),
            spec.storage,
        );
        (q, k, v)
    }

    fn prepare_dit_qkv(
        qkv: FloatTensor<Self>,
        q_gamma: FloatTensor<Self>,
        k_gamma: FloatTensor<Self>,
        cos: FloatTensor<Self>,
        sin: FloatTensor<Self>,
        spec: DitQkvSpec,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        let dtype = qkv.dtype;
        let [q, k, v] = prep::prepare(
            qkv,
            Some((q_gamma, k_gamma)),
            cos,
            sin,
            [1, spec.heads, spec.s, 128],
            spec.rope_half_dim,
            spec.fp32_rope,
            f32::from_bits(spec.eps_bits),
            dtype,
        );
        (q, k, v)
    }
}

#[cfg(feature = "autodiff")]
impl<B, C> H3KernelBackend for burn::backend::Autodiff<B, C>
where
    B: H3KernelBackend,
    C: burn::backend::autodiff::checkpoint::strategy::CheckpointStrategy,
{
    fn video_projection_matmul(lhs: FloatTensor<Self>, rhs: FloatTensor<Self>) -> FloatTensor<Self> {
        use burn::backend::ops::FloatTensorOps;
        Self::float_cast(Self::float_matmul(lhs, rhs), burn::tensor::DType::F32.into())
    }

    fn packed_dit_attention(
        qkv: FloatTensor<Self>,
        q_gamma: FloatTensor<Self>,
        k_gamma: FloatTensor<Self>,
        cos: FloatTensor<Self>,
        sin: FloatTensor<Self>,
        spec: DitQkvSpec,
    ) -> FloatTensor<Self> {
        let (q, k, v) = Self::prepare_dit_qkv(qkv, q_gamma, k_gamma, cos, sin, spec);
        use burn::backend::TensorMetadata;
        let out = q.dtype();
        burn_sdpa::<Self>(q, k, v, out, 1f32.to_bits())
    }
    fn prepared_sdpa(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        out: burn::tensor::DType,
        scale: u32,
    ) -> FloatTensor<Self> {
        burn_sdpa::<Self>(q, k, v, out, scale)
    }
    fn custom_antialias_1d(
        x: FloatTensor<Self>,
        up_filter: FloatTensor<Self>,
        alpha: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        down_filter: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        fallback_backend_antialias_1d::<Self>(x, up_filter, alpha, beta, down_filter)
    }

    fn custom_conv1d_f32(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        spec: Conv1dSpec,
    ) -> FloatTensor<Self> {
        fallback_backend_conv1d::<Self>(x, weight, Some(bias), spec)
    }

    fn custom_conv1d_f32_no_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        spec: Conv1dSpec,
    ) -> FloatTensor<Self> {
        fallback_backend_conv1d::<Self>(x, weight, None, spec)
    }

    fn custom_conv_transpose1d_f32(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        spec: ConvTranspose1dSpec,
    ) -> FloatTensor<Self> {
        fallback_backend_conv_transpose1d::<Self>(x, weight, Some(bias), spec)
    }

    fn custom_conv_transpose1d_f32_no_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        spec: ConvTranspose1dSpec,
    ) -> FloatTensor<Self> {
        fallback_backend_conv_transpose1d::<Self>(x, weight, None, spec)
    }

    fn prepare_vae_qkv(
        qkv: FloatTensor<Self>,
        cos: FloatTensor<Self>,
        sin: FloatTensor<Self>,
        spec: VaeQkvSpec,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        fallback_prepare_vae_qkv::<Self>(qkv, cos, sin, spec)
    }

    fn prepare_dit_qkv(
        qkv: FloatTensor<Self>,
        q_gamma: FloatTensor<Self>,
        k_gamma: FloatTensor<Self>,
        cos: FloatTensor<Self>,
        sin: FloatTensor<Self>,
        spec: DitQkvSpec,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        fallback_prepare_dit_qkv::<Self>(qkv, q_gamma, k_gamma, cos, sin, spec)
    }
}
