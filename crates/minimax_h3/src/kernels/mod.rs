//! MiniMax H3 QKV preparation and audio VAE kernels registered with Burn Dispatch and Fusion.

mod audio;
mod backend;
mod fallback;
mod prep;
#[cfg(test)]
mod tests;
mod types;

pub use backend::H3KernelBackend;
use burn::{
    backend::Dispatch,
    nn::conv::{Conv1d, ConvTranspose1d},
    tensor::Tensor,
};
pub use types::{Conv1dSpec, ConvTranspose1dSpec, DitQkvSpec, VaeQkvSpec};
use types::{conv_transpose1d_out_shape, conv1d_out_shape};

pub(crate) fn video_projection_matmul(lhs: Tensor<2>, rhs: Tensor<2>) -> Tensor<2> {
    Tensor::from_dispatch(Dispatch::video_projection_matmul(
        lhs.into_dispatch(),
        rhs.into_dispatch(),
    ))
}

/// Fused BigVGAN 2x oversampled `AntiAlias1d` (`[B, C, T] -> [B, C, T]` in `F32`).
pub fn antialias_1d(
    x: Tensor<3>,
    up_filter: Tensor<3>,
    alpha: Tensor<3>,
    beta: Tensor<3>,
    down_filter: Tensor<3>,
) -> Tensor<3> {
    Tensor::from_dispatch(Dispatch::custom_antialias_1d(
        x.into_dispatch(),
        up_filter.into_dispatch(),
        alpha.into_dispatch(),
        beta.into_dispatch(),
        down_filter.into_dispatch(),
    ))
}

/// Fast `F32` 1D convolution helper (`groups = 1`) for [`Conv1d`] modules.
pub fn apply_conv1d_f32(
    conv: &Conv1d,
    x: Tensor<3>,
    stride: usize,
    pad: usize,
    dilation: usize,
) -> Tensor<3> {
    let spec = Conv1dSpec {
        stride,
        pad,
        dilation,
    };
    let w = conv.weight.val();
    match &conv.bias {
        Some(b) => Tensor::from_dispatch(Dispatch::custom_conv1d_f32(
            x.into_dispatch(),
            w.into_dispatch(),
            b.val().into_dispatch(),
            spec,
        )),
        None => Tensor::from_dispatch(Dispatch::custom_conv1d_f32_no_bias(
            x.into_dispatch(),
            w.into_dispatch(),
            spec,
        )),
    }
}

/// Fast `F32` 1D transposed convolution helper (`groups = 1, dilation = 1, output_padding = 0`).
pub fn apply_conv_transpose1d_f32(
    conv: &ConvTranspose1d,
    x: Tensor<3>,
    stride: usize,
    pad: usize,
) -> Tensor<3> {
    let spec = ConvTranspose1dSpec { stride, pad };
    let w = conv.weight.val();
    match &conv.bias {
        Some(b) => Tensor::from_dispatch(Dispatch::custom_conv_transpose1d_f32(
            x.into_dispatch(),
            w.into_dispatch(),
            b.val().into_dispatch(),
            spec,
        )),
        None => Tensor::from_dispatch(Dispatch::custom_conv_transpose1d_f32_no_bias(
            x.into_dispatch(),
            w.into_dispatch(),
            spec,
        )),
    }
}

/// Fused `[B * S, H * 192]` QKV split + unit-RMSNorm(Q, K) + partial RoPE into three BHSD tensors. V is scaled by 1/16 before storage.
pub fn prepare_vae_qkv(
    qkv: Tensor<2>,
    cos: Tensor<2>,
    sin: Tensor<2>,
    b: usize,
    s: usize,
    heads: usize,
    eps: f32,
) -> (Tensor<4>, Tensor<4>, Tensor<4>) {
    let input_dtype = qkv.dtype();
    let storage = if qkv.device().supports_dtype(burn::tensor::DType::F16) {
        burn::tensor::DType::F16
    } else {
        burn::tensor::DType::F32
    };
    let spec = VaeQkvSpec {
        storage,
        b,
        s,
        heads,
        eps_bits: eps.to_bits(),
    };
    let (q, k, v) = Dispatch::prepare_vae_qkv(
        qkv.into_dispatch(),
        cos.cast(input_dtype).into_dispatch(),
        sin.cast(input_dtype).into_dispatch(),
        spec,
    );
    (
        Tensor::from_dispatch(q),
        Tensor::from_dispatch(k),
        Tensor::from_dispatch(v),
    )
}

/// With `fp32_rope`, keeps normalized Q/K and both rotation products in F32 until storage.
/// The default rounds normalized Q/K and the upper component’s product to the projection
/// dtype before completing each rotation. Gamma tensors may be BF16, F16 or F32.
#[allow(clippy::too_many_arguments)]
pub fn prepare_dit_qkv(
    qkv: Tensor<2>,
    q_gamma: Tensor<1>,
    k_gamma: Tensor<1>,
    rope: Option<&(Tensor<2>, Tensor<2>)>,
    s: usize,
    heads: usize,
    eps: f32,
    fp32_rope: bool,
) -> (Tensor<4>, Tensor<4>, Tensor<4>) {
    let (qkv, qg_eff, kg_eff, cos, sin, spec) =
        dit_arguments(qkv, q_gamma, k_gamma, rope, s, heads, eps, fp32_rope);
    let (q, k, v) = Dispatch::prepare_dit_qkv(
        qkv.into_dispatch(),
        qg_eff.into_dispatch(),
        kg_eff.into_dispatch(),
        cos.into_dispatch(),
        sin.into_dispatch(),
        spec,
    );
    (
        Tensor::from_dispatch(q),
        Tensor::from_dispatch(k),
        Tensor::from_dispatch(v),
    )
}

/// Batched DiT attention. Its two GPU stages prepare QKV and compute SDPA.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dit_attention(
    qkv: Tensor<2>,
    q_gamma: Tensor<1>,
    k_gamma: Tensor<1>,
    rope: Option<&(Tensor<2>, Tensor<2>)>,
    s: usize,
    heads: usize,
    eps: f32,
    fp32_rope: bool,
) -> Tensor<4> {
    #[cfg(target_vendor = "apple")]
    if !fp32_rope && native_metal_sdpa(&qkv.device()) {
        let (qkv, qg, kg, cos, sin, spec) =
            dit_arguments(qkv, q_gamma, k_gamma, rope, s, heads, eps, fp32_rope);
        return Tensor::from_dispatch(Dispatch::packed_dit_attention(
            qkv.into_dispatch(),
            qg.into_dispatch(),
            kg.into_dispatch(),
            cos.into_dispatch(),
            sin.into_dispatch(),
            spec,
        ));
    }
    let dtype = qkv.dtype();
    let (q, k, v) = prepare_dit_qkv(qkv, q_gamma, k_gamma, rope, s, heads, eps, fp32_rope);
    prepared_attention(q, k, v, dtype, 1.)
}

#[cfg(target_vendor = "apple")]
fn native_metal_sdpa(device: &burn::tensor::Device) -> bool {
    matches!(
        device.as_dispatch(),
        burn_dispatch::DispatchDevice::Cube(cubecl::Device::Metal(_))
    ) && !device.is_autodiff()
        && custom_linear::metal_sdpa::available()
}

#[allow(clippy::too_many_arguments)]
fn dit_arguments(
    qkv: Tensor<2>,
    q_gamma: Tensor<1>,
    k_gamma: Tensor<1>,
    rope: Option<&(Tensor<2>, Tensor<2>)>,
    s: usize,
    heads: usize,
    eps: f32,
    fp32_rope: bool,
) -> (
    Tensor<2>,
    Tensor<1>,
    Tensor<1>,
    Tensor<2>,
    Tensor<2>,
    DitQkvSpec,
) {
    let (cos, sin, rope_half_dim) = match rope {
        Some((c, sn)) => {
            let dt = qkv.dtype();
            let c_dt = if c.dtype() == dt {
                c.clone()
            } else {
                c.clone().cast(dt)
            };
            let s_dt = if sn.dtype() == dt {
                sn.clone()
            } else {
                sn.clone().cast(dt)
            };
            let r = c.dims()[1];
            (c_dt, s_dt, r)
        }
        None => (qkv.clone(), qkv.clone(), 0usize),
    };
    let native_gamma_ok = q_gamma.dtype() == k_gamma.dtype()
        && matches!(
            q_gamma.dtype(),
            burn::tensor::DType::BF16 | burn::tensor::DType::F16 | burn::tensor::DType::F32
        );
    let (qg_eff, kg_eff) = if native_gamma_ok {
        (q_gamma, k_gamma)
    } else {
        let qg = if q_gamma.dtype() == burn::tensor::DType::F32 {
            q_gamma
        } else {
            q_gamma.cast(burn::tensor::DType::F32)
        };
        let kg = if k_gamma.dtype() == burn::tensor::DType::F32 {
            k_gamma
        } else {
            k_gamma.cast(burn::tensor::DType::F32)
        };
        (qg, kg)
    };
    let spec = DitQkvSpec {
        s,
        heads,
        rope_half_dim,
        eps_bits: eps.to_bits(),
        fp32_rope,
    };
    (qkv, qg_eff, kg_eff, cos, sin, spec)
}

/// Non-causal self-attention on prepared BHSD tensors. The output is BSHD.
/// A supplied value scale undoes the storage scale used by the video decoder.
pub fn prepared_attention(
    q: Tensor<4>,
    k: Tensor<4>,
    v: Tensor<4>,
    out: burn::tensor::DType,
    value_scale: f32,
) -> Tensor<4> {
    #[cfg(target_vendor = "apple")]
    if native_metal_sdpa(&q.device())
        && q.dims() == k.dims()
        && q.dims() == v.dims()
        && q.dtype() == k.dtype()
        && q.dtype() == v.dtype()
        && custom_linear::metal_sdpa::supports(q.dims()[3], q.dtype(), out, value_scale)
    {
        return Tensor::from_dispatch(Dispatch::prepared_sdpa(
            q.into_dispatch(),
            k.into_dispatch(),
            v.into_dispatch(),
            out,
            value_scale.to_bits(),
        ));
    }
    let y = burn::tensor::module::attention(
        q.cast(out),
        k.cast(out),
        v.cast(out),
        None,
        None,
        None,
        Default::default(),
    );
    let y = if value_scale == 1. {
        y
    } else {
        y * value_scale
    };
    y.swap_dims(1, 2)
}

/// Submissions of the dedicated Metal SDPA kernel in this process.
pub fn metal_sdpa_launches() -> usize {
    #[cfg(target_vendor = "apple")]
    {
        custom_linear::metal_sdpa::launches()
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        0
    }
}
