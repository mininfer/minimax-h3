#[cfg(any(test, feature = "autodiff"))]
use super::DitQkvSpec;
#[cfg(feature = "autodiff")]
use super::VaeQkvSpec;
use super::{Conv1dSpec, ConvTranspose1dSpec};
use burn::{
    backend::{Backend, TensorMetadata, tensor::FloatTensor},
    tensor::{
        Shape,
        ops::{ConvOptions, ConvTransposeOptions, PadMode},
    },
};

pub(crate) fn fallback_backend_antialias_1d<B: Backend>(
    x: FloatTensor<B>,
    up_filter: FloatTensor<B>,
    alpha: FloatTensor<B>,
    beta: FloatTensor<B>,
    down_filter: FloatTensor<B>,
) -> FloatTensor<B> {
    let dims = x.shape();
    let (b, c) = (dims[0], dims[1]);
    let up_w = B::float_expand(up_filter, Shape::new([c, 1, 12]));
    let x_pad = B::float_pad(x, &[(5, 5)], PadMode::Edge);
    let x_up = B::float_mul_scalar(
        B::conv_transpose1d(
            x_pad,
            up_w,
            None,
            ConvTransposeOptions::new([2], [0], [0], [1], c),
        ),
        2.0f32.into(),
    );
    let len = x_up.shape()[2];
    let u = B::float_slice(
        x_up,
        &[
            burn::tensor::Slice::from(0..b),
            burn::tensor::Slice::from(0..c),
            burn::tensor::Slice::from(15..len - 15),
        ],
    );
    let ea = B::float_exp(alpha);
    let eb = B::float_add_scalar(B::float_exp(beta), 1e-9f32.into());
    let s = B::float_sin(B::float_mul(u.clone(), ea));
    let s2 = B::float_mul(s.clone(), s);
    let act = B::float_add(u, B::float_div(s2, eb));
    let a_pad = B::float_pad(act, &[(5, 6)], PadMode::Edge);
    let down_w = B::float_expand(down_filter, Shape::new([c, 1, 12]));
    B::conv1d(a_pad, down_w, None, ConvOptions::new([2], [0], [1], c))
}

pub(crate) fn fallback_backend_conv1d<B: Backend>(
    x: FloatTensor<B>,
    weight: FloatTensor<B>,
    bias: Option<FloatTensor<B>>,
    spec: Conv1dSpec,
) -> FloatTensor<B> {
    B::conv1d(
        x,
        weight,
        bias,
        ConvOptions::new([spec.stride], [spec.pad], [spec.dilation], 1),
    )
}

pub(crate) fn fallback_backend_conv_transpose1d<B: Backend>(
    x: FloatTensor<B>,
    weight: FloatTensor<B>,
    bias: Option<FloatTensor<B>>,
    spec: ConvTranspose1dSpec,
) -> FloatTensor<B> {
    B::conv_transpose1d(
        x,
        weight,
        bias,
        ConvTransposeOptions::new([spec.stride], [spec.pad], [0], [1], 1),
    )
}

#[cfg(feature = "autodiff")]
pub(crate) fn fallback_prepare_vae_qkv<B: Backend>(
    qkv: FloatTensor<B>,
    cos: FloatTensor<B>,
    sin: FloatTensor<B>,
    spec: VaeQkvSpec,
) -> (FloatTensor<B>, FloatTensor<B>, FloatTensor<B>) {
    use burn::tensor::Slice;
    let bs = spec.b * spec.s;
    let h = spec.heads;
    let eps = f32::from_bits(spec.eps_bits);
    let qkv3 = B::float_reshape(qkv, Shape::new([bs, h, 192]));
    let r = cos.shape()[1];
    let c3 = B::float_reshape(cos, Shape::new([bs, 1, r]));
    let s3 = B::float_reshape(sin, Shape::new([bs, 1, r]));

    let norm_rope = |x: FloatTensor<B>| -> FloatTensor<B> {
        let sq = B::float_mul(x.clone(), x.clone());
        let mean = B::float_mean_dim(sq, 2);
        let rms = B::float_sqrt(B::float_add_scalar(mean, eps.into()));
        let xn = B::float_div(x, rms);
        let a = B::float_slice(
            xn.clone(),
            &[Slice::from(0..bs), Slice::from(0..h), Slice::from(0..r)],
        );
        let b_part = B::float_slice(
            xn.clone(),
            &[Slice::from(0..bs), Slice::from(0..h), Slice::from(r..2 * r)],
        );
        let rot0 = B::float_sub(
            B::float_mul(a.clone(), c3.clone()),
            B::float_mul(b_part.clone(), s3.clone()),
        );
        let rot1 = B::float_add(
            B::float_mul(b_part, c3.clone()),
            B::float_mul(a, s3.clone()),
        );
        let mut pieces = vec![rot0, rot1];
        if 2 * r < 64 {
            pieces.push(B::float_slice(
                xn,
                &[
                    Slice::from(0..bs),
                    Slice::from(0..h),
                    Slice::from(2 * r..64),
                ],
            ));
        }
        B::float_reshape(B::float_cat(pieces, 2), Shape::new([spec.b, spec.s, h, 64]))
    };
    let q4 = norm_rope(B::float_slice(
        qkv3.clone(),
        &[Slice::from(0..bs), Slice::from(0..h), Slice::from(0..64)],
    ));
    let k4 = norm_rope(B::float_slice(
        qkv3.clone(),
        &[Slice::from(0..bs), Slice::from(0..h), Slice::from(64..128)],
    ));
    let v4 = B::float_reshape(
        B::float_slice(
            qkv3,
            &[Slice::from(0..bs), Slice::from(0..h), Slice::from(128..192)],
        ),
        Shape::new([spec.b, spec.s, h, 64]),
    );
    let v4 = B::float_mul_scalar(v4, 0.0625f32.into());
    let prep = |x| B::float_swap_dims(B::float_cast(x, spec.storage.into()), 1, 2);
    (prep(q4), prep(k4), prep(v4))
}

#[cfg(any(test, feature = "autodiff"))]
pub(crate) fn fallback_prepare_dit_qkv<B: Backend>(
    qkv: FloatTensor<B>,
    q_gamma: FloatTensor<B>,
    k_gamma: FloatTensor<B>,
    cos: FloatTensor<B>,
    sin: FloatTensor<B>,
    spec: DitQkvSpec,
) -> (FloatTensor<B>, FloatTensor<B>, FloatTensor<B>) {
    use burn::tensor::{DType, Slice};
    let s = spec.s;
    let h = spec.heads;
    let inner = h * 128;
    let r = spec.rope_half_dim;
    let eps = f32::from_bits(spec.eps_bits);
    let dt = qkv.dtype();

    let norm_rope = |x_raw: FloatTensor<B>, gamma: FloatTensor<B>| -> FloatTensor<B> {
        let xf = if dt == DType::F32 {
            x_raw
        } else {
            B::float_cast(x_raw, DType::F32.into())
        };
        let gf = if gamma.dtype() == DType::F32 {
            gamma
        } else {
            B::float_cast(gamma, DType::F32.into())
        };
        let sq = B::float_mul(xf.clone(), xf.clone());
        let mean = B::float_mean_dim(sq, 2);
        let rms = B::float_sqrt(B::float_add_scalar(mean, eps.into()));
        let xn_f = B::float_mul(
            B::float_div(xf, rms),
            B::float_reshape(gf, Shape::new([1, 1, 128])),
        );
        if r == 0 {
            return B::float_cast(xn_f, dt.into());
        }
        // H3's narrow rotation rounds the normalized inputs and the upper component's
        // product. Form the other multiply-add in F32 before the final cast.
        let rotate_value = |x| {
            if spec.fp32_rope || dt == DType::F32 {
                x
            } else {
                B::float_cast(B::float_cast(x, dt.into()), DType::F32.into())
            }
        };
        let xn = rotate_value(xn_f);
        let c_dt = B::float_cast(cos.clone(), DType::F32.into());
        let s_dt = B::float_cast(sin.clone(), DType::F32.into());
        let c3 = B::float_reshape(c_dt, Shape::new([s, 1, r]));
        let s3 = B::float_reshape(s_dt, Shape::new([s, 1, r]));
        let a = B::float_slice(
            xn.clone(),
            &[Slice::from(0..s), Slice::from(0..h), Slice::from(0..r)],
        );
        let b_part = B::float_slice(
            xn.clone(),
            &[Slice::from(0..s), Slice::from(0..h), Slice::from(r..2 * r)],
        );
        let rot0 = B::float_sub(
            B::float_mul(a.clone(), c3.clone()),
            rotate_value(B::float_mul(b_part.clone(), s3.clone())),
        );
        let rot1 = B::float_add(rotate_value(B::float_mul(b_part, c3)), B::float_mul(a, s3));
        let mut pieces = vec![rot0, rot1];
        if 2 * r < 128 {
            pieces.push(B::float_slice(
                xn,
                &[
                    Slice::from(0..s),
                    Slice::from(0..h),
                    Slice::from(2 * r..128),
                ],
            ));
        }
        B::float_cast(B::float_cat(pieces, 2), dt.into())
    };

    let q_3d = B::float_reshape(
        B::float_slice(qkv.clone(), &[Slice::from(0..s), Slice::from(0..inner)]),
        Shape::new([s, h, 128]),
    );
    let k_3d = B::float_reshape(
        B::float_slice(
            qkv.clone(),
            &[Slice::from(0..s), Slice::from(inner..2 * inner)],
        ),
        Shape::new([s, h, 128]),
    );
    let v_2d = B::float_slice(qkv, &[Slice::from(0..s), Slice::from(2 * inner..3 * inner)]);

    let q = norm_rope(q_3d, q_gamma);
    let k = norm_rope(k_3d, k_gamma);
    let bhsd = |x| B::float_swap_dims(B::float_reshape(x, Shape::new([1, s, h, 128])), 1, 2);
    (bhsd(q), bhsd(k), bhsd(v_2d))
}
