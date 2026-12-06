//! Fused split, Q/K RMSNorm, partial RoPE, and sequence-major to BHSD packing.

use burn::backend::cubecl::dtype_to_storage_type;
use burn::tensor::{DType, Shape};
use burn_cubecl::{
    kernel::untile, ops::numeric::empty_device_contiguous_dtype, tensor::CubeTensor,
};
use cubecl::{calculate_cube_count_elemwise, prelude::*};

#[cube(launch, address_type = "dynamic")]
fn prepare_kernel<I: Float, G: Float, O: Float>(
    qkv: &Tensor<I>,
    q_gamma: &Tensor<G>,
    k_gamma: &Tensor<G>,
    cos: &Tensor<I>,
    sin: &Tensor<I>,
    q: &mut Tensor<O>,
    k: &mut Tensor<O>,
    v: &mut Tensor<O>,
    eps: f32,
    #[comptime] d: usize,
    #[comptime] rope_half: usize,
    #[comptime] fp32_rope: bool,
    #[define(I, G, O)] _types: [ElemType; 3],
) {
    let group = CUBE_POS;
    let head_count = q.shape(1);
    let rows = qkv.shape(0);
    if group >= 3 * rows * head_count {
        terminate!();
    }
    let which = group % 3;
    let head = (group / 3) % head_count;
    let row = group / (3 * head_count);
    let seq = q.shape(2);
    let dst = ((row / seq * head_count + head) * seq + row % seq) * d;
    // The VAE interleaves Q,K,V per head. The DiT packs three full projections.
    let col = if comptime!(d == 64) {
        (head * 3 + which) * d
    } else {
        (which * head_count + head) * d
    };
    let origin = row * qkv.stride(0) + col * qkv.stride(1);
    let lane = UNIT_POS as usize;
    if which == 2 {
        #[unroll]
        for i in 0..comptime!(d / 32) {
            let j = lane + i * 32;
            let x = f32::cast_from(qkv[origin + j * qkv.stride(1)]);
            let scaled = if comptime!(d == 64) { x * 0.0625 } else { x };
            v[dst + j] = O::cast_from(scaled);
        }
        terminate!();
    }

    let mut vals = Shared::<[f32]>::new_slice(d);
    let mut means = Shared::<[f32]>::new_slice(32usize);
    let mut mu = 0.0f32;
    #[unroll]
    for i in 0..comptime!(d / 32) {
        let j = lane + i * 32;
        let x = f32::cast_from(qkv[origin + j * qkv.stride(1)]);
        vals[j] = x;
        if comptime!(d == 64) {
            mu += x * x;
        } else {
            mu = fma(x * x - mu, 1.0f32 / (i + 1) as f32, mu);
        }
    }
    #[unroll]
    for round in 0..5usize {
        means[lane] = mu;
        sync_cube();
        let other = means[lane ^ (16usize >> round)];
        if comptime!(d == 64) {
            mu += other;
        } else if comptime!(!fp32_rope && round == 4) {
            // The narrow RMSNorm folds epsilon into the last pairwise mean.
            mu = fma(other - mu, 0.5f32, mu + eps);
        } else {
            mu = fma(other - mu, 0.5f32, mu);
        }
        sync_cube();
    }
    if comptime!(d == 64) {
        mu *= 1.0f32 / 64.0f32;
    }
    let norm = if comptime!(d == 128 && !fp32_rope) {
        f32::inverse_sqrt(mu)
    } else {
        f32::sqrt(mu + eps)
    };
    #[unroll]
    for i in 0..comptime!(d / 32) {
        let j = lane + i * 32;
        let mut x = if comptime!(d == 128 && !fp32_rope) {
            vals[j] * norm
        } else {
            vals[j] / norm
        };
        if comptime!(d == 128) {
            let gamma = if which == 0 {
                q_gamma[j * q_gamma.stride(0)]
            } else {
                k_gamma[j * k_gamma.stride(0)]
            };
            x *= f32::cast_from(gamma);
            if comptime!(!fp32_rope) {
                x = f32::cast_from(O::cast_from(x));
            }
        }
        vals[j] = x;
    }
    sync_cube();
    #[unroll]
    for i in 0..comptime!(d / 32) {
        let j = lane + i * 32;
        let mut x = vals[j];
        if comptime!(rope_half > 0) && j < 2 * rope_half {
            let upper = j >= rope_half;
            let phase = if upper { j - rope_half } else { j };
            let partner = if upper { phase } else { phase + rope_half };
            let c = f32::cast_from(cos[row * cos.stride(0) + phase * cos.stride(1)]);
            let s = f32::cast_from(sin[row * sin.stride(0) + phase * sin.stride(1)]);
            let y = vals[partner];
            // In the narrow rotation the upper input's product rounds before the
            // lower input is fused into it. Keep that boundary explicit on all backends.
            x = if comptime!(d == 128 && !fp32_rope) {
                if upper {
                    fma(y, s, f32::cast_from(O::cast_from(x * c)))
                } else {
                    fma(x, c, -f32::cast_from(O::cast_from(y * s)))
                }
            } else if upper {
                fma(y, s, x * c)
            } else {
                fma(x, c, -y * s)
            };
        }
        if which == 0 {
            q[dst + j] = O::cast_from(x);
        } else {
            k[dst + j] = O::cast_from(x);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare(
    qkv: CubeTensor,
    gamma: Option<(CubeTensor, CubeTensor)>,
    cos: CubeTensor,
    sin: CubeTensor,
    shape: [usize; 4],
    rope_half: usize,
    fp32_rope: bool,
    eps: f32,
    output_dtype: DType,
) -> [CubeTensor; 3] {
    let [batch, heads, seq, d] = shape;
    let qkv = untile(qkv);
    assert_eq!(
        qkv.meta.shape().as_slice(),
        [batch * seq, heads * 3 * d],
        "packed QKV dimensions disagree with attention spec"
    );
    assert!(
        rope_half <= d / 2,
        "rotary dimension exceeds head dimension"
    );
    let cos = untile(cos);
    let sin = untile(sin);
    assert_eq!(cos.device, qkv.device, "cosine table device mismatch");
    assert_eq!(sin.device, qkv.device, "sine table device mismatch");
    if rope_half > 0 {
        assert_eq!(
            cos.meta.shape().as_slice(),
            [batch * seq, rope_half],
            "cosine table shape"
        );
        assert_eq!(sin.meta.shape(), cos.meta.shape(), "sine table shape");
        assert_eq!(cos.dtype, qkv.dtype, "cosine table dtype");
        assert_eq!(sin.dtype, qkv.dtype, "sine table dtype");
    }
    if let Some((q, k)) = &gamma {
        assert_eq!(q.meta.shape().as_slice(), [d], "Q gamma shape");
        assert_eq!(k.meta.shape().as_slice(), [d], "K gamma shape");
        assert_eq!(q.dtype, k.dtype, "Q/K gamma dtype");
        assert_eq!(q.device, qkv.device, "Q gamma device mismatch");
        assert_eq!(k.device, qkv.device, "K gamma device mismatch");
    }
    let (q_gamma, k_gamma) = gamma
        .map(|(q, k)| (untile(q), untile(k)))
        .unwrap_or_else(|| (qkv.clone(), qkv.clone()));
    let out = || {
        empty_device_contiguous_dtype(
            qkv.client.clone(),
            qkv.device.clone(),
            Shape::new(shape),
            output_dtype,
        )
    };
    let (q, k, v) = (out(), out(), out());
    if batch == 0 || heads == 0 || seq == 0 {
        return [q, k, v];
    }
    let client = qkv.client.clone();
    let cube_dim = CubeDim::new_1d(32);
    let cube_count = calculate_cube_count_elemwise(&client, batch * heads * seq * 3 * 32, cube_dim);
    let address = [&qkv, &q_gamma, &k_gamma, &cos, &sin, &q]
        .into_iter()
        .map(CubeTensor::required_address_type)
        .max()
        .unwrap();
    let types = [qkv.dtype, q_gamma.dtype, output_dtype].map(dtype_to_storage_type);
    prepare_kernel::launch(
        &client,
        cube_count,
        cube_dim,
        address,
        qkv.into_tensor_arg(),
        q_gamma.into_tensor_arg(),
        k_gamma.into_tensor_arg(),
        cos.into_tensor_arg(),
        sin.into_tensor_arg(),
        q.clone().into_tensor_arg(),
        k.clone().into_tensor_arg(),
        v.clone().into_tensor_arg(),
        eps,
        d,
        rope_half,
        fp32_rope,
        types,
    );
    [q, k, v]
}

#[cfg(all(test, target_vendor = "apple"))]
mod tests {
    use super::*;
    use burn::{backend::ops::FloatTensorOps, tensor::TensorData};
    use burn_cubecl::{CubeBackend, CubeDevice, ops::into_data_sync};
    use half::bf16;

    #[test]
    fn fp32_rope_keeps_normalized_values_until_the_final_cast() {
        let device = CubeDevice::Metal(Default::default());
        let bf = |v: f32| bf16::from_f32(v);
        let input =
            CubeBackend::float_from_data(TensorData::new(vec![bf(1.); 384], [1, 384]), &device);
        let table = |x| CubeBackend::float_from_data(TensorData::new(vec![bf(x)], [1, 1]), &device);
        let (c, s) = (0.703125, 0.60546875);
        let (cos, sin) = (table(c), table(s));
        let mut weights = vec![1.0f32; 128];
        weights[..2].copy_from_slice(&[1.006, 0.871]);
        let gamma = CubeBackend::float_from_data(TensorData::new(weights.clone(), [128]), &device);
        let read = |x| into_data_sync(x).try_to_vec::<bf16>().unwrap();
        // The narrow pair was recorded from H3's original GPU shader on these inputs.
        let narrow = [bf16::from_bits(15930), bf16::from_bits(16285)];
        let wide = [
            bf(weights[0] * c - weights[1] * s),
            bf(weights[1] * c + weights[0] * s),
        ];
        assert_ne!(narrow, wide);
        for (fp32_rope, expected) in [(false, narrow), (true, wide)] {
            let [q, k, _] = prepare(
                input.clone(),
                Some((gamma.clone(), gamma.clone())),
                cos.clone(),
                sin.clone(),
                [1, 1, 1, 128],
                1,
                fp32_rope,
                0.,
                DType::BF16,
            );
            assert_eq!(read(q)[..2], expected);
            assert_eq!(read(k)[..2], expected);
        }
    }
}
