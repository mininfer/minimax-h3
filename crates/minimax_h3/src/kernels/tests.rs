use super::fallback::fallback_prepare_dit_qkv;
use super::*;
use crate::ops::{attention_batched_seq, attention_seq, attention_seq_v2d};
use burn::tensor::{
    DType, Device, TensorData, activation,
    ops::{ConvOptions, ConvTransposeOptions, PadMode},
};

fn test_device() -> Device {
    burn_dispatch::DispatchDevice::Cube(cubecl::Device::default()).into()
}

fn seeded<const D: usize>(dims: [usize; D], seed: u64, dev: &Device) -> Tensor<D> {
    let len: usize = dims.iter().product();
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    let data: Vec<f32> = (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s & 0xFFFF) as f32 / 32768.0) - 1.0
        })
        .collect();
    Tensor::<D>::from_data(TensorData::new(data, dims), dev)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn f32_attention_matches_reference_under_value_cancellation() {
    let dev = test_device();
    let dim = 128;
    let mut query = vec![0.0f32; dim];
    query[0] = 1.0;
    let tensor = |data, rows| Tensor::<3>::from_data(TensorData::new(data, [rows, 1, dim]), &dev);
    for rows in [2, 65] {
        let mut keys = vec![0.0f32; rows * dim];
        let mut values = vec![0.0f32; rows * dim];
        keys[dim] = -7.84375;
        values[..dim].fill(1.0);
        values[dim..2 * dim].fill(-2.0);
        if rows > 2 {
            // A new maximum in the second key tile rescales the first tile's residual.
            for key in keys[2 * dim..].chunks_exact_mut(dim) {
                key[0] = -1024.0;
            }
            keys[(rows - 1) * dim] = 7.84375;
        }
        let scale = 1.0 / (dim as f64).sqrt();
        let sum: f64 = keys
            .chunks_exact(dim)
            .map(|key| (f64::from(key[0]) * scale).exp())
            .sum();
        let expected = ((1.0 - 2.0 * (-7.84375 * scale).exp()) / sum) as f32;
        let y = attention_seq(
            tensor(query.clone(), 1),
            tensor(keys, rows),
            tensor(values, rows),
            false,
        );
        let actual = y.to_data_as::<f32>().try_to_vec::<f32>().unwrap();
        assert_eq!(actual.len(), dim);
        for value in actual {
            assert!(
                (value - expected).abs() < 2e-6,
                "rows={rows}: {value} vs {expected}"
            );
        }
    }
}

#[test]
fn d128_tail_gqa_and_prepared_qkv_match_reference() {
    let dev = test_device();
    let q = Tensor::<3>::zeros([65, 2, 128], &dev).cast(DType::BF16);
    let k = Tensor::<3>::zeros([65, 2, 128], &dev).cast(DType::BF16);
    let v = Tensor::<3>::ones([65, 2, 128], &dev).cast(DType::BF16);
    let out = attention_seq(q, k, v, false)
        .cast(DType::F32)
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    for &val in &out {
        assert!(
            (val - 1.0).abs() < 1e-3,
            "unmasked padded keys corrupted softmax denominator: got {val}, expected 1.0"
        );
    }

    let q_multi = seeded([67, 4, 128], 106, &dev).cast(DType::BF16);
    let k_multi = seeded([67, 2, 128], 107, &dev).cast(DType::BF16);
    let v_multi = seeded([67, 2, 128], 108, &dev).cast(DType::BF16);
    let got_multi = attention_seq(q_multi.clone(), k_multi.clone(), v_multi.clone(), true)
        .cast(DType::F32)
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    let ref_multi = crate::ops::attention_from_primitives(
        q_multi.cast(DType::F32),
        k_multi.cast(DType::F32),
        v_multi.cast(DType::F32),
        true,
    )
    .cast(DType::F32)
    .into_data()
    .try_to_vec::<f32>()
    .unwrap();
    assert!(
        max_abs_diff(&got_multi, &ref_multi) < 2e-2,
        "GQA causal attention mismatch: {}",
        max_abs_diff(&got_multi, &ref_multi)
    );

    let s = 67usize;
    let h = 4usize;
    let qkv = seeded([s, 3 * h * 128], 101, &dev).cast(DType::BF16);
    let qg = seeded([128], 102, &dev);
    let kg = seeded([128], 103, &dev);
    let cos = seeded([s, 60], 104, &dev).cast(DType::BF16);
    let sin = seeded([s, 60], 105, &dev).cast(DType::BF16);
    for g_dt in [DType::F32, DType::BF16] {
        let qg_dt = qg.clone().cast(g_dt);
        let kg_dt = kg.clone().cast(g_dt);
        for rope_opt in [Some((cos.clone(), sin.clone())), None] {
            let (q, k, v) = prepare_dit_qkv(
                qkv.clone(),
                qg_dt.clone(),
                kg_dt.clone(),
                rope_opt.as_ref(),
                s,
                h,
                1e-5,
                false,
            );
            let packed = dit_attention(
                qkv.clone(),
                qg_dt.clone(),
                kg_dt.clone(),
                rope_opt.as_ref(),
                s,
                h,
                1e-5,
                false,
            )
            .cast(DType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
            let reference = burn::tensor::module::attention(
                q.clone().cast(DType::F32),
                k.clone().cast(DType::F32),
                v.clone().cast(DType::F32),
                None,
                None,
                None,
                Default::default(),
            )
            .swap_dims(1, 2)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
            assert!(max_abs_diff(&packed, &reference) < 0.02);
            let (c_ref, s_ref, r_dim) = match &rope_opt {
                Some((c, sn)) => (c.clone(), sn.clone(), 60usize),
                None => {
                    let d = qkv.clone().slice([0..1, 0..1]);
                    (d.clone(), d, 0usize)
                }
            };
            let (qr, kr, vr) = fallback_prepare_dit_qkv::<Dispatch>(
                qkv.clone().into_dispatch(),
                qg_dt.clone().into_dispatch(),
                kg_dt.clone().into_dispatch(),
                c_ref.into_dispatch(),
                s_ref.into_dispatch(),
                DitQkvSpec {
                    s,
                    heads: h,
                    rope_half_dim: r_dim,
                    eps_bits: 1e-5f32.to_bits(),
                    fp32_rope: false,
                },
            );
            for (value, reference) in [(q, qr), (k, kr), (v, vr)] {
                let actual = value.to_data_as::<f32>().try_to_vec::<f32>().unwrap();
                let reference = Tensor::<4>::from_dispatch(reference)
                    .to_data_as::<f32>()
                    .try_to_vec::<f32>()
                    .unwrap();
                assert!(
                    max_abs_diff(&actual, &reference) < 2e-2,
                    "g_dt={g_dt:?} rope_half_dim={r_dim}"
                );
            }
        }
    }
}

#[test]
fn antialias_1d_matches_burn_reference_across_lengths_and_stereo_batches() {
    let dev = test_device();
    for (b, c, t) in [(1, 8, 1), (2, 16, 17), (2, 32, 600)] {
        let x = seeded([b, c, t], 101, &dev);
        let up = seeded([1, 1, 12], 102, &dev) * 0.25;
        let alpha = seeded([1, c, 1], 103, &dev) * 0.5;
        let beta = seeded([1, c, 1], 104, &dev) * 0.5;
        let down = seeded([1, 1, 12], 105, &dev) * 0.25;

        let got = antialias_1d(
            x.clone(),
            up.clone(),
            alpha.clone(),
            beta.clone(),
            down.clone(),
        )
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();

        let up_w = up.expand([c, 1, 12]);
        let x_up = burn::tensor::module::conv_transpose1d(
            x.pad([(5, 5)], PadMode::Edge),
            up_w,
            None,
            ConvTransposeOptions::new([2], [0], [0], [1], c),
        ) * 2.0;
        let len = x_up.dims()[2];
        let u = x_up.slice([0..b, 0..c, 15..len - 15]);
        let s = (u.clone() * alpha.exp()).sin().square();
        let act = u + s / (beta.exp() + 1e-9);
        let expected = burn::tensor::module::conv1d(
            act.pad([(5, 6)], PadMode::Edge),
            down.expand([c, 1, 12]),
            None,
            ConvOptions::new([2], [0], [1], c),
        )
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();

        let err = max_abs_diff(&got, &expected);
        assert!(err < 1e-4, "b={b} c={c} t={t}: max_abs={err}");
    }
}

#[test]
fn conv1d_and_conv_transpose1d_f32_match_burn_reference() {
    use burn::nn::{
        PaddingConfig1d,
        conv::{Conv1dConfig, ConvTranspose1dConfig},
    };
    let dev = test_device();

    for (cin, cout, k, d, t, bias) in [
        (32, 64, 1, 1, 122, true),
        (64, 32, 7, 1, 122, true),
        (40, 24, 11, 5, 193, true),
        (11, 13, 3, 2, 33, false),
        (16, 16, 3, 3, 600, true),
        (8, 1, 7, 1, 500, false),
    ] {
        let pad = (k * d - d) / 2;
        let conv = Conv1dConfig::new(cin, cout, k)
            .with_dilation(d)
            .with_padding(PaddingConfig1d::Explicit(pad, pad))
            .with_bias(bias)
            .init(&dev);
        let x = seeded([2, cin, t], 201 + k as u64, &dev);
        let got = apply_conv1d_f32(&conv, x.clone(), 1, pad, d)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let expected = conv.forward(x).into_data().try_to_vec::<f32>().unwrap();
        let err = max_abs_diff(&got, &expected);
        assert!(
            err < 2e-4,
            "conv1d ({cin}->{cout}, k={k}, d={d}, t={t}): max_abs={err}"
        );
    }

    for (cin, cout, s, k, t) in [
        (64, 32, 5, 9usize, 122),
        (32, 16, 2, 4, 305),
        (16, 8, 2, 4, 610),
        (11, 13, 3, 2, 35),
    ] {
        let pad = k.saturating_sub(s) / 2;
        let up = ConvTranspose1dConfig::new([cin, cout], k)
            .with_stride(s)
            .with_padding(pad)
            .init(&dev);
        let x = seeded([2, cin, t], 301 + s as u64, &dev);
        let got = apply_conv_transpose1d_f32(&up, x.clone(), s, pad)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let expected = up.forward(x).into_data().try_to_vec::<f32>().unwrap();
        let err = max_abs_diff(&got, &expected);
        assert!(
            err < 2e-4,
            "conv_transpose1d ({cin}->{cout}, s={s}, k={k}): max_abs={err}"
        );
    }
}

#[test]
fn vae_d64_attention_matches_f32_reference() {
    let dev = test_device();

    // 3D [Nq, H, 64] F32 with odd Nq=197
    let q3 = seeded([197, 6, 64], 401, &dev);
    let k3 = seeded([197, 6, 64], 402, &dev);
    let v3 = seeded([197, 6, 64], 403, &dev);
    let got3 = attention_seq(q3.clone(), k3.clone(), v3.clone(), false)
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    let sc = (64.0f64).sqrt().recip();
    let ref3 = activation::softmax(
        q3.swap_dims(0, 1).matmul(k3.swap_dims(0, 1).transpose()) * sc,
        2,
    )
    .matmul(v3.swap_dims(0, 1))
    .swap_dims(0, 1)
    .into_data()
    .try_to_vec::<f32>()
    .unwrap();
    assert!(max_abs_diff(&got3, &ref3) < 1e-3);

    // 4D [B=3, Nq=197, H=4, 64] F32 with strided V slice
    let qkv4 = seeded([3, 197, 4, 192], 501, &dev);
    let q4 = qkv4.clone().slice([0..3, 0..197, 0..4, 0..64]);
    let k4 = qkv4.clone().slice([0..3, 0..197, 0..4, 64..128]);
    let v4 = qkv4.slice([0..3, 0..197, 0..4, 128..192]);
    let got4 = attention_batched_seq(q4.clone(), k4.clone(), v4.clone(), false)
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    let ref4 = activation::softmax(
        q4.swap_dims(1, 2).matmul(k4.swap_dims(1, 2).transpose()) * sc,
        3,
    )
    .matmul(v4.swap_dims(1, 2))
    .swap_dims(1, 2)
    .into_data()
    .try_to_vec::<f32>()
    .unwrap();
    assert!(max_abs_diff(&got4, &ref4) < 1e-3);

    // VAE preparation and standard attention with 24 rotary pairs.
    let (b, s, h, r) = (2usize, 131usize, 6usize, 24usize);
    let bs = b * s;
    let qkv = seeded([bs, h * 192], 511, &dev);
    let cos = seeded([bs, r], 512, &dev);
    let sin = seeded([bs, r], 513, &dev);
    let (q, k, v) = prepare_vae_qkv(qkv.clone(), cos.clone(), sin.clone(), b, s, h, 1e-5);
    let got_qkv = prepared_attention(q, k, v, DType::F32, 16.0)
        .reshape([bs, h * 64])
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    let qkv3 = qkv.reshape([bs, h, 192]);
    let c3 = cos.reshape([bs, 1, r]);
    let s3 = sin.reshape([bs, 1, r]);
    let norm_rope = |x: Tensor<3>| -> Tensor<4> {
        let rms = (x.clone().square().mean_dim(2) + 1e-5).sqrt();
        let xn = x / rms;
        let a = xn.clone().slice([0..bs, 0..h, 0..r]);
        let bp = xn.clone().slice([0..bs, 0..h, r..2 * r]);
        let tail = xn.slice([0..bs, 0..h, 2 * r..64]);
        Tensor::cat(
            vec![
                a.clone() * c3.clone() - bp.clone() * s3.clone(),
                bp * c3.clone() + a * s3.clone(),
                tail,
            ],
            2,
        )
        .reshape([b, s, h, 64])
    };
    let q_ref = norm_rope(qkv3.clone().slice([0..bs, 0..h, 0..64]));
    let k_ref = norm_rope(qkv3.clone().slice([0..bs, 0..h, 64..128]));
    let v_ref = qkv3.slice([0..bs, 0..h, 128..192]).reshape([b, s, h, 64]);
    let ref_qkv = attention_batched_seq(q_ref, k_ref, v_ref, false)
        .reshape([bs, h * 64])
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    assert!(max_abs_diff(&got_qkv, &ref_qkv) < 1e-3);
}

#[test]
fn sdpa_seq_d128_gqa_causal_and_strided_views_match_reference() {
    let dev = test_device();
    // Check BF16/F16 inputs across GQA, causal masking and strided value views.
    let sc128 = (128.0f64).sqrt().recip();
    for (dt, tol) in [(DType::BF16, 3e-2f32), (DType::F16, 5e-3f32)] {
        let q_gqa = seeded([131, 8, 128], 801, &dev).cast(dt);
        let k_gqa = seeded([197, 2, 128], 802, &dev).cast(dt);
        let v_gqa = seeded([197, 2, 128], 803, &dev).cast(dt);
        for causal in [false, true] {
            let got_gqa = attention_seq(q_gqa.clone(), k_gqa.clone(), v_gqa.clone(), causal)
                .cast(DType::F32)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let q_f = q_gqa.clone().cast(DType::F32).swap_dims(0, 1);
            let k_f = k_gqa
                .clone()
                .cast(DType::F32)
                .reshape([197, 2, 1, 128])
                .expand([197, 2, 4, 128])
                .reshape([197, 8, 128])
                .swap_dims(0, 1);
            let v_f = v_gqa
                .clone()
                .cast(DType::F32)
                .reshape([197, 2, 1, 128])
                .expand([197, 2, 4, 128])
                .reshape([197, 8, 128])
                .swap_dims(0, 1);
            let mut scores = q_f.matmul(k_f.transpose()) * sc128;
            if causal {
                let off = 197isize - 131isize;
                let m_vals: Vec<f32> = (0..131)
                    .flat_map(|i| {
                        (0..197).map(move |j| {
                            if (j as isize) > (i as isize + off) {
                                -1.0e30f32
                            } else {
                                0.0f32
                            }
                        })
                    })
                    .collect();
                let mask = Tensor::<3>::from_data(TensorData::new(m_vals, [1, 131, 197]), &dev);
                scores = scores + mask;
            }
            let ref_gqa = activation::softmax(scores, 2)
                .matmul(v_f)
                .swap_dims(0, 1)
                .cast(dt)
                .cast(DType::F32)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let err_gqa = max_abs_diff(&got_gqa, &ref_gqa);
            assert!(
                err_gqa < tol,
                "d128 gqa dt={dt:?} causal={causal}: max_abs={err_gqa} >= {tol}"
            );
        }

        let qkv_2d = seeded([197, 3 * 4 * 128], 811, &dev).cast(dt);
        let q_sl = qkv_2d
            .clone()
            .slice([0..197, 0..512])
            .reshape([197, 4, 128]);
        let k_sl = qkv_2d
            .clone()
            .slice([0..197, 512..1024])
            .reshape([197, 4, 128]);
        let v_sl_2d = qkv_2d.clone().slice([0..197, 1024..1536]);
        let v_sl = qkv_2d.slice([0..197, 1024..1536]).reshape([197, 4, 128]);
        let got_sl = attention_seq_v2d(q_sl.clone(), k_sl.clone(), v_sl_2d, false)
            .cast(DType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let ref_sl = activation::softmax(
            q_sl.cast(DType::F32)
                .swap_dims(0, 1)
                .matmul(k_sl.cast(DType::F32).swap_dims(0, 1).transpose())
                * sc128,
            2,
        )
        .matmul(v_sl.cast(DType::F32).swap_dims(0, 1))
        .swap_dims(0, 1)
        .cast(dt)
        .cast(DType::F32)
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
        let err_sl = max_abs_diff(&got_sl, &ref_sl);
        assert!(
            err_sl < tol,
            "d128 sliced dt={dt:?}: max_abs={err_sl} >= {tol}"
        );
    }
}
