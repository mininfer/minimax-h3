use crate::*;
use burn::{
    module::Param,
    nn::{Linear, LinearConfig, LinearLayout},
    tensor::{
        DType, Device, TensorData, activation,
        module::linear as ref_linear,
    },
};
use std::sync::Arc;

fn test_device() -> Device {
    #[cfg(all(target_vendor = "apple", feature = "metal"))]
    {
        burn_dispatch::DispatchDevice::Cube(cubecl::Device::Metal(Default::default())).into()
    }
    #[cfg(not(all(target_vendor = "apple", feature = "metal")))]
    {
        Device::default()
    }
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
fn projection_from_swapped_slab_uses_gate_rows_first() {
    let dev = test_device();
    let values = [0.0f32, 1., 2., 3., 4., 5., 6., 7., 8.];
    let bytes: Vec<u8> = values.into_iter().flat_map(f32::to_ne_bytes).collect();
    let mut builder = SlabBuilder::new(None, Arc::new(bytes));
    builder.push(0, 4);
    let dst = builder.push_swapped_halves(4, 32);
    let seed = Tensor::<1>::from_data([0f32], &dev);
    let proj = builder.finish().load_col_linear(&seed, 2, 4, 4, dst, 32, None);
    let x = Tensor::<2>::from_data([[1f32, 0.]], &dev);
    let result = apply_linear(&proj, x).into_data().try_to_vec::<f32>().unwrap();
    assert_eq!(result, [5., 7., 1., 3.]);
}

fn ref_swiglu(x: Tensor<2>) -> Tensor<2> {
    let [rows, two_w] = x.dims();
    let w = two_w / 2;
    let dt = x.dtype();
    let gate = x.clone().slice([0..rows, 0..w]).cast(DType::F32);
    let up = x.slice([0..rows, w..two_w]);
    activation::silu(gate).cast(dt) * up
}

#[test]
fn matches_reference_across_dtypes_layouts_and_odd_shapes() {
    let dev = test_device();
    for layout in [LinearLayout::Col, LinearLayout::Row] {
        for has_bias in [true, false] {
            let cfg = LinearConfig::new(70, 50)
                .with_bias(has_bias)
                .with_layout(layout);
            let layer = cfg.init(&dev);
            let x_f32 = seeded([37, 70], 11, &dev);

            let expected = ref_linear(
                x_f32.clone(),
                layer.weight.val(),
                layer.bias.as_ref().map(|b| b.val()),
            )
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

            for (dtype, tol) in [(DType::F32, 1e-4f32), (DType::F16, 2e-2), (DType::BF16, 8e-2)]
            {
                let got = apply_linear(&layer, x_f32.clone().cast(dtype))
                    .cast(DType::F32)
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap();
                let err = max_abs_diff(&got, &expected);
                assert!(
                    err < tol,
                    "layout={layout:?} bias={has_bias} dtype={dtype:?}: max_abs={err} >= {tol}"
                );
            }
        }
    }
}

#[test]
fn supports_1d_3d_sliced_inputs_and_fusion_stream_chaining() {
    let dev = test_device();
    let layer = LinearConfig::new(64, 48)
        .with_bias(true)
        .with_layout(LinearLayout::Col)
        .init(&dev);

    // 1D input
    let x1 = seeded([64], 21, &dev).cast(DType::BF16);
    let y1 = apply_linear(&layer, x1.clone()).cast(DType::F32);
    let r1 = ref_linear(
        x1.cast(DType::F32),
        layer.weight.val(),
        layer.bias.as_ref().map(|b| b.val()),
    );
    assert!(
        max_abs_diff(
            &y1.into_data().try_to_vec::<f32>().unwrap(),
            &r1.into_data().try_to_vec::<f32>().unwrap(),
        ) < 8e-2
    );

    // 3D sliced non-zero-offset input chained with upstream SiLU and downstream residual add
    let base = seeded([2, 20, 64], 31, &dev).cast(DType::BF16);
    let res = seeded([2, 13, 48], 41, &dev).cast(DType::BF16);
    let sliced = base.slice([0..2, 3..16, 0..64]);

    let act_in = activation::silu(sliced.clone().cast(DType::F32)).cast(DType::BF16);
    let fused_out = (apply_linear(&layer, act_in.clone()) + res.clone()) * 0.5;

    let ref_out = (ref_linear(
        act_in.cast(DType::F32),
        layer.weight.val().cast(DType::BF16).cast(DType::F32),
        layer.bias.as_ref().map(|b| b.val().cast(DType::BF16).cast(DType::F32)),
    ) + res.cast(DType::F32))
        * 0.5;

    let err = max_abs_diff(
        &fused_out.cast(DType::F32).into_data().try_to_vec::<f32>().unwrap(),
        &ref_out.into_data().try_to_vec::<f32>().unwrap(),
    );
    assert!(err < 6e-2, "3D fused chain max_abs={err}");
}

#[test]
fn gguf_qlinear_matches_host_dequant_across_q4k_q5k_q6k_and_batch_sizes() {
    let dev = test_device();
    let n = 38usize;
    let k = 512usize; // 2 super-blocks (or 16 32-elem blocks) per row
    for (gguf_ty, bs, bbytes) in [
        (6u32, 32usize, 22usize),
        (8, 32, 34),
        (10, 256, 84),
        (11, 256, 110),
        (12, 256, 144),
        (13, 256, 176),
        (14, 256, 210),
    ] {
        let num_blk = (n * k) / bs;
        let mut raw = vec![0u8; num_blk * bbytes];
        let mut st = 0x1234_5678_9ABC_DEF0u64 ^ (gguf_ty as u64);
        for sb in 0..num_blk {
            let blk = &mut raw[sb * bbytes..(sb + 1) * bbytes];
            for byte in blk.iter_mut() {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                *byte = (st & 0xFF) as u8;
            }
            let d_bits = half::f16::from_f32(0.0005).to_le_bytes();
            let dm_bits = half::f16::from_f32(0.004).to_le_bytes();
            match gguf_ty {
                6 | 8 => blk[0..2].copy_from_slice(&d_bits),
                10 => {
                    blk[80..82].copy_from_slice(&d_bits);
                    blk[82..84].copy_from_slice(&dm_bits);
                }
                11 => blk[108..110].copy_from_slice(&d_bits),
                14 => blk[208..210].copy_from_slice(&d_bits),
                _ => {
                    blk[0..2].copy_from_slice(&d_bits);
                    blk[2..4].copy_from_slice(&dm_bits);
                }
            }
        }
        let raw_arc: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(raw);
        let mut sb_builder = SlabBuilder::new(None, raw_arc.clone());
        let dst_off = sb_builder.push(0, num_blk * bbytes);
        let resident = sb_builder.finish();

        let src_stream = QuantWeightSource {
            bytes: raw_arc,
            nocache_file: None,
            offset: 0,
            len: num_blk * bbytes,
            gguf_ty,
            out_features: n,
            in_features: k,
            resident_slab: None,
            staging: Default::default(),
        };
        let src_resident = src_stream.clone().with_resident_slab(resident, dst_off);

        let w_f32 = Tensor::<2>::from_data(
            TensorData::new(crate::gguf::dequantize_f32(src_stream.bytes.as_ref().as_ref(), gguf_ty).unwrap(), [n, k]),
            &dev,
        )
        .transpose();
        let bias_f32 = seeded([n], 77, &dev);

        for src in [&src_stream, &src_resident] {
            for m in [1usize, 4, 19, 32, 96, 192] {
                let x_f32 = seeded([m, k], 88 + m as u64, &dev);
                for (dtype, tol) in [(DType::F32, 1e-4f32), (DType::BF16, 1.5e-2)] {
                    let got = gguf_qlinear_optional(
                        x_f32.clone().cast(dtype),
                        src.clone(),
                        Some(bias_f32.clone().cast(dtype)),
                    )
                    .cast(DType::F32)
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap();

                    let w_ref = if dtype == DType::BF16 && m > 64 {
                        w_f32.clone().cast(DType::BF16).cast(DType::F32)
                    } else {
                        w_f32.clone()
                    };
                    let expected = ref_linear(
                        x_f32.clone().cast(dtype).cast(DType::F32),
                        w_ref,
                        Some(bias_f32.clone().cast(dtype).cast(DType::F32)),
                    )
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap();

                    let err = got
                        .iter()
                        .zip(&expected)
                        .map(|(x, y)| (x - y).abs() / y.abs().max(1.0))
                        .fold(0.0f32, f32::max);
                    assert!(
                        err < tol,
                        "ty={gguf_ty} resident={} m={m} dtype={dtype:?}: max_rel={err} >= {tol}",
                        src.resident_slab.is_some()
                    );
                }
            }
        }
    }
}

#[test]
fn fused_gemm_epilogues_match_reference() {
    let dev = test_device();
    // Fused `F32 × F16w` SwiGLU (`VitBlock` `ff.w1` with bias) and LayerScale residual (`64x64` & `64x128`)
    for m_rows in [73usize, 160usize] {
        let k_dim = 256usize;
        let n_dim = 256usize;
        let x_vit = seeded([m_rows, k_dim], 530 + m_rows as u64, &dev) * 0.25;
        let res_vit = seeded([m_rows, n_dim], 531 + m_rows as u64, &dev);
        let scale_vit = seeded([n_dim], 532, &dev);
        let w_sw_py = Tensor::<2>::from_data(
            (seeded([2 * n_dim, k_dim], 533, &dev) * 0.1)
                .cast(DType::F16)
                .into_data(),
            &dev,
        );
        let b_sw = seeded([2 * n_dim], 534, &dev) * 0.1;
        let w1_lin = Linear {
            weight: Param::from_tensor(w_sw_py.transpose()),
            bias: Some(Param::from_tensor(b_sw)),
        };
        let got_w1 = apply_linear_swiglu(&w1_lin, x_vit.clone())
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let ref_w1 = ref_swiglu(apply_linear(&w1_lin, x_vit.clone()))
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(
            max_abs_diff(&got_w1, &ref_w1) < 2e-3,
            "f16w swiglu m={m_rows} mismatch"
        );

        let w_ls_py = Tensor::<2>::from_data(
            (seeded([n_dim, k_dim], 535, &dev) * 0.1)
                .cast(DType::F16)
                .into_data(),
            &dev,
        );
        let b_ls = seeded([n_dim], 536, &dev) * 0.1;
        let w2_lin = Linear {
            weight: Param::from_tensor(w_ls_py.transpose()),
            bias: Some(Param::from_tensor(b_ls)),
        };
        let got_ls = apply_linear_layerscale_residual(
            &w2_lin,
            x_vit.clone(),
            res_vit.clone(),
            scale_vit.clone(),
        )
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
        let ref_ls = (res_vit + apply_linear(&w2_lin, x_vit) * scale_vit.reshape([1, n_dim]))
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(
            max_abs_diff(&got_ls, &ref_ls) < 2e-3,
            "f16w layerscale m={m_rows} mismatch"
        );
    }

    // Fused `BF16` and `F16` multi-segment AdaLN gated residual (`64x64` & `64x128`)
    for (dt, tol) in [(DType::BF16, 2e-2f32), (DType::F16, 5e-3f32)] {
        for m_rows in [96usize, 160usize] {
            let (k_dim, n_dim) = (256usize, 256usize);
            let x_in = (seeded([m_rows, k_dim], 540 + m_rows as u64, &dev) * 0.2).cast(dt);
            let res_in = seeded([m_rows, n_dim], 541 + m_rows as u64, &dev).cast(dt);
            let m_ad = seeded([6, 6, n_dim], 542, &dev).cast(dt);
            let w_py = Tensor::<2>::from_data(
                (seeded([n_dim, k_dim], 543, &dev) * 0.1)
                    .cast(dt)
                    .into_data(),
                &dev,
            );
            let lin_g = Linear {
                weight: Param::from_tensor(w_py.transpose()),
                bias: None,
            };
            let segs = [(0usize, 17usize, 0usize), (17, 55, 2), (55, m_rows, 5)];
            let got_gt = apply_linear_residual_gated(
                &lin_g,
                x_in.clone(),
                res_in.clone(),
                &m_ad,
                &segs,
                2,
            )
            .cast(DType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
            let proj = apply_linear(&lin_g, x_in);
            let mut ref_parts = Vec::new();
            for (st, en, rw) in segs {
                let g = m_ad
                    .clone()
                    .slice([rw..rw + 1, 2..3, 0..n_dim])
                    .reshape([1, n_dim]);
                ref_parts.push(
                    (res_in.clone().slice([st..en, 0..n_dim]).cast(DType::F32)
                        + proj.clone().slice([st..en, 0..n_dim]).cast(DType::F32)
                            * g.cast(DType::F32))
                    .cast(dt),
                );
            }
            let ref_gt = Tensor::cat(ref_parts, 0)
                .cast(DType::F32)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            assert!(
                max_abs_diff(&got_gt, &ref_gt) < tol,
                "gated residual dt={dt:?} m={m_rows} mismatch"
            );
        }
    }

}

#[test]
fn ozaki_f32_large_gemm_and_direct_upload_match_reference() {
    let dev = test_device();
    let cfg = LinearConfig::new(320, 288)
        .with_bias(true)
        .with_layout(LinearLayout::Col);
    let layer = cfg.init(&dev);
    let x = seeded([300, 320], 601, &dev);
    let got = apply_linear(&layer, x.clone())
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    let expected = ref_linear(
        x.clone(),
        layer.weight.val(),
        layer.bias.as_ref().map(|b| b.val()),
    )
    .into_data()
    .try_to_vec::<f32>()
    .unwrap();
    let err = max_abs_diff(&got, &expected);
    assert!(err < 5e-4, "ozaki3 f32 max_abs={err}");

    let w_py = layer.weight.val().transpose().into_data();
    let b_py = layer.bias.as_ref().unwrap().val().into_data();
    let mut combined = Vec::new();
    let w_len = w_py.as_bytes().len();
    let b_len = b_py.as_bytes().len();
    combined.extend_from_slice(w_py.as_bytes());
    combined.extend_from_slice(b_py.as_bytes());
    let arc_bytes: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(combined);
    let seed = Tensor::<1>::zeros([1], &dev);
    let uploaded = load_col_linear_from_arc(
        &seed,
        320,
        288,
        arc_bytes,
        0,
        w_len,
        Some((&seed, w_len, b_len)),
    );
    let got_up = apply_linear(&uploaded, x.clone())
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    assert!(max_abs_diff(&got_up, &expected) < 5e-4);

    let w_bf16_py = layer.weight.val().cast(DType::BF16).transpose().into_data();
    let norm_f32 = seeded([288], 602, &dev);
    let norm_bytes = norm_f32.clone().into_data();
    let mut file_blob = vec![0u8; 64];
    let w_src = file_blob.len();
    file_blob.extend_from_slice(w_bf16_py.as_bytes());
    let b_src = file_blob.len();
    file_blob.extend_from_slice(b_py.as_bytes());
    let n_src = file_blob.len();
    file_blob.extend_from_slice(norm_bytes.as_bytes());

    let arc_blob: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(file_blob);
    let mut builder = SlabBuilder::new(None, arc_blob.clone());
    let w_dst = builder.push(w_src, w_bf16_py.as_bytes().len());
    let b_dst = builder.push(b_src, b_len);
    let n_dst = builder.push(n_src, norm_bytes.as_bytes().len());
    let slab = builder.finish();

    let seed_bf16 = Tensor::<1>::zeros([1], &dev).cast(DType::BF16);
    let slab_lin = slab.load_col_linear(
        &seed_bf16,
        320,
        288,
        w_src,
        w_dst,
        w_bf16_py.as_bytes().len(),
        Some((&seed, b_src, b_dst, b_len)),
    );
    let slab_norm = slab.tensor_1d(&seed, n_src, n_dst, norm_bytes.as_bytes().len(), 288);
    let got_slab = (apply_linear(&slab_lin, x.clone().cast(DType::BF16)).cast(DType::F32)
        * slab_norm.clone().reshape([1, 288]))
    .into_data()
    .try_to_vec::<f32>()
    .unwrap();
    let ref_slab = (ref_linear(
        x.clone().cast(DType::BF16).cast(DType::F32),
        layer.weight.val().cast(DType::BF16).cast(DType::F32),
        Some(layer.bias.as_ref().unwrap().val()),
    ) * norm_f32.reshape([1, 288]))
    .into_data()
    .try_to_vec::<f32>()
    .unwrap();
    assert!(max_abs_diff(&got_slab, &ref_slab) < 5e-2);

    // StorageModePrivate slab test
    {
        let rg = WeightResidencyGroup::new();
        let mut multi_blob = vec![0u8; 128];
        let mut multi_srcs = Vec::with_capacity(5);
        let mut ref_weights = Vec::with_capacity(5);
        for idx in 0..5usize {
            let w_orig = (seeded([288, 320], 650 + idx as u64, &dev) * 0.1).cast(DType::BF16);
            let src = multi_blob.len();
            if idx == 3 {
                let first = w_orig.clone().slice([0..144, 0..320]).into_data();
                let second = w_orig.clone().slice([144..288, 0..320]).into_data();
                multi_blob.extend_from_slice(second.as_bytes());
                multi_blob.extend_from_slice(first.as_bytes());
            } else {
                let raw = w_orig.clone().into_data();
                multi_blob.extend_from_slice(raw.as_bytes());
            }
            multi_srcs.push(src);
            ref_weights.push(w_orig.transpose());
        }
        let w_bytes = 288 * 320 * 2;
        let arc_multi: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(multi_blob);
        let mut priv_builder = SlabBuilder::new(None, arc_multi)
            .with_residency(Some(rg.clone()))
            .with_private_gpu(true);
        let mut multi_dsts = Vec::with_capacity(5);
        for (idx, &src) in multi_srcs.iter().enumerate() {
            let dst = if idx == 3 {
                priv_builder.push_swapped_halves(src, w_bytes)
            } else {
                priv_builder.push(src, w_bytes)
            };
            multi_dsts.push(dst);
        }
        let priv_slab = priv_builder.finish();
        let priv_lins: Vec<Linear> = (0..5)
            .map(|idx| {
                priv_slab.load_col_linear(
                    &seed_bf16,
                    320,
                    288,
                    multi_srcs[idx],
                    multi_dsts[idx],
                    w_bytes,
                    None,
                )
            })
            .collect();

        for (idx, priv_lin) in priv_lins.iter().enumerate() {
            let got_priv_bf16 = apply_linear(priv_lin, x.clone().cast(DType::BF16))
                .cast(DType::F32)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            if idx == 0 {
                rg.activate();
            }
            let ref_priv_bf16 = ref_linear(
                x.clone().cast(DType::BF16).cast(DType::F32),
                ref_weights[idx].clone().cast(DType::F32),
                None,
            )
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
            assert!(
                max_abs_diff(&got_priv_bf16, &ref_priv_bf16) < 5e-2,
                "private multi-slice idx={idx} bf16 mismatch"
            );

            let got_priv_f32 = apply_linear(priv_lin, x.clone())
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let ref_priv_f32 = ref_linear(
                x.clone(),
                ref_weights[idx].clone().cast(DType::F32),
                None,
            )
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
            assert!(
                max_abs_diff(&got_priv_f32, &ref_priv_f32) < 5e-4,
                "private multi-slice idx={idx} f32 mismatch"
            );
        }
        rg.release_locks();
        drop(priv_lins);
        drop(priv_slab);
        drop(rg);
    }

    // Native BF16 / F16 weight + F32 input fast paths
    for w_dt in [DType::BF16, DType::F16] {
        for col_layout in [true, false] {
            let w_base = seeded([320, 288], 701, &dev).cast(w_dt);
            let w_typed = if col_layout {
                let py = Tensor::<2>::from_data(w_base.transpose().into_data(), &dev);
                Param::from_tensor(py.transpose())
            } else {
                Param::from_tensor(Tensor::<2>::from_data(w_base.into_data(), &dev))
            };
            let b_typed = Param::from_tensor(seeded([288], 702, &dev).cast(w_dt));
            let mixed_lin = Linear {
                weight: w_typed,
                bias: Some(b_typed),
            };
            for m_rows in [2usize, 96usize] {
                let x_in = seeded([m_rows, 320], 710 + m_rows as u64, &dev);
                let got_m = apply_linear(&mixed_lin, x_in.clone())
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap();
                let exp_m = ref_linear(
                    x_in,
                    mixed_lin.weight.val().cast(DType::F32),
                    mixed_lin.bias.as_ref().map(|b| b.val().cast(DType::F32)),
                )
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
                let tol = if w_dt == DType::F16 { 5e-3 } else { 5e-4 };
                let err_m = max_abs_diff(&got_m, &exp_m);
                assert!(
                    err_m < tol,
                    "w_dt={w_dt:?} col={col_layout} m={m_rows}: max_abs={err_m} >= {tol}"
                );
            }
        }
    }
}

#[test]
fn fused_linear_swiglu_no_bias_matches_split_across_dtypes_layouts_and_odd_shapes() {
    let dev = test_device();
    for layout in [LinearLayout::Col, LinearLayout::Row] {
        for (d_in, width, m_rows) in [(128usize, 192usize, 128usize), (160, 144, 73)] {
            let base_cfg = LinearConfig::new(d_in, 2 * width)
                .with_bias(false)
                .with_layout(layout);
            let base_layer = base_cfg.init(&dev);
            let x_f32 = seeded([m_rows, d_in], 811 + m_rows as u64, &dev) * 0.25;
            for (dt, tol) in [(DType::BF16, 2e-2f32), (DType::F16, 5e-3), (DType::F32, 1e-4)] {
                let w_dt = if matches!(layout, LinearLayout::Col) {
                    let py = Tensor::<2>::from_data(
                        base_layer.weight.val().cast(dt).transpose().into_data(),
                        &dev,
                    );
                    Param::from_tensor(py.transpose())
                } else {
                    Param::from_tensor(Tensor::<2>::from_data(
                        base_layer.weight.val().cast(dt).into_data(),
                        &dev,
                    ))
                };
                let layer_dt = Linear {
                    weight: w_dt,
                    bias: None,
                };
                let x_dt = x_f32.clone().cast(dt);
                let got = apply_linear_swiglu_no_bias(&layer_dt, x_dt.clone())
                    .cast(DType::F32)
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap();
                let split = ref_swiglu(apply_linear(&layer_dt, x_dt))
                    .cast(DType::F32)
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap();
                let err = max_abs_diff(&got, &split);
                assert!(
                    err < tol,
                    "fused_linear_swiglu layout={layout:?} dt={dt:?} shape=[{m_rows},{d_in}]->{width}: max_abs={err} >= {tol}"
                );
            }
        }
    }
}

#[test]
fn zero_copy_mmap_slab_unaligned_offsets_128x64_and_forced_fallback_match() {
    let dev = test_device();
    let tmp_path = std::env::temp_dir().join(format!(
        "neptune_zc_slab_test_{}_{}.bin",
        std::process::id(),
        8841u32
    ));
    let mut raw_file = vec![0u8; 131_072];

    let (m, d_in, d_out) = (73usize, 160usize, 128usize);
    let w_f32_host = seeded([d_out, d_in], 9901, &dev) * 0.25;
    let x_f32 = seeded([m, d_in], 9902, &dev) * 0.25;

    let off_bf16 = 72usize;
    let bytes_bf16 = w_f32_host.clone().cast(DType::BF16).into_data();
    let b_bf16 = bytes_bf16.as_bytes();
    raw_file[off_bf16..off_bf16 + b_bf16.len()].copy_from_slice(b_bf16);

    let off_f16 = 65_536 + 176;
    let bytes_f16 = w_f32_host.clone().cast(DType::F16).into_data();
    let b_f16 = bytes_f16.as_bytes();
    raw_file[off_f16..off_f16 + b_f16.len()].copy_from_slice(b_f16);

    std::fs::write(&tmp_path, &raw_file).unwrap();

    let rg = WeightResidencyGroup::new();
    if let Some(zc) = SharedWeightSlab::try_from_mmap_file(&tmp_path, 1 << 20, Some(rg.clone())) {
        rg.activate();
        assert!(zc.can_slice(off_bf16, b_bf16.len(), 2));
        assert!(zc.can_slice(off_f16, b_f16.len(), 2));

        let seed_bf16 = Tensor::<1>::zeros([1], &dev).cast(DType::BF16);
        let seed_f16 = Tensor::<1>::zeros([1], &dev).cast(DType::F16);

        let w_zc_bf16 = zc.tensor_2d(&seed_bf16, off_bf16, off_bf16, b_bf16.len(), d_out, d_in);
        let lin_zc_bf16 = Linear {
            weight: Param::from_tensor(w_zc_bf16.transpose()),
            bias: None,
        };
        let ref_bf16 = Linear {
            weight: Param::from_tensor(Tensor::<2>::from_data(bytes_bf16, &dev).transpose()),
            bias: None,
        };
        let x_bf16 = x_f32.clone().cast(DType::BF16);
        let got_bf16 = apply_linear(&lin_zc_bf16, x_bf16.clone())
            .cast(DType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let exp_bf16 = apply_linear(&ref_bf16, x_bf16.clone())
            .cast(DType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(got_bf16, exp_bf16, "zero-copy BF16 offset=72 mismatch");

        let w_zc_f16 = zc.tensor_2d(&seed_f16, off_f16, off_f16, b_f16.len(), d_out, d_in);
        let lin_zc_f16 = Linear {
            weight: Param::from_tensor(w_zc_f16.transpose()),
            bias: None,
        };
        let ref_f16 = Linear {
            weight: Param::from_tensor(
                Tensor::<2>::from_data(bytes_f16, (&dev, DType::F16)).transpose(),
            ),
            bias: None,
        };
        let got_f16w = apply_linear(&lin_zc_f16, x_f32.clone())
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let exp_f16w = apply_linear(&ref_f16, x_f32.clone())
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(got_f16w, exp_f16w, "zero-copy F16w->F32 offset=176 mismatch");

        unsafe {
            std::env::set_var("MINIMAX_FORCE_LINEAR_FALLBACK", "1");
        }
        let got_fb = apply_linear(&lin_zc_bf16, x_bf16)
            .cast(DType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        unsafe {
            std::env::remove_var("MINIMAX_FORCE_LINEAR_FALLBACK");
        }
        assert!(
            max_abs_diff(&got_fb, &exp_bf16) < 2e-2,
            "forced fallback on zero-copy slice failed"
        );

        drop(lin_zc_bf16);
        drop(lin_zc_f16);
        rg.release_locks();
        drop(rg);
        drop(zc);
    }
    let _ = std::fs::remove_file(&tmp_path);

    let (m_big, k_big, n_big) = (260usize, 8192usize, 320usize);
    let x_big = (seeded([m_big, k_big], 9910, &dev) * 0.05).cast(DType::BF16);
    let w_big = (seeded([n_big, k_big], 9911, &dev) * 0.05).cast(DType::BF16);
    let lin_big = Linear {
        weight: Param::from_tensor(w_big.clone().transpose()),
        bias: None,
    };
    let got_128x64 = apply_linear(&lin_big, x_big.clone())
        .cast(DType::F32)
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    let ref_128x64 = x_big
        .cast(DType::F32)
        .matmul(w_big.cast(DType::F32).transpose())
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    assert!(
        max_abs_diff(&got_128x64, &ref_128x64) < 2e-2,
        "128x64 BF16 MPP mismatch"
    );
}

#[cfg(all(target_vendor = "apple", feature = "metal"))]
#[test]
fn concurrent_gguf_sequences_read_their_own_weights() {
    // Eight streamed Q8_0 projections wrap the four upload slots twice.
    let start = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        for session in 0u8..2 {
            let start = &start;
            scope.spawn(move || {
                start.wait();
                let dev = test_device();
                let x = Tensor::<2>::ones([1, 256], (&dev, DType::F32));
                let mut weights = Vec::new();
                for index in 0..8 {
                    let mut block = [1 + session * 8 + index; 34];
                    block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
                    let raw = block.repeat(8 * 8);
                    weights.push(QuantWeightSource {
                        len: raw.len(),
                        bytes: Arc::new(raw),
                        nocache_file: None,
                        offset: 0,
                        gguf_ty: 8,
                        out_features: 8,
                        in_features: 256,
                        resident_slab: None,
                        staging: Default::default(),
                    });
                }
                QuantWeightSource::prefetch_sequence(&mut weights);
                let outputs: Vec<_> = weights.into_iter()
                    .map(|w| gguf_qlinear_optional(x.clone(), w, None))
                    .collect();
                for (index, y) in outputs.into_iter().enumerate() {
                    let expected = 256.0 * (1 + usize::from(session) * 8 + index) as f32;
                    assert_eq!(y.into_data().try_to_vec::<f32>().unwrap(), vec![expected; 8]);
                }
            });
        }
    });
}
