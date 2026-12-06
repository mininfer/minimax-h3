use super::{
    LinearAdaLnGateParams, LinearParams, MPP_LINEAR_MSL, PrecompiledMslKernel, SRC_TAG_MPP_GEMM,
    SplitParams, dtype_index, ensure_contig, input_2d_stride, pod_to_meta,
    slab_dma::{lookup_unaligned_elem_rem, materialize_external_weight_if_needed},
    supports_metal4, weight_layout,
};
use burn::tensor::{DType, Shape};
use burn_cubecl::{
    kernel::{cast, into_contiguous},
    ops::numeric::empty_device_contiguous_dtype,
    tensor::CubeTensor,
};
use cubecl::{
    client::Client, ir::attributes::BufferIOAttr, prelude::CubeCount, server::KernelArguments,
};

const MPP_PIPELINES_64X64: [[&str; 2]; 3] = [
    ["mpp_bf16_row", "mpp_bf16_col"],
    ["mpp_f16_row", "mpp_f16_col"],
    ["mpp_f32_row", "mpp_f32_col"],
];

const MPP_PIPELINES_64X128: [[&str; 2]; 3] = [
    ["mpp_bf16_row_64x128", "mpp_bf16_col_64x128"],
    ["mpp_f16_row_64x128", "mpp_f16_col_64x128"],
    ["mpp_f32_row_64x128", "mpp_f32_col_64x128"],
];

const MPP_PIPELINES_128X64: [[&str; 2]; 3] = [
    ["mpp_bf16_row_128x64", "mpp_bf16_col_128x64"],
    ["mpp_f16_row_128x64", "mpp_f16_col_128x64"],
    ["mpp_f32_row_128x64", "mpp_f32_col_128x64"],
];

const MPP_SWIGLU_PIPELINES: [[&str; 2]; 3] = [
    ["mpp_swiglu_bf16_row", "mpp_swiglu_bf16_col"],
    ["mpp_swiglu_f16_row", "mpp_swiglu_f16_col"],
    ["mpp_swiglu_f32_row", "mpp_swiglu_f32_col"],
];

#[inline]
fn mpp_kernel(entrypoint: &'static str, threads: u32) -> Box<PrecompiledMslKernel> {
    Box::new(PrecompiledMslKernel {
        source_tag: SRC_TAG_MPP_GEMM,
        source: MPP_LINEAR_MSL,
        entrypoint,
        threads,
    })
}

#[inline]
fn group_m_hint_for_n(n: usize) -> u32 {
    if n >= 8192 { 1 } else { 0 }
}

/// Attempts to execute `output = input @ weight (+ bias)` on Metal 4 `MPP` (`matmul2d`) directly
/// on `CubeCL`'s active `MetalStream` without host synchronization.
pub(crate) fn try_launch_metal4_linear(
    input: &CubeTensor,
    weight: &CubeTensor,
    bias: Option<&CubeTensor>,
    out_shape: Shape,
) -> Option<CubeTensor> {
    if !matches!(input.device, cubecl::Device::Metal(_)) || !supports_metal4() {
        return None;
    }
    let dt_idx = dtype_index(input.dtype)?;

    let in_dims = input.meta.shape();
    let w_dims = weight.meta.shape();
    if in_dims.is_empty() || w_dims.len() != 2 {
        return None;
    }
    let k = in_dims[in_dims.len() - 1];
    let n = w_dims[1];
    if w_dims[0] != k || k == 0 {
        return None;
    }
    let m: usize = in_dims[..in_dims.len() - 1].iter().product();

    let client: Client = input.client.clone();
    if m == 0 || n == 0 {
        return Some(empty_device_contiguous_dtype(
            client,
            input.device.clone(),
            out_shape,
            input.dtype,
        ));
    }

    let f16_weight_f32_in = input.dtype == DType::F32 && weight.dtype == DType::F16;
    let bf16_weight_f32_in = input.dtype == DType::F32 && weight.dtype == DType::BF16;
    let w_cast;
    let w_ref = if weight.dtype == input.dtype || f16_weight_f32_in || bf16_weight_f32_in {
        weight
    } else {
        let w_mat = materialize_external_weight_if_needed(weight.clone());
        w_cast = cast(w_mat, input.dtype);
        &w_cast
    };

    let b_cast;
    let b_ref = match bias {
        Some(b) if b.dtype == input.dtype => Some(b),
        Some(b) => {
            b_cast = cast(b.clone(), input.dtype);
            Some(&b_cast)
        }
        None => None,
    };

    let a_contig;
    let (a_tensor, lda) = match input_2d_stride(input.meta.shape(), input.meta.strides()) {
        Some(lda) => (input, lda),
        None => {
            a_contig = into_contiguous(input.clone());
            (
                &a_contig,
                input_2d_stride(a_contig.meta.shape(), a_contig.meta.strides())?,
            )
        }
    };

    let w_contig;
    let (w_tensor, transpose_b, ldb) = match weight_layout(w_ref.meta.shape(), w_ref.meta.strides())
    {
        Some((tb, ldb)) => (w_ref, tb, ldb),
        None => {
            let w_mat = materialize_external_weight_if_needed(w_ref.clone());
            w_contig = into_contiguous(w_mat);
            let (tb, ldb) = weight_layout(w_contig.meta.shape(), w_contig.meta.strides())?;
            (&w_contig, tb, ldb)
        }
    };

    let b_contig;
    let (b_tensor_opt, stride_bias) = match b_ref {
        Some(b) => {
            if b.meta.num_elements() != n {
                return None;
            }
            let sb = *b.meta.strides().last().unwrap_or(&1);
            if sb == 0 && n > 1 {
                b_contig = into_contiguous(b.clone());
                (Some(&b_contig), 1usize)
            } else {
                (Some(b), sb.max(1))
            }
        }
        None => (None, 1usize),
    };

    let b_elem_rem = lookup_unaligned_elem_rem(&client, &w_tensor.handle, w_tensor.dtype.size());
    let allow_wide = std::env::var_os("MINIMAX_LINEAR_64X64").is_none();
    let want_128x64 = allow_wide
        && std::env::var_os("MINIMAX_LINEAR_128X64").is_some()
        && m >= 256
        && n >= 256
        && k >= 8192
        && k > n;
    let want_64x128 = allow_wide && m >= 128 && n >= 256 && k >= 256;

    let use_gemv_w_f32 = (bf16_weight_f32_in || f16_weight_f32_in)
        && transpose_b
        && m <= 8
        && k.is_multiple_of(4)
        && n.div_ceil(8) <= 65_535;
    let use_ozaki = !f16_weight_f32_in
        && !bf16_weight_f32_in
        && dt_idx == 2
        && b_elem_rem == 0
        && m >= 256
        && n >= 256
        && k >= 256;

    let out = empty_device_contiguous_dtype(
        client.clone(),
        input.device.clone(),
        out_shape,
        input.dtype,
    );
    let bias_handle = b_tensor_opt
        .map(|b| b.handle.clone())
        .unwrap_or_else(|| a_tensor.handle.clone());

    let params = LinearParams {
        m: m as u32,
        n: n as u32,
        k: k as u32,
        lda: lda as u32,
        ldb: ldb as u32,
        ldc: n as u32,
        stride_bias: stride_bias as u32,
        has_bias: u32::from(b_tensor_opt.is_some()),
        b_elem_rem,
        _pad0: group_m_hint_for_n(n),
    };

    if use_gemv_w_f32 {
        let ep = if bf16_weight_f32_in {
            "gemv_bf16w_f32_col"
        } else {
            "gemv_f16w_f32_col"
        };
        let args = KernelArguments::new()
            .with_buffer_io(a_tensor.handle.clone().binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(w_tensor.handle.clone().binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(bias_handle.binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(out.handle.clone().binding(), BufferIOAttr::ReadWrite)
            .with_info(pod_to_meta(&params));
        client.launch(
            mpp_kernel(ep, 256),
            CubeCount::Static(n.div_ceil(8) as u32, 1, 1),
            args,
        );
    } else if bf16_weight_f32_in {
        let a_bytes = m.checked_mul(k)?.checked_mul(2)?;
        let a0 = client.empty(a_bytes);
        let a1 = client.empty(a_bytes);
        let groups = (m * k).div_ceil(256);
        let gx = groups.min(65_535);
        let gy = groups.div_ceil(65_535);
        if gy > 65_535 || n.div_ceil(64) > 65_535 || m.div_ceil(64) > 65_535 {
            return None;
        }
        let sp = SplitParams {
            rows: m as u32,
            cols: k as u32,
            ld_src: lda as u32,
            grid_x: gx as u32,
        };
        let split_args = KernelArguments::new()
            .with_buffer_io(a_tensor.handle.clone().binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(a0.clone().binding(), BufferIOAttr::ReadWrite)
            .with_buffer_io(a1.clone().binding(), BufferIOAttr::ReadWrite)
            .with_info(pod_to_meta(&sp));
        client.launch(
            mpp_kernel("split_f32_to_bf16_2d", 256),
            CubeCount::Static(gx as u32, gy as u32, 1),
            split_args,
        );

        let ep = if transpose_b {
            "mpp_bf16w_f32_col"
        } else {
            "mpp_bf16w_f32_row"
        };
        let mm_args = KernelArguments::new()
            .with_buffer_io(a0.binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(a1.binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(w_tensor.handle.clone().binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(bias_handle.binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(out.handle.clone().binding(), BufferIOAttr::ReadWrite)
            .with_info(pod_to_meta(&params));
        client.launch(
            mpp_kernel(ep, 128),
            CubeCount::Static(n.div_ceil(64) as u32, m.div_ceil(64) as u32, 1),
            mm_args,
        );
    } else if f16_weight_f32_in {
        let a_f16 = client.empty(m.checked_mul(k)?.checked_mul(2)?);
        let row_scales = client.empty(m.checked_mul(4)?);
        let gx = m.min(65_535);
        let gy = m.div_ceil(65_535);
        let (ep, bm, bn) = if want_128x64 {
            (
                if transpose_b {
                    "mpp_f16w_f32_col_128x64"
                } else {
                    "mpp_f16w_f32_row_128x64"
                },
                128usize,
                64usize,
            )
        } else if want_64x128 {
            (
                if transpose_b {
                    "mpp_f16w_f32_col_64x128"
                } else {
                    "mpp_f16w_f32_row_64x128"
                },
                64usize,
                128usize,
            )
        } else {
            (
                if transpose_b {
                    "mpp_f16w_f32_col"
                } else {
                    "mpp_f16w_f32_row"
                },
                64usize,
                64usize,
            )
        };
        if gy > 65_535 || n.div_ceil(bn) > 65_535 || m.div_ceil(bm) > 65_535 {
            return None;
        }
        let sp = SplitParams {
            rows: m as u32,
            cols: k as u32,
            ld_src: lda as u32,
            grid_x: gx as u32,
        };
        let cast_args = KernelArguments::new()
            .with_buffer_io(a_tensor.handle.clone().binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(a_f16.clone().binding(), BufferIOAttr::ReadWrite)
            .with_buffer_io(row_scales.clone().binding(), BufferIOAttr::ReadWrite)
            .with_info(pod_to_meta(&sp));
        client.launch(
            mpp_kernel("cast_f32_to_f16_rowscaled", 256),
            CubeCount::Static(gx as u32, gy as u32, 1),
            cast_args,
        );

        let mm_args = KernelArguments::new()
            .with_buffer_io(a_f16.binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(w_tensor.handle.clone().binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(row_scales.binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(bias_handle.binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(out.handle.clone().binding(), BufferIOAttr::ReadWrite)
            .with_info(pod_to_meta(&params));
        client.launch(
            mpp_kernel(ep, 128),
            CubeCount::Static(n.div_ceil(bn) as u32, m.div_ceil(bm) as u32, 1),
            mm_args,
        );
    } else if use_ozaki {
        let a_bytes = m.checked_mul(k)?.checked_mul(2)?;
        let b_bytes = n.checked_mul(k)?.checked_mul(2)?;
        if n.div_ceil(64) > 65_535 || m.div_ceil(64) > 65_535 {
            return None;
        }
        let a0 = client.empty(a_bytes);
        let a1 = client.empty(a_bytes);
        let b0 = client.empty(b_bytes);
        let b1 = client.empty(b_bytes);

        let groups_a = (m * k).div_ceil(256);
        let gx_a = groups_a.min(65_535);
        let gy_a = groups_a.div_ceil(65_535);
        let (b_rows, b_cols) = if transpose_b { (n, k) } else { (k, n) };
        let groups_b = (b_rows * b_cols).div_ceil(256);
        let gx_b = groups_b.min(65_535);
        let gy_b = groups_b.div_ceil(65_535);
        if gy_a > 65_535 || gy_b > 65_535 {
            return None;
        }

        let sp_a = SplitParams {
            rows: m as u32,
            cols: k as u32,
            ld_src: lda as u32,
            grid_x: gx_a as u32,
        };
        client.launch(
            mpp_kernel("split_f32_to_bf16_2d", 256),
            CubeCount::Static(gx_a as u32, gy_a as u32, 1),
            KernelArguments::new()
                .with_buffer_io(a_tensor.handle.clone().binding(), BufferIOAttr::ReadOnly)
                .with_buffer_io(a0.clone().binding(), BufferIOAttr::ReadWrite)
                .with_buffer_io(a1.clone().binding(), BufferIOAttr::ReadWrite)
                .with_info(pod_to_meta(&sp_a)),
        );

        let sp_b = SplitParams {
            rows: b_rows as u32,
            cols: b_cols as u32,
            ld_src: ldb as u32,
            grid_x: gx_b as u32,
        };
        client.launch(
            mpp_kernel("split_f32_to_bf16_2d", 256),
            CubeCount::Static(gx_b as u32, gy_b as u32, 1),
            KernelArguments::new()
                .with_buffer_io(w_tensor.handle.clone().binding(), BufferIOAttr::ReadOnly)
                .with_buffer_io(b0.clone().binding(), BufferIOAttr::ReadWrite)
                .with_buffer_io(b1.clone().binding(), BufferIOAttr::ReadWrite)
                .with_info(pod_to_meta(&sp_b)),
        );

        let ep = if transpose_b {
            "mpp_f32_ozaki3_col"
        } else {
            "mpp_f32_ozaki3_row"
        };
        client.launch(
            mpp_kernel(ep, 128),
            CubeCount::Static(n.div_ceil(64) as u32, m.div_ceil(64) as u32, 1),
            KernelArguments::new()
                .with_buffer_io(a0.binding(), BufferIOAttr::ReadOnly)
                .with_buffer_io(a1.binding(), BufferIOAttr::ReadOnly)
                .with_buffer_io(b0.binding(), BufferIOAttr::ReadOnly)
                .with_buffer_io(b1.binding(), BufferIOAttr::ReadOnly)
                .with_buffer_io(bias_handle.binding(), BufferIOAttr::ReadOnly)
                .with_buffer_io(out.handle.clone().binding(), BufferIOAttr::ReadWrite)
                .with_info(pod_to_meta(&params)),
        );
    } else {
        let (ep, tile_bm, tile_bn) = if want_128x64 {
            (MPP_PIPELINES_128X64[dt_idx][usize::from(transpose_b)], 128usize, 64usize)
        } else if want_64x128 {
            (MPP_PIPELINES_64X128[dt_idx][usize::from(transpose_b)], 64usize, 128usize)
        } else {
            (MPP_PIPELINES_64X64[dt_idx][usize::from(transpose_b)], 64usize, 64usize)
        };
        if n.div_ceil(tile_bn) > 65_535 || m.div_ceil(tile_bm) > 65_535 {
            return None;
        }
        let args = KernelArguments::new()
            .with_buffer_io(a_tensor.handle.clone().binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(w_tensor.handle.clone().binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(bias_handle.binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(out.handle.clone().binding(), BufferIOAttr::ReadWrite)
            .with_info(pod_to_meta(&params));
        client.launch(
            mpp_kernel(ep, 128),
            CubeCount::Static(
                n.div_ceil(tile_bn) as u32,
                m.div_ceil(tile_bm) as u32,
                1,
            ),
            args,
        );
    }

    Some(out)
}

/// Executes `SwiGLU(input @ weight (+ bias))` in a fused Metal 4 `MPP` GEMM epilogue (`[M, K] -> [M, N/2]`),
/// supporting both homogeneous bias-free `{BF16, F16, F32}` projections and mixed-precision `F32` input
/// against `F16` `ColLayout` weights with optional `F32` bias.
pub(crate) fn try_launch_metal4_linear_swiglu(
    input: &CubeTensor,
    weight: &CubeTensor,
    bias: Option<&CubeTensor>,
) -> Option<CubeTensor> {
    if !matches!(input.device, cubecl::Device::Metal(_))
        || std::env::var_os("MINIMAX_NO_FUSED_SWIGLU").is_some()
        || !supports_metal4()
    {
        return None;
    }

    let in_dims = input.meta.shape();
    let w_dims = weight.meta.shape();
    if in_dims.len() != 2 || w_dims.len() != 2 {
        return None;
    }
    let (m, k) = (in_dims[0], in_dims[1]);
    let n = w_dims[1];
    if w_dims[0] != k || k == 0 || !n.is_multiple_of(2) {
        return None;
    }
    let width = n / 2;
    let client: Client = input.client.clone();
    if m == 0 || width == 0 {
        return Some(empty_device_contiguous_dtype(
            client,
            input.device.clone(),
            Shape::new([m, width]),
            input.dtype,
        ));
    }

    let f16_weight_f32_in = input.dtype == DType::F32 && weight.dtype == DType::F16;
    if !f16_weight_f32_in && (bias.is_some() || input.dtype != weight.dtype) {
        return None;
    }

    let a_contig;
    let (a_tensor, lda) = match input_2d_stride(input.meta.shape(), input.meta.strides()) {
        Some(lda) => (input, lda),
        None => {
            a_contig = into_contiguous(input.clone());
            (
                &a_contig,
                input_2d_stride(a_contig.meta.shape(), a_contig.meta.strides())?,
            )
        }
    };

    let w_contig;
    let (w_tensor, transpose_b, ldb) = match weight_layout(weight.meta.shape(), weight.meta.strides())
    {
        Some((tb, ldb)) => (weight, tb, ldb),
        None => {
            let w_mat = materialize_external_weight_if_needed(weight.clone());
            w_contig = into_contiguous(w_mat);
            let (tb, ldb) = weight_layout(w_contig.meta.shape(), w_contig.meta.strides())?;
            (&w_contig, tb, ldb)
        }
    };

    if width.div_ceil(64) > 65_535 || m.div_ceil(64) > 65_535 {
        return None;
    }

    let b_elem_rem = lookup_unaligned_elem_rem(&client, &w_tensor.handle, w_tensor.dtype.size());

    if f16_weight_f32_in {
        if !transpose_b {
            return None;
        }
        let b_cast;
        let b_ref = match bias {
            Some(b) if b.dtype == DType::F32 => Some(b),
            Some(b) => {
                b_cast = cast(b.clone(), DType::F32);
                Some(&b_cast)
            }
            None => None,
        };
        let b_contig;
        let (b_tensor_opt, stride_bias) = match b_ref {
            Some(b) => {
                if b.meta.num_elements() != n {
                    return None;
                }
                let sb = *b.meta.strides().last().unwrap_or(&1);
                if sb == 0 && n > 1 {
                    b_contig = into_contiguous(b.clone());
                    (Some(&b_contig), 1usize)
                } else {
                    (Some(b), sb.max(1))
                }
            }
            None => (None, 1usize),
        };

        let gx = m.min(65_535);
        let gy = m.div_ceil(65_535);
        if gy > 65_535 {
            return None;
        }

        let a_f16 = client.empty(m.checked_mul(k)?.checked_mul(2)?);
        let row_scales = client.empty(m.checked_mul(4)?);
        let out = empty_device_contiguous_dtype(
            client.clone(),
            input.device.clone(),
            Shape::new([m, width]),
            DType::F32,
        );
        let bias_handle = b_tensor_opt
            .map(|b| b.handle.clone())
            .unwrap_or_else(|| a_tensor.handle.clone());

        let sp = SplitParams {
            rows: m as u32,
            cols: k as u32,
            ld_src: lda as u32,
            grid_x: gx as u32,
        };
        client.launch(
            mpp_kernel("cast_f32_to_f16_rowscaled", 256),
            CubeCount::Static(gx as u32, gy as u32, 1),
            KernelArguments::new()
                .with_buffer_io(a_tensor.handle.clone().binding(), BufferIOAttr::ReadOnly)
                .with_buffer_io(a_f16.clone().binding(), BufferIOAttr::ReadWrite)
                .with_buffer_io(row_scales.clone().binding(), BufferIOAttr::ReadWrite)
                .with_info(pod_to_meta(&sp)),
        );

        let params = LinearParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            lda: k as u32,
            ldb: ldb as u32,
            ldc: width as u32,
            stride_bias: stride_bias as u32,
            has_bias: u32::from(b_tensor_opt.is_some()),
            b_elem_rem,
            _pad0: group_m_hint_for_n(n),
        };
        client.launch(
            mpp_kernel("mpp_f16w_swiglu_f32_col", 128),
            CubeCount::Static(width.div_ceil(64) as u32, m.div_ceil(64) as u32, 1),
            KernelArguments::new()
                .with_buffer_io(a_f16.binding(), BufferIOAttr::ReadOnly)
                .with_buffer_io(w_tensor.handle.clone().binding(), BufferIOAttr::ReadOnly)
                .with_buffer_io(row_scales.binding(), BufferIOAttr::ReadOnly)
                .with_buffer_io(bias_handle.binding(), BufferIOAttr::ReadOnly)
                .with_buffer_io(out.handle.clone().binding(), BufferIOAttr::ReadWrite)
                .with_info(pod_to_meta(&params)),
        );
        return Some(out);
    }

    let dt_idx = dtype_index(input.dtype)?;
    let ep = MPP_SWIGLU_PIPELINES[dt_idx][usize::from(transpose_b)];
    let out = empty_device_contiguous_dtype(
        client.clone(),
        input.device.clone(),
        Shape::new([m, width]),
        input.dtype,
    );
    let params = LinearParams {
        m: m as u32,
        n: n as u32,
        k: k as u32,
        lda: lda as u32,
        ldb: ldb as u32,
        ldc: width as u32,
        stride_bias: 1,
        has_bias: 0,
        b_elem_rem,
        _pad0: 0,
    };
    client.launch(
        mpp_kernel(ep, 128),
        CubeCount::Static(width.div_ceil(64) as u32, m.div_ceil(64) as u32, 1),
        KernelArguments::new()
            .with_buffer_io(a_tensor.handle.clone().binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(w_tensor.handle.clone().binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(out.handle.clone().binding(), BufferIOAttr::ReadWrite)
            .with_info(pod_to_meta(&params)),
    );
    Some(out)
}

/// Executes `Y[r, c] = residual[r, c] + (input @ weight (+ bias))[r, c] * gate[seg_row(r), slot, c]`
/// in a single fused Metal 4 `MPP` GEMM epilogue:
/// - Homogeneous bias-free `BF16`/`F16` `ColLayout` multi-segment AdaLN gating (`mpp_{bf16,f16}_col_*_gated`).
/// - Mixed-precision `F32` input × `F16` `ColLayout` weight + optional `F32` bias + 1-segment LayerScale
///   residual (`mpp_f16w_f32_col_*_ls_res`).
pub(crate) fn try_launch_metal4_linear_residual_gated(
    input: &CubeTensor,
    weight: &CubeTensor,
    bias: Option<&CubeTensor>,
    residual: &CubeTensor,
    gate: &CubeTensor,
    spec: &crate::AdaLnSpec,
) -> Option<CubeTensor> {
    if !matches!(input.device, cubecl::Device::Metal(_))
        || std::env::var_os("MINIMAX_NO_FUSED_RESIDUAL_GATE").is_some()
        || residual.dtype != input.dtype
        || !supports_metal4()
    {
        return None;
    }

    let in_dims = input.meta.shape();
    let w_dims = weight.meta.shape();
    let res_dims = residual.meta.shape();
    if in_dims.len() != 2 || w_dims.len() != 2 || res_dims.len() != 2 {
        return None;
    }
    let (m, k) = (in_dims[0], in_dims[1]);
    let n = w_dims[1];
    if w_dims[0] != k || res_dims[0] != m || res_dims[1] != n || k == 0 {
        return None;
    }
    let client: Client = input.client.clone();
    if m == 0 || n == 0 {
        return Some(residual.clone());
    }

    let a_contig;
    let (a_tensor, lda) = match input_2d_stride(input.meta.shape(), input.meta.strides()) {
        Some(lda) => (input, lda),
        None => {
            a_contig = into_contiguous(input.clone());
            (
                &a_contig,
                input_2d_stride(a_contig.meta.shape(), a_contig.meta.strides())?,
            )
        }
    };

    let w_contig;
    let (w_tensor, transpose_b, ldb) = match weight_layout(weight.meta.shape(), weight.meta.strides())
    {
        Some((tb, ldb)) => (weight, tb, ldb),
        None => {
            let w_mat = materialize_external_weight_if_needed(weight.clone());
            w_contig = into_contiguous(w_mat);
            let (tb, ldb) = weight_layout(w_contig.meta.shape(), w_contig.meta.strides())?;
            (&w_contig, tb, ldb)
        }
    };
    if !transpose_b {
        return None;
    }

    let res_c = ensure_contig(residual);
    let b_elem_rem = lookup_unaligned_elem_rem(&client, &w_tensor.handle, w_tensor.dtype.size());
    let allow_wide = std::env::var_os("MINIMAX_LINEAR_64X64").is_none();
    let want_128x64 = allow_wide
        && std::env::var_os("MINIMAX_LINEAR_128X64").is_some()
        && m >= 256
        && n >= 256
        && k >= 8192
        && k > n;
    let want_64x128 = allow_wide && m >= 128 && n >= 256 && k >= 256;

    // 1. Mixed-precision `F32` activation × `F16` ColLayout weight + LayerScale residual (`VitBlock`).
    if input.dtype == DType::F32 && weight.dtype == DType::F16 {
        if spec.num_segs != 1
            || spec.slot_a != 0
            || spec.seg_starts[0] != 0
            || spec.seg_ends[0] as usize != m
            || spec.seg_rows[0] != 0
            || gate.meta.num_elements() != n
        {
            return None;
        }
        let b_cast;
        let b_ref = match bias {
            Some(b) if b.dtype == DType::F32 => Some(b),
            Some(b) => {
                b_cast = cast(b.clone(), DType::F32);
                Some(&b_cast)
            }
            None => None,
        };
        let b_contig;
        let (b_tensor_opt, stride_bias) = match b_ref {
            Some(b) => {
                if b.meta.num_elements() != n {
                    return None;
                }
                let sb = *b.meta.strides().last().unwrap_or(&1);
                if sb == 0 && n > 1 {
                    b_contig = into_contiguous(b.clone());
                    (Some(&b_contig), 1usize)
                } else {
                    (Some(b), sb.max(1))
                }
            }
            None => (None, 1usize),
        };

        let scale_f32 = if gate.dtype == DType::F32 {
            ensure_contig(gate)
        } else {
            ensure_contig(&cast(gate.clone(), DType::F32))
        };

        let gx = m.min(65_535);
        let gy = m.div_ceil(65_535);
        let (ep, bm, bn) = if want_64x128 {
            ("mpp_f16w_f32_col_64x128_ls_res", 64usize, 128usize)
        } else {
            ("mpp_f16w_f32_col_ls_res", 64usize, 64usize)
        };
        if gy > 65_535 || n.div_ceil(bn) > 65_535 || m.div_ceil(bm) > 65_535 {
            return None;
        }

        let a_f16 = client.empty(m.checked_mul(k)?.checked_mul(2)?);
        let row_scales = client.empty(m.checked_mul(4)?);
        let out = empty_device_contiguous_dtype(
            client.clone(),
            input.device.clone(),
            Shape::new([m, n]),
            DType::F32,
        );
        let bias_handle = b_tensor_opt
            .map(|b| b.handle.clone())
            .unwrap_or_else(|| a_tensor.handle.clone());

        let sp = SplitParams {
            rows: m as u32,
            cols: k as u32,
            ld_src: lda as u32,
            grid_x: gx as u32,
        };
        client.launch(
            mpp_kernel("cast_f32_to_f16_rowscaled", 256),
            CubeCount::Static(gx as u32, gy as u32, 1),
            KernelArguments::new()
                .with_buffer_io(a_tensor.handle.clone().binding(), BufferIOAttr::ReadOnly)
                .with_buffer_io(a_f16.clone().binding(), BufferIOAttr::ReadWrite)
                .with_buffer_io(row_scales.clone().binding(), BufferIOAttr::ReadWrite)
                .with_info(pod_to_meta(&sp)),
        );

        let params = LinearParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            lda: k as u32,
            ldb: ldb as u32,
            ldc: n as u32,
            stride_bias: stride_bias as u32,
            has_bias: u32::from(b_tensor_opt.is_some()),
            b_elem_rem,
            _pad0: group_m_hint_for_n(n),
        };
        client.launch(
            mpp_kernel(ep, 128),
            CubeCount::Static(n.div_ceil(bn) as u32, m.div_ceil(bm) as u32, 1),
            KernelArguments::new()
                .with_buffer_io(a_f16.binding(), BufferIOAttr::ReadOnly)
                .with_buffer_io(w_tensor.handle.clone().binding(), BufferIOAttr::ReadOnly)
                .with_buffer_io(row_scales.binding(), BufferIOAttr::ReadOnly)
                .with_buffer_io(bias_handle.binding(), BufferIOAttr::ReadOnly)
                .with_buffer_io(res_c.handle.binding(), BufferIOAttr::ReadOnly)
                .with_buffer_io(scale_f32.handle.binding(), BufferIOAttr::ReadOnly)
                .with_buffer_io(out.handle.clone().binding(), BufferIOAttr::ReadWrite)
                .with_info(pod_to_meta(&params)),
        );
        return Some(out);
    }

    // 2. Homogeneous bias-free `BF16` / `F16` ColLayout multi-segment AdaLN gated residual (`DitBlock`).
    if bias.is_some() || weight.dtype != input.dtype || b_elem_rem != 0 {
        return None;
    }
    let dt_idx = match input.dtype {
        DType::BF16 => 0usize,
        DType::F16 => 1usize,
        _ => return None,
    };
    let g_dims = gate.meta.shape();
    if spec.num_segs == 0
        || spec.num_segs > 16
        || spec.slot_a >= 6
        || g_dims.len() != 3
        || g_dims[1] != 6
        || g_dims[2] != n
    {
        return None;
    }
    let mut prev_end = 0usize;
    for s_idx in 0..spec.num_segs {
        let st = spec.seg_starts[s_idx] as usize;
        let en = spec.seg_ends[s_idx] as usize;
        let rw = spec.seg_rows[s_idx] as usize;
        if st != prev_end || en < st || rw >= g_dims[0] {
            return None;
        }
        prev_end = en;
    }
    if prev_end != m {
        return None;
    }

    let gate_dt = if gate.dtype == input.dtype {
        ensure_contig(gate)
    } else {
        ensure_contig(&cast(gate.clone(), input.dtype))
    };

    let (ep, bm, bn) = if want_128x64 {
        (
            if dt_idx == 0 {
                "mpp_bf16_col_128x64_gated"
            } else {
                "mpp_f16_col_128x64_gated"
            },
            128usize,
            64usize,
        )
    } else if want_64x128 {
        (
            if dt_idx == 0 {
                "mpp_bf16_col_64x128_gated"
            } else {
                "mpp_f16_col_64x128_gated"
            },
            64usize,
            128usize,
        )
    } else {
        (
            if dt_idx == 0 {
                "mpp_bf16_col_gated"
            } else {
                "mpp_f16_col_gated"
            },
            64usize,
            64usize,
        )
    };
    if n.div_ceil(bn) > 65_535 || m.div_ceil(bm) > 65_535 {
        return None;
    }

    let out = empty_device_contiguous_dtype(
        client.clone(),
        input.device.clone(),
        Shape::new([m, n]),
        input.dtype,
    );
    let group_m_override = group_m_hint_for_n(n);
    let gp = LinearAdaLnGateParams {
        m: m as u32,
        n: n as u32,
        k: k as u32,
        lda: lda as u32,
        ldb: ldb as u32,
        ldc: n as u32,
        num_segs: spec.num_segs as u32,
        gate_slot: (spec.slot_a as u32 & 0xFF) | (group_m_override << 8),
        seg_ends: spec.seg_ends,
        seg_rows: spec.seg_rows,
    };
    client.launch(
        mpp_kernel(ep, 128),
        CubeCount::Static(n.div_ceil(bn) as u32, m.div_ceil(bm) as u32, 1),
        KernelArguments::new()
            .with_buffer_io(a_tensor.handle.clone().binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(w_tensor.handle.clone().binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(res_c.handle.binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(gate_dt.handle.binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(out.handle.clone().binding(), BufferIOAttr::ReadWrite)
            .with_info(pod_to_meta(&gp)),
    );
    Some(out)
}
