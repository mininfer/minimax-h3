//! Metal 4 SDPA for the dense BHSD tensors produced by H3 QKV preparation.
use super::{
    PrecompiledMslKernel, dtype_index, ensure_contig, input_2d_stride, pod_to_meta, supports_metal4,
};
use burn::tensor::{DType, Shape};
use burn_cubecl::{ops::numeric::empty_device_contiguous_dtype, tensor::CubeTensor};
use cubecl::{ir::attributes::BufferIOAttr, prelude::CubeCount, server::KernelArguments};
use std::sync::atomic::{AtomicUsize, Ordering};

const D128_SOURCE: &str = include_str!("../../shaders/mpp_sdpa_d128.metal");
const D64_SOURCE: &str = include_str!("../../shaders/mpp_sdpa_d64.metal");
// Distinct from the older sequence-major kernels in the persistent Metal cache.
const D128_TAG: u8 = 13;
const D64_TAG: u8 = 14;

static LAUNCHES: AtomicUsize = AtomicUsize::new(0);

/// Completed submissions of a single Metal SDPA kernel, across head widths.
pub fn launches() -> usize {
    LAUNCHES.load(Ordering::Relaxed)
}

/// Whether the selected native Metal backend supports MPP.
pub fn available() -> bool {
    supports_metal4()
}

/// Whether a native SDPA kernel is defined for this head width, precision and V scale.
pub fn supports(head_dim: usize, input: DType, output: DType, value_scale: f32) -> bool {
    select_kernel(head_dim, input, output, value_scale, false).is_some()
}

fn select_kernel(
    head_dim: usize,
    input: DType,
    output: DType,
    value_scale: f32,
    packed: bool,
) -> Option<PrecompiledMslKernel> {
    let (source_tag, source, entrypoint) = match (head_dim, input, output) {
        (128, DType::BF16 | DType::F16, out) if out == input && value_scale == 1.0 => {
            let name = match (packed, out) {
                (true, DType::BF16) => "mpp_sdpa_packed_bf16_d128",
                (true, _) => "mpp_sdpa_packed_f16_d128",
                (false, DType::BF16) => "mpp_sdpa_bf16_d128",
                _ => "mpp_sdpa_f16_d128",
            };
            (D128_TAG, D128_SOURCE, name)
        }
        (64, DType::F16, DType::F32) => (D64_TAG, D64_SOURCE, "mpp_sdpa_f32_d64"),
        _ => return None,
    };
    Some(PrecompiledMslKernel {
        source_tag,
        source,
        entrypoint,
        threads: 128,
    })
}

/// Inputs have shape [B,H,S,D]. The output is sequence-major [B,S,H,D].
/// The video decoder requests an f32 output and restores its V storage scale here.
pub fn try_launch(
    q: &CubeTensor,
    k: &CubeTensor,
    v: &CubeTensor,
    output: DType,
    value_scale: f32,
) -> Option<CubeTensor> {
    submit(q, k, v, output, value_scale, None)
}

fn submit(
    q: &CubeTensor,
    k: &CubeTensor,
    v: &CubeTensor,
    output: DType,
    value_scale: f32,
    valid_rows: Option<usize>,
) -> Option<CubeTensor> {
    if !matches!(q.device, cubecl::Device::Metal(_))
        || !available()
        || [k, v]
            .iter()
            .any(|x| x.device != q.device || x.dtype != q.dtype || x.meta.shape() != q.meta.shape())
        || [q, k, v]
            .iter()
            .any(|x| !x.is_contiguous() || x.meta.is_tiled())
    {
        return None;
    }
    let [b, h, pitch, d]: [usize; 4] = q.meta.shape().as_slice().try_into().ok()?;
    let s = valid_rows.unwrap_or(pitch);
    if b == 0
        || h == 0
        || s == 0
        || b.checked_mul(h)? > 65535
        || s.div_ceil(32) > 65535
        || h.checked_mul(d)? > i32::MAX as usize
    {
        return None;
    }
    let kernel = select_kernel(d, q.dtype, output, value_scale, valid_rows.is_some())?;
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct SdpaParams {
        batch: u32,
        heads: u32,
        seq: u32,
        pitch: u32,
        scale: f32,
        value_scale: f32,
    }
    let params = SdpaParams {
        batch: b as u32,
        heads: h as u32,
        seq: s as u32,
        pitch: pitch as u32,
        scale: (d as f32).sqrt().recip(),
        value_scale,
    };
    let out = empty_device_contiguous_dtype(
        q.client.clone(),
        q.device.clone(),
        Shape::new([b, s, h, d]),
        output,
    );
    let mut args = KernelArguments::new();
    for t in [q, k, v] {
        args = args.with_buffer_io(t.handle.clone().binding(), BufferIOAttr::ReadOnly);
    }
    q.client.launch(
        Box::new(kernel),
        CubeCount::Static(s.div_ceil(32) as u32, (b * h) as u32, 1),
        args.with_buffer_io(out.handle.clone().binding(), BufferIOAttr::ReadWrite)
            .with_info(pod_to_meta(&params)),
    );
    LAUNCHES.fetch_add(1, Ordering::Relaxed);
    Some(out)
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct QkvRopeD128Params {
    s: u32,
    s_pad: u32,
    h: u32,
    r: u32,
    grid_x: u32,
    gamma_dt: u32,
    eps: f32,
    _pad0: u32,
    qkv_ld: u64,
    cos_ld: u64,
    sin_ld: u64,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct QkvRopeParams {
    bs: u32,
    h: u32,
    r: u32,
    grid_x: u32,
    eps: f32,
    seq: u32,
    _pad1: u32,
    _pad2: u32,
}

/// Pack normalized, rotated DiT Q/K/V with zero tails and submit one SDPA kernel.
#[allow(clippy::too_many_arguments)]
pub fn try_dit_attention(
    qkv: &CubeTensor,
    q_gamma: &CubeTensor,
    k_gamma: &CubeTensor,
    cos: &CubeTensor,
    sin: &CubeTensor,
    s: usize,
    h: usize,
    r: usize,
    eps: f32,
) -> Option<CubeTensor> {
    if !matches!(qkv.device, cubecl::Device::Metal(_))
        || [q_gamma, k_gamma, cos, sin]
            .iter()
            .any(|x| x.device != qkv.device)
        || q_gamma.dtype != k_gamma.dtype
        || cos.dtype != qkv.dtype
        || sin.dtype != qkv.dtype
        || !supports_metal4()
    {
        return None;
    }
    let dt_idx = match qkv.dtype {
        DType::BF16 => 0usize,
        DType::F16 => 1usize,
        _ => return None,
    };
    let gamma_dt = dtype_index(q_gamma.dtype)? as u32;
    if s == 0 || h == 0 || r > 64 {
        return None;
    }
    let qd = qkv.meta.shape();
    if qd.len() != 2
        || qd[0] != s
        || qd[1] != h.checked_mul(384)?
        || q_gamma.meta.num_elements() != 128
        || k_gamma.meta.num_elements() != 128
    {
        return None;
    }
    if r > 0 {
        let cd = cos.meta.shape();
        let sd = sin.meta.shape();
        if cd.len() != 2 || cd != sd || cd[0] != s || cd[1] != r {
            return None;
        }
    }

    let s_pad = s.checked_next_multiple_of(128)?;
    if s_pad > i32::MAX as usize || s.div_ceil(32) > 65_535 || h > 65_535 {
        return None;
    }
    let total_heads = s_pad.checked_mul(h)?;
    let prep_groups = total_heads.div_ceil(8);
    let prep_gx = prep_groups.min(65_535);
    let prep_gy = prep_groups.div_ceil(65_535);
    if prep_gy > 65_535 {
        return None;
    }

    let qkv_contig;
    let (qkv_t, qkv_ld) = match input_2d_stride(qkv.meta.shape(), qkv.meta.strides()) {
        Some(ld) => (qkv, ld),
        None => {
            qkv_contig = burn_cubecl::kernel::into_contiguous(qkv.clone());
            (
                &qkv_contig,
                input_2d_stride(qkv_contig.meta.shape(), qkv_contig.meta.strides())?,
            )
        }
    };
    let qg_c = ensure_contig(q_gamma);
    let kg_c = ensure_contig(k_gamma);
    let cos_c = ensure_contig(cos);
    let sin_c = ensure_contig(sin);
    let cos_ld = if r > 0 { cos_c.meta.strides()[0] } else { 0 };
    let sin_ld = if r > 0 { sin_c.meta.strides()[0] } else { 0 };

    let client = qkv.client.clone();
    let outputs: [CubeTensor; 3] = std::array::from_fn(|_| {
        empty_device_contiguous_dtype(
            client.clone(),
            qkv.device.clone(),
            Shape::new([1, h, s_pad, 128]),
            qkv.dtype,
        )
    });
    let [q, k, v] = &outputs;
    let prep_params = QkvRopeD128Params {
        s: s as u32,
        s_pad: s_pad as u32,
        h: h as u32,
        r: r as u32,
        grid_x: prep_gx as u32,
        gamma_dt,
        eps,
        _pad0: 0,
        qkv_ld: qkv_ld as u64,
        cos_ld: cos_ld as u64,
        sin_ld: sin_ld as u64,
    };
    client.launch(
        Box::new(PrecompiledMslKernel {
            source_tag: D128_TAG,
            source: D128_SOURCE,
            entrypoint: [
                "qkv_rmsnorm_rope_pack_d128_bf16",
                "qkv_rmsnorm_rope_pack_d128_f16",
            ][dt_idx],
            threads: 256,
        }),
        CubeCount::Static(prep_gx as u32, prep_gy as u32, 1),
        KernelArguments::new()
            .with_buffer_io(qkv_t.handle.clone().binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(qg_c.handle.binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(kg_c.handle.binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(cos_c.handle.binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(sin_c.handle.binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(q.handle.clone().binding(), BufferIOAttr::ReadWrite)
            .with_buffer_io(k.handle.clone().binding(), BufferIOAttr::ReadWrite)
            .with_buffer_io(v.handle.clone().binding(), BufferIOAttr::ReadWrite)
            .with_info(pod_to_meta(&prep_params)),
    );

    submit(q, k, v, qkv.dtype, 1., Some(s))
}

/// Pack normalized VideoVAE projections, scaling V before F16 storage.
pub fn prepare_vae(
    qkv: &CubeTensor,
    cos: &CubeTensor,
    sin: &CubeTensor,
    b: usize,
    s: usize,
    h: usize,
    eps: f32,
) -> Option<[CubeTensor; 3]> {
    if !matches!(qkv.device, cubecl::Device::Metal(_))
        || cos.device != qkv.device
        || sin.device != qkv.device
        || qkv.dtype != DType::F32
        || cos.dtype != DType::F32
        || sin.dtype != DType::F32
        || !supports_metal4()
    {
        return None;
    }
    let bs = b.checked_mul(s)?;
    if b == 0 || s == 0 || h == 0 || s.div_ceil(32) > 65_535 || b.checked_mul(h)? > 65_535 {
        return None;
    }
    let qd = qkv.meta.shape();
    let cd = cos.meta.shape();
    let sd = sin.meta.shape();
    if qd.len() != 2
        || cd.len() != 2
        || cd != sd
        || qd[0] != bs
        || qd[1] != h.checked_mul(192)?
        || cd[0] != bs
    {
        return None;
    }
    let r = cd[1];
    if r == 0 || r > 32 {
        return None;
    }

    let total_heads = bs.checked_mul(h)?;
    let prep_groups = total_heads.div_ceil(8);
    let prep_gx = prep_groups.min(65_535);
    let prep_gy = prep_groups.div_ceil(65_535);
    if prep_gy > 65_535 {
        return None;
    }

    let qkv_c = ensure_contig(qkv);
    let cos_c = ensure_contig(cos);
    let sin_c = ensure_contig(sin);

    let client = qkv.client.clone();
    let outputs = std::array::from_fn(|_| {
        empty_device_contiguous_dtype(
            client.clone(),
            qkv.device.clone(),
            Shape::new([b, h, s, 64]),
            DType::F16,
        )
    });
    let [q, k, v] = &outputs;
    let prep_params = QkvRopeParams {
        bs: u32::try_from(bs).ok()?,
        h: h as u32,
        r: r as u32,
        grid_x: prep_gx as u32,
        eps,
        seq: s as u32,
        _pad1: 0,
        _pad2: 0,
    };
    client.launch(
        Box::new(PrecompiledMslKernel {
            source_tag: D64_TAG,
            source: D64_SOURCE,
            entrypoint: "qkv_rmsnorm_rope_split_f16",
            threads: 256,
        }),
        CubeCount::Static(prep_gx as u32, prep_gy as u32, 1),
        KernelArguments::new()
            .with_buffer_io(qkv_c.handle.binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(cos_c.handle.binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(sin_c.handle.binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(q.handle.clone().binding(), BufferIOAttr::ReadWrite)
            .with_buffer_io(k.handle.clone().binding(), BufferIOAttr::ReadWrite)
            .with_buffer_io(v.handle.clone().binding(), BufferIOAttr::ReadWrite)
            .with_info(pod_to_meta(&prep_params)),
    );

    Some(outputs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepared_attention_supports_only_the_shader_precision_and_scale_combinations() {
        use DType::{BF16, F16, F32};

        for (width, input, output, scale, expected) in [
            (64, F16, F32, 1.0, true),
            (64, F16, F32, 16.0, true),
            (64, BF16, F32, 1.0, false),
            (64, F16, F16, 1.0, false),
            (128, BF16, BF16, 1.0, true),
            (128, F16, F16, 1.0, true),
            (128, F16, BF16, 1.0, false),
            (128, BF16, BF16, 16.0, false),
            (128, F32, F32, 1.0, false),
            (96, F16, F32, 1.0, false),
        ] {
            assert_eq!(
                supports(width, input, output, scale),
                expected,
                "D{width} {input:?} -> {output:?}, value_scale={scale}"
            );
        }
    }
}
