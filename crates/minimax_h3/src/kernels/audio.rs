//! Fused audio VAE kernels lowered by CubeCL.
use super::{
    Conv1dSpec, ConvTranspose1dSpec, conv_transpose1d_out_shape, conv1d_out_shape, fallback,
};
use burn::{
    backend::TensorMetadata,
    tensor::{DType, Shape},
};
use burn_cubecl::{
    CubeBackend, kernel::into_contiguous, ops::numeric::empty_device_contiguous_dtype,
    tensor::CubeTensor,
};
use cubecl::prelude::*;

const AUDIO_TILE: usize = 128;

#[cube(launch)]
fn antialias_kernel(
    x: &Tensor<f32>,
    up: &Tensor<f32>,
    alpha: &Tensor<f32>,
    beta: &Tensor<f32>,
    down: &Tensor<f32>,
    y: &mut Tensor<f32>,
) {
    let tid = UNIT_POS as usize;
    let row = CUBE_POS_Y as usize;
    let base = CUBE_POS_X as usize * AUDIO_TILE;
    let t = x.shape(2);
    let channel = row % x.shape(1);
    let a = f32::exp(alpha[channel]);
    let inv_b = 1.0 / (f32::exp(beta[channel]) + 1e-9);
    let mut input = Shared::<[f32]>::new_slice(AUDIO_TILE + 12);
    let mut activation = Shared::<[f32]>::new_slice(2 * AUDIO_TILE + 10);
    let mut i = tid;
    while i < AUDIO_TILE + 12 {
        let source = i32::clamp((base + i) as i32 - 6, 0, t as i32 - 1) as usize;
        input[i] = x[row * t + source];
        i += AUDIO_TILE;
    }
    sync_cube();
    i = tid;
    while i < 2 * AUDIO_TILE + 10 {
        let u = i32::clamp((2 * base + i) as i32 - 5, 0, (2 * t - 1) as i32);
        let parity = u & 1;
        let mut acc = 0.0f32;
        #[unroll]
        for j in 0..6usize {
            let source = i32::clamp(u / 2 + 2 + parity - j as i32, 0, t as i32 - 1);
            let tap = (1 - parity) as usize + 2 * j;
            acc = fma(up[tap], input[(source + 6 - base as i32) as usize], acc);
        }
        let sample = 2.0 * acc;
        let sine = f32::sin(sample * a);
        activation[i] = sample + sine * sine * inv_b;
        i += AUDIO_TILE;
    }
    sync_cube();
    if base + tid < t {
        let mut acc = 0.0f32;
        #[unroll]
        for k in 0..12usize {
            acc = fma(down[k], activation[2 * tid + k], acc);
        }
        y[row * t + base + tid] = acc;
    }
}

pub(crate) fn antialias(
    x: CubeTensor,
    up: CubeTensor,
    alpha: CubeTensor,
    beta: CubeTensor,
    down: CubeTensor,
) -> CubeTensor {
    let shape = x.shape();
    let rows = shape[0] * shape[1];
    let tiles = shape[2].div_ceil(AUDIO_TILE);
    let hw = &x.client.properties().hardware;
    let limits = hw.max_cube_count;
    if hw.max_units_per_cube < AUDIO_TILE as u32
        || hw.max_cube_dim.0 < AUDIO_TILE as u32
        || hw.max_shared_memory_size < (3 * AUDIO_TILE + 22) * size_of::<f32>()
        || rows == 0
        || tiles == 0
        || tiles > limits.0 as usize
        || rows > limits.1 as usize
        || shape[2] > (i32::MAX as usize / 2 - AUDIO_TILE)
        || shape.num_elements() > u32::MAX as usize
        || [&x, &up, &alpha, &beta, &down]
            .iter()
            .any(|v| v.dtype != DType::F32)
        || up.meta.num_elements() != 12
        || down.meta.num_elements() != 12
        || alpha.meta.num_elements() != shape[1]
        || beta.meta.num_elements() != shape[1]
    {
        return fallback::fallback_backend_antialias_1d::<CubeBackend>(x, up, alpha, beta, down);
    }
    let out = empty_device_contiguous_dtype(x.client.clone(), x.device.clone(), shape, DType::F32);
    antialias_kernel::launch(
        &out.client,
        CubeCount::new_2d(tiles as u32, rows as u32),
        CubeDim::new_1d(AUDIO_TILE as u32),
        into_contiguous(x).into_tensor_arg(),
        into_contiguous(up).into_tensor_arg(),
        into_contiguous(alpha).into_tensor_arg(),
        into_contiguous(beta).into_tensor_arg(),
        into_contiguous(down).into_tensor_arg(),
        out.clone().into_tensor_arg(),
    );
    out
}

// Each plane computes 8 output channels by 32 time positions. In a transposed
// convolution, fix (output_time + padding) % stride for the whole tile so only
// taps from that phase participate, and consecutive input time loads stay adjacent.
#[cube(launch)]
fn conv_mma_kernel(
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    bias: &Tensor<f32>,
    y: &mut Tensor<f32>,
    #[comptime] stride: usize,
    #[comptime] pad: usize,
    #[comptime] dilation: usize,
    #[comptime] transpose: bool,
    #[comptime] has_bias: bool,
) {
    let tid = UNIT_POS as usize;
    let units = CUBE_DIM as usize;
    let batch_phase = CUBE_POS_Z as usize;
    let mut batch = batch_phase;
    let mut phase = 0usize;
    if transpose {
        batch = batch_phase / stride;
        phase = batch_phase % stride;
    }
    let oc0 = CUBE_POS_Y as usize * 8;
    let q0 = CUBE_POS_X as usize * 32;
    let cin = x.shape(1);
    let cout = y.shape(1);
    let output_len = y.shape(2);
    let k = w.shape(2);
    let mut weights = Shared::<[f32]>::new_slice(64usize);
    let mut samples = Shared::<[f32]>::new_slice(256usize);
    let mut acc = Sequence::<cmma::Matrix<f32>>::new();
    #[unroll]
    for _ in 0..4usize {
        acc.push(cmma::Matrix::<f32>::from_value(
            cmma::MatrixIdent::Accumulator,
            8usize,
            8usize,
            8usize,
            cmma::MatrixLayout::Undefined,
            0.0,
        ));
    }
    let mut ic0 = 0usize;
    while ic0 < cin {
        let mut tap = phase;
        while tap < k {
            let mut i = tid;
            while i < 64 {
                let oc = oc0 + i / 8;
                let ic = ic0 + i % 8;
                let mut value = 0.0f32;
                if oc < cout && ic < cin {
                    if transpose {
                        value = w[ic * w.stride(0) + oc * w.stride(1) + tap * w.stride(2)];
                    } else {
                        value = w[oc * w.stride(0) + ic * w.stride(1) + tap * w.stride(2)];
                    }
                }
                weights[i] = value;
                i += units;
            }
            i = tid;
            while i < 256 {
                let ic = ic0 + i / 32;
                let q = q0 + i % 32;
                let mut time = (q * stride + tap * dilation) as i32 - pad as i32;
                if transpose {
                    time = q as i32 - (tap / stride) as i32;
                }
                let mut value = 0.0f32;
                if ic < cin && time >= 0 && (time as usize) < x.shape(2) {
                    value = x[batch * x.stride(0) + ic * x.stride(1) + time as usize * x.stride(2)];
                }
                samples[i] = value;
                i += units;
            }
            sync_cube();
            let a = cmma::Matrix::<f32>::from_slice(
                cmma::MatrixIdent::A,
                8usize,
                8usize,
                8usize,
                cmma::MatrixLayout::RowMajor,
                weights.as_slice(),
                8,
            );
            #[unroll]
            for j in 0..4usize {
                let b = cmma::Matrix::<f32>::from_slice(
                    cmma::MatrixIdent::B,
                    8usize,
                    8usize,
                    8usize,
                    cmma::MatrixLayout::RowMajor,
                    &samples[j * 8..256],
                    32,
                );
                cmma::execute(&a, &b, acc.index(j), acc.index(j));
            }
            sync_cube();
            if transpose {
                tap += stride;
            } else {
                tap += 1;
            }
        }
        ic0 += 8;
    }
    #[unroll]
    for j in 0..4usize {
        cmma::store(
            &mut samples[j * 8..256],
            acc.index(j),
            32,
            cmma::MatrixLayout::RowMajor,
        );
    }
    sync_cube();
    let mut i = tid;
    while i < 256 {
        let oc = oc0 + i / 32;
        let q = q0 + i % 32;
        let mut time = q as i32;
        if transpose {
            time = (q * stride + phase) as i32 - pad as i32;
        }
        if oc < cout && time >= 0 && (time as usize) < y.shape(2) {
            let mut value = samples[i];
            if has_bias {
                value += bias[oc * bias.stride(0)];
            }
            y[(batch * cout + oc) * output_len + time as usize] = value;
        }
        i += units;
    }
}

#[allow(clippy::too_many_arguments)]
fn try_conv_mma(
    x: &CubeTensor,
    w: &CubeTensor,
    bias: Option<&CubeTensor>,
    shape: Shape,
    stride: usize,
    pad: usize,
    dilation: usize,
    transpose: bool,
) -> Option<CubeTensor> {
    let props = x.client.properties();
    let f32_ty = ElemType::Float(cubecl::ir::FloatKind::F32);
    let plane = props.hardware.plane_size_min;
    if x.dtype != DType::F32
        || w.dtype != DType::F32
        || bias.is_some_and(|b| {
            b.dtype != DType::F32
                || b.meta.is_tiled()
                || b.required_address_type() == AddressType::U64
        })
        || x.shape()[1] < 8
        || shape[1] < 8
        || !props.features.matmul.cmma.iter().any(|c| {
            c.m == 8
                && c.n == 8
                && c.k == 8
                && c.a_type == f32_ty
                && c.b_type == f32_ty
                && c.cd_type == f32_ty
        })
        || plane == 0
        || plane != props.hardware.plane_size_max
        || plane > props.hardware.max_units_per_cube
        || plane > props.hardware.max_cube_dim.0
        || props.hardware.max_shared_memory_size < (64 + 256) * size_of::<f32>()
        || [x, w].iter().any(|t| {
            t.meta.is_tiled()
                || t.required_address_type() == AddressType::U64
                || t.shape()[2] > i32::MAX as usize
        })
        || shape.num_elements() > i32::MAX as usize
    {
        return None;
    }
    let phases = if transpose { stride } else { 1 };
    let times = if transpose {
        shape[2].checked_add(pad)?.div_ceil(stride)
    } else {
        shape[2]
    };
    // Time coordinates include the final partial tile and are signed for padding.
    let max_time = times
        .checked_add(31)?
        .checked_mul(stride)?
        .checked_add(w.shape()[2].checked_mul(dilation)?)?;
    if max_time > i32::MAX as usize || pad > i32::MAX as usize {
        return None;
    }
    let (nx, ny, nz) = (
        times.div_ceil(32),
        shape[1].div_ceil(8),
        shape[0].checked_mul(phases)?,
    );
    let limit = props.hardware.max_cube_count;
    if nx == 0
        || ny == 0
        || nz == 0
        || nx > limit.0 as usize
        || ny > limit.1 as usize
        || nz > limit.2 as usize
    {
        return None;
    }
    let y = empty_device_contiguous_dtype(x.client.clone(), x.device.clone(), shape, DType::F32);
    conv_mma_kernel::launch(
        &x.client,
        CubeCount::new_3d(nx as u32, ny as u32, nz as u32),
        CubeDim::new_1d(plane),
        x.clone().into_tensor_arg(),
        w.clone().into_tensor_arg(),
        bias.unwrap_or(x).clone().into_tensor_arg(),
        y.clone().into_tensor_arg(),
        stride,
        pad,
        dilation,
        transpose,
        bias.is_some(),
    );
    Some(y)
}

pub(crate) fn conv1d(
    x: CubeTensor,
    w: CubeTensor,
    bias: Option<CubeTensor>,
    spec: Conv1dSpec,
) -> CubeTensor {
    let shape = conv1d_out_shape(&x.shape(), &w.shape(), &spec);
    try_conv_mma(
        &x,
        &w,
        bias.as_ref(),
        shape,
        spec.stride,
        spec.pad,
        spec.dilation,
        false,
    )
    .unwrap_or_else(|| fallback::fallback_backend_conv1d::<CubeBackend>(x, w, bias, spec))
}
pub(crate) fn conv_transpose1d(
    x: CubeTensor,
    w: CubeTensor,
    bias: Option<CubeTensor>,
    spec: ConvTranspose1dSpec,
) -> CubeTensor {
    let shape = conv_transpose1d_out_shape(&x.shape(), &w.shape(), &spec);
    try_conv_mma(&x, &w, bias.as_ref(), shape, spec.stride, spec.pad, 1, true).unwrap_or_else(
        || fallback::fallback_backend_conv_transpose1d::<CubeBackend>(x, w, bias, spec),
    )
}
