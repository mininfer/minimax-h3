//! Unified-stream Metal 4 `MetalPerformancePrimitives` (`mpp::tensor_ops::matmul2d`) and
//! custom compute kernels dispatched directly onto `CubeCL`'s active `MetalStream`.
//!
//! All shaders compile once via `cubecl-metal`'s MSL 3.2 / MSL 4.0 pipeline cache and encode
//! asynchronously onto the same `MTLCommandQueue` and `MTLComputeCommandEncoder` as Burn and
//! `mini-neptune` kernels — with zero `AddrProbe` launches and zero cross-queue stalls.

mod gemm;
mod qlinear;
mod slab_dma;
pub mod sdpa;

pub(crate) use gemm::{
    try_launch_metal4_linear, try_launch_metal4_linear_residual_gated,
    try_launch_metal4_linear_swiglu,
};
pub(crate) use qlinear::{QmvStagingRing, try_launch_gguf_qlinear};
pub(crate) use slab_dma::{
    MetalDeviceSeedInner, MetalResidencyGroup, PendingPrivateUpload, RealizedSlab,
    clear_slab_staging_pool_pub, materialize_external_weight_if_needed,
    metal4_working_set_budget, realize_private_batch_direct_on_device,
    realize_private_batch_on_device, realize_private_on_device, try_mmap_zero_copy_slab,
    try_slab_2d, try_upload_2d, unregister_private_slab_tags,
};

use burn::tensor::DType;
use burn_cubecl::{kernel::into_contiguous, tensor::CubeTensor};
use bytemuck::{Pod, Zeroable};
use cubecl::{
    CubeKernel, PrecompiledSource,
    ir::{UIntKind, metadata::Info},
    prelude::*,
    server::MetadataBindingInfo,
};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLBuffer, MTLDevice, MTLGPUFamily};
use std::sync::OnceLock;

/// Retained slab or staging buffer shared by the model's DMA and compute threads.
#[derive(Clone, Debug)]
pub(crate) struct WeightBuffer(Retained<ProtocolObject<dyn MTLBuffer>>);
// SAFETY: retaining and releasing an MTLBuffer are thread-safe. The slab and staging
// owners synchronize CPU writes with GPU use before recycling an allocation.
unsafe impl Send for WeightBuffer {}
unsafe impl Sync for WeightBuffer {}

pub(super) const SRC_TAG_MPP_GEMM: u8 = 1;
pub(super) const SRC_TAG_GGUF_QUANT: u8 = 4;

pub(super) const MPP_LINEAR_MSL: &str = include_str!("../../shaders/mpp_gemm.metal");
pub(super) const GGUF_QUANT_MSL: &str = include_str!("../../shaders/gguf_quant.metal");

/// Returns `true` when the system Metal GPU supports `MTLGPUFamily::Metal4`, registering the
/// external slab `MTLBuffer` resolver with `cubecl-metal` on first check.
pub(super) fn supports_metal4() -> bool {
    static SUPPORTS: OnceLock<bool> = OnceLock::new();
    *SUPPORTS.get_or_init(|| {
        slab_dma::ensure_external_resolver_registered();
        objc2_metal::MTLCreateSystemDefaultDevice()
            .is_some_and(|dev| dev.supportsFamily(MTLGPUFamily::Metal4))
    })
}

/// Reusable `CubeKernel` wrapper for precompiled Metal 4 (`MSL 4.0`) shaders dispatched onto
/// `CubeCL`'s active `MetalStream`.
pub(super) struct PrecompiledMslKernel {
    pub(super) source_tag: u8,
    pub(super) source: &'static str,
    pub(super) entrypoint: &'static str,
    pub(super) threads: u32,
}

impl KernelMetadata for PrecompiledMslKernel {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
            .with_info((self.source_tag, self.entrypoint))
            .with_cube_dim(CubeDim::new_1d(self.threads).0)
    }

    fn name(&self) -> &'static str {
        self.entrypoint
    }

    fn address_type(&self) -> ElemType {
        UIntKind::U64.into()
    }
}

impl CubeKernel for PrecompiledMslKernel {
    fn define(&self) -> KernelDefinition {
        let settings = KernelSettings::new(
            CubeDim::new_1d(self.threads).0,
            ExecutionMode::Checked,
            AddressType::U64,
        )
        .kernel_name(self.entrypoint);
        KernelDefinition {
            body: Scope::root(settings.clone()),
            settings,
            info: Info::default(),
        }
    }

    fn source(&self) -> Option<PrecompiledSource> {
        Some(PrecompiledSource {
            source: self.source.to_string(),
            entrypoint_name: self.entrypoint.to_string(),
            lang: "msl",
        })
    }
}

/// Packs an 8-byte-multiple `#[repr(C)]` `Pod` uniform struct into `MetadataBindingInfo` so
/// `MetalServer::launch` binds it directly via `setBytes_length_atIndex(..., resources.len())`.
pub(super) fn pod_to_meta<T: Pod>(val: &T) -> MetadataBindingInfo {
    let bytes = bytemuck::bytes_of(val);
    let mut words = vec![0u64; bytes.len().div_ceil(8)];
    bytemuck::cast_slice_mut::<u64, u8>(&mut words)[..bytes.len()].copy_from_slice(bytes);
    MetadataBindingInfo::custom(words)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct LinearParams {
    pub(super) m: u32,
    pub(super) n: u32,
    pub(super) k: u32,
    pub(super) lda: u32,
    pub(super) ldb: u32,
    pub(super) ldc: u32,
    pub(super) stride_bias: u32,
    pub(super) has_bias: u32,
    pub(super) b_elem_rem: u32,
    pub(super) _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct QmvParams {
    pub(super) m: u32,
    pub(super) n: u32,
    pub(super) k: u32,
    pub(super) lda: u32,
    pub(super) stride_bias: u32,
    pub(super) has_bias: u32,
    pub(super) gguf_ty: u32,
    pub(super) block_bytes: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct DequantParams {
    pub(super) total_elems: u64,
    pub(super) grid_x: u64,
    pub(super) gguf_ty: u32,
    pub(super) _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct LinearAdaLnGateParams {
    pub(super) m: u32,
    pub(super) n: u32,
    pub(super) k: u32,
    pub(super) lda: u32,
    pub(super) ldb: u32,
    pub(super) ldc: u32,
    pub(super) num_segs: u32,
    pub(super) gate_slot: u32,
    pub(super) seg_ends: [u32; 16],
    pub(super) seg_rows: [u32; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct SplitParams {
    pub(super) rows: u32,
    pub(super) cols: u32,
    pub(super) ld_src: u32,
    pub(super) grid_x: u32,
}

pub(super) fn dtype_index(dtype: DType) -> Option<usize> {
    match dtype {
        DType::BF16 => Some(0),
        DType::F16 => Some(1),
        DType::F32 => Some(2),
        _ => None,
    }
}

/// Collapses leading dimensions `[d_0, ..., d_{D-2}, K]` to `(M, K, lda)` without copying
/// whenever trailing axis `K` has unit stride and all leading axes pack uniformly over `lda`.
pub(super) fn input_2d_stride(shape: &[usize], strides: &[usize]) -> Option<usize> {
    let rank = shape.len();
    if rank == 0 {
        return None;
    }
    let k = shape[rank - 1];
    if k > 1 && strides[rank - 1] != 1 {
        return None;
    }
    if rank == 1 {
        return Some(k.max(1));
    }
    let lda = strides[rank - 2].max(k.max(1));
    for axis in (0..rank - 2).rev() {
        if shape[axis] > 1 && strides[axis] != shape[axis + 1] * strides[axis + 1] {
            return None;
        }
    }
    Some(lda)
}

/// Inspects a 2D `[K, N]` weight matrix and returns `(transpose_b, ldb)` if directly usable
/// by `tensor_inline` without copying (`transpose_b = true` means physical `[N, K]` ColLayout).
pub(super) fn weight_layout(shape: &[usize], strides: &[usize]) -> Option<(bool, usize)> {
    if shape.len() != 2 {
        return None;
    }
    let (k, n) = (shape[0], shape[1]);
    if (k <= 1 || strides[0] == 1) && (n <= 1 || strides[1] >= k) {
        Some((true, strides[1].max(k.max(1))))
    } else if (n <= 1 || strides[1] == 1) && (k <= 1 || strides[0] >= n) {
        Some((false, strides[0].max(n.max(1))))
    } else {
        None
    }
}

pub(super) fn ensure_contig(ten: &CubeTensor) -> CubeTensor {
    if crate::is_packed_contiguous(ten.meta.shape(), ten.meta.strides()) {
        ten.clone()
    } else {
        into_contiguous(ten.clone())
    }
}
