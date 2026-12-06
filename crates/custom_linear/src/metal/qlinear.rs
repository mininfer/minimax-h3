use super::WeightBuffer;
use super::{
    DequantParams, GGUF_QUANT_MSL, LinearParams, MPP_LINEAR_MSL, PrecompiledMslKernel, QmvParams,
    SRC_TAG_GGUF_QUANT, SRC_TAG_MPP_GEMM, dtype_index, input_2d_stride, pod_to_meta,
    slab_dma::{IoChunk, run_io_chunks, slab_raw_byte_handle},
    supports_metal4,
};
use burn::tensor::Shape;
use burn_cubecl::{
    kernel::{cast, into_contiguous},
    ops::numeric::empty_device_contiguous_dtype,
    tensor::CubeTensor,
};
use cubecl::{
    client::Client,
    ir::attributes::BufferIOAttr,
    prelude::CubeCount,
    server::{Handle, KernelArguments},
};
use cubecl_metal::compute::MetalServer;
use objc2_metal::{MTLBuffer, MTLDevice, MTLGPUFamily, MTLResource};
use std::{collections::VecDeque, fs::File, sync::Arc};

const QMV_SLOTS: usize = 4;

#[derive(Clone)]
struct WeightRange {
    bytes: Arc<dyn AsRef<[u8]> + Send + Sync>,
    nocache_file: Option<Arc<File>>,
    offset: usize,
    len: usize,
}

impl From<&crate::QuantWeightSource> for WeightRange {
    fn from(w: &crate::QuantWeightSource) -> Self {
        Self {
            bytes: w.bytes.clone(),
            nocache_file: w.nocache_file.clone(),
            offset: w.offset,
            len: w.len,
        }
    }
}

impl WeightRange {
    fn matches(&self, other: &Self) -> bool {
        self.offset == other.offset
            && self.len == other.len
            && Arc::ptr_eq(&self.bytes, &other.bytes)
            && match (&self.nocache_file, &other.nocache_file) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            }
    }
}

struct QmvStageSlot {
    handle: Handle,
    buffer: WeightBuffer,
    offset: usize,
    weight: Option<WeightRange>,
    in_flight: bool,
}

#[derive(Default)]
pub(crate) struct QmvStagingRing {
    slots: [Option<QmvStageSlot>; QMV_SLOTS],
    cursor: usize,
    upcoming: VecDeque<WeightRange>,
}

impl QmvStagingRing {
    pub(crate) fn with_weights(weights: &[crate::QuantWeightSource]) -> Self {
        if std::env::var_os("MINIMAX_NO_GGUF_PREFETCH").is_some() {
            return Self::default();
        }
        Self {
            upcoming: weights.iter().map(WeightRange::from).collect(),
            ..Self::default()
        }
    }

    fn find(&self, weight: &WeightRange) -> Option<usize> {
        self.slots.iter().position(|slot| {
            slot.as_ref()
                .and_then(|s| s.weight.as_ref())
                .is_some_and(|w| w.matches(weight))
        })
    }

    fn upload(&mut self, index: usize, client: &Client, weight: &WeightRange) -> Option<()> {
        let slot = &mut self.slots[index];
        if slot
            .as_ref()
            .is_none_or(|s| s.handle.size() < weight.len as u64)
        {
            // Dedicated allocations are fresh (outside the reuse pools). The real CubeCL
            // handle keeps this buffer alive through queued launches, including ring drop.
            let size = weight.len.max(1).checked_next_multiple_of(4096)?;
            let handle = client.memory_dedicated_allocation((), |()| client.empty(size));
            let resource = client.get_resource::<MetalServer>(handle.clone()).ok()?;
            *slot = Some(QmvStageSlot {
                handle,
                buffer: WeightBuffer(resource.resource().retained()),
                offset: resource.resource().offset(),
                weight: None,
                in_flight: false,
            });
        }
        let slot = slot.as_mut()?;
        debug_assert!(!slot.in_flight);
        slot.weight = None;
        let address = slot.buffer.0.contents().as_ptr() as usize + slot.offset;
        fill_quant_weight_shared_buffer(address, weight).then_some(())?;
        slot.weight = Some(weight.clone());
        Some(())
    }

    fn load(&mut self, client: &Client, output: &Handle, weight: &WeightRange) -> Option<Handle> {
        // A stream barrier permits rewriting slots only on the same device and stream.
        // When an embedding caller switches either, retire the old handles through CubeCL.
        if self
            .slots
            .iter()
            .flatten()
            .next()
            .is_some_and(|s| s.handle.service != output.service || s.handle.stream != output.stream)
        {
            self.slots = Default::default();
            self.cursor = 0;
        }
        self.cursor = if let Some(i) = self.find(weight) {
            i
        } else {
            let i = (self.cursor + 1) % QMV_SLOTS;
            if self.slots[i].as_ref().is_some_and(|s| s.in_flight) {
                cubecl::future::block_on(client.sync()).ok()?;
                for s in self.slots.iter_mut().flatten() {
                    s.in_flight = false;
                }
            }
            self.upload(i, client, weight)?;
            i
        };
        let slot = self.slots[self.cursor].as_mut()?;
        slot.in_flight = true;
        Some(slot.handle.clone())
    }

    fn prefetch(&mut self, client: &Client, current: &WeightRange) {
        while self.upcoming.front().is_some_and(|w| w.matches(current)) {
            self.upcoming.pop_front();
        }
        let Some(next) = self.upcoming.front().cloned() else {
            return;
        };
        let i = (self.cursor + 1) % QMV_SLOTS;
        if self.find(&next).is_none() && self.slots[i].as_ref().is_none_or(|s| !s.in_flight) {
            // Let the submitted projection run while the CPU fills the next weight.
            if client.flush().is_ok() {
                let _ = self.upload(i, client, &next);
            }
        }
    }
}

/// Streams `weight` into the session's unused shared Metal slot,
/// using `F_NOCACHE` parallel `pread` when backed by disk.
fn fill_quant_weight_shared_buffer(dst_base: usize, weight: &WeightRange) -> bool {
    let total_len = weight.len;

    if total_len == 0 {
        return true;
    }

    if let Some(ref f) = weight.nocache_file
        && total_len >= 256 * 1024
    {
        const CHUNK: usize = 4 * 1024 * 1024;
        let mut chunks = Vec::with_capacity(total_len.div_ceil(CHUNK));
        let mut off = 0usize;
        while off < total_len {
            let n = (total_len - off).min(CHUNK);
            chunks.push(IoChunk::Pread {
                file_off: (weight.offset + off) as u64,
                dst_addr: dst_base + off,
                len: n,
            });
            off += n;
        }
        run_io_chunks(Some(f.clone()), chunks);
        return true;
    }

    let backing: &[u8] = weight.bytes.as_ref().as_ref();
    let Some(raw) = backing.get(weight.offset..weight.offset.saturating_add(total_len)) else {
        return false;
    };
    let src_base = raw.as_ptr() as usize;
    if total_len >= 8 * 1024 * 1024 {
        let step = total_len.div_ceil(4);
        let mut chunks = Vec::with_capacity(4);
        let mut off = 0usize;
        while off < total_len {
            let n = (total_len - off).min(step);
            chunks.push(IoChunk::Memcpy {
                src_addr: src_base + off,
                dst_addr: dst_base + off,
                len: n,
            });
            off += n;
        }
        run_io_chunks(None, chunks);
    } else {
        unsafe {
            std::ptr::copy_nonoverlapping(src_base as *const u8, dst_base as *mut u8, total_len);
        }
    }

    true
}

const QMV_PIPELINES: [&str; 3] = ["gguf_qmv_bf16", "gguf_qmv_f16", "gguf_qmv_f32"];
const QMM_PIPELINES: [&str; 3] = ["gguf_qmm_bf16", "gguf_qmm_f16", "gguf_qmm_f32"];
const DEQUANT_PIPELINES: [&str; 3] = ["gguf_dequant_bf16", "gguf_dequant_f16", "gguf_dequant_f32"];
const MPP_COL_PIPELINES: [&str; 3] = ["mpp_bf16_col", "mpp_f16_col", "mpp_f32_col"];

/// Executes `output = input @ W^T (+ bias)` directly against packed GGUF super-blocks on `CubeCL`'s
/// active `MetalStream`.
pub(crate) fn try_launch_gguf_qlinear(
    input: &CubeTensor,
    weight: &crate::QuantWeightSource,
    bias: Option<&CubeTensor>,
    out_shape: Shape,
) -> Option<CubeTensor> {
    let cubecl::Device::Metal(device) = &input.device else {
        return None;
    };
    let supported = if matches!(device, cubecl_metal::MetalDevice::DefaultDevice) {
        supports_metal4()
    } else {
        let resource = input
            .client
            .get_resource::<MetalServer>(input.handle.clone())
            .ok()?;
        resource
            .resource()
            .buffer()
            .device()
            .supportsFamily(MTLGPUFamily::Metal4)
    };
    if !supported {
        return None;
    }
    let dt_idx = dtype_index(input.dtype)?;
    let (bs, bbytes) = crate::gguf::gguf_block_spec(weight.gguf_ty)?;

    let in_dims = input.meta.shape();
    if in_dims.is_empty() {
        return None;
    }
    let k = in_dims[in_dims.len() - 1];
    let n = weight.out_features;
    if weight.in_features != k || k == 0 {
        return None;
    }
    let m: usize = in_dims[..in_dims.len() - 1].iter().product();
    let total_elems = n.checked_mul(k)?;
    if !total_elems.is_multiple_of(bs) || (total_elems / bs).checked_mul(bbytes)? != weight.len {
        return None;
    }

    let client = input.client.clone();
    if m == 0 || n == 0 {
        return Some(empty_device_contiguous_dtype(
            client,
            input.device.clone(),
            out_shape,
            input.dtype,
        ));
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

    let b_cast;
    let b_ref = match bias {
        Some(b) if b.dtype == input.dtype => Some(b),
        Some(b) => {
            b_cast = cast(b.clone(), input.dtype);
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

    let resident_handle = match &weight.resident_slab {
        Some((slab, dst_off)) => Some(slab_raw_byte_handle(
            &client,
            &a_tensor.handle,
            slab,
            *dst_off,
            weight.len,
        )?),
        None => None,
    };

    let out =
        empty_device_contiguous_dtype(client.clone(), input.device.clone(), out_shape, input.dtype);
    // Serialize slot selection, upload and submission for this ring only. Other
    // encoder invocations own separate rings, even if both use the same checkpoint.
    let mut staging = None;
    let w_handle = match resident_handle {
        Some(handle) => handle,
        None => {
            let mut ring = weight.staging.ring.lock().ok()?;
            let range = WeightRange::from(weight);
            let handle = ring.load(&client, &out.handle, &range)?;
            staging = Some((ring, range));
            handle
        }
    };
    let mut prefetch = || {
        if let Some((ring, range)) = staging.as_mut() {
            ring.prefetch(&client, range);
        }
    };

    let is_quant_block =
        k.is_multiple_of(256) && matches!(weight.gguf_ty, 6 | 8 | 10 | 11 | 12 | 13 | 14);
    let use_qmv = m <= 4 && is_quant_block;
    let use_qmm = is_quant_block && ((5..=64).contains(&m) || (m > 64 && dt_idx == 2));

    let bias_handle = b_tensor_opt
        .map(|b| b.handle.clone())
        .unwrap_or_else(|| a_tensor.handle.clone());

    if use_qmv || use_qmm {
        let (ep, threads, gx, gy) = if use_qmv {
            (QMV_PIPELINES[dt_idx], 256u32, n.div_ceil(8), m.div_ceil(4))
        } else {
            (
                QMM_PIPELINES[dt_idx],
                128u32,
                n.div_ceil(32),
                m.div_ceil(32),
            )
        };
        if gx > 65_535 || gy > 65_535 {
            return None;
        }
        let params = QmvParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            lda: lda as u32,
            stride_bias: stride_bias as u32,
            has_bias: u32::from(b_tensor_opt.is_some()),
            gguf_ty: weight.gguf_ty,
            block_bytes: bbytes as u32,
        };
        client.launch(
            Box::new(PrecompiledMslKernel {
                source_tag: SRC_TAG_GGUF_QUANT,
                source: GGUF_QUANT_MSL,
                entrypoint: ep,
                threads,
            }),
            CubeCount::Static(gx as u32, gy as u32, 1),
            KernelArguments::new()
                .with_buffer_io(a_tensor.handle.clone().binding(), BufferIOAttr::ReadOnly)
                .with_buffer_io(w_handle.binding(), BufferIOAttr::ReadOnly)
                .with_buffer_io(bias_handle.binding(), BufferIOAttr::ReadOnly)
                .with_buffer_io(out.handle.clone().binding(), BufferIOAttr::ReadWrite)
                .with_info(pod_to_meta(&params)),
        );
        prefetch();
        return Some(out);
    }

    let groups = if matches!(weight.gguf_ty, 10..=14) {
        (total_elems / 256).div_ceil(8)
    } else {
        total_elems.div_ceil(256)
    };
    let gx = groups.min(65_535);
    let gy = groups.div_ceil(65_535);
    if gy > 65_535 || n.div_ceil(64) > 65_535 || m.div_ceil(64) > 65_535 {
        return None;
    }

    let deq_scratch = client.empty(total_elems.checked_mul(input.dtype.size())?);
    let deq_params = DequantParams {
        total_elems: total_elems as u64,
        grid_x: gx as u64,
        gguf_ty: weight.gguf_ty,
        _pad: 0,
    };
    client.launch(
        Box::new(PrecompiledMslKernel {
            source_tag: SRC_TAG_GGUF_QUANT,
            source: GGUF_QUANT_MSL,
            entrypoint: DEQUANT_PIPELINES[dt_idx],
            threads: 256,
        }),
        CubeCount::Static(gx as u32, gy as u32, 1),
        KernelArguments::new()
            .with_buffer_io(w_handle.binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(deq_scratch.clone().binding(), BufferIOAttr::ReadWrite)
            .with_info(pod_to_meta(&deq_params)),
    );

    let lin_params = LinearParams {
        m: m as u32,
        n: n as u32,
        k: k as u32,
        lda: lda as u32,
        ldb: k as u32,
        ldc: n as u32,
        stride_bias: stride_bias as u32,
        has_bias: u32::from(b_tensor_opt.is_some()),
        b_elem_rem: 0,
        _pad0: if n >= 8192 { 1 } else { 0 },
    };
    client.launch(
        Box::new(PrecompiledMslKernel {
            source_tag: SRC_TAG_MPP_GEMM,
            source: MPP_LINEAR_MSL,
            entrypoint: MPP_COL_PIPELINES[dt_idx],
            threads: 128,
        }),
        CubeCount::Static(n.div_ceil(64) as u32, m.div_ceil(64) as u32, 1),
        KernelArguments::new()
            .with_buffer_io(a_tensor.handle.clone().binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(deq_scratch.binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(bias_handle.binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(out.handle.clone().binding(), BufferIOAttr::ReadWrite)
            .with_info(pod_to_meta(&lin_params)),
    );

    prefetch();
    Some(out)
}
