#[cfg(doc)]
use crate::CustomLinearBackend;
use crate::slab::SharedWeightSlab;
use burn::tensor::Shape;
use std::{fmt, fs::File, sync::Arc};

/// Reusable upload slots for weights from one store or one ordered encoder invocation.
/// Queued Burn operations retain their staging handles when they are executed lazily.
#[derive(Clone, Default)]
pub struct GgufStaging {
    #[cfg(all(target_vendor = "apple", feature = "metal"))]
    pub(crate) ring: Arc<std::sync::Mutex<crate::metal::QmvStagingRing>>,
}

/// Zero-copy view over a raw GGUF quantized or unquantized 2D `[out_features, in_features]`
/// weight slice (`F32=0`, `F16=1`, `Q5_0=6`, `Q8_0=8`, `Q2_K=10`, `Q3_K=11`, `Q4_K=12`,
/// `Q5_K=13`, `Q6_K=14`, `BF16=30`), optionally pre-staged into a resident [`SharedWeightSlab`].
#[derive(Clone)]
pub struct QuantWeightSource {
    /// Shared reference to the backing GGUF memory map or byte buffer.
    pub bytes: Arc<dyn AsRef<[u8]> + Send + Sync>,
    /// Optional `F_NOCACHE` file descriptor for page-cache-bypassing `pread` on Apple platforms.
    pub nocache_file: Option<Arc<File>>,
    /// Byte offset of this tensor's first block inside [`Self::bytes`] (and [`Self::nocache_file`]).
    pub offset: usize,
    /// Total packed byte length of this tensor (`(out_features * in_features / block_elems) * block_bytes`).
    pub len: usize,
    /// Raw GGUF `ggml_type` discriminant (`0`, `1`, `6`, `8`, `10..=14`, or `30`).
    pub gguf_ty: u32,
    /// Output feature count (`N`, number of rows in `[out_features, in_features]`).
    pub out_features: usize,
    /// Input feature count (`K`, number of columns in `[out_features, in_features]`).
    pub in_features: usize,
    /// Optional `(slab, dst_offset)` when the packed blocks have been staged into a [`SharedWeightSlab`].
    pub resident_slab: Option<(SharedWeightSlab, usize)>,
    /// Upload storage shared by streamed projections in this invocation.
    pub staging: GgufStaging,
}

impl QuantWeightSource {
    /// Set up one-weight lookahead on a fresh ring for this ordered execution.
    pub fn prefetch_sequence(weights: &mut [Self]) {
        #[cfg(all(target_vendor = "apple", feature = "metal"))]
        {
            let staging = GgufStaging {
                ring: Arc::new(std::sync::Mutex::new(
                    crate::metal::QmvStagingRing::with_weights(weights),
                )),
            };
            for weight in weights {
                weight.staging = staging.clone();
            }
        }
        #[cfg(not(all(target_vendor = "apple", feature = "metal")))]
        let _ = weights;
    }

    /// Attaches a pre-staged [`SharedWeightSlab`] and 256-byte-aligned `dst_offset` to this weight view.
    pub fn with_resident_slab(mut self, slab: SharedWeightSlab, dst_offset: usize) -> Self {
        self.resident_slab = Some((slab, dst_offset));
        self
    }
}

impl fmt::Debug for QuantWeightSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QuantWeightSource")
            .field("offset", &self.offset)
            .field("len", &self.len)
            .field("gguf_ty", &self.gguf_ty)
            .field("out_features", &self.out_features)
            .field("in_features", &self.in_features)
            .field("resident", &self.resident_slab.is_some())
            .finish()
    }
}

/// Direct unified-memory 2D byte upload source (`[rows, cols]` matching `seed.dtype()`),
/// retaining `Arc` ownership over the backing `Mmap`/buffer across lazy `Fusion` streams.
#[derive(Clone)]
pub struct Upload2dSpec {
    /// Shared byte buffer or memory map holding the raw tensor payload.
    pub bytes: Arc<dyn AsRef<[u8]> + Send + Sync>,
    /// Start byte offset within [`Self::bytes`].
    pub offset: usize,
    /// Byte length of the `[rows, cols]` slice (`rows * cols * elem_size`).
    pub len: usize,
    /// Leading row count of the uploaded 2D tensor.
    pub rows: usize,
    /// Trailing column count of the uploaded 2D tensor.
    pub cols: usize,
}

impl fmt::Debug for Upload2dSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Upload2dSpec")
            .field("offset", &self.offset)
            .field("len", &self.len)
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .finish()
    }
}

/// Host-side output shape derivation (`[spec.rows, spec.cols]`) for [`CustomLinearBackend::custom_upload_2d`].
pub fn upload_2d_shape(_seed: &Shape, spec: &Upload2dSpec) -> Shape {
    Shape::new([spec.rows, spec.cols])
}

/// Contiguous `(src_offset, dst_offset, len)` byte copy segment within a [`SharedWeightSlab`].
#[derive(Clone, Copy, Debug)]
pub struct SlabSegment {
    /// Source byte offset in the checkpoint file or fallback byte buffer.
    pub src_offset: usize,
    /// Destination byte offset inside the realized [`SharedWeightSlab`] `MTLBuffer`.
    pub dst_offset: usize,
    /// Number of bytes to copy for this segment.
    pub len: usize,
}

/// Sub-slice descriptor extracting a zero-copy `[rows, cols]` tensor from a [`SharedWeightSlab`].
#[derive(Clone, Debug)]
pub struct SlabSliceSpec {
    /// Owning [`SharedWeightSlab`] realized on first slice access.
    pub slab: SharedWeightSlab,
    /// Original byte offset for a whole-file mmap slab with no packing segments.
    pub src_offset: usize,
    /// 256-byte-aligned byte offset inside the realized [`SharedWeightSlab`] `MTLBuffer`.
    pub dst_offset: usize,
    /// Byte length of the `[rows, cols]` slice (`rows * cols * elem_size`).
    pub len: usize,
    /// Leading row count of the extracted 2D tensor.
    pub rows: usize,
    /// Trailing column count of the extracted 2D tensor.
    pub cols: usize,
}

/// Host-side output shape derivation (`[spec.rows, spec.cols]`) for [`CustomLinearBackend::custom_slab_2d`].
pub fn slab_2d_shape(_seed: &Shape, spec: &SlabSliceSpec) -> Shape {
    Shape::new([spec.rows, spec.cols])
}

/// Up to 16 coalesced segment-to-row assignments for fused GEMM gated-residual epilogues
/// ([`CustomLinearBackend::custom_linear_residual_gated`] and
/// [`CustomLinearBackend::custom_linear_residual_gated_no_bias`]).
#[derive(Clone, Copy, Debug)]
pub struct AdaLnSpec {
    /// Active segment count in `0..=16`.
    pub num_segs: usize,
    /// Inclusive start row index in `input`/`residual` for each active segment.
    pub seg_starts: [u32; 16],
    /// Exclusive end row index in `input`/`residual` for each active segment.
    pub seg_ends: [u32; 16],
    /// Gate table row index `gate[row, .., ..]` for each active segment.
    pub seg_rows: [u32; 16],
    /// Gate slot index along axis `1` of `gate` (`0` for 1D LayerScale vectors).
    pub slot_a: usize,
    /// Reserved secondary slot index (`0`).
    pub slot_b: usize,
}

pub(crate) fn is_packed_contiguous(shape: &[usize], strides: &[usize]) -> bool {
    if shape.len() != strides.len() {
        return false;
    }
    let mut expected = 1usize;
    for (&dim, &st) in shape.iter().rev().zip(strides.iter().rev()) {
        if dim > 1 && st != expected {
            return false;
        }
        expected = expected.saturating_mul(dim.max(1));
    }
    true
}

/// Pure host-side output shape derivation (`[M, K] x [K, 2*W] -> [M, W]`) for fused `Linear + SwiGLU`.
pub fn linear_swiglu_out_shape(input: &Shape, weight: &Shape) -> Shape {
    let mut dims = input.to_vec();
    let out_features = weight[weight.num_dims() - 1] / 2;
    if let Some(last) = dims.last_mut() {
        *last = out_features;
    }
    Shape::from(dims)
}

/// Pure host-side output shape derivation (`[.., d_in] x [d_in, d_out] -> [.., d_out]`).
/// Executes immediately during `Fusion` stream registration without reading GPU memory.
pub fn linear_out_shape(input: &Shape, weight: &Shape) -> Shape {
    let mut dims = input.to_vec();
    let out_features = weight[weight.num_dims() - 1];
    if let Some(last) = dims.last_mut() {
        *last = out_features;
    }
    Shape::from(dims)
}

/// Host-side output shape derivation for [`QuantWeightSource`] (`[.., d_in] -> [.., out_features]`).
pub fn qlinear_out_shape(input: &Shape, weight: &QuantWeightSource) -> Shape {
    let mut dims = input.to_vec();
    if let Some(last) = dims.last_mut() {
        *last = weight.out_features;
    }
    Shape::from(dims)
}
