use crate::{AdaLnSpec, QuantWeightSource, SlabSliceSpec, Upload2dSpec, linear_out_shape};
use burn::{
    backend::{Backend, TensorMetadata, tensor::FloatTensor},
    tensor::{Shape, TensorData},
};

/// Composes standard backend primitive ops (`reshape -> matmul -> add -> reshape`) as a universal
/// fallback for non-Metal4 CubeCL runtimes and differentiable `Autodiff` execution.
pub(crate) fn fallback_backend_linear<B: Backend>(
    input: FloatTensor<B>,
    weight: FloatTensor<B>,
    bias: Option<FloatTensor<B>>,
) -> FloatTensor<B> {
    let in_shape = input.shape();
    let w_shape = weight.shape();
    let out_shape = linear_out_shape(&in_shape, &w_shape);
    let rank = in_shape.num_dims();
    let k = in_shape[rank - 1];
    let n = w_shape[w_shape.num_dims() - 1];
    let m: usize = in_shape[..rank - 1].iter().product();

    let input_2d = if rank == 2 {
        input
    } else {
        B::float_reshape(input, Shape::new([m, k]))
    };

    let weight = if weight.dtype() == input_2d.dtype() {
        weight
    } else {
        B::float_cast(weight, input_2d.dtype().into())
    };

    let mut out_2d = B::float_matmul(input_2d, weight);
    if let Some(b) = bias {
        let b = if b.dtype() == out_2d.dtype() {
            b
        } else {
            B::float_cast(b, out_2d.dtype().into())
        };
        let b_2d = B::float_reshape(b, Shape::new([1, n]));
        out_2d = B::float_add(out_2d, b_2d);
    }

    if rank == 2 {
        out_2d
    } else {
        B::float_reshape(out_2d, out_shape)
    }
}

pub(crate) fn fallback_backend_qlinear<B: Backend>(
    input: FloatTensor<B>,
    weight: &QuantWeightSource,
    bias: Option<FloatTensor<B>>,
) -> FloatTensor<B> {
    let dev = input.device();
    let dtype = input.dtype();
    let raw = &weight.bytes.as_ref().as_ref()[weight.offset..weight.offset + weight.len];
    let vals =
        crate::gguf::dequantize_f32(raw, weight.gguf_ty).expect("invalid GGUF linear weight");
    let w_nk = B::float_from_data(
        TensorData::new(vals, [weight.out_features, weight.in_features]),
        &dev,
    );
    let w_cast = if w_nk.dtype() == dtype {
        w_nk
    } else {
        B::float_cast(w_nk, dtype.into())
    };
    let w_kn = B::float_swap_dims(w_cast, 0, 1);
    fallback_backend_linear::<B>(input, w_kn, bias)
}

pub(crate) fn fallback_backend_upload_2d<B: Backend>(
    seed: FloatTensor<B>,
    spec: Upload2dSpec,
) -> FloatTensor<B> {
    let dev = seed.device();
    let dtype = seed.dtype();
    let raw = &spec.bytes.as_ref().as_ref()[spec.offset..spec.offset + spec.len];
    let data = TensorData::from_bytes_vec(raw.to_vec(), Shape::new([spec.rows, spec.cols]), dtype);
    B::float_from_data(data, &dev)
}

fn read_slab_slice(src: &crate::slab::SlabInitSource, spec: &SlabSliceSpec) -> Vec<u8> {
    let mut result = vec![0; spec.len];
    let read = |offset: usize, dst: &mut [u8]| {
        #[cfg(unix)]
        if let Some(file) = &src.nocache_file {
            use std::os::unix::fs::FileExt;
            if file.read_exact_at(dst, offset as u64).is_ok() {
                return;
            }
        }
        dst.copy_from_slice(&src.fallback_bytes.as_ref().as_ref()[offset..offset + dst.len()]);
    };
    if src.segments.is_empty() {
        // Whole-checkpoint mmap slabs use the original file coordinates.
        read(spec.src_offset, &mut result);
        return result;
    }
    let end = spec
        .dst_offset
        .checked_add(spec.len)
        .expect("slab slice overflow");
    let first = src
        .segments
        .partition_point(|s| s.dst_offset + s.len <= spec.dst_offset);
    for segment in src.segments[first..]
        .iter()
        .take_while(|s| s.dst_offset < end)
    {
        let begin = spec.dst_offset.max(segment.dst_offset);
        let stop = end.min(segment.dst_offset + segment.len);
        let offset = segment.src_offset + (begin - segment.dst_offset);
        read(
            offset,
            &mut result[begin - spec.dst_offset..stop - spec.dst_offset],
        );
    }
    result
}

pub(crate) fn fallback_backend_slab_2d<B: Backend>(
    seed: FloatTensor<B>,
    spec: SlabSliceSpec,
) -> FloatTensor<B> {
    let dev = seed.device();
    let dtype = seed.dtype();
    let guard = spec.slab.inner.init.lock().unwrap();
    let src = guard
        .as_ref()
        .expect("fallback_backend_slab_2d requires SlabInitSource");
    let raw = read_slab_slice(src, &spec);
    drop(guard);
    let data = TensorData::from_bytes_vec(raw, Shape::new([spec.rows, spec.cols]), dtype);
    B::float_from_data(data, &dev)
}

pub(crate) fn fallback_backend_swiglu_2d<B: Backend>(x: FloatTensor<B>) -> FloatTensor<B> {
    use burn::tensor::{DType, Slice};
    let sh = x.shape();
    let (rows, twice) = (sh[0], sh[1]);
    let width = twice / 2;
    let dt = x.dtype();
    let gate = B::float_slice(x.clone(), &[Slice::from(0..rows), Slice::from(0..width)]);
    let up = B::float_slice(x, &[Slice::from(0..rows), Slice::from(width..twice)]);
    let gf = if dt == DType::F32 {
        gate
    } else {
        B::float_cast(gate, DType::F32.into())
    };
    let neg_g = B::float_neg(gf.clone());
    let denom = B::float_add_scalar(B::float_exp(neg_g), 1.0f32.into());
    let silu_f = B::float_div(gf, denom);
    let silu_dt = if dt == DType::F32 {
        silu_f
    } else {
        B::float_cast(silu_f, dt.into())
    };
    B::float_mul(silu_dt, up)
}

pub(crate) fn fallback_backend_linear_residual_gated<B: Backend>(
    input: FloatTensor<B>,
    weight: FloatTensor<B>,
    bias: Option<FloatTensor<B>>,
    residual: FloatTensor<B>,
    gate: FloatTensor<B>,
    spec: AdaLnSpec,
) -> FloatTensor<B> {
    use burn::tensor::{DType, Slice};
    let other = fallback_backend_linear::<B>(input, weight, bias);
    let width = residual.shape()[1];
    let dt = residual.dtype();

    if gate.shape().num_dims() == 1 {
        let g_f = if gate.dtype() == DType::F32 {
            gate
        } else {
            B::float_cast(gate, DType::F32.into())
        };
        let g_2d = B::float_reshape(g_f, Shape::new([1, width]));
        let rf = if dt == DType::F32 {
            residual
        } else {
            B::float_cast(residual, DType::F32.into())
        };
        let of = if dt == DType::F32 {
            other
        } else {
            B::float_cast(other, DType::F32.into())
        };
        let sum = B::float_add(rf, B::float_mul(of, g_2d));
        return if dt == DType::F32 {
            sum
        } else {
            B::float_cast(sum, dt.into())
        };
    }

    let m_dt = if gate.dtype() == dt {
        gate
    } else {
        B::float_cast(gate, dt.into())
    };
    let mut parts = Vec::with_capacity(spec.num_segs);
    for i in 0..spec.num_segs {
        let start = spec.seg_starts[i] as usize;
        let end = spec.seg_ends[i] as usize;
        let row = spec.seg_rows[i] as usize;
        let xs = B::float_slice(
            residual.clone(),
            &[Slice::from(start..end), Slice::from(0..width)],
        );
        let os = B::float_slice(
            other.clone(),
            &[Slice::from(start..end), Slice::from(0..width)],
        );
        let g = B::float_reshape(
            B::float_slice(
                m_dt.clone(),
                &[
                    Slice::from(row..row + 1),
                    Slice::from(spec.slot_a..spec.slot_a + 1),
                    Slice::from(0..width),
                ],
            ),
            Shape::new([1, width]),
        );
        let xf = if dt == DType::F32 {
            xs
        } else {
            B::float_cast(xs, DType::F32.into())
        };
        let of = if dt == DType::F32 {
            os
        } else {
            B::float_cast(os, DType::F32.into())
        };
        let gf = if dt == DType::F32 {
            g
        } else {
            B::float_cast(g, DType::F32.into())
        };
        let sum = B::float_add(xf, B::float_mul(of, gf));
        parts.push(if dt == DType::F32 {
            sum
        } else {
            B::float_cast(sum, dt.into())
        });
    }
    if parts.len() == 1 {
        parts.pop().unwrap()
    } else {
        B::float_cat(parts, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SlabBuilder;
    use std::sync::Arc;

    #[test]
    fn slab_fallback_reads_swapped_halves_in_destination_order() {
        let bytes: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(vec![99, 1, 2, 3, 4, 5, 6, 77]);
        let mut b = SlabBuilder::new(None, bytes);
        b.push(0, 1);
        let dst = b.push_swapped_halves(1, 6);
        let slab = b.finish();
        let mut spec = SlabSliceSpec {
            slab: slab.clone(),
            src_offset: 1,
            dst_offset: dst,
            len: 6,
            rows: 2,
            cols: 3,
        };
        let guard = slab.inner.init.lock().unwrap();
        let src = guard.as_ref().unwrap();
        assert_eq!(read_slab_slice(src, &spec), [4, 5, 6, 1, 2, 3]);
        spec.dst_offset += 2;
        spec.len = 3;
        assert_eq!(read_slab_slice(src, &spec), [6, 1, 2]);
    }
}
