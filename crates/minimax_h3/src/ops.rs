//! Tensor operator primitives and multi-tier attention routing for MiniMax H3 inference.
//!
//! This module provides shared linear projections, mixed-precision normalizations, point-wise
//! activations, partial rotary position embeddings ([`rope`]), and scaled dot-product attention
//! (`SDPA`) entry points used across [`crate::dit`], [`crate::qwen3_vl_dense`],
//! [`crate::visual_vae`], and [`crate::audio_vae`].
//!
//! # Column-Major Linear Weights
//!
//! [`col_linear`] allocates Burn `Linear` parameters in physical `[d_out, d_in]` storage with
//! transpose mappers attached. PyTorch checkpoints therefore load directly onto Metal buffers
//! with an `O(1)` logical stride flip and without upstream `LinearConfig::init`'s per-parameter
//! `device.sync()` stalls. [`apply_linear`] then dispatches GPU mixed-precision GEMMs without
//! mutating or duplicating host weights.
//!
//! # Attention Dispatch Hierarchy
//!
//! Attention uses Burn's four-dimensional module operation with bottom-right-aligned causal masking.
use crate::{DType, Device, Tensor, TensorData};
use burn::nn::{Initializer, LayerNorm, Linear};
use burn::tensor::{
    activation,
    module::{attention as burn_attention, layer_norm},
    ops::AttentionModuleOptions,
};
use contracts::{debug_requires, requires};

/// Constructs a `Linear` layer backed by column-major `[d_out, d_in]` physical storage.
///
/// Bypasses upstream `LinearConfig::init`'s per-parameter `device.sync()` barriers and attaches
/// transpose mappers for initialization, loading, and saving. PyTorch `[d_out, d_in]` checkpoint
/// tensors therefore map onto GPU memory with zero CPU transposition and zero stream stalls.
///
/// # Examples
///
/// ```no_run
/// use minimax_h3::ops::{apply_linear, col_linear};
/// use minimax_h3::Tensor;
///
/// let dev = minimax_h3::device();
/// let proj = col_linear(64, 128, true, &dev);
/// let x = Tensor::<2>::zeros([8, 64], &dev);
/// let y = apply_linear(&proj, x);
/// assert_eq!(y.dims(), [8, 128]);
/// ```
pub fn col_linear(d_in: usize, d_out: usize, bias: bool, dev: &Device) -> Linear {
    let init = Initializer::KaimingUniform {
        gain: 1.0 / 3.0_f64.sqrt(),
        fan_out_only: false,
    };
    let weight = init
        .init_with([d_out, d_in], Some(d_out), Some(d_input_nonzero(d_in)), dev)
        .save_mapper(|t| t.transpose())
        .load_mapper(|t| t.transpose())
        .init_mapper(|t| t.transpose());
    let bias = bias.then(|| {
        init.init_with([d_out], Some(d_input_nonzero(d_in)), Some(d_out), dev)
    });
    Linear { weight, bias }
}

#[inline]
fn d_input_nonzero(d_in: usize) -> usize {
    d_in.max(1)
}

/// Applies the mixed-precision affine projection `y = x W + b`, casting `layer` weights on GPU to
/// match `x.dtype()`.
///
/// Delegates to `custom_linear::apply_linear` so Metal 4 MPP or Burn matmul kernels consume
/// column-major `[d_out, d_in]` weights directly while preserving all leading dimensions of `x`.
///
/// $$y = x W + b$$
///
/// # Panics
///
/// In debug builds, panics if `D == 0` or if `x.dims()[D - 1] != layer.weight.dims()[0]`.
#[debug_requires(D >= 1, "apply_linear requires rank D >= 1")]
#[debug_requires(
    x.dims()[D - 1] == layer.weight.dims()[0],
    "apply_linear input feature dimension mismatch"
)]
#[debug_ensures(
    ret.dtype() == old(x.dtype()) && ret.dims()[D - 1] == layer.weight.dims()[1]
)]
pub fn apply_linear<const D: usize>(layer: &Linear, x: Tensor<D>) -> Tensor<D> {
    custom_linear::apply_linear(layer, x)
}

/// Applies `LayerNorm` over the trailing dimension in `F32` and casts back to `x.dtype()`.
///
/// Computes `LN(x) = ((x - mu) / sqrt(sigma^2 + eps)) * gamma + beta` after upcasting `x`,
/// `gamma`, and optional `beta` to `F32`.
///
/// $$\operatorname{LN}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} \odot \gamma + \beta$$
///
/// # Panics
///
/// In debug builds, panics if `D == 0`, if `x.dims()[D - 1] != norm.gamma.dims()[0]`, or if
/// `eps <= 0.0`.
#[debug_requires(D >= 1, "apply_layer_norm requires rank D >= 1")]
#[debug_requires(
    x.dims()[D - 1] == norm.gamma.dims()[0],
    "apply_layer_norm feature dimension mismatch"
)]
#[debug_requires(eps > 0.0, "apply_layer_norm epsilon must be positive")]
#[debug_ensures(ret.dtype() == old(x.dtype()) && ret.dims() == old(x.dims()))]
pub fn apply_layer_norm<const D: usize>(norm: &LayerNorm, x: Tensor<D>, eps: f64) -> Tensor<D> {
    let dtype = x.dtype();
    let w = norm.gamma.val().cast(DType::F32);
    let b = norm.beta.as_ref().map(|b| b.val().cast(DType::F32));
    layer_norm(x.cast(DType::F32), w, b, eps).cast(dtype)
}

/// Applies parameter-free unit-scale RMS normalization over the trailing axis in `F32`.
///
/// Computes `x / sqrt(mean(x^2) + eps)` in `F32` along dimension `D - 1` and casts the output back
/// to `x.dtype()`.
///
/// $$\operatorname{RMS}_{1}(x) = \frac{x}{\sqrt{\frac{1}{C}\sum_{i=1}^{C} x_i^2 + \varepsilon}}$$
///
/// # Panics
///
/// In debug builds, panics if `D == 0` or if `eps <= 0.0`.
#[debug_requires(D >= 1, "rms_norm_unit requires rank D >= 1")]
#[debug_requires(eps > 0.0, "rms_norm_unit epsilon must be positive")]
#[debug_ensures(ret.dtype() == old(x.dtype()) && ret.dims() == old(x.dims()))]
pub fn rms_norm_unit<const D: usize>(x: Tensor<D>, eps: f64) -> Tensor<D> {
    let dtype = x.dtype();
    let x = x.cast(DType::F32);
    let rms = (x.clone().square().mean_dim(D - 1) + eps).sqrt();
    (x / rms).cast(dtype)
}

/// Applies split-half SwiGLU activation (`[N, 2 * F] -> [N, F]`).
///
/// Splits the trailing feature axis into equal zero-copy strided halves `[g, u]`, upcasts both
/// halves to `F32`, and evaluates `(SiLU(g) * u)` in `F32` before casting back to `x.dtype()`.
///
/// $$\operatorname{SwiGLU}([g, u]) = \operatorname{SiLU}(g) \odot u, \quad \operatorname{SiLU}(g) = \frac{g}{1 + e^{-g}}$$
///
/// # Panics
///
/// In debug builds, panics if `x.dims()[1] == 0` or if `x.dims()[1]` is odd.
#[debug_requires(x.dims()[1] > 0 && x.dims()[1].is_multiple_of(2), "swiglu requires even feature width")]
#[debug_ensures(
    ret.dtype() == old(x.dtype())
        && ret.dims() == [old(x.dims()[0]), old(x.dims()[1]) / 2]
)]
pub fn swiglu(x: Tensor<2>) -> Tensor<2> {
    let [rows, two_w] = x.dims();
    let w = two_w / 2;
    let dt = x.dtype();
    let gate = x.clone().slice([0..rows, 0..w]).cast(DType::F32);
    let up = x.slice([0..rows, w..two_w]).cast(DType::F32);
    (activation::silu(gate) * up).cast(dt)
}

/// Computes the AdaLN gated residual update `x + other * gate` in `F32` and casts back to
/// `x.dtype()`.
///
/// Expects `x` and `other` of shape `[N, D]` and a broadcastable `gate` row of shape `[1, D]`.
///
/// $$y = x + \text{other} \odot g$$
///
/// # Panics
///
/// In debug builds, panics if `x.dims() != other.dims()` or if `gate.dims() != [1, x.dims()[1]]`.
#[debug_requires(x.dims() == other.dims(), "gated_residual x and other shape mismatch")]
#[debug_requires(gate.dims() == [1, x.dims()[1]], "gated_residual gate must have shape [1, D]")]
#[debug_ensures(ret.dtype() == old(x.dtype()) && ret.dims() == old(x.dims()))]
pub fn gated_residual(x: Tensor<2>, other: Tensor<2>, gate: Tensor<2>) -> Tensor<2> {
    let dtype = x.dtype();
    (x.cast(DType::F32) + other.cast(DType::F32) * gate.cast(DType::F32)).cast(dtype)
}

/// Computes numerically balanced linear interpolation `(1 - weight) * start + weight * end`.
///
/// Anchors the subtraction around `start` when `weight < 0.5` and around `end` when
/// `weight >= 0.5` to preserve endpoint accuracy near `0.0` and `1.0`.
///
/// $$\operatorname{lerp}(a, b, w) = (1 - w) a + w b$$
///
/// # Panics
///
/// In debug builds, panics if `start` and `end` differ in shape or [`DType`].
#[debug_requires(start.dims() == end.dims(), "lerp start and end shape mismatch")]
#[debug_requires(start.dtype() == end.dtype(), "lerp start and end dtype mismatch")]
#[debug_ensures(ret.dtype() == old(start.dtype()) && ret.dims() == old(start.dims()))]
pub fn lerp(start: Tensor<2>, end: Tensor<2>, weight: f32) -> Tensor<2> {
    if weight < 0.5 {
        start.clone() + (end - start) * weight
    } else {
        end.clone() - (end - start) * (1.0 - weight)
    }
}

/// Computes softmax along the trailing dimension (`D - 1`).
///
/// $$\operatorname{softmax}(x)_i = \frac{e^{x_i - \max(x)}}{\sum_j e^{x_j - \max(x)}}$$
///
/// # Panics
///
/// In debug builds, panics if `D == 0`.
#[debug_requires(D >= 1, "softmax requires rank D >= 1")]
#[debug_ensures(ret.dtype() == old(x.dtype()) && ret.dims() == old(x.dims()))]
pub fn softmax<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    activation::softmax(x, D - 1)
}

/// Broadcasts sequence-major GQA key/value heads from `[N, Hkv, D]` to `[N, Hq, D]`.
///
/// Returns `kv` unchanged when `Hkv == hq`; otherwise repeats each KV head across its
/// `hq / Hkv` query group.
///
/// # Panics
///
/// Panics if `Hkv == 0` or if `hq % Hkv != 0`.
#[requires(
    kv.dims()[1] > 0 && hq % kv.dims()[1] == 0,
    "expand_kv_heads_seq requires GQA divisibility (Hq % Hkv == 0)"
)]
#[debug_ensures(
    ret.dtype() == old(kv.dtype())
        && ret.dims() == [old(kv.dims()[0]), hq, old(kv.dims()[2])]
)]
#[inline]
pub fn expand_kv_heads_seq(kv: Tensor<3>, hq: usize) -> Tensor<3> {
    let [n, hkv, d] = kv.dims();
    if hkv == hq {
        kv
    } else {
        let group = hq / hkv;
        kv.reshape([n, hkv, 1, d])
            .expand([n, hkv, group, d])
            .reshape([n, hq, d])
    }
}

/// Computes head-major scaled dot-product attention (`[Hq, Nq, Dv]`) from `Q: [Hq, Nq, D]`,
/// `K: [Hkv, Nk, D]`, and `V: [Hkv, Nk, Dv]`.
///
/// Broadcasts groups of KV heads and forwards BHSD tensors to Burn.
///
/// # Panics
///
/// Panics if `Hkv == 0`, if `Hq % Hkv != 0`, or if `K` and `V` have different head counts. In
/// debug builds, also panics if `Q` and `K` feature widths differ or `K` and `V` sequence lengths
/// differ.
#[requires(
    k.dims()[0] > 0 && q.dims()[0] % k.dims()[0] == 0 && k.dims()[0] == v.dims()[0],
    "attention requires GQA divisibility (Hq % Hkv == 0) and matching KV head counts"
)]
#[debug_requires(
    q.dims()[2] == k.dims()[2] && k.dims()[1] == v.dims()[1],
    "attention key/value dimension mismatch"
)]
#[debug_ensures(
    ret.dtype() == old(q.dtype())
        && ret.dims() == [old(q.dims()[0]), old(q.dims()[1]), old(v.dims()[2])]
)]
pub fn attention(q: Tensor<3>, k: Tensor<3>, v: Tensor<3>, causal: bool) -> Tensor<3> {
    attention_bhsd(
        q.unsqueeze_dim(0),
        k.unsqueeze_dim(0),
        v.unsqueeze_dim(0),
        causal,
    )
    .squeeze_dim(0)
}

/// Map grouped query heads onto a broadcast dimension of Burn attention.
fn attention_bhsd(q: Tensor<4>, k: Tensor<4>, v: Tensor<4>, causal: bool) -> Tensor<4> {
    let [batch, heads, nq, d] = q.dims();
    let [_, kv_heads, nk, _] = k.dims();
    let dv = v.dims()[3];
    let dtype = q.dtype();
    let (q, k, v) = if heads == kv_heads {
        (q, k, v)
    } else {
        assert!(
            kv_heads > 0 && heads.is_multiple_of(kv_heads),
            "attention requires GQA divisibility"
        );
        let groups = heads / kv_heads;
        (
            q.reshape([batch * kv_heads, groups, nq, d]),
            k.reshape([batch * kv_heads, 1, nk, d])
                .expand([batch * kv_heads, groups, nk, d]),
            v.reshape([batch * kv_heads, 1, nk, dv])
                .expand([batch * kv_heads, groups, nk, dv]),
        )
    };
    // H3's rectangular causal fallback used a finite additive mask. Preserve the
    // fully masked query rows when there are fewer keys than queries.
    let bias = (causal && nk < nq).then(|| {
        let mask = (0..nq)
            .flat_map(|i| (0..nk).map(move |j| if j + nq > i + nk { -1e30f32 } else { 0. }))
            .collect::<Vec<_>>();
        Tensor::<4>::from_data(TensorData::new(mask, [1, 1, nq, nk]), &q.device())
    });
    let options = AttentionModuleOptions {
        is_causal: causal && bias.is_none(),
        ..Default::default()
    };
    let (q, k, v) = if bias.is_some() || k.dtype() != dtype || v.dtype() != dtype {
        (q.cast(DType::F32), k.cast(DType::F32), v.cast(DType::F32))
    } else {
        (q, k, v)
    };
    let out = burn_attention(q, k, v, None, bias, None, options);
    out.cast(dtype).reshape([batch, heads, nq, dv])
}

/// Computes sequence-major scaled dot-product attention from `Q: [Nq, Hq, D]`, `K: [Nk, Hkv, D]`,
/// and a 2D-sliced `V` tensor (`v_2d: [Nk, Hkv * Dv]`).
///
/// # Panics
///
/// Panics if `Hkv == 0`, if `Hq % Hkv != 0`, or if `v_2d` cannot be reshaped to `[Nk, Hkv, Dv]`.
pub fn attention_seq_v2d(q: Tensor<3>, k: Tensor<3>, v_2d: Tensor<2>, causal: bool) -> Tensor<3> {
    let [nk, hk, _] = k.dims();
    let dv = v_2d.dims()[1] / hk;
    attention_seq(q, k, v_2d.reshape([nk, hk, dv]), causal)
}

/// Computes Burn attention in sequence-major layout, returning `[Nq,Hq,Dv]`.
///
/// # Panics
///
/// Panics if `Hkv == 0`, if `Hq % Hkv != 0`, or if `K` and `V` have different head counts. In
/// debug builds, also panics if `Q`/`K` head dimensions or `K`/`V` sequence lengths differ.
#[requires(
    k.dims()[1] > 0 && q.dims()[1] % k.dims()[1] == 0 && k.dims()[1] == v.dims()[1],
    "attention_seq requires GQA divisibility (Hq % Hkv == 0) and matching KV head counts"
)]
#[debug_requires(
    q.dims()[2] == k.dims()[2] && k.dims()[0] == v.dims()[0],
    "attention_seq key/value dimension mismatch"
)]
#[debug_ensures(
    ret.dtype() == old(q.dtype())
        && ret.dims() == [old(q.dims()[0]), old(q.dims()[1]), old(v.dims()[2])]
)]
pub fn attention_seq(q: Tensor<3>, k: Tensor<3>, v: Tensor<3>, causal: bool) -> Tensor<3> {
    attention(
        q.swap_dims(0, 1),
        k.swap_dims(0, 1),
        v.swap_dims(0, 1),
        causal,
    )
    .swap_dims(0, 1)
}

/// Computes batched sequence-major scaled dot-product attention (`[B, Nq, Hq, Dv]`) from
/// `Q: [B, Nq, Hq, D]`, `K: [B, Nk, Hkv, D]`, and `V: [B, Nk, Hkv, Dv]`.
///
/// Permutes the inputs to BHSD for Burn attention.
///
/// # Panics
///
/// Panics if `B == 0`, if batch sizes differ across `Q`/`K`/`V`, if `Hkv == 0`, if `Hq % Hkv != 0`,
/// or if `K` and `V` head counts differ.
#[requires(
    q.dims()[0] > 0
        && q.dims()[0] == k.dims()[0]
        && q.dims()[0] == v.dims()[0]
        && k.dims()[2] > 0
        && q.dims()[2] % k.dims()[2] == 0
        && k.dims()[2] == v.dims()[2],
    "attention_batched_seq requires matching batch and GQA divisibility"
)]
#[debug_requires(
    q.dims()[3] == k.dims()[3] && k.dims()[1] == v.dims()[1],
    "attention_batched_seq key/value dimension mismatch"
)]
#[debug_ensures(
    ret.dtype() == old(q.dtype())
        && ret.dims()
            == [
                old(q.dims()[0]),
                old(q.dims()[1]),
                old(q.dims()[2]),
                old(v.dims()[3]),
            ]
)]
pub fn attention_batched_seq(q: Tensor<4>, k: Tensor<4>, v: Tensor<4>, causal: bool) -> Tensor<4> {
    attention_bhsd(
        q.swap_dims(1, 2),
        k.swap_dims(1, 2),
        v.swap_dims(1, 2),
        causal,
    )
    .swap_dims(1, 2)
}

#[cfg(test)]
/// Evaluates sequence-major scaled dot-product attention strictly from primitive `matmul`,
/// `mask_fill`, and `softmax` operations (`Q: [Nq, Hq, D]`, `K: [Nk, Hkv, D]`, `V: [Nk, Hkv, Dv]`).
///
/// Emits a pure `Matmul -> Softmax -> Matmul` Burn graph (using stride-`0` `expand` views when
/// `Hq != Hkv`) without `flash_attention` module hooks, serving as an explicit reference
/// implementation.
///
/// # Panics
///
/// Panics if `Hkv == 0`, if `Hq % Hkv != 0`, or if `K` and `V` head counts differ.
#[requires(
    k.dims()[1] > 0 && q.dims()[1] % k.dims()[1] == 0 && k.dims()[1] == v.dims()[1],
    "attention_from_primitives requires GQA divisibility (Hq % Hkv == 0) and matching KV head counts"
)]
#[debug_requires(
    q.dims()[2] == k.dims()[2] && k.dims()[0] == v.dims()[0],
    "attention_from_primitives key/value dimension mismatch"
)]
#[debug_ensures(
    ret.dtype() == old(q.dtype())
        && ret.dims() == [old(q.dims()[0]), old(q.dims()[1]), old(v.dims()[2])]
)]
pub(crate) fn attention_from_primitives(q: Tensor<3>, k: Tensor<3>, v: Tensor<3>, causal: bool) -> Tensor<3> {
    let [nq, hq, d] = q.dims();
    let [nk, hkv, _] = k.dims();
    let dv = v.dims()[2];

    let (q4, k4, v4) = if hq == hkv {
        (
            q.reshape([1, nq, hq, d]).swap_dims(1, 2),
            k.reshape([1, nk, hkv, d]).swap_dims(1, 2),
            v.reshape([1, nk, hkv, dv]).swap_dims(1, 2),
        )
    } else {
        let group = hq / hkv;
        (
            q.reshape([nq, hkv, group, d]).permute([1, 2, 0, 3]),
            k.reshape([nk, hkv, 1, d])
                .permute([1, 2, 0, 3])
                .expand([hkv, group, nk, d]),
            v.reshape([nk, hkv, 1, dv])
                .permute([1, 2, 0, 3])
                .expand([hkv, group, nk, dv]),
        )
    };

    let scale = (d as f64).sqrt().recip();
    let scores = q4.matmul(k4.swap_dims(2, 3)) * scale;
    let scores = if causal {
        let offset = nk as isize - nq as isize;
        let mask_vec: Vec<bool> = (0..nq)
            .flat_map(|i| (0..nk).map(move |j| (j as isize) > (i as isize + offset)))
            .collect();
        let mask = Tensor::<4, burn::tensor::Bool>::from_data(
            TensorData::new(mask_vec, [1, 1, nq, nk]),
            &scores.device(),
        );
        scores.mask_fill(mask, f32::NEG_INFINITY)
    } else {
        scores
    };
    let out4 = activation::softmax(scores, 3).matmul(v4);
    if hq == hkv {
        out4.swap_dims(1, 2).reshape([nq, hq, dv])
    } else {
        out4.permute([2, 0, 1, 3]).reshape([nq, hq, dv])
    }
}

/// Applies split-half partial rotary position embeddings (`RoPE`) to `x: [S, H, D]`.
///
/// Given `cos` and `sin` tables of shape `[S, R]` with `2 * R <= D`, rotates the leading two
/// width slices `a = x[.., 0..R]` and `b = x[.., R..2 * R]` into
/// `[a * cos - b * sin, b * cos + a * sin]` across all heads `H`, and concatenates any unrotated
/// tail slice `x[.., 2 * R..D]` unchanged.
///
/// $$\operatorname{RoPE}([a, b, t]) = \begin{bmatrix} a \odot \cos\theta - b \odot \sin\theta \\ b \odot \cos\theta + a \odot \sin\theta \\ t \end{bmatrix}$$
///
/// # Panics
///
/// In debug builds, panics if `cos.dims()[0] != S`, if `sin.dims() != cos.dims()`, or if
/// `2 * R > D`.
#[debug_requires(
    cos.dims()[0] == x.dims()[0] && sin.dims() == cos.dims(),
    "rope sequence/angle shape mismatch"
)]
#[debug_requires(
    cos.dims()[1] * 2 <= x.dims()[2],
    "rope rotary half-dim exceeds head_dim"
)]
#[debug_ensures(ret.dtype() == old(x.dtype()) && ret.dims() == old(x.dims()))]
pub fn rope(x: Tensor<3>, cos: Tensor<2>, sin: Tensor<2>) -> Tensor<3> {
    let [s, h, d] = x.dims();
    let r = cos.dims()[1];
    let dtype = x.dtype();
    let c = cos.cast(dtype).reshape([s, 1, r]);
    let sn = sin.cast(dtype).reshape([s, 1, r]);
    let a = x.clone().slice([0..s, 0..h, 0..r]);
    let b = x.clone().slice([0..s, 0..h, r..2 * r]);
    let mut pieces = vec![
        a.clone() * c.clone() - b.clone() * sn.clone(),
        b * c + a * sn,
    ];
    if 2 * r < d {
        pieces.push(x.slice([0..s, 0..h, 2 * r..d]));
    }
    Tensor::cat(pieces, 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seeded_tensor<const D: usize>(dims: [usize; D], seed: u64, dev: &Device) -> Tensor<D> {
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

    #[test]
    fn odd_length_attention_matches_fp32() {
        let dev = crate::device();
        for (nq, nk, causal) in [(100, 130, false), (100, 100, true)] {
            let q = seeded_tensor([nq, 4, 128], 1, &dev).cast(DType::BF16);
            let k = seeded_tensor([nk, 4, 128], 2, &dev).cast(DType::BF16);
            let v = seeded_tensor([nk, 4, 128], 3, &dev).cast(DType::BF16);

            let actual = attention_seq(q.clone(), k.clone(), v.clone(), causal)
                .cast(DType::F32)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let reference = attention_seq(
                q.cast(DType::F32),
                k.cast(DType::F32),
                v.cast(DType::F32),
                causal,
            )
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nr = 0.0f64;
            let mut max_abs = 0.0f32;
            for (&a, &r) in actual.iter().zip(&reference) {
                dot += (a as f64) * (r as f64);
                na += (a as f64) * (a as f64);
                nr += (r as f64) * (r as f64);
                max_abs = max_abs.max((a - r).abs());
            }
            let cosine = dot / (na.sqrt() * nr.sqrt());
            assert!(
                cosine > 0.9999 && max_abs < 0.02,
                "causal={causal}: cosine={cosine:.6}, max_abs={max_abs:.6}"
            );
        }
    }

    #[test]
    fn gqa_attention_matches_fp32_primitives() {
        let dev = crate::device();
        // Exercise head expansion for both D128 BF16 and larger FP32 heads.
        // and the `F32` query-chunked path.
        for (nq, nk, hq, hkv, d, causal, dtype) in [
            (65, 97, 8, 2, 128, true, DType::BF16),
            (48, 64, 8, 1, 128, false, DType::F32),
            (24, 32, 8, 2, 320, true, DType::F32),
        ] {
            let q = seeded_tensor([nq, hq, d], 11, &dev).cast(dtype);
            let k = seeded_tensor([nk, hkv, d], 12, &dev).cast(dtype);
            let v = seeded_tensor([nk, hkv, d], 13, &dev).cast(dtype);

            let actual = attention_seq(q.clone(), k.clone(), v.clone(), causal)
                .cast(DType::F32)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();

            let k_exp = expand_kv_heads_seq(k.cast(DType::F32), hq);
            let v_exp = expand_kv_heads_seq(v.cast(DType::F32), hq);
            let reference = attention_from_primitives(q.cast(DType::F32), k_exp, v_exp, causal)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();

            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nr = 0.0f64;
            let mut max_abs = 0.0f32;
            for (&a, &r) in actual.iter().zip(&reference) {
                dot += (a as f64) * (r as f64);
                na += (a as f64) * (a as f64);
                nr += (r as f64) * (r as f64);
                max_abs = max_abs.max((a - r).abs());
            }
            let cosine = dot / (na.sqrt() * nr.sqrt());
            let tol = if dtype == DType::BF16 { 0.025 } else { 1e-3 };
            assert!(
                cosine > 0.9999 && max_abs < tol,
                "d={d} hq={hq} hkv={hkv} causal={causal}: cosine={cosine:.6}, max_abs={max_abs:.6}"
            );
        }
    }

    #[test]
    fn causal_attention_with_fewer_keys_preserves_the_finite_mask_rows() {
        let dev = crate::device();
        let q = Tensor::<3>::zeros([1, 3, 1], &dev);
        let k = Tensor::<3>::zeros([1, 2, 1], &dev);
        let v = Tensor::<3>::from_data([[[1.0f32], [3.]]], &dev);
        let actual = attention(q, k, v, true)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(actual, [2., 1., 2.]);
    }

    #[test]
    #[should_panic(expected = "GQA divisibility")]
    fn attention_seq_rejects_non_divisible_gqa_heads() {
        let dev = crate::device();
        let q = seeded_tensor([8, 6, 64], 21, &dev);
        let k = seeded_tensor([8, 4, 64], 22, &dev);
        let v = seeded_tensor([8, 4, 64], 23, &dev);
        let _ = attention_seq(q, k, v, false);
    }

    #[test]
    fn vision_d72_and_audio_d256_match_fp32_attention() {
        let dev = crate::device();
        // VisionModel-like shape (`D = 72`, sequence-major `F32` GQA)
        let q_vis = seeded_tensor([37, 6, 72], 31, &dev);
        let k_vis = seeded_tensor([53, 2, 72], 32, &dev);
        let v_vis = seeded_tensor([53, 2, 72], 33, &dev);
        crate::sync_only(&dev).unwrap();

        let out_vis = attention_seq(q_vis.clone(), k_vis.clone(), v_vis.clone(), false)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        let ref_vis = attention_from_primitives(
            q_vis,
            expand_kv_heads_seq(k_vis, 6),
            expand_kv_heads_seq(v_vis, 6),
            false,
        )
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
        for (&a, &r) in out_vis.iter().zip(&ref_vis) {
            assert!((a - r).abs() < 5e-4, "vis d=72 mismatch: {a} vs {r}");
        }

        // AudioVae Bottleneck-like shape (`D = 256`, head-major causal `F32`)
        let q_aud = seeded_tensor([4, 41, 256], 41, &dev);
        let k_aud = seeded_tensor([2, 41, 256], 42, &dev);
        let v_aud = seeded_tensor([2, 41, 256], 43, &dev);
        crate::sync_only(&dev).unwrap();

        let expected = attention_from_primitives(
            q_aud.clone().swap_dims(0, 1),
            k_aud.clone().swap_dims(0, 1),
            v_aud.clone().swap_dims(0, 1),
            true,
        )
        .swap_dims(0, 1)
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
        let out_aud = attention(q_aud, k_aud, v_aud, true)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(
            out_aud
                .iter()
                .zip(expected)
                .all(|(a, r)| (a - r).abs() < 5e-4)
        );
    }

    #[test]
    fn swiglu_bf16_wide_strided_matches_f32_reference() {
        let dev = crate::device();
        let (rows, w) = (19usize, 2048usize);
        let mut raw = Vec::with_capacity(rows * 2 * w);
        for i in 0..(rows * 2 * w) {
            let v = (((i * 97 + 13) % 503) as f32 - 251.0) / 17.0;
            raw.push(if i % 511 == 0 { v * 128.0 } else { v });
        }
        let x_bf16 = Tensor::<2>::from_data(TensorData::new(raw, [rows, 2 * w]), &dev)
            .cast(DType::BF16);
        let x_ref = x_bf16
            .clone()
            .cast(DType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let got = swiglu(x_bf16)
            .cast(DType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(got.len(), rows * w);
        for r in 0..rows {
            for c in 0..w {
                let g = x_ref[r * 2 * w + c];
                let u = x_ref[r * 2 * w + w + c];
                let exp = half::bf16::from_f32((g / (1.0 + (-g).exp())) * u).to_f32();
                let act = got[r * w + c];
                let tol = exp.abs() * 0.01 + 1e-3;
                assert!(
                    (act - exp).abs() <= tol,
                    "swiglu mismatch at ({r}, {c}): got {act}, expected {exp}"
                );
            }
        }
    }
}
