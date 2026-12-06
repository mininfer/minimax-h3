//! Qwen3-VL 32B dense multimodal text and vision towers with `< 1 GiB` GGUF GPU streaming.
//!
//! This module implements the text conditioning tower ([`TextModel`], [`encode_gguf_states`],
//! [`encode_text`]) and 27-block vision encoder ([`VisionModel`]) that produce prompt embeddings
//! for [`crate::dit`].
//!
//! # Text Tower (`model.*`)
//!
//! - **Causal GQA and 3-axis MRoPE**: Each [`TextLayer`] runs causal Grouped-Query Attention
//!   (`64` query heads and `8` KV heads of width `128` in Qwen3-VL 32B) with per-head `q_norm`
//!   and `k_norm` ([`RmsNorm`]) and interleaved 3-axis Multimodal RoPE (`base = 5,000,000`,
//!   cycling `[t, h, w]` across the first `60` rotary pairs and assigning the trailing `4` pairs
//!   to axis `0`), followed by a SwiGLU MLP.
//! - **DeepStack multimodal injection**: [`VisionModel`] taps intermediate features at blocks `8`,
//!   `16`, and `24` (`0`-indexed) through `deepstack_merger_list` and stores them in
//!   [`Features::deepstack`]. During text encoding, those three feature maps are added residually
//!   into the corresponding [`VisualSpan`] token slices after text layers `0`, `1`, and `2`.
//! - **Unnormalized final hidden states**: Neither [`TextModel::encode_states`] nor
//!   [`encode_gguf_states`] applies a final output `RMSNorm` (`model.norm`), because MiniMax H3's
//!   [`crate::dit::Dit::condition_proj`] and [`crate::dit::TokenRefiner`] expect the raw
//!   final-layer hidden states directly.
//! - **Bounded-memory GGUF streaming**: [`encode_gguf_states`] batch-uploads all layers' small 1D
//!   norm weights and biases upfront in `2..=5` `Tensor::from_data` transfers, streams quantized
//!   2D projections directly on GPU via `custom_linear::gguf_qlinear_optional` without host `F32`
//!   dequantization, and calls [`crate::sync_and_cleanup`] every `10` layers so 32B unified-memory
//!   residency stays under `< 1 GiB`.
//!
//! # Vision Tower (`visual.*`)
//!
//! [`VisionModel::encode`] consumes temporal pairs of RGB frames (`[T, H, W, 3]` in `[0.0, 1.0]`,
//! `T % 2 == 0`, `H` and `W` divisible by `32`). Spatiotemporal `2 x 16 x 16` patch packing is
//! factored across intermediate `reshape`/`permute` steps of rank `<= 8` to stay within CubeCL's
//! tensor rank limit. After adding bilinearly interpolated `48 x 48` learned spatial embeddings,
//! `27` windowed [`VisionBlock`]s apply 2D RoPE (`base = 10,000`) within each temporal pair before
//! `2x2` spatial [`PatchMerger`]s project tokens to the text hidden width (`5120`).
use crate::gguf::GgufStore;
use crate::model_store::{StoreProbe, f32_pytorch_store, pytorch_store};
use crate::norm::RmsNorm;
use crate::ops::{self, apply_layer_norm, apply_linear, col_linear};
use crate::{DType, Device, Tensor, TensorData, sync_and_cleanup};
use anyhow::{Result, anyhow, ensure};
use burn::module::{Module, Param};
use burn::nn::{Embedding, EmbeddingConfig, Initializer, LayerNorm, LayerNormConfig, Linear};
use burn::store::{ModuleSnapshot, ModuleStore};
use burn::tensor::activation::{gelu, gelu_approximate};
use contracts::debug_requires;
use std::path::Path;

// ============================================================================
// Tokenization & Multimodal Feature Spans
// ============================================================================

/// Tokenizes `prompt` using a HuggingFace `tokenizer.json` file at `path` without adding special
/// tokens.
///
/// # Errors
///
/// Returns an error if `path` cannot be loaded, if tokenization fails, or if `prompt` produces
/// zero token IDs.
pub fn tokenize(path: &Path, prompt: &str) -> Result<Vec<u32>> {
    let t = tokenizers::Tokenizer::from_file(path).map_err(|e| anyhow!("{e}"))?;
    let ids = t
        .encode(prompt, false)
        .map_err(|e| anyhow!("{e}"))?
        .get_ids()
        .to_vec();
    ensure!(!ids.is_empty(), "prompt contains no tokens");
    Ok(ids)
}

/// Encoded stem embeddings, DeepStack tap features, and pre-merge patch grid produced by
/// [`VisionModel::encode`].
pub struct Features {
    /// Final `2x2`-merged visual token embeddings of shape `[N / 4, merger_out]` (`[N / 4, 5120]`)
    /// substituted at visual placeholder positions prior to layer `0`.
    pub embedding: Tensor<2>,
    /// Intermediate `2x2`-merged visual embeddings tapped after vision blocks `8`, `16`, and `24`
    /// and injected residually after text layers `0`, `1`, and `2`.
    pub deepstack: Vec<Tensor<2>>,
    /// Unmerged patch grid dimensions `[gt, gh, gw]` (`[T / 2, H / 16, W / 16]`).
    pub grid: [usize; 3],
}

/// Contiguous visual token span inside a multimodal prompt sequence.
pub struct VisualSpan {
    /// Starting token index in the prompt sequence where `features.embedding` begins.
    pub start: usize,
    /// Stem and DeepStack visual representations covering `start..start + features.embedding.dims()[0]`.
    pub features: Features,
}

fn mrope_cos_sin(positions: &[[f32; 3]], head_dim: usize, device: &Device) -> (Tensor<2>, Tensor<2>) {
    let seq = positions.len();
    let half = head_dim / 2;
    let interleaved = (half / 3) * 3; // 60 out of 64 for head_dim = 128
    let mut angles = Vec::with_capacity(seq * half);
    for pos in positions {
        for j in 0..half {
            let axis = if j < interleaved { j % 3 } else { 0 };
            angles.push(pos[axis] * 5_000_000f32.powf(-(j as f32) / (half as f32)));
        }
    }
    let a = Tensor::<2>::from_data(TensorData::new(angles, [seq, half]), device);
    (a.clone().cos(), a.sin())
}

fn inject_deepstack(
    h: Tensor<2>,
    layer_idx: usize,
    visual: &[VisualSpan],
    dtype: DType,
) -> Tensor<2> {
    if layer_idx >= 3 || visual.is_empty() {
        return h;
    }
    let [seq, hidden] = h.dims();
    let mut pieces = Vec::new();
    let mut off = 0usize;
    for span in visual {
        if layer_idx >= span.features.deepstack.len() {
            continue;
        }
        let n = span.features.embedding.dims()[0];
        if span.start > off {
            pieces.push(h.clone().slice([off..span.start, 0..hidden]));
        }
        pieces.push(
            h.clone().slice([span.start..span.start + n, 0..hidden])
                + span.features.deepstack[layer_idx].clone().cast(dtype),
        );
        off = span.start + n;
    }
    if pieces.is_empty() {
        return h;
    }
    if off < seq {
        pieces.push(h.slice([off..seq, 0..hidden]));
    }
    Tensor::cat(pieces, 0)
}

// ============================================================================
// Text Tower (`model.*`, 50 layers in Qwen3-VL 32B)
// ============================================================================

/// Structural hyperparameters of the Qwen3-VL text backbone probed from checkpoint tensors.
#[derive(Clone, Debug)]
pub struct TextConfig {
    /// Token vocabulary size (`model.embed_tokens.weight` row count).
    pub vocab_size: usize,
    /// Transformer hidden dimension (`5120` in Qwen3-VL 32B).
    pub hidden_size: usize,
    /// Number of decoder layers (`model.layers.*`).
    pub num_layers: usize,
    /// Total query projection width (`q_heads * head_dim`, e.g. `8192`).
    pub q_dim: usize,
    /// Total key/value projection width (`kv_heads * head_dim`, e.g. `1024`).
    pub kv_dim: usize,
    /// Per-head attention width (`128`).
    pub head_dim: usize,
    /// SwiGLU MLP intermediate width (`gate_proj` / `up_proj` output width).
    pub intermediate_size: usize,
    /// Whether `q_proj`, `k_proj`, and `v_proj` carry additive biases.
    pub qkv_bias: bool,
    /// Whether `o_proj` carries an additive bias.
    pub o_bias: bool,
    /// Whether `gate_proj`, `up_proj`, and `down_proj` carry additive biases.
    pub mlp_bias: bool,
    /// Epsilon (`1e-6`) used by layer and QK [`RmsNorm`] modules.
    pub rms_eps: f64,
}

impl TextConfig {
    /// Infers [`TextConfig`] dimensions and bias flags from `model.*` entries in `store`.
    ///
    /// # Errors
    ///
    /// Returns an error if `model.layers.*` or required layer-0 projection tensors are missing.
    pub fn from_store<S: ModuleStore>(store: &mut S) -> Result<Self> {
        let num_layers = store.count_layers("model.layers", "input_layernorm.weight")?;
        ensure!(num_layers > 0, "no model.layers.* found in text encoder checkpoint");
        let embed_shape = store.shape("model.embed_tokens.weight")?;
        let q_shape = store.shape("model.layers.0.self_attn.q_proj.weight")?;
        let k_shape = store.shape("model.layers.0.self_attn.k_proj.weight")?;
        let qn_shape = store.shape("model.layers.0.self_attn.q_norm.weight")?;
        let gate_shape = store.shape("model.layers.0.mlp.gate_proj.weight")?;
        Ok(Self {
            vocab_size: embed_shape[0],
            hidden_size: q_shape[1],
            num_layers,
            q_dim: q_shape[0],
            kv_dim: k_shape[0],
            head_dim: qn_shape[0],
            intermediate_size: gate_shape[0],
            qkv_bias: store.has("model.layers.0.self_attn.q_proj.bias")?,
            o_bias: store.has("model.layers.0.self_attn.o_proj.bias")?,
            mlp_bias: store.has("model.layers.0.mlp.gate_proj.bias")?,
            rms_eps: 1e-6,
        })
    }
}

/// Grouped-Query Attention projections and per-head QK [`RmsNorm`] inside [`TextLayer`].
#[derive(Module, Debug)]
pub struct TextAttention {
    /// Query projection (`hidden_size -> q_dim`, e.g. `5120 -> 8192` for `64 x 128` heads).
    pub q_proj: Linear,
    /// Key projection (`hidden_size -> kv_dim`, e.g. `5120 -> 1024` for `8 x 128` heads).
    pub k_proj: Linear,
    /// Value projection (`hidden_size -> kv_dim`).
    pub v_proj: Linear,
    /// Output projection (`q_dim -> hidden_size`).
    pub o_proj: Linear,
    /// Per-head query [`RmsNorm`] (`[head_dim]`, `eps = 1e-6`).
    pub q_norm: RmsNorm,
    /// Per-head key [`RmsNorm`] (`[head_dim]`, `eps = 1e-6`).
    pub k_norm: RmsNorm,
}

/// Split-projection SwiGLU feed-forward network inside [`TextLayer`].
#[derive(Module, Debug)]
pub struct TextMlp {
    /// Gate projection (`hidden_size -> intermediate_size`) fed into `F32` SiLU.
    pub gate_proj: Linear,
    /// Up projection (`hidden_size -> intermediate_size`).
    pub up_proj: Linear,
    /// Down projection (`intermediate_size -> hidden_size`).
    pub down_proj: Linear,
}

/// Single Qwen3-VL causal decoder layer with GQA, QK-RMSNorm, 3-axis MRoPE, and SwiGLU MLP.
#[derive(Module, Debug)]
pub struct TextLayer {
    /// Pre-attention [`RmsNorm`] over `hidden_size`.
    pub input_layernorm: RmsNorm,
    /// Causal Grouped-Query Attention sublayer.
    pub self_attn: TextAttention,
    /// Pre-MLP [`RmsNorm`] over `hidden_size`.
    pub post_attention_layernorm: RmsNorm,
    /// SwiGLU feed-forward sublayer.
    pub mlp: TextMlp,
}

impl TextLayer {
    /// Allocates an uninitialized [`TextLayer`] matching `cfg` on `dev`.
    pub fn new(cfg: &TextConfig, dev: &Device) -> Self {
        Self {
            input_layernorm: RmsNorm::new(cfg.hidden_size, cfg.rms_eps, dev),
            self_attn: TextAttention {
                q_proj: col_linear(cfg.hidden_size, cfg.q_dim, cfg.qkv_bias, dev),
                k_proj: col_linear(cfg.hidden_size, cfg.kv_dim, cfg.qkv_bias, dev),
                v_proj: col_linear(cfg.hidden_size, cfg.kv_dim, cfg.qkv_bias, dev),
                o_proj: col_linear(cfg.q_dim, cfg.hidden_size, cfg.o_bias, dev),
                q_norm: RmsNorm::new(cfg.head_dim, cfg.rms_eps, dev),
                k_norm: RmsNorm::new(cfg.head_dim, cfg.rms_eps, dev),
            },
            post_attention_layernorm: RmsNorm::new(cfg.hidden_size, cfg.rms_eps, dev),
            mlp: TextMlp {
                gate_proj: col_linear(cfg.hidden_size, cfg.intermediate_size, cfg.mlp_bias, dev),
                up_proj: col_linear(cfg.hidden_size, cfg.intermediate_size, cfg.mlp_bias, dev),
                down_proj: col_linear(cfg.intermediate_size, cfg.hidden_size, cfg.mlp_bias, dev),
            },
        }
    }

    /// Evaluates one causal GQA + MRoPE + SwiGLU decoder layer over `h: [seq, hidden_size]`.
    ///
    /// - `h' = h + W_o * CausalGQA(RoPE(RMS_q(W_q n_1)), RoPE(RMS_k(W_k n_1)), W_v n_1),  n_1 = RMS_1(h)`
    /// - `y = h' + W_down * (SiLU(W_gate n_2) * (W_up n_2)),  n_2 = RMS_2(h')`
    ///
    /// $$h' = h + W_o \operatorname{CausalGQA}\!\left(\operatorname{RoPE}(\operatorname{RMS}_q(W_q n_1)), \operatorname{RoPE}(\operatorname{RMS}_k(W_k n_1)), W_v n_1\right)$$
    /// $$y = h' + W_{\text{down}}\!\left(\operatorname{SiLU}(W_{\text{gate}} n_2) \odot (W_{\text{up}} n_2)\right)$$
    ///
    /// # Panics
    ///
    /// Panics if GQA head counts violate `q_heads % kv_heads == 0`. In debug builds, also panics
    /// if `h` or `cos`/`sin` dimensions mismatch layer norms.
    #[debug_requires(
        h.dims()[1] == self.input_layernorm.gamma.dims()[0],
        "TextLayer hidden_size mismatch"
    )]
    #[debug_requires(
        cos.dims()[0] == h.dims()[0]
            && sin.dims() == cos.dims()
            && cos.dims()[1] * 2 == self.self_attn.q_norm.gamma.dims()[0],
        "TextLayer MRoPE cos/sin shape mismatch"
    )]
    #[debug_ensures(ret.dtype() == old(h.dtype()) && ret.dims() == old(h.dims()))]
    pub fn forward(&self, h: Tensor<2>, cos: &Tensor<2>, sin: &Tensor<2>) -> Tensor<2> {
        let [seq, _] = h.dims();
        let head_dim = self.self_attn.q_norm.gamma.dims()[0];
        let q_dim = self.self_attn.q_proj.weight.dims()[1];
        let kv_dim = self.self_attn.k_proj.weight.dims()[1];
        let q_heads = q_dim / head_dim;
        let kv_heads = kv_dim / head_dim;

        let n = self.input_layernorm.forward(h.clone());
        let q = apply_linear(&self.self_attn.q_proj, n.clone()).reshape([seq, q_heads, head_dim]);
        let k = apply_linear(&self.self_attn.k_proj, n.clone()).reshape([seq, kv_heads, head_dim]);
        let v = apply_linear(&self.self_attn.v_proj, n).reshape([seq, kv_heads, head_dim]);

        let q = ops::rope(self.self_attn.q_norm.forward(q), cos.clone(), sin.clone());
        let k = ops::rope(self.self_attn.k_norm.forward(k), cos.clone(), sin.clone());

        let attn = ops::attention_seq(q, k, v, true).reshape([seq, q_dim]);
        let h = h + apply_linear(&self.self_attn.o_proj, attn);

        let n = self.post_attention_layernorm.forward(h.clone());
        let gate = apply_linear(&self.mlp.gate_proj, n.clone());
        let up = apply_linear(&self.mlp.up_proj, n);
        // let act = ops::swiglu(Tensor::cat(vec![gate, up], 1));
        let act = burn::tensor::activation::silu(gate.cast(DType::F32)).cast(up.dtype()) * up;
        h + apply_linear(&self.mlp.down_proj, act)
    }
}

/// Inner Qwen3-VL `model.*` container holding token embeddings and decoder layers (without final norm).
#[derive(Module, Debug)]
pub struct TextBackbone {
    /// Vocabulary embedding table (`[vocab_size, hidden_size]`).
    pub embed_tokens: Embedding,
    /// Ordered stack of causal [`TextLayer`] blocks.
    pub layers: Vec<TextLayer>,
}

/// Full resident SafeTensors Qwen3-VL text encoder (`model.*` namespace).
#[derive(Module, Debug)]
pub struct TextModel {
    /// Underlying `model.*` backbone matching SafeTensors parameter paths.
    pub model: TextBackbone,
}

impl TextModel {
    /// Loads a resident [`TextModel`] from a SafeTensors file or sharded directory at `path`,
    /// ignoring any `visual.*` vision-tower weights in the same checkpoint.
    ///
    /// # Errors
    ///
    /// Returns an error if `path` cannot be opened, if `TextConfig` probing fails, or if any
    /// `model.*` layer parameter is missing or malformed.
    pub fn load_safetensors(path: &Path, dev: &Device) -> Result<Self> {
        let mut store = pytorch_store(path)?;
        let cfg = TextConfig::from_store(&mut store)?;
        let mut tm = Self {
            model: TextBackbone {
                embed_tokens: EmbeddingConfig::new(cfg.vocab_size, cfg.hidden_size).init(dev),
                layers: (0..cfg.num_layers)
                    .map(|_| TextLayer::new(&cfg, dev))
                    .collect(),
            },
        };
        let mut sub = store.without_prefix("visual.").allow_partial(true);
        let applied = tm.load_from(&mut sub).map_err(|e| anyhow!("{e}"))?;
        ensure!(
            applied.missing.is_empty() && applied.errors.is_empty(),
            "TextModel load errors: missing={:?}, errors={:?}",
            applied.missing,
            applied.errors
        );
        Ok(tm)
    }

    /// Runs all resident [`TextLayer`]s over token/multimodal stem embeddings `h: [seq, hidden_size]`,
    /// injecting DeepStack [`VisualSpan`] residuals after layers `0`, `1`, and `2` and returning
    /// the unnormalized final-layer hidden state consumed by MiniMax H3.
    ///
    /// # Errors
    ///
    /// Returns an error if `positions.len() != h.dims()[0]`.
    pub fn encode_states(
        &self,
        h: Tensor<2>,
        positions: &[[f32; 3]],
        visual: &[VisualSpan],
        dtype: DType,
    ) -> Result<Tensor<2>> {
        let seq = h.dims()[0];
        ensure!(positions.len() == seq, "MRoPE length mismatch");
        let dev = h.device();
        let head_dim = self.model.layers[0].self_attn.q_norm.gamma.dims()[0];
        let (cos, sin) = mrope_cos_sin(positions, head_dim, &dev);
        let mut h = h.cast(dtype);
        let total = self.model.layers.len();
        for (i, layer) in self.model.layers.iter().enumerate() {
            h = layer.forward(h, &cos, &sin);
            h = inject_deepstack(h, i, visual, dtype);
            if i % 10 == 9 {
                eprintln!("Qwen layer {}/{total}", i + 1);
            }
        }
        Ok(h)
    }
}

/// Streams all Qwen3-VL text layers directly from GGUF quantized super-blocks on GPU, returning
/// the unnormalized final-layer hidden states (`[seq, hidden_size]`) required by MiniMax H3.
///
/// Batch-uploads all layers' 1D norm weights and optional biases upfront in `2..=5` host-to-device
/// transfers, executes 2D projections via `custom_linear::gguf_qlinear_optional` without host `F32`
/// dequantization, injects DeepStack [`VisualSpan`] features after layers `0`, `1`, and `2`, and
/// calls [`crate::sync_and_cleanup`] every `10` layers (plus once upon completion) so 32B unified
/// memory residency stays under `< 1 GiB`.
///
/// # Errors
///
/// Returns an error if `positions.len() != h.dims()[0]`, if required GGUF tensors are missing, or
/// if Metal synchronization fails.
pub fn encode_gguf_states(
    store: &mut GgufStore,
    h: Tensor<2>,
    positions: &[[f32; 3]],
    visual: &[VisualSpan],
    dtype: DType,
    dev: &Device,
) -> Result<Tensor<2>> {
    let seq = h.dims()[0];
    ensure!(positions.len() == seq, "MRoPE length mismatch");
    let cfg = TextConfig::from_store(store)?;
    let (cos, sin) = mrope_cos_sin(positions, cfg.head_dim, dev);
    let mut h = h.cast(dtype);
    let q_heads = cfg.q_dim / cfg.head_dim;
    let kv_heads = cfg.kv_dim / cfg.head_dim;
    let nl = cfg.num_layers;

    // Batch-upload all 50 layers' tiny 1D norms & biases in 2-5 `Tensor::from_data` calls total
    // instead of 350 per-layer GPU stream flushes!
    let mut hidden_norms = Vec::with_capacity(nl * 2 * cfg.hidden_size);
    let mut head_norms = Vec::with_capacity(nl * 2 * cfg.head_dim);
    let mut q_biases = Vec::new();
    let mut k_biases = Vec::new();
    let mut v_biases = Vec::new();
    let mut o_biases = Vec::new();
    let mut mlp_biases = Vec::new();

    for i in 0..nl {
        let p = format!("model.layers.{i}.");
        hidden_norms.extend_from_slice(&store.dequantize_1d_f32(&format!("{p}input_layernorm.weight"))?);
        hidden_norms.extend_from_slice(&store.dequantize_1d_f32(&format!("{p}post_attention_layernorm.weight"))?);
        head_norms.extend_from_slice(&store.dequantize_1d_f32(&format!("{p}self_attn.q_norm.weight"))?);
        head_norms.extend_from_slice(&store.dequantize_1d_f32(&format!("{p}self_attn.k_norm.weight"))?);
        if cfg.qkv_bias {
            q_biases.extend_from_slice(&store.dequantize_1d_f32(&format!("{p}self_attn.q_proj.bias"))?);
            k_biases.extend_from_slice(&store.dequantize_1d_f32(&format!("{p}self_attn.k_proj.bias"))?);
            v_biases.extend_from_slice(&store.dequantize_1d_f32(&format!("{p}self_attn.v_proj.bias"))?);
        }
        if cfg.o_bias {
            o_biases.extend_from_slice(&store.dequantize_1d_f32(&format!("{p}self_attn.o_proj.bias"))?);
        }
        if cfg.mlp_bias {
            mlp_biases.extend_from_slice(&store.dequantize_1d_f32(&format!("{p}mlp.gate_proj.bias"))?);
            mlp_biases.extend_from_slice(&store.dequantize_1d_f32(&format!("{p}mlp.up_proj.bias"))?);
            mlp_biases.extend_from_slice(&store.dequantize_1d_f32(&format!("{p}mlp.down_proj.bias"))?);
        }
    }

    let hidden_norm_t = Tensor::<2>::from_data(TensorData::new(hidden_norms, [nl * 2, cfg.hidden_size]), dev);
    let head_norm_t = Tensor::<2>::from_data(TensorData::new(head_norms, [nl * 2, cfg.head_dim]), dev);
    let q_bias_t = cfg.qkv_bias.then(|| Tensor::<2>::from_data(TensorData::new(q_biases, [nl, cfg.q_dim]), dev).cast(dtype));
    let kv_bias_t = cfg.qkv_bias.then(|| {
        let mut kv_all = Vec::with_capacity(nl * 2 * cfg.kv_dim);
        for i in 0..nl {
            kv_all.extend_from_slice(&k_biases[i * cfg.kv_dim..(i + 1) * cfg.kv_dim]);
            kv_all.extend_from_slice(&v_biases[i * cfg.kv_dim..(i + 1) * cfg.kv_dim]);
        }
        Tensor::<2>::from_data(TensorData::new(kv_all, [nl * 2, cfg.kv_dim]), dev).cast(dtype)
    });
    let o_bias_t = cfg.o_bias.then(|| Tensor::<2>::from_data(TensorData::new(o_biases, [nl, cfg.hidden_size]), dev).cast(dtype));
    let mlp_bias_t = cfg.mlp_bias.then(|| {
        let stride = 2 * cfg.intermediate_size + cfg.hidden_size;
        Tensor::<1>::from_data(TensorData::new(mlp_biases, [nl * stride]), dev).cast(dtype)
    });

    let mut projections = Vec::with_capacity(nl);
    for i in 0..nl {
        let weight = |suffix| store.quant_weight(&format!("model.layers.{i}.{suffix}.weight"));
        projections.push([
            weight("self_attn.q_proj")?, weight("self_attn.k_proj")?,
            weight("self_attn.v_proj")?, weight("self_attn.o_proj")?,
            weight("mlp.gate_proj")?, weight("mlp.up_proj")?, weight("mlp.down_proj")?,
        ]);
    }
    custom_linear::QuantWeightSource::prefetch_sequence(projections.as_flattened_mut());

    for (i, [wq, wk, wv, wo, wg, wu, wd]) in projections.into_iter().enumerate() {
        let in_norm = RmsNorm {
            gamma: Param::from_tensor(hidden_norm_t.clone().slice([i * 2..i * 2 + 1, 0..cfg.hidden_size]).reshape([cfg.hidden_size])),
            eps: cfg.rms_eps,
        };
        let post_norm = RmsNorm {
            gamma: Param::from_tensor(hidden_norm_t.clone().slice([i * 2 + 1..i * 2 + 2, 0..cfg.hidden_size]).reshape([cfg.hidden_size])),
            eps: cfg.rms_eps,
        };
        let q_norm = RmsNorm {
            gamma: Param::from_tensor(head_norm_t.clone().slice([i * 2..i * 2 + 1, 0..cfg.head_dim]).reshape([cfg.head_dim])),
            eps: cfg.rms_eps,
        };
        let k_norm = RmsNorm {
            gamma: Param::from_tensor(head_norm_t.clone().slice([i * 2 + 1..i * 2 + 2, 0..cfg.head_dim]).reshape([cfg.head_dim])),
            eps: cfg.rms_eps,
        };

        let qb = q_bias_t.as_ref().map(|t| t.clone().slice([i..i + 1, 0..cfg.q_dim]).reshape([cfg.q_dim]));
        let kb = kv_bias_t.as_ref().map(|t| t.clone().slice([i * 2..i * 2 + 1, 0..cfg.kv_dim]).reshape([cfg.kv_dim]));
        let vb = kv_bias_t.as_ref().map(|t| t.clone().slice([i * 2 + 1..i * 2 + 2, 0..cfg.kv_dim]).reshape([cfg.kv_dim]));
        let ob = o_bias_t.as_ref().map(|t| t.clone().slice([i..i + 1, 0..cfg.hidden_size]).reshape([cfg.hidden_size]));
        let (gb, ub, db) = match &mlp_bias_t {
            Some(mb) => {
                let st = 2 * cfg.intermediate_size + cfg.hidden_size;
                let base = i * st;
                let im = cfg.intermediate_size;
                (
                    Some(mb.clone().slice(base..base + im)),
                    Some(mb.clone().slice(base + im..base + 2 * im)),
                    Some(mb.clone().slice(base + 2 * im..base + st)),
                )
            }
            None => (None, None, None),
        };

        let n = in_norm.forward(h.clone());
        let q = custom_linear::gguf_qlinear_optional(
            n.clone(),
            wq,
            qb,
        )
        .reshape([seq, q_heads, cfg.head_dim]);
        let k = custom_linear::gguf_qlinear_optional(
            n.clone(),
            wk,
            kb,
        )
        .reshape([seq, kv_heads, cfg.head_dim]);
        let v = custom_linear::gguf_qlinear_optional(
            n,
            wv,
            vb,
        )
        .reshape([seq, kv_heads, cfg.head_dim]);

        let q = ops::rope(q_norm.forward(q), cos.clone(), sin.clone());
        let k = ops::rope(k_norm.forward(k), cos.clone(), sin.clone());

        let attn = ops::attention_seq(q, k, v, true).reshape([seq, cfg.q_dim]);
        h = h
            + custom_linear::gguf_qlinear_optional(
                attn,
                wo,
                ob,
            );

        let n2 = post_norm.forward(h.clone());
        let gate = custom_linear::gguf_qlinear_optional(
            n2.clone(),
            wg,
            gb,
        );
        let up = custom_linear::gguf_qlinear_optional(
            n2,
            wu,
            ub,
        );
        let act = burn::tensor::activation::silu(gate.cast(DType::F32)).cast(up.dtype()) * up;
        h = h
            + custom_linear::gguf_qlinear_optional(
                act,
                wd,
                db,
            );

        h = inject_deepstack(h, i, visual, dtype);
        if i % 10 == 9 {
            sync_and_cleanup(dev)?;
            eprintln!("Qwen layer {}/{}", i + 1, nl);
        }
    }
    sync_and_cleanup(dev)?;
    // H3 consumes the unnormalized final-layer hidden state.
    Ok(h)
}

/// Encodes pure text token `ids` into unnormalized final-layer hidden states (`[ids.len(), hidden_size]`)
/// by streaming layers from either a `.safetensors` or `.gguf` Qwen3-VL checkpoint at `weights`.
///
/// Assigns sequential diagonal MRoPE coordinates `[i, i, i]` to token `i`. For `.safetensors`
/// checkpoints, loads and drops one [`TextLayer`] at a time (flushing allocator pools every `5`
/// layers); for `.gguf` checkpoints, delegates to [`encode_gguf_states`].
///
/// # Errors
///
/// Returns an error if `weights` cannot be opened, if checkpoint tensors fail to load, or if device
/// synchronization fails.
pub fn encode_text(
    weights: &Path,
    ids: &[u32],
    dtype: DType,
    dev: &Device,
) -> Result<Tensor<2>> {
    let seq = ids.len();
    let positions: Vec<[f32; 3]> = (0..seq).map(|i| [i as f32; 3]).collect();
    if weights.extension().and_then(|e| e.to_str()) == Some("safetensors") {
        let mut store = pytorch_store(weights)?;
        let cfg = TextConfig::from_store(&mut store)?;
        let mut embed = EmbeddingConfig::new(cfg.vocab_size, cfg.hidden_size).init(dev);
        let mut emb_sub = store.sub_store("model.embed_tokens.");
        let applied = embed.load_from(&mut emb_sub).map_err(|e| anyhow!("{e}"))?;
        ensure!(
            applied.missing.is_empty() && applied.errors.is_empty(),
            "embed_tokens load failed: missing={:?}, errors={:?}",
            applied.missing,
            applied.errors
        );
        let idx = Tensor::<1, burn::tensor::Int>::from_data(
            TensorData::new(ids.iter().map(|&x| x as i32).collect(), [seq]),
            dev,
        )
        .unsqueeze::<2>();
        let mut h = embed.forward(idx).reshape([seq, cfg.hidden_size]).cast(dtype);
        drop(embed);

        let (cos, sin) = mrope_cos_sin(&positions, cfg.head_dim, dev);
        for i in 0..cfg.num_layers {
            let mut sub = store.sub_store(&format!("model.layers.{i}."));
            let mut layer = TextLayer::new(&cfg, dev);
            let applied = layer.load_from(&mut sub).map_err(|e| anyhow!("{e}"))?;
            ensure!(
                applied.missing.is_empty() && applied.errors.is_empty(),
                "Qwen layer {i} load failed: missing={:?}, errors={:?}",
                applied.missing,
                applied.errors
            );
            h = layer.forward(h, &cos, &sin);
            drop(layer);
            if i % 5 == 4 {
                sync_and_cleanup(dev)?;
            }
            if i % 10 == 9 {
                eprintln!("Qwen layer {}/{}", i + 1, cfg.num_layers);
            }
        }
        sync_and_cleanup(dev)?;
        Ok(h)
    } else {
        let mut g = GgufStore::open(weights, dtype)?;
        let h = g.embedding(ids, dev)?.cast(dtype);
        encode_gguf_states(&mut g, h, &positions, &[], dtype, dev)
    }
}

// ============================================================================
// Vision Tower (`visual.*`, 27 ViT blocks + DeepStack mergers)
// ============================================================================

/// Structural hyperparameters of the Qwen3-VL `visual.*` ViT tower probed from a checkpoint.
#[derive(Clone, Debug)]
pub struct VisionConfig {
    /// Vision transformer hidden dimension (`1152`).
    pub dim: usize,
    /// Number of [`VisionBlock`] layers (`27`).
    pub num_blocks: usize,
    /// Fused QKV output width (`3 * dim = 3456`).
    pub qkv_dim: usize,
    /// Vision MLP hidden width (`linear_fc1` output dimension).
    pub mlp_dim: usize,
    /// Whether `visual.blocks.*.attn.qkv` carries a bias.
    pub qkv_bias: bool,
    /// Whether `visual.blocks.*.attn.proj` carries a bias.
    pub proj_bias: bool,
    /// Whether `visual.blocks.*.mlp.linear_fc1` and `linear_fc2` carry biases.
    pub mlp_bias: bool,
    /// Input width to [`PatchMerger`] (`4 * dim = 4608` for `2x2` spatial merging).
    pub merger_in: usize,
    /// Intermediate width of [`PatchMerger`] (`linear_fc1` output, `4608`).
    pub merger_hidden: usize,
    /// Output width of [`PatchMerger`] matching text `hidden_size` (`5120`).
    pub merger_out: usize,
    /// Whether [`PatchMerger`] linear layers carry biases.
    pub merger_bias: bool,
    /// Number of DeepStack tap mergers (`3`, tapped at blocks `8`, `16`, and `24`).
    pub num_deepstack: usize,
    /// Number of learned spatial position tokens (`2304` for a `48 x 48` base grid).
    pub pos_tokens: usize,
}

impl VisionConfig {
    /// Probes `visual.*` tensor shapes and bias flags from `store` to build a [`VisionConfig`].
    ///
    /// # Errors
    ///
    /// Returns an error if `visual.blocks.*` or merger/position tensors are missing.
    pub fn from_store<S: ModuleStore>(store: &mut S) -> Result<Self> {
        let num_blocks = store.count_layers("visual.blocks", "norm1.weight")?;
        ensure!(num_blocks > 0, "no visual.blocks.* found in vision checkpoint");
        let dim = store.shape("visual.blocks.0.norm1.weight")?[0];
        let qkv_dim = store.shape("visual.blocks.0.attn.qkv.weight")?[0];
        let mlp_dim = store.shape("visual.blocks.0.mlp.linear_fc1.weight")?[0];
        let fc1_shape = store.shape("visual.merger.linear_fc1.weight")?;
        let fc2_shape = store.shape("visual.merger.linear_fc2.weight")?;
        let pos_tokens = store.shape("visual.pos_embed.weight")?[0];
        let num_deepstack = store.count_layers("visual.deepstack_merger_list", "norm.weight")?;
        Ok(Self {
            dim,
            num_blocks,
            qkv_dim,
            mlp_dim,
            qkv_bias: store.has("visual.blocks.0.attn.qkv.bias")?,
            proj_bias: store.has("visual.blocks.0.attn.proj.bias")?,
            mlp_bias: store.has("visual.blocks.0.mlp.linear_fc1.bias")?,
            merger_in: fc1_shape[1],
            merger_hidden: fc1_shape[0],
            merger_out: fc2_shape[0],
            merger_bias: store.has("visual.merger.linear_fc1.bias")?,
            num_deepstack,
            pos_tokens,
        })
    }
}

/// 3D spatiotemporal patch projection weights (`2 x 16 x 16` RGB tubes -> `dim`).
#[derive(Module, Debug)]
pub struct PatchProj {
    /// Convolution kernel stored as `[dim, 3, 2, 16, 16]` and flattened to `[dim, 1536]` in GEMM form.
    pub weight: Param<Tensor<5>>,
    /// Per-channel bias of shape `[dim]`.
    pub bias: Param<Tensor<1>>,
}

/// Patch embedding wrapper matching `visual.patch_embed.proj.*` checkpoint paths.
#[derive(Module, Debug)]
pub struct PatchEmbed {
    /// Underlying `2 x 16 x 16` patch projection.
    pub proj: PatchProj,
}

/// Learned 2D spatial position table (`[pos_tokens, dim]`, e.g. `48 x 48` bilinearly interpolated).
#[derive(Module, Debug)]
pub struct PosEmbed {
    /// Flattened `[grid_side * grid_side, dim]` spatial embedding table.
    pub weight: Param<Tensor<2>>,
}

/// Multi-head (`16 x 72`) self-attention projections inside [`VisionBlock`].
#[derive(Module, Debug)]
pub struct VisionAttention {
    /// Fused QKV projection (`dim -> 3 * dim`, e.g. `1152 -> 3456`).
    pub qkv: Linear,
    /// Output projection (`dim -> dim`).
    pub proj: Linear,
}

/// Two-layer tanh-approximate GELU feed-forward network inside [`VisionBlock`].
#[derive(Module, Debug)]
pub struct VisionMlp {
    /// Up projection (`dim -> mlp_dim`).
    pub linear_fc1: Linear,
    /// Down projection (`mlp_dim -> dim`).
    pub linear_fc2: Linear,
}

/// Temporal-pair windowed Vision Transformer block with 2D RoPE and `LayerNorm`.
#[derive(Module, Debug)]
pub struct VisionBlock {
    /// Pre-attention `LayerNorm` (`eps = 1e-6`).
    pub norm1: LayerNorm,
    /// Windowed bidirectional self-attention sublayer.
    pub attn: VisionAttention,
    /// Pre-MLP `LayerNorm` (`eps = 1e-6`).
    pub norm2: LayerNorm,
    /// GELU feed-forward sublayer.
    pub mlp: VisionMlp,
}

impl VisionBlock {
    /// Allocates an uninitialized [`VisionBlock`] from `cfg` on `dev`.
    pub fn new(cfg: &VisionConfig, dev: &Device) -> Self {
        Self {
            norm1: LayerNormConfig::new(cfg.dim).with_epsilon(1e-6).init(dev),
            attn: VisionAttention {
                qkv: col_linear(cfg.dim, cfg.qkv_dim, cfg.qkv_bias, dev),
                proj: col_linear(cfg.dim, cfg.dim, cfg.proj_bias, dev),
            },
            norm2: LayerNormConfig::new(cfg.dim).with_epsilon(1e-6).init(dev),
            mlp: VisionMlp {
                linear_fc1: col_linear(cfg.dim, cfg.mlp_dim, cfg.mlp_bias, dev),
                linear_fc2: col_linear(cfg.mlp_dim, cfg.dim, cfg.mlp_bias, dev),
            },
        }
    }

    /// Evaluates bidirectional 2D-RoPE self-attention independently within each of `gt` temporal
    /// windows of `spatial` (`gh * gw`) tokens, followed by the GELU MLP.
    ///
    /// - `x' = x + W_proj * Attn_win(RoPE(Q), RoPE(K), V),  [Q, K, V] = W_qkv(LN_1(x))`
    /// - `y = x' + W_2 * GELU_tanh(W_1 * LN_2(x'))`
    ///
    /// $$x' = x + W_{\text{proj}}\operatorname{Attn}_{\text{win}}\!\left(\operatorname{RoPE}(Q), \operatorname{RoPE}(K), V\right), \quad y = x' + W_2 \operatorname{GELU}_{\tanh}\!\left(W_1 \operatorname{LN}_2(x')\right)$$
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `gt == 0`, `spatial == 0`, `x.dims()[0] != gt * spatial`, or if
    /// feature/RoPE dimensions mismatch.
    #[debug_requires(
        gt > 0 && spatial > 0 && x.dims()[0] == gt * spatial,
        "VisionBlock sequence length must equal gt * spatial"
    )]
    #[debug_requires(
        x.dims()[1] == self.norm1.gamma.dims()[0],
        "VisionBlock hidden dimension mismatch"
    )]
    #[debug_requires(
        cos.dims()[0] == x.dims()[0]
            && sin.dims() == cos.dims()
            && x.dims()[1] % (cos.dims()[1] * 2) == 0,
        "VisionBlock 2D RoPE shape mismatch"
    )]
    #[debug_ensures(ret.dtype() == old(x.dtype()) && ret.dims() == old(x.dims()))]
    pub fn forward(
        &self,
        x: Tensor<2>,
        cos: &Tensor<2>,
        sin: &Tensor<2>,
        gt: usize,
        spatial: usize,
    ) -> Tensor<2> {
        let [n, dim] = x.dims();
        let head_dim = cos.dims()[1] * 2; // 72
        let heads = dim / head_dim; // 16

        let a = apply_layer_norm(&self.norm1, x.clone(), 1e-6);
        let qkv = apply_linear(&self.attn.qkv, a).reshape([n, 3, heads, head_dim]);
        let split = |j: usize| {
            qkv.clone()
                .slice([0..n, j..j + 1, 0..heads, 0..head_dim])
                .reshape([n, heads, head_dim])
        };
        let q = ops::rope(split(0), cos.clone(), sin.clone());
        let k = ops::rope(split(1), cos.clone(), sin.clone());
        let v = custom_linear::into_contiguous(split(2));

        let mut chunks = Vec::with_capacity(gt);
        for tt in 0..gt {
            let range = tt * spatial..(tt + 1) * spatial;
            let part = |z: &Tensor<3>| z.clone().slice([range.clone(), 0..heads, 0..head_dim]);
            chunks.push(
                ops::attention_seq(part(&q), part(&k), part(&v), false).reshape([spatial, dim]),
            );
        }
        let x = x + apply_linear(&self.attn.proj, Tensor::cat(chunks, 0));

        let a = apply_layer_norm(&self.norm2, x.clone(), 1e-6);
        let a = apply_linear(&self.mlp.linear_fc1, a);
        x + apply_linear(&self.mlp.linear_fc2, gelu_approximate(a))
    }
}

/// `2x2` spatial token merger (`[N, dim] -> [N / 4, merger_out]`) projecting vision tokens into
/// the text hidden space.
#[derive(Module, Debug)]
pub struct PatchMerger {
    /// `LayerNorm` applied either before (`[dim]`) or after (`[4 * dim]`) `2x2` token grouping.
    pub norm: LayerNorm,
    /// First MLP projection (`4 * dim -> merger_hidden`, e.g. `4608 -> 4608`).
    pub linear_fc1: Linear,
    /// Second MLP projection (`merger_hidden -> merger_out`, e.g. `4608 -> 5120`).
    pub linear_fc2: Linear,
}

impl PatchMerger {
    /// Creates a [`PatchMerger`] using post-reshape `LayerNorm` (`[4 * dim]`) when
    /// `post_reshape == true` (`deepstack_merger_list`) or pre-reshape `LayerNorm` (`[dim]`) when
    /// `post_reshape == false` (`visual.merger`).
    pub fn new(cfg: &VisionConfig, post_reshape: bool, dev: &Device) -> Self {
        let norm_dim = if post_reshape { cfg.merger_in } else { cfg.dim };
        Self {
            norm: LayerNormConfig::new(norm_dim).with_epsilon(1e-6).init(dev),
            linear_fc1: col_linear(cfg.merger_in, cfg.merger_hidden, cfg.merger_bias, dev),
            linear_fc2: col_linear(cfg.merger_hidden, cfg.merger_out, cfg.merger_bias, dev),
        }
    }

    /// Merges `2x2`-ordered patch tokens `[N, D]` into `[N / 4, D_out]` via `LayerNorm`,
    /// `linear_fc1`, exact `GELU`, and `linear_fc2`.
    ///
    /// - Pre-reshape (`visual.merger`): `y = W_2 * GELU(W_1 * Reshape_{N/4, 4D}(LN(x)))`
    /// - Post-reshape (`deepstack_merger_list`): `y = W_2 * GELU(W_1 * LN(Reshape_{N/4, 4D}(x)))`
    ///
    /// $$y = W_2 \operatorname{GELU}\!\left(W_1 \, \mathcal{N}_{2\times 2}(x)\right)$$
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `N == 0`, `N % 4 != 0`, or `4 * D != linear_fc1.in_features`.
    #[debug_requires(
        x.dims()[0] > 0 && x.dims()[0] % 4 == 0,
        "PatchMerger token count must be a positive multiple of 4"
    )]
    #[debug_requires(
        x.dims()[1] * 4 == self.linear_fc1.weight.dims()[0],
        "PatchMerger input width mismatch"
    )]
    #[debug_ensures(
        ret.dtype() == old(x.dtype())
            && ret.dims() == [old(x.dims()[0]) / 4, self.linear_fc2.weight.dims()[1]]
    )]
    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let n = x.dims()[0];
        let merged = self.linear_fc1.weight.dims()[0]; // 4608
        let norm_dim = self.norm.gamma.dims()[0];
        let x = if norm_dim == merged {
            apply_layer_norm(&self.norm, x.reshape([n / 4, merged]), 1e-6)
        } else {
            apply_layer_norm(&self.norm, x, 1e-6).reshape([n / 4, merged])
        };
        let x = apply_linear(&self.linear_fc1, x);
        apply_linear(&self.linear_fc2, gelu(x))
    }
}

/// Inner `visual.*` ViT module hierarchy (27 [`VisionBlock`]s + DeepStack and stem [`PatchMerger`]s).
#[derive(Module, Debug)]
pub struct VisionBackbone {
    /// Spatiotemporal `2 x 16 x 16` patch stem.
    pub patch_embed: PatchEmbed,
    /// Learned `48 x 48` spatial position embedding table.
    pub pos_embed: PosEmbed,
    /// Stack of `27` windowed 2D-RoPE [`VisionBlock`] layers.
    pub blocks: Vec<VisionBlock>,
    /// Three post-reshape [`PatchMerger`]s tapped after blocks `8`, `16`, and `24`.
    pub deepstack_merger_list: Vec<PatchMerger>,
    /// Final pre-reshape [`PatchMerger`] producing stem embeddings after block `26`.
    pub merger: PatchMerger,
}

impl VisionBackbone {
    /// Allocates an uninitialized [`VisionBackbone`] from `cfg` on `dev`.
    pub fn new(cfg: &VisionConfig, dev: &Device) -> Self {
        Self {
            patch_embed: PatchEmbed {
                proj: PatchProj {
                    weight: Initializer::Zeros.init([cfg.dim, 3, 2, 16, 16], dev),
                    bias: Initializer::Zeros.init([cfg.dim], dev),
                },
            },
            pos_embed: PosEmbed {
                weight: Initializer::Zeros.init([cfg.pos_tokens, cfg.dim], dev),
            },
            blocks: (0..cfg.num_blocks)
                .map(|_| VisionBlock::new(cfg, dev))
                .collect(),
            deepstack_merger_list: (0..cfg.num_deepstack)
                .map(|_| PatchMerger::new(cfg, true, dev))
                .collect(),
            merger: PatchMerger::new(cfg, false, dev),
        }
    }
}

/// Qwen3-VL 27-block vision encoder (`visual.*` namespace) supporting both SafeTensors and GGUF.
#[derive(Module, Debug)]
pub struct VisionModel {
    /// Underlying `visual.*` ViT backbone.
    pub visual: VisionBackbone,
}

impl VisionModel {
    /// Loads [`VisionModel`] from the `visual.*` tensors inside an open [`GgufStore`].
    ///
    /// # Errors
    ///
    /// Returns an error if `VisionConfig` probing fails or if any `visual.*` tensor is missing or
    /// incompatible.
    pub fn load_from_gguf(store: &GgufStore, dev: &Device) -> Result<Self> {
        let mut probe = store.sub_store("");
        let cfg = VisionConfig::from_store(&mut probe)?;
        let mut sub = store.sub_store("visual.");
        let mut visual = VisionBackbone::new(&cfg, dev);
        let applied = visual.load_from(&mut sub).map_err(|e| anyhow!("{e}"))?;
        ensure!(
            applied.missing.is_empty() && applied.errors.is_empty(),
            "VisionModel GGUF load errors: missing={:?}, errors={:?}",
            applied.missing,
            applied.errors
        );
        Ok(Self { visual })
    }

    /// Loads [`VisionModel`] in `F32` from either a `.safetensors` or `.gguf` file at `path`.
    ///
    /// # Errors
    ///
    /// Returns an error if `path` cannot be opened or if `visual.*` weights fail validation.
    pub fn load(path: &Path, dev: &Device) -> Result<Self> {
        if path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            let mut store = f32_pytorch_store(path)?;
            let cfg = VisionConfig::from_store(&mut store)?;
            let mut sub = store.sub_store("visual.");
            let mut visual = VisionBackbone::new(&cfg, dev);
            let applied = visual.load_from(&mut sub).map_err(|e| anyhow!("{e}"))?;
            ensure!(
                applied.missing.is_empty() && applied.errors.is_empty(),
                "VisionModel safetensors load errors: missing={:?}, errors={:?}",
                applied.missing,
                applied.errors
            );
            Ok(Self { visual })
        } else {
            let g = GgufStore::open(path, DType::F32)?;
            Self::load_from_gguf(&g, dev)
        }
    }

    /// Encodes temporal pairs of RGB frames `pixels: [T, H, W, 3]` in `[0.0, 1.0]` into stem and
    /// DeepStack [`Features`].
    ///
    /// Rescales pixels to `[-1.0, 1.0]`, packs `2 x 16 x 16` patches in `2x2` spatial merger order
    /// using rank-`<= 8` `reshape`/`permute` stages (staying within CubeCL's rank-`8` ceiling),
    /// adds bilinearly interpolated `48 x 48` position embeddings, runs `27` windowed 2D-RoPE
    /// [`VisionBlock`]s tapping indices `8`, `16`, and `24` for [`Features::deepstack`], and merges
    /// final tokens to `[N / 4, 5120]`.
    ///
    /// # Errors
    ///
    /// Returns an error if `pixels` does not satisfy `C == 3`, `T > 0`, `T % 2 == 0`, `H % 32 == 0`,
    /// and `W % 32 == 0`, or if reading `pos_embed` fails.
    pub fn encode(&self, pixels: Tensor<4>) -> Result<Features> {
        let [t, h, wi, c] = pixels.dims();
        ensure!(
            c == 3 && t > 0 && t % 2 == 0 && h % 32 == 0 && wi % 32 == 0,
            "vision requires pairs of frames and a canvas divisible by 32"
        );
        let gt = t / 2;
        let gh = h / 16;
        let gw = wi / 16;
        let n = gt * gh * gw;

        // Split spatial and temporal packing to stay within CubeCL's rank-8 limit.
        let patches = (pixels.cast(DType::F32) * 2.0 - 1.0)
            .reshape([t, gh / 2, 32, gw / 2, 32, 3])
            .permute([0, 1, 3, 2, 4, 5])
            .reshape([t, gh / 2, gw / 2, 2, 16, 2, 16, 3])
            .permute([0, 1, 2, 3, 5, 7, 4, 6])
            .reshape([gt, 2, gh / 2, gw / 2, 2, 2, 3, 256])
            .permute([0, 2, 3, 4, 5, 6, 1, 7])
            .reshape([n, 1536]);

        self.encode_patches(patches, [gt, gh, gw])
    }

    /// Runs the vision tower on normalized Qwen patches in spatial merger order.
    /// Returns an error when the grid cannot be merged in 2x2 groups or disagrees with the rows.
    pub fn encode_patches(&self, patches: Tensor<2>, grid: [usize; 3]) -> Result<Features> {
        let [gt, gh, gw] = grid;
        let n = gt
            .checked_mul(gh)
            .and_then(|x| x.checked_mul(gw))
            .ok_or_else(|| anyhow!("vision grid overflow"))?;
        ensure!(
            n > 0 && gh % 2 == 0 && gw % 2 == 0 && patches.dims() == [n, 1536],
            "invalid vision patch grid {grid:?} for {:?}",
            patches.dims()
        );
        let dev = patches.device();
        let dim = self.visual.pos_embed.weight.dims()[1];

        let weight = self
            .visual
            .patch_embed
            .proj
            .weight
            .val()
            .cast(DType::F32)
            .reshape([dim, 1536]);
        let bias = self
            .visual
            .patch_embed
            .proj
            .bias
            .val()
            .cast(DType::F32)
            .reshape([1, dim]);
        let mut x = patches.matmul(weight.transpose()) + bias;

        let pos_tokens = self.visual.pos_embed.weight.dims()[0];
        let grid_side = (pos_tokens as f64).sqrt().round() as usize; // 48
        let max_idx = grid_side.saturating_sub(1); // 47
        let pe = self
            .visual
            .pos_embed
            .weight
            .val()
            .cast(DType::F32)
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|e| anyhow!("pos_embed read failed: {e:?}"))?;

        let mut pos = Vec::with_capacity(n * dim);
        let mut angles = Vec::with_capacity(n * 36);
        let denom_y = (gh.saturating_sub(1)).max(1) as f32;
        let denom_x = (gw.saturating_sub(1)).max(1) as f32;
        for _ in 0..gt {
            for by in 0..gh / 2 {
                for bx in 0..gw / 2 {
                    for iy in 0..2 {
                        for ix in 0..2 {
                            let y = by * 2 + iy;
                            let xx = bx * 2 + ix;
                            let fy = y as f32 * (max_idx as f32) / denom_y;
                            let fx = xx as f32 * (max_idx as f32) / denom_x;
                            let y0 = fy.floor() as usize;
                            let x0 = fx.floor() as usize;
                            let dy = fy - y0 as f32;
                            let dx = fx - x0 as f32;
                            for ch in 0..dim {
                                let at = |yy: usize, xx: usize| {
                                    pe[(yy.min(max_idx) * grid_side + xx.min(max_idx)) * dim + ch]
                                };
                                pos.push(
                                    at(y0, x0) * (1.0 - dy) * (1.0 - dx)
                                        + at(y0, x0 + 1) * (1.0 - dy) * dx
                                        + at(y0 + 1, x0) * dy * (1.0 - dx)
                                        + at(y0 + 1, x0 + 1) * dy * dx,
                                );
                            }
                            for coord in [y, xx] {
                                for j in 0..18 {
                                    angles.push(coord as f32 * 10000f32.powf(-(j as f32) / 18.0));
                                }
                            }
                        }
                    }
                }
            }
        }

        x = x + Tensor::<2>::from_data(TensorData::new(pos, [n, dim]), &dev);
        let a = Tensor::<2>::from_data(TensorData::new(angles, [n, 36]), &dev);
        let (cos, sin) = (a.clone().cos(), a.sin());

        let tap_layers = [8usize, 16, 24];
        let mut deepstack = Vec::with_capacity(tap_layers.len());
        let spatial = gh * gw;
        for (i, block) in self.visual.blocks.iter().enumerate() {
            x = block.forward(x, &cos, &sin, gt, spatial);
            if let Some(j) = tap_layers.iter().position(|&tap| tap == i)
                && j < self.visual.deepstack_merger_list.len()
            {
                deepstack.push(self.visual.deepstack_merger_list[j].forward(x.clone()));
            }
        }

        Ok(Features {
            embedding: self.visual.merger.forward(x),
            deepstack,
            grid: [gt, gh, gw],
        })
    }
}
