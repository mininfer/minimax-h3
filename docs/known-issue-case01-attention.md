# Known issue: Mini-Neptune attention is slower than native Metal on H3 case 01

**Open performance issue.** In a release run on December 5, 2026, Mini-Neptune took **40.627 ms** per attention call at the warm median. H3’s dedicated Metal SDPA kernel took **11.036 ms**. Mini-Neptune took **3.68×** as long. All three numerical comparisons passed. The open target is for the Mini-Neptune median to fall strictly below the Metal median on this fixture. [Comparison test](../crates/minimax_h3/tests/attention_vs_metal.rs)

## Workload and results

Both routes run non-causal self-attention on the same Q, K and V captured from a DiT denoising block in H3 case 01. Each tensor has BF16 elements and shape `[1, 56, 3440, 128]` in batch, head, sequence, head-dimension order. The measurement covers the attention call with Q/K/V already on the GPU. [Case 01](../bench/cases/01_t2va.json) · [Fixture capture](../bench/attention_reference.py)

The test checks the route on every call. In the recorded run, the Metal route submitted one native SDPA and claimed zero Neptune regions. The Burn `attention` call on the Mini-Neptune route claimed one region and recorded eight loop dispatches, four matmul calls and six reduction calls. Both routes reported zero fallbacks. Two warmup pairs preceded ten timed pairs. The test alternated which route ran first and measured elapsed wall time through GPU synchronization.

| BF16 output comparison | Relative L2 error | Cosine similarity |
| --- | ---: | ---: |
| Mini-Neptune vs. Metal | 0.000503 | 0.99999987 |
| Mini-Neptune vs. ComfyUI FP32 | 0.001662 | 0.99999862 |
| Metal vs. ComfyUI FP32 | 0.001665 | 0.99999861 |

Each comparison must satisfy relative L2 ≤ 0.005 and cosine similarity ≥ 0.9999. The test checks these tolerances before asserting `neptune < metal`. The local run record is `bench/results/01_t2va/attention-vs-metal-20261205T132750Z-xugO/compare.log`.

## Reproduce

Use Apple Silicon with Metal 4 and the case 01 capture directory containing `q.safetensors`, `k.safetensors`, `v.safetensors` and `fp32.safetensors`. The test is marked `#[ignore]` so it can be run explicitly with the fixture. [Capture instructions](../bench/README.md#burn-and-metal-sdpa-on-identical-h3-inputs)

```sh
# From the minimax-h3 checkout
export MINIMAX_ATTENTION_FIXTURE=/absolute/path/to/case01/fixture
unset MINIMAX_NO_NEPTUNE
cargo test --release --locked -p minimax_h3 --no-default-features --features neptune \
  --test attention_vs_metal -- --ignored --exact case01_neptune_attention_faster_than_metal \
  --nocapture --test-threads=1
```
