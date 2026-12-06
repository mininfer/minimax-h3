# MiniMax H3 Benchmark Suite (`bench/`)

Unified benchmark harness for **end-to-end MiniMax H3 generation**, **isolated `DiT` / `VideoVAE` / Layer-0 operator profiling**, and **cross-framework ComfyUI MPS comparison**. Production code (`main.rs` and `pipeline::Generate`) stays uninstrumented; isolated profiling runs through the standalone [`crates/minimax_h3/examples/perf_bench.rs`](../crates/minimax_h3/examples/perf_bench.rs) binary.

## Directory Layout

```text
crates/minimax_h3/examples/
└── perf_bench.rs       # Standalone component & operator Rust profiler (--kind dit | video-vae | operators)

bench/
├── assets/             # 4 deterministic media fixtures synthesized & verified by prepare_assets.py
├── cases/              # 01 .. 09 fixed JSON benchmark cases across MiniMax H3 capabilities
├── prepare_assets.py   # Fixture generator & invariant checker (>=2s stereo audio, >=48f video, mod-32 dims)
├── run.py              # Unified benchmark runner (--kind e2e | dit | video-vae | operators; --engine native | both | comfy)
├── comfy_worker.py     # Internal FP32 reference worker, launched with the ComfyUI Python environment
├── compare.py          # Timing speedup, peak memory, shared-input hash, and F32 SafeTensors parity comparator
├── results/<case-id>/
│   ├── fixtures/<input-id>/            # Immutable shared inputs, including initial noise
│   ├── references/comfy/<ref-id>/      # Published ComfyUI outputs and environment manifest
│   └── runs/<run-id>/                  # One native execution and its comparison
└── runs/               # Historical benchmark archives
```

---

## 1. 9-Case Capability Matrix

| Case ID | Family | Capability & Internal Conditioning Path | `minimax_h3` Native | `ComfyUI` Parity & Timing |
| :--- | :--- | :--- | :---: | :--- |
| `01_t2va` | `fl2va` | Pure text-to-video + stereo audio (baseline) | Ready | E2E & isolated components |
| `02_i2va_first` | `fl2va` | First-frame image-to-video + audio (`VisionModel` + DeepStack + 1-frame encode) | Ready | E2E & isolated components |
| `03_fl2va_pair` | `fl2va` | First + last keyframe video + audio (dual-image encode + dual temporal anchors) | Ready | E2E & isolated components |
| `04_ref_image` | `ref2va` | Subject reference-image video + audio (`<Picture 1>` visual segment) | Ready | E2E & isolated components |
| `05_ref_audio` | `ref2va` | Reference-audio video + audio (`<Audio 1>` + `AudioVae` DAC encode) | Ready | E2E & isolated components |
| `06_ref_video` | `ref2va` | Reference video + soundtrack (`<Video 1>` + `<Audio 1>` + chunked video encode) | Ready | E2E & isolated components |
| `07_ref_combo` | `ref2va` | Multimodal image + audio reference (`<Picture 1>` + `<Audio 1>` joint routing) | Ready | E2E & isolated components |
| `08_t2i` | `image` | `H3-Image` 1024×1024 text-to-image (PDD 7-step head + 2D `ImageVae`) | Ready | Skipped on ComfyUI (see note) |
| `09_i2i_edit` | `image` | `H3-Image` reference-image editing (2D `ImageVae` encode + multi-image ref) | Ready | Skipped on ComfyUI (see note) |

The current ComfyUI adapter covers the audio-video families in cases 01–07. Cases 08 and 09 can produce native measurements and carry a missing independent reference status.

## Fixed cases and checkpoint paths

A case JSON fixes the prompt, checkpoint, condition media, canvas, frames, steps, seed, native DiT compute dtype and native weight streaming policy. To benchmark a smaller workload, add a separately named JSON case. Video frame counts follow `17k + 5` (5, 22, 39, …), and image cases use one frame. The runner validates the requested frame count before launching the GPU and assigns the output directory. Model and asset paths support `~` and repository-relative paths. Identical checkpoint and asset contents can be relocated without changing the input identity.

The native engine supports the following checkpoint formats.

- **Base & Pruned SafeTensors (`fl2va`, `ref2va`, `H3-Image`)**: Single-file Comfy-layout `.safetensors` (`Comfy-Org/MiniMax-H3`, `Comfy-Org/MiniMax-H3-Image`) as well as official multi-shard `MiniMaxAI/MiniMax-H3-Image` directories (`transformer/`, `transformer_diffusers/`, `pdd_fused_heads.safetensors`, `pdd_config.json`, `vae/`).
- **Unsloth / Comfy Quantized GGUF (`unsloth/MiniMax-H3-Image-GGUF`)**: Single-file `.gguf` checkpoints (`UD-Q4_K_XL`, `Q4_K_M`, `Q5_K`, `Q6_K`, `Q8_0`, `Q3_K`, `Q2_K`, `BF16`, `F16`) executed directly from Metal 4 `SharedWeightSlab` buffers via `gguf_qmv_*` / `gguf_qmm_*` / `gguf_dequant_* + mpp_*`.
- **HyperFlow H3 Flash 14B (`VideoRebirthAI/hyperflow-h3-flash`)**: Both quantized `.gguf` (`fl2va_gguf/`, `ref2va_gguf/`) and multi-shard Diffusers BF16 (`fl2va_bf16/`, `ref2va_bf16/`) checkpoints, automatically activating rank-`r` factorized projections, pruned block counts (`dropped_blocks`), 2-time `(t, r)` `hyperflow_gate` conditioning, and distilled 4/6/8-step sigma schedules (JSON `steps` of 5, 7 or 9 grid points).

---

## Preparing a reference and running the engine

Run these commands from the repository root.

```bash
python3 bench/run.py --list
python3 bench/run.py --cases 03 --dry-run
python3 bench/run.py --cases 03 --engine comfy
python3 bench/run.py --cases 03 --tag native-before
python3 bench/run.py --cases 03 --tag native-after
```

The `comfy` command builds the reference once and reuses a complete matching reference on later calls. `--engine both` prepares the reference and then runs native. The default `native` command always creates a fresh run and uses the selected reference if one is published. A machine running native can reuse a prepared case directory without installing ComfyUI. A missing reference leaves a native measurement with its reference status.

For end-to-end comparisons the runner sets `save_intermediates: true` in the resolved native request so both engines export the required tensors. CLI and Studio generation default to media and run metadata.

Each native invocation gets a unique run ID shared by the selected cases. `--tag` labels the run. The input identity includes the effective case, condition assets and model contents. The reference identity also covers the shared input fixture, benchmark kind, reference compute policy, reference worker and reference environment, including ComfyUI, Torch and relevant plugins. An archived BF16 ComfyUI run and a new FP32 reference have distinct identities. Changing the native binary or comparison tolerance allows the same reference to be reused. Cached performance numbers describe the reference machine and the original time of measurement.

## Archived case 01 results

The [performance table in the project README](../README.md#performance) uses case 01 on an Apple M5 Max with a 40-core GPU and 64 GiB of unified memory. The native runs (`e2e_20261123_final` and `e2e_20261123_no_neptune`) used the same Burn 0.22.1 / CubeCL 0.11.4 binary, initial noise and resident weights. Only `MINIMAX_NO_NEPTUNE` changed. The archived ComfyUI run (`20261117_182648_comfy_e2e`) used PyTorch MPS, ComfyUI-GGUF and AppleSilicon-FP8 with BF16 DiT compute. Current numerical checks use the FP32 reference described below.

## Numerical checks and component profiling

For `e2e`, `dit` and `video-vae`, the numerical reference uses ComfyUI/PyTorch FP32 compute with the same checkpoint files and shared inputs as native. Native uses the case JSON’s `dtype`. For example, a BF16 DiT case compares native BF16 inference with ComfyUI FP32 inference. Checkpoint precision still matters: loading BF16 weights into FP32 preserves the values stored in the BF16 checkpoint. A Q4 GGUF text encoder produces dequantized values determined by its quantized blocks. Measuring the error introduced when the original weights were quantized requires a separate run with the original checkpoint.

On a 64 GiB Metal machine, the reference loads FP32 DiT blocks one at a time for E2E and isolated DiT. Its latency includes repeated weight loading. Use identical compute precision and loading policies for a cross-engine speed comparison. The `operators` benchmark uses the case JSON’s compute dtype on both engines and records timings.

| Kind | Shared inputs | Required numerical outputs |
| --- | --- | --- |
| `e2e` | Prompt, raw condition media and initial noise tensors. Both engines run their own text and condition encoders. | Text features, per-modality final latents, decoded pixels and audio waveform for AV cases |
| `dit` | Text features, initial noise, conditioning metadata and applicable visual/audio condition tensors | Final video/audio latents or image latent |
| `video-vae` | Identical video latent | Decoded pixels |
| `operators` | Workload shape from a completed E2E run | Timing only |

Point `--source-run` to a completed E2E run directory, its run ID, or an existing archived E2E suite directory. Copy the run ID printed by the E2E command into `E2E_RUN_ID` below. Each component run uses the case's declared generation parameters.

```bash
python3 bench/run.py --cases 03 --kind dit --source-run "$E2E_RUN_ID" --engine both
python3 bench/run.py --cases 03 --kind video-vae --source-run "$E2E_RUN_ID" --repeats 3 --engine both
python3 bench/run.py --cases 03 --kind operators --source-run "$E2E_RUN_ID" --repeats 7
```

The comparator checks shared input contents and computes cosine similarity, relative L2, RMSE and maximum absolute error on F32 SafeTensors. Missing required outputs fail the comparison. For AV E2E and DiT, thresholds follow native compute precision. Native F32 uses cosine ≥ 0.9999 and relative L2 ≤ 0.001. Native BF16 uses 0.999/0.05 for one evaluation, 0.995/0.10 for two or three, and 0.98/0.25 for longer trajectories. Isolated VideoVAE uses 0.9999/0.01. The JSON `steps` field counts grid points, so the number of evaluations is `steps - 1`.

## Burn and Metal SDPA on identical H3 inputs

Capture the first DiT block of an existing case 01 run. The reference worker rounds post-RoPE Q/K and V once to BF16, widens those values to FP32 and runs ComfyUI's attention. It writes BHSD inputs and the FP32 output for the Rust acceptance test. The plugin-off and plugin-on processes use the same files.

```sh
~/ComfyUI/.venv/bin/python bench/attention_reference.py --source-run "$CASE01_RUN" --out "$FIXTURE"
export MINIMAX_ATTENTION_FIXTURE="$FIXTURE"
MINIMAX_NO_NEPTUNE=1 MINIMAX_ATTENTION_REPORT="$FIXTURE/burn.json" cargo test --release --locked -p minimax_h3 --no-default-features --features neptune --test attention_acceptance -- --ignored --nocapture
MINIMAX_ATTENTION_REPORT="$FIXTURE/neptune.json" cargo test --release --locked -p minimax_h3 --no-default-features --features neptune --test attention_acceptance -- --ignored --nocapture
```

The single-operator accuracy gate is relative L2 ≤ 0.005 and cosine ≥ 0.9999 against the unrounded FP32 reference. Each run also reports the error from only rounding that reference to BF16, the actual attention dispatch count, first synchronized latency, and seven warm samples after two warmups. A baseline exceeding the accuracy gate writes its metrics and fails the test. Case 01 end-to-end uses the existing video, audio, latent and text gates.


Set `MINIMAX_ATTENTION_IMPL=metal` and use a separate `MINIMAX_ATTENTION_REPORT` path to measure the dedicated native Metal 4 implementation on the same fixture. This measurement checks ten SDPA submissions for ten calls. In a normal case run, `metal_sdpa.denoise_per_step` and `metal_sdpa.video_decode` count the dedicated kernel submissions. The normal end-to-end timer uses wall time. The dispatch audit replays work separately with per-launch profiling.
