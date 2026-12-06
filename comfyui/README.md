# ComfyUI-mininfer

ComfyUI-mininfer accelerates existing MiniMax H3 audio/video workflows on Apple Silicon using Burn, the mini-neptune fusion plugin and the native `_minimax_h3` extension. Open your usual workflow and queue it. ComfyUI keeps its tokenizer, sampler, sigma schedule, CFG and output nodes.

| Workflow component | Native route |
| --- | --- |
| H3 AV DiT | A supported floating-point H3 safetensors checkpoint loaded by the standard diffusion-model loader. A Rust session owns the transformer blocks across denoising steps and returns both video and audio predictions. |
| Text and visual conditioning | The H3 Qwen3-VL GGUF encoder loaded by ComfyUI-GGUF. ComfyUI supplies the token stream and modality information. |
| Video and audio VAEs | Standard VAELoader with recognized H3 AV checkpoints. Encoding and decoding dispatch independently. |

Other models and unsupported checkpoint formats use their existing ComfyUI implementations. For example, a graph with an INT8 ConvRot DiT and an NVFP4 text encoder can still use the native H3 VAEs. Custom patches, devices and tile options can affect routing. The server log records completed native calls as `mininfer.route <component> native`. A `fallback` entry includes the reason when an attached adapter delegates to ComfyUI. Set `MININFER_DISABLE=1` before launching ComfyUI to disable automatic acceleration.

## Installation

### Option 1: Prebuilt Release Zip (Recommended)

If upgrading, move the old `ComfyUI-MiniNeptune` folder out of `custom_nodes` first. For workflows saved with explicit mininfer or Neptune nodes, enable legacy mode below.

1. Download `ComfyUI-mininfer-v*-macos-arm64.zip` from **GitHub Releases**.
2. Extract it into `ComfyUI/custom_nodes/` so the path is `ComfyUI/custom_nodes/ComfyUI-mininfer/`.
3. Restart ComfyUI (ensure `ffmpeg` is installed, e.g. `brew install ffmpeg`, when using reference videos or MP4 export).

### Option 2: Build from Source

```bash
# Build and bundle _minimax_h3.abi3.so into comfyui/
python3 scripts/package_macos.py --only plugin --install-local-plugin
ln -sfn "$(pwd)/comfyui" ~/ComfyUI/custom_nodes/ComfyUI-mininfer
```

## Workflows and verification

[`examples/h3_stock_api.json`](examples/h3_stock_api.json) uses the standard H3 conditioning, sampling, decode and video output nodes with the ComfyUI-GGUF text loader. Select your installed checkpoint names when importing it. [The reference workflow](examples/h3_stock_refs_api.json) also loads an image, a video with its soundtrack, and a separate audio clip. The example inputs are `bench/assets/first.png`, `ref_video.mp4` and `ref_audio.wav`. Place them in the ComfyUI input directory or select your own files.

From the repository root, use the ComfyUI environment to run the graph on a temporary local server. Use a new output directory for each run. The verifier checks the native routes, saves decoded tensors before media compression and checks that the workflow produces an MP4.

```sh
~/ComfyUI/.venv/bin/python scripts/comfyui/verify_workflow.py --comfy-root ~/ComfyUI --baseline --output /tmp/h3-stock
~/ComfyUI/.venv/bin/python scripts/comfyui/verify_workflow.py --comfy-root ~/ComfyUI --output /tmp/h3-native
~/ComfyUI/.venv/bin/python scripts/comfyui/verify_workflow.py --comfy-root ~/ComfyUI --input-dir bench/assets \
  --workflow comfyui/examples/h3_stock_refs_api.json --output /tmp/h3-refs \
  --expect text dit video_encode audio_encode video_decode audio_decode
```

Pass `--cache-lifecycle` to check repeated submissions and a changed seed using the standard ComfyUI cache. For numerical acceptance, pass `--reference /tmp/h3-stock` to the native run with the same workflow. The comparison writes per-output errors and exits nonzero when a threshold is exceeded.

## Existing explicit-node workflows

Set `MININFER_LEGACY_NODES=1` before launching ComfyUI to register the explicit nodes. Both `MininferH3…` and saved `NeptuneH3…` IDs resolve in this mode. The image-model workflows also use these explicit nodes.

### Loaders & Multimodal References (`mininfer/H3/Loaders`)
- **mininfer H3 Model Bundle** (`MininferH3ModelLoader`): Selects SafeTensors, sharded Diffusers folders, or GGUF checkpoints from `ComfyUI/models/{diffusion_models,text_encoders,vae}`.
- **mininfer H3 Add Reference** (`MininferH3ReferenceMedia`): Chains up to 12 `Ref2VA` references (`IMAGE`, `AUDIO`, or video path) or up to 16 `H3-Image` reference images.

### Turnkey All-in-One Nodes (`mininfer/H3`)
- **mininfer H3 Video+Audio Generate** (`MininferH3GenerateAV`): One-node `fl2va` / `ref2va` / `HyperFlow` generation outputting standard ComfyUI `IMAGE` (`[F, H, W, 3]`), `AUDIO` (`32 kHz` stereo), and optional `mp4_path`.
- **mininfer H3-Image Generate** (`MininferH3GenerateImage`): One-node `H3-Image` PDD text-to-image and multi-image reference editing outputting ComfyUI `IMAGE` (`[1, H, W, 3]`).

### Modular Stage Nodes (`mininfer/H3/Stages`)
- **Conditioning**: `MininferH3ConditionAV`, `MininferH3ConditionImage`
- **DiT Sampling**: `MininferH3SamplerAV`, `MininferH3SamplerImage`
- **VAE Encode / Decode**: `MininferH3VideoVAEDecode`, `MininferH3VideoVAEEncode`, `MininferH3AudioVAEDecode`, `MininferH3AudioVAEEncode`, `MininferH3ImageVAEDecode`, `MininferH3ImageVAEEncode`
- **Media Export**: `MininferH3MuxMP4`

Example API/UI workflows are available in [`examples/`](examples/).
