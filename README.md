# mininfer for MiniMax H3

mininfer uses **mini-neptune** to fuse GPU operations in its Rust inference engine for MiniMax H3.

The CLI and Studio run the full pipeline, and the ComfyUI plugin brings the same engine components to existing workflows. [mini-neptune](../mini-neptune) · [Burn](https://github.com/tracel-ai/burn)

## Performance

These archived runs generated a 512 × 288, 73-frame video with stereo audio from the same prompt and seed. The two mininfer runs used the same binary, with mini-neptune disabled and enabled. [Benchmark setup](bench/README.md#archived-case-01-results)

| Metric | ComfyUI | Our engine, Mini-Neptune disabled | Our engine, Mini-Neptune enabled |
| :--- | ---: | ---: | ---: |
| End-to-end generation | 232.79 s | 125.35 s | **93.64 s** |
| Denoising (9 steps) | 164.66 s | 86.32 s | 58.02 s |
| Video decoding | 27.27 s | 16.77 s | 12.31 s |
| Peak unified memory | 44.12 GiB | 38.02 GiB | 38.02 GiB |

## Supported Platforms

The current release supports Metal on Apple Silicon Macs. Support for additional platforms is planned.

## Supported Models

- [MiniMax H3 FL2VA](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/main/FL2VA)
- [MiniMax H3 Ref2VA](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/main/Ref2VA)
- [MiniMax H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image)
- [HyperFlow H3 Flash 14B](https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash)

## Documentation

- [MiniMax H3 Benchmarks](bench/README.md)
- [ComfyUI plugin](comfyui/README.md)
- [Known issue with Mini-Neptune attention performance on H3 case 01](docs/known-issue-case01-attention.md)

## Quick Start

Check out `mini-neptune` alongside `minimax-h3`. Install FFmpeg for media I/O and Elan for the Lean toolchain. From the `minimax-h3` root, run the following commands, then select your checkpoints in **Settings**.

```bash
elan toolchain install "$(cat ../mini-neptune/crates/neptune-cas/lean/lean-toolchain)"
cargo run --release --locked -p minimax_h3
```

![mininfer Studio prompt editor, generation settings, and preview](docs/images/mininfer-studio.png)

```bash
# Run unit and integration tests (including active Mini-Neptune takeover verification)
cargo test -p custom_linear
cargo test -p minimax_h3 --no-default-features --features neptune

# Headless CLI generation
python3 bench/run.py --cases 01

# Package the plugin, CLI and Studio
python3 scripts/package_macos.py
```
