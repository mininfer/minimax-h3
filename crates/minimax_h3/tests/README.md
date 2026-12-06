# MiniMax H3: Real-Checkpoint Parity Tests

These integration tests load real checkpoints on Apple Silicon (`Metal` + `ffmpeg`) and are marked `#[ignore]` so `cargo test` stays fast without local model weights. Run them explicitly from the repository root:

1. **Neptune on/off parity ([`neptune_parity.rs`](neptune_parity.rs))**:
   ```sh
   cargo test --release -p minimax_h3 --no-default-features --features neptune --test neptune_parity -- --ignored --nocapture
   ```
   `tiny_av_matches_without_neptune` starts from the [case 01 checkpoint paths](../../../bench/cases/01_t2va.json) and generates **5 frames at 64×64** with FP32 DiT, streamed weights, two schedule points and seed `42`. It supplies a synthetic text tensor and reuses the same initial noise. Two fresh processes run with Neptune disabled and enabled. The test checks byte-identical text and noise inputs, then requires cosine ≥ 0.99999 and relative L2 ≤ 0.002 for the video latent, audio latent, pixels and waveform. Override checkpoint paths with `MINIMAX_H3_FL2VA_DIT`, `MINIMAX_H3_VIDEO_VAE` and `MINIMAX_H3_AUDIO_VAE`. [Test and assertions](neptune_parity.rs)

2. **Resident Metal 4 fast-path vs streamed parity ([`fast_path_parity.rs`](fast_path_parity.rs))**:
   ```sh
   cargo test --release -p minimax_h3 --no-default-features --features neptune --test fast_path_parity -- --ignored --nocapture --test-threads=1
   ```
   - `f32_av_resident_and_vae_fast_path_matches_streamed`: Compares `stream_weights = false` (resident weight slabs, `MTLResidencySet`, `VideoVae` `custom_vit_blocks_d64`, and `AudioVae`) against `stream_weights = true` in `F32` on [case 01](../../../bench/cases/01_t2va.json), enforcing `cosine >= 0.99999` and `relative_l2 <= 1e-3`.
   - `bf16_image_pdd_resident_matches_streamed`: Compares `stream_weights = false` (private-GPU weight slabs, background tail DMA, `custom_dit_blocks_d128`) against `stream_weights = true` in `BF16` over 2 PDD steps on [case 08](../../../bench/cases/08_t2i.json) (`H3-Image` + `ImageVae`, override via `MINIMAX_H3_IMAGE_DIT` / `MINIMAX_H3_IMAGE_VAE`), enforcing `cosine >= 0.995` and `relative_l2 <= 0.08`.

## Case 01 attention performance TODO

The [Metal comparison](attention_vs_metal.rs) uses the same captured DiT Q/K/V for both implementations. The BF16 inputs are in BHSD order with shape `[1, 56, 3440, 128]`. Set `MINIMAX_ATTENTION_FIXTURE` to the absolute directory containing `q.safetensors`, `k.safetensors`, `v.safetensors` and `fp32.safetensors`. [Capture instructions](../../../bench/README.md#burn-and-metal-sdpa-on-identical-h3-inputs)

```sh
cargo test --release --locked -p minimax_h3 --no-default-features --features neptune \
  --test attention_vs_metal -- --ignored --nocapture --test-threads=1
```

The test verifies the selected route on every call, compares the two outputs directly and checks both against ComfyUI FP32. After warmup it runs ten serial pairs in alternating order and waits for the GPU after each call. The performance assertion requires Neptune’s median latency to be strictly below native Metal’s. Run it explicitly on Apple Silicon with Metal 4 to track this open target.
