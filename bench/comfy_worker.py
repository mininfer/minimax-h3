"""Execute one fixed reference case using the selected ComfyUI checkout on MPS."""
from __future__ import annotations
import argparse
import copy
import gc
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import time
import tempfile
import types
from typing import Any


def _ffmpeg_decode_frames(ffmpeg_bin: str, path: str, width: int, height: int, count: int, torch_mod: Any) -> Any:
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        path,
        "-an",
        "-vf",
        f"fps=24,scale={width}:{height}:flags=lanczos",
        "-frames:v",
        str(count),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0 or not res.stdout:
        raise RuntimeError(f"ffmpeg frame decode failed for {path}: {res.stderr.decode(errors='replace')}")
    frame_bytes = width * height * 3
    n = len(res.stdout) // frame_bytes
    t = torch_mod.frombuffer(bytearray(res.stdout[: n * frame_bytes]), dtype=torch_mod.uint8)
    return t.reshape(n, height, width, 3).float().div_(255.0)


def _ffmpeg_decode_audio(ffmpeg_bin: str, path: str, max_seconds: float, torch_mod: Any) -> Any:
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        path,
        "-vn",
        "-t",
        str(max_seconds),
        "-ar",
        "32000",
        "-ac",
        "2",
        "-f",
        "f32le",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0 or not res.stdout:
        raise RuntimeError(f"ffmpeg audio decode failed for {path}: {res.stderr.decode(errors='replace')}")
    samples = len(res.stdout) // 8
    t = torch_mod.frombuffer(bytearray(res.stdout[: samples * 8]), dtype=torch_mod.float32)
    return t.reshape(1, samples, 2).transpose(1, 2).contiguous()


def _ffmpeg_mux_mp4(ffmpeg_bin: str, out_mp4: Path, pixels_bcthw: Any, audio_b2l: Any, torch_mod: Any) -> None:
    _, _, frames, h, w = pixels_bcthw.shape
    rgb_u8 = (
        pixels_bcthw[0]
        .permute(1, 2, 3, 0)
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(torch_mod.uint8)
        .cpu()
        .contiguous()
    )
    raw_video = out_mp4.with_suffix(".rgb")
    raw_video.write_bytes(bytes(rgb_u8.numpy()))

    interleaved = audio_b2l[0].transpose(0, 1).cpu().contiguous()
    raw_audio = out_mp4.with_suffix(".f32le")
    raw_audio.write_bytes(bytes(interleaved.numpy()))

    try:
        cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{w}x{h}",
            "-framerate",
            "24",
            "-i",
            str(raw_video),
            "-f",
            "f32le",
            "-ar",
            "32000",
            "-ac",
            "2",
            "-i",
            str(raw_audio),
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-t",
            str(frames / 24.0),
            str(out_mp4),
        ]
        res = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg mux failed: {res.stderr.decode(errors='replace')}")
    finally:
        raw_video.unlink(missing_ok=True)
        raw_audio.unlink(missing_ok=True)


def _deterministic_fixture_torch(shape: tuple[int, ...], seed: int, dtype: Any, device: str, torch_mod: Any) -> Any:
    """Bit-identical generator matching `deterministic_fixture` in `examples/perf_bench.rs`."""
    import numpy as np  # type: ignore

    n = 1
    for d in shape:
        n *= d
    idx = np.arange(n, dtype=np.uint32)
    with np.errstate(over="ignore"):
        w = idx * np.uint32(747796405) + np.uint32(seed) * np.uint32(2891336453)
        w = (w ^ (w >> np.uint32(16))) * np.uint32(2246822519)
        w = w ^ (w >> np.uint32(13))
    bits = np.uint32(0x3F800000) | (w >> np.uint32(9))
    vals = bits.view(np.float32) * np.float32(2.0) - np.float32(3.0)
    return torch_mod.from_numpy(vals.reshape(shape)).to(device=device, dtype=dtype)


def _percentile(vals: list[float], p: float) -> float:
    s = sorted(vals)
    idx = round((len(s) - 1) * p)
    return float(s[min(idx, len(s) - 1)])


class CheckpointReader:
    """Read one CPU staging tensor per transfer without retaining a checkpoint-wide mapping."""

    def __init__(self, path: str, torch_module: Any):
        self.file = open(path, "rb", buffering=0)
        size = struct.unpack("<Q", self.file.read(8))[0]
        if size > 100_000_000:
            raise ValueError(f"{path}: invalid safetensors header size")
        self.header = json.loads(self.file.read(size))
        self.offset = 8 + size
        self.payload_bytes = os.fstat(self.file.fileno()).st_size - self.offset
        self.torch = torch_module
        if sys.platform == "darwin":
            import fcntl
            fcntl.fcntl(self.file.fileno(), fcntl.F_NOCACHE, 1)

    def get_tensor(self, name: str) -> Any:
        entry = self.header[name]
        begin, end = entry["data_offsets"]
        dtype = {"BF16": self.torch.bfloat16, "F16": self.torch.float16,
                 "F32": self.torch.float32}[entry["dtype"]]
        if not 0 <= begin <= end <= self.payload_bytes or end - begin != math.prod(entry["shape"]) * dtype.itemsize:
            raise ValueError(f"invalid checkpoint shape or offsets: {name}")
        self.file.seek(self.offset + begin)
        data = bytearray(end - begin)
        if self.file.readinto(data) != len(data):
            raise ValueError(f"truncated checkpoint tensor {name}")
        return self.torch.frombuffer(data, dtype=dtype).reshape(entry["shape"])

    def close(self) -> None:
        self.file.close()


def _encode_qwen_fp32(gguf_nodes, encoder_path, tokenizer_path, prompt, token_options):
    """Use the case GGUF, dequantizing packed weights per operation into FP32."""
    from contextlib import ExitStack
    from unittest.mock import patch
    import torch
    import comfy.sd
    import folder_paths
    from transformers import PreTrainedTokenizerFast

    clip_data = gguf_nodes.CLIPLoaderGGUF().load_data([encoder_path])
    for name, weight in clip_data[0].items():
        # Qwen vision interpolation takes its working dtype from pos_embed.weight.
        # Only promote ordinary floating weights. GGUF K blocks stay packed.
        if getattr(weight, "tensor_type", None) is not None and weight.tensor_type.name in ("F16", "BF16"):
            dequantize = importlib.import_module("ComfyUI-GGUF.dequant").dequantize_tensor
            clip_data[0][name] = dequantize(weight, torch.float32, torch.float32).as_subclass(torch.Tensor)

    ops = gguf_nodes.GGMLOps
    detect = comfy.sd.llama_detect
    ops_module = importlib.import_module("ComfyUI-GGUF.ops")
    dequant = ops_module.dequantize_tensor
    evidence = {"dequant": {}, "linear": {}}

    def fp32_dequant(weight, dtype, dequant_dtype):
        unpacked = dequant(weight, dtype, dequant_dtype)
        qtype = getattr(weight, "tensor_type", None)
        if qtype is not None and qtype.name.startswith("Q"):
            if dequant_dtype != torch.float32 or unpacked.dtype != torch.float32:
                raise RuntimeError(f"{qtype.name}: GGUF dequantization used {dequant_dtype} -> {unpacked.dtype}")
            evidence["dequant"][qtype.name] = str(unpacked.dtype)
        return unpacked

    with ExitStack() as stack:
        stack.enter_context(patch.object(ops_module.GGMLLayer, "dequant_dtype", torch.float32))
        stack.enter_context(patch.object(ops_module.GGMLLayer, "patch_dtype", torch.float32))
        stack.enter_context(patch.object(ops_module, "dequantize_tensor", fp32_dequant))
        # MiniMax.te captures dtype_llama at construction and gives it priority over CLIP.dtype.
        stack.enter_context(patch.object(comfy.sd, "llama_detect", lambda sd: detect(sd) | {"dtype_llama": torch.float32}))
        clip = comfy.sd.load_text_encoder_state_dicts(
            clip_type=comfy.sd.CLIPType.MINIMAX,
            state_dicts=clip_data,
            model_options={"custom_operations": ops, "dtype": torch.float32,
                           "load_device": torch.device("mps"), "initial_device": torch.device("cpu")},
            embedding_directory=folder_paths.get_folder_paths("embeddings"),
        )
        clip.patcher = gguf_nodes.GGUFModelPatcher.clone(clip.patcher)
        del clip_data
        clip.tokenizer.qwen3vl_32b.tokenizer = PreTrainedTokenizerFast(tokenizer_file=tokenizer_path)
        transformer = clip.cond_stage_model.qwen3vl_32b.transformer
        if transformer.dtype != torch.float32:
            raise RuntimeError(f"Qwen instantiated with {transformer.dtype}")
        # Scope the observation to the first text and vision projections, including
        # the actual weights passed to F.linear after GGUF's cast_bias_weight().
        for name, layer in (("text", transformer.model.layers[0].self_attn.q_proj),
                            ("vision", transformer.visual.blocks[0].attn.qkv)):
            forward = layer.forward
            linear = torch.nn.functional.linear

            def audited_forward(*args, _name=name, _forward=forward, _linear=linear, **kwargs):
                def audited_linear(input, weight, bias=None):
                    out = _linear(input, weight, bias)
                    dtypes = {"input": input.dtype, "weight": weight.dtype, "output": out.dtype}
                    if bias is not None:
                        dtypes["bias"] = bias.dtype
                    if any(dt != torch.float32 for dt in dtypes.values()):
                        raise RuntimeError(f"Qwen {_name} reference linear used {dtypes}")
                    evidence["linear"][_name] = {k: str(v) for k, v in dtypes.items()}
                    return out

                with patch.object(torch.nn.functional, "linear", audited_linear):
                    return _forward(*args, **kwargs)

            stack.enter_context(patch.object(layer, "forward", audited_forward))

        tokens = clip.tokenize(prompt, **token_options)
        cond_out = clip.encode_from_tokens_scheduled(tokens)
        text = cond_out[0][0][0]
        if text.dtype != torch.float32 or "text" not in evidence["linear"]:
            raise RuntimeError(f"Qwen text FP32 execution not observed: {evidence}")
        has_visual = bool(token_options.get("images")) or any(
            item["type"] in ("image", "video") for item in token_options.get("minimax_ref_items", [])
        )
        if has_visual and "vision" not in evidence["linear"]:
            raise RuntimeError("Qwen vision FP32 execution not observed")
        if not evidence["dequant"]:
            raise RuntimeError("no packed GGUF K-quant weight was dequantized")
        return text.cpu().contiguous(), cond_out[0][1]["minimax_token_tags"].cpu(), evidence


def run_comfy_worker(args: argparse.Namespace) -> None:
    comfy_root = args.comfy.resolve()
    src_case = args.worker_src.resolve()
    out_case = args.worker_out.resolve()
    out_case.mkdir(parents=True, exist_ok=True)
    kind_mode = args.worker_kind

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import prepare_assets  # noqa: E402

    ffmpeg_bin = prepare_assets.find_ffmpeg()

    sys.path.insert(0, str(comfy_root))
    sys.path.insert(0, str(comfy_root / "custom_nodes"))
    sys.argv = [sys.argv[0]]

    if kind_mode != "operators":
        os.environ["PYTORCH_MPS_FAST_MATH"] = "0"
    import torch  # type: ignore
    import comfy.ops  # type: ignore
    import comfy.quant_ops  # type: ignore
    import comfy.sd  # type: ignore

    plugin_loaded: list[str] = []
    if args.apple_plugin and args.apple_plugin.is_dir() and (args.apple_plugin / "__init__.py").is_file():
        spec = importlib.util.spec_from_file_location(
            "h3_apple_plugin",
            args.apple_plugin / "__init__.py",
            submodule_search_locations=[str(args.apple_plugin)],
        )
        assert spec is not None and spec.loader is not None
        plugin = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = plugin
        spec.loader.exec_module(plugin)
        plugin_loaded.append(str(args.apple_plugin))

    from comfy.ldm.minimax.audio_vae import MiniMaxH3AudioVAE  # type: ignore
    from comfy.ldm.minimax.model import DiTBlock, MiniMaxH3Model, PackedLayout, rope_rotation_table  # type: ignore
    from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE  # type: ignore
    from comfy.ldm.modules.attention import optimized_attention  # type: ignore
    from safetensors import safe_open  # type: ignore
    from safetensors.torch import load_file, save_file  # type: ignore

    if "PYTORCH_MPS_HIGH_WATERMARK_RATIO" not in os.environ:
        torch.mps.set_per_process_memory_fraction(1.0)
    if kind_mode != "operators":
        torch.set_float32_matmul_precision("highest")
        if args.apple_plugin or torch.is_autocast_enabled("mps"):
            raise ValueError("FP32 references require standard ComfyUI operations with autocast disabled")
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)
    device = "mps"

    def sync() -> None:
        torch.mps.synchronize()

    req = json.loads(args.request.read_text())
    dtype_str = req["dtype"]
    if kind_mode != "operators" and dtype_str != "f32":
        raise ValueError(f"{kind_mode} references require an FP32 compute request, got {dtype_str}")
    observed = {}

    def check_f32(name: str, *values: Any) -> None:
        dtypes = [str(v.dtype) for v in values]
        if any(v.dtype != torch.float32 for v in values):
            raise ValueError(f"{name}: expected FP32 tensors, got {dtypes}")
        observed[name] = dtypes

    def check_projection(module: Any, inputs: Any, output: Any) -> None:
        check_f32("dit_qkv_input_weight_output", inputs[0], module.weight, output)
    (out_case / "request.json").write_text(json.dumps(req, indent=2) + "\n")

    dtype = torch.float32 if dtype_str == "f32" else torch.bfloat16
    stream = req["stream_weights"]

    # --------------------------------------------------------------------------
    # Isolated Mode A: `--kind video-vae`
    # --------------------------------------------------------------------------
    if kind_mode == "video-vae":
        repeats = max(1, args.repeats)
        z_src = src_case / "video-latent.safetensors"
        if not z_src.is_file():
            raise RuntimeError(f"Missing {z_src}; run `e2e` or `dit` first to export video-latent.safetensors")
        z = load_file(str(z_src))["input"].to(device=device, dtype=torch.float32)
        sync()
        started = time.perf_counter()

        print("H3_STAGE weight_load", file=sys.stderr, flush=True)
        t_load0 = time.perf_counter()
        v_vae = MiniMaxH3VideoVAE().to(device=device, dtype=torch.float32)
        v_vae.load_state_dict(load_file(req["video_vae"]), strict=True)
        v_vae.requires_grad_(False)
        sync()
        load_seconds = time.perf_counter() - t_load0

        print("H3_STAGE video_decode", file=sys.stderr, flush=True)
        tf0 = time.perf_counter()
        first_y = (v_vae.decode(z) + 1.0) * 0.5
        sync()
        first_seconds = time.perf_counter() - tf0
        print(f"denoise 1/{1 + repeats}: {first_seconds:.3f}s (cold)", file=sys.stderr, flush=True)
        del first_y

        for _ in range(args.warmup):
            tmp = (v_vae.decode(z) + 1.0) * 0.5
            sync()
            del tmp

        warm_seconds: list[float] = []
        last_pix = None
        for r in range(repeats):
            tw0 = time.perf_counter()
            y = (v_vae.decode(z) + 1.0) * 0.5
            sync()
            dt_s = time.perf_counter() - tw0
            warm_seconds.append(dt_s)
            print(f"denoise {r + 2}/{1 + repeats}: {dt_s:.3f}s (warm)", file=sys.stderr, flush=True)
            last_pix = y
        total_seconds = time.perf_counter() - started

        assert last_pix is not None and torch.isfinite(last_pix).all()
        check_f32("video_vae_input_parameter_output", z, next(v_vae.parameters()), last_pix)
        pix_cpu = last_pix.float().cpu().contiguous()
        frames = int(pix_cpu.shape[2])
        save_file({"output": pix_cpu}, str(out_case / "pixels.safetensors"))

        warm_med = float(statistics.median(warm_seconds))
        report = {
            "backend": "ComfyUI PyTorch MPS" + (" + AppleSilicon-FP8" if args.apple_plugin else ""),
            "kind": "video-vae",
            "family": req.get("family", "fl2va"),
            "canvas": [req["width"], req["height"]],
            "frames": frames,
            "requested_frames": frames,
            "stream_weights": False,
            "grid_points": 2 + repeats,
            "model_evaluations": 1 + repeats,
            "weight_load_seconds": load_seconds,
            "vae_first_seconds": first_seconds,
            "vae_warm_seconds": warm_seconds,
            "video_decode_seconds": warm_med,
            "denoise_seconds": [first_seconds, *warm_seconds],
            "total_seconds": total_seconds,
            "precision": {"vae": "f32"}, "observed_dtypes": observed,
        }
        (out_case / "run.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        return

    # --------------------------------------------------------------------------
    # Isolated Mode B: `--kind operators`
    # --------------------------------------------------------------------------
    if kind_mode == "operators":
        repeats = max(5, args.repeats)
        warmup = max(1, args.warmup)
        text_sh = load_file(str(src_case / "text.safetensors"))["output"].shape
        vid_sh = load_file(str(src_case / "noise/video.safetensors"))["input"].shape
        aud_sh = load_file(str(src_case / "noise/audio.safetensors"))["input"].shape
        vc_len = (
            load_file(str(src_case / "visual-condition.safetensors"))["input"].shape[0]
            if (src_case / "visual-condition.safetensors").is_file()
            else 0
        )
        ac_len = (
            load_file(str(src_case / "audio-condition.safetensors"))["input"].shape[0]
            if (src_case / "audio-condition.safetensors").is_file()
            else 0
        )
        _, _, vt, h_lat, w_lat = vid_sh
        s = int(text_sh[0] + vc_len + ac_len + vt * (h_lat // 2) * (w_lat // 2) + aud_sh[3] * 2)

        print(f"H3_STAGE weight_load (blocks.0 only, seq={s}, dtype={dtype_str})", file=sys.stderr, flush=True)
        t_load0 = time.perf_counter()
        blk = DiTBlock(
            5376,
            56,
            128,
            14336,
            8,
            1e-5,
            1e-5,
            apply_silu=False,
            adaln_dtype=torch.float32,
            dtype=dtype,
            device="meta",
            operations=comfy.ops.disable_weight_init,
        )
        ckpt = safe_open(req["dit"], framework="pt", device="cpu")
        desired = {k: v.dtype for k, v in blk.state_dict().items()}
        b_state = {
            k: ckpt.get_tensor(f"blocks.0.{k}").to(device=device, dtype=d)
            for k, d in desired.items()
        }
        blk.load_state_dict(b_state, strict=True, assign=True)
        blk.eval()
        blk.requires_grad_(False)
        sync()
        load_seconds = time.perf_counter() - t_load0

        x_hidden = _deterministic_fixture_torch((s, 5376), 1, dtype, device, torch)
        x_attn_out = _deterministic_fixture_torch((s, 7168), 2, dtype, device, torch)
        x_ffn_mid = _deterministic_fixture_torch((s, 14336), 3, dtype, device, torch)
        x_swiglu = _deterministic_fixture_torch((s, 28672), 4, dtype, device, torch)
        q_in = _deterministic_fixture_torch((s, 56, 128), 5, dtype, device, torch)
        k_in = _deterministic_fixture_torch((s, 56, 128), 6, dtype, device, torch)
        v_in = _deterministic_fixture_torch((s, 56, 128), 7, dtype, device, torch)
        angles_half = _deterministic_fixture_torch((s, 48), 8, torch.float32, device, torch)
        rope_table = rope_rotation_table(torch.cat([angles_half, angles_half], dim=-1), dtype)
        q_hm = q_in.transpose(0, 1).unsqueeze(0).contiguous()
        k_hm = k_in.transpose(0, 1).unsqueeze(0).contiguous()
        v_hm = v_in.transpose(0, 1).unsqueeze(0).contiguous()
        swiglu_fn = comfy.ops.INPUT_ACT_EAGER["swiglu"]

        def bench_op(name: str, fn: Any) -> dict[str, Any]:
            sync()
            t0 = time.perf_counter()
            out = fn()
            sync()
            first_ms = (time.perf_counter() - t0) * 1000.0
            del out
            for _ in range(warmup):
                out = fn()
                sync()
                del out
            warm_ms = []
            for _ in range(repeats):
                tw = time.perf_counter()
                out = fn()
                sync()
                warm_ms.append((time.perf_counter() - tw) * 1000.0)
                del out
            med = float(statistics.median(warm_ms))
            p10, p90 = _percentile(warm_ms, 0.10), _percentile(warm_ms, 0.90)
            print(f"  {name:<16} first={first_ms:7.2f}ms | warm_med={med:7.2f}ms [{p10:.2f}, {p90:.2f}]", file=sys.stderr, flush=True)
            return {"first_ms": first_ms, "warm_ms": warm_ms, "median_ms": med, "p10_ms": p10, "p90_ms": p90}

        print("H3_STAGE operators", file=sys.stderr, flush=True)
        started = time.perf_counter()
        qw = blk.attn.q_norm.weight.to(device)
        kw = blk.attn.k_norm.weight.to(device)
        rot_dim = rope_table.shape[-3] * 2
        ops_map = {
            "qkv_gemm": bench_op("qkv_gemm", lambda: blk.attn.qkv_proj(x_hidden)),
            "out_gemm": bench_op("out_gemm", lambda: blk.attn.out_proj(x_attn_out)),
            "ffn_up_gemm": bench_op("ffn_up_gemm", lambda: blk.mlp.fc1(x_hidden)),
            "ffn_down_gemm": bench_op("ffn_down_gemm", lambda: blk.mlp.fc2(x_ffn_mid)),
            "attention_seq": bench_op(
                "attention_seq",
                lambda: optimized_attention(q_hm, k_hm, v_hm, 56, mask=None, skip_reshape=True),
            ),
            "qk_rms_rope": bench_op(
                "qk_rms_rope",
                lambda: comfy.quant_ops.ck.rms_rope_split_half(
                    q_in.unsqueeze(0), k_in.unsqueeze(0), rope_table, qw, kw, epsilon=1e-5, rot_dim=rot_dim
                ),
            ),
            "rms_hidden": bench_op("rms_hidden", lambda: blk.norm1(x_hidden)),
            "swiglu": bench_op("swiglu", lambda: swiglu_fn(x_swiglu)),
        }
        total_seconds = time.perf_counter() - started
        report = {
            "backend": "ComfyUI PyTorch MPS" + (" + AppleSilicon-FP8" if args.apple_plugin else ""),
            "kind": "operators",
            "family": req.get("family", "fl2va"),
            "canvas": [req["width"], req["height"]],
            "frames": req["frames"],
            "sequence_len": s,
            "weight_load_seconds": load_seconds,
            "operators": ops_map,
            "total_seconds": total_seconds,
            "precision": {"dit": dtype_str},
        }
        (out_case / "run.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        return

    # --------------------------------------------------------------------------
    # Modes C & D: `--kind dit` (isolated DiT) and `--kind e2e` (full 7-stage)
    # --------------------------------------------------------------------------
    if dtype == torch.float32 and not stream:
        raise RuntimeError("FP32 DiT requires `--stream true` on 64 GiB Unified Memory")

    video = load_file(str(src_case / "noise/video.safetensors"))["input"].to(device)
    audio = load_file(str(src_case / "noise/audio.safetensors"))["input"].to(device)
    vt, h, w = video.shape[2:]

    if kind_mode == "dit":
        # Isolated DiT: read pre-exported text + conditioning rows outside timer, skip Qwen & VAEs
        text_2d = load_file(str(src_case / "text.safetensors"))["output"].float()
        cond_doc = json.loads((src_case / "conditioning.json").read_text())
        tags = torch.tensor(cond_doc["tags"], dtype=torch.long)
        keyframes, refs = [], []
        for c in cond_doc["conditions"]:
            ck = c["kind"]
            if ck in ("first_frame", "last_frame"):
                keyframes.append({"resolved_frame_index": 0 if ck == "first_frame" else req["frames"] - 1})
            elif ck == "image":
                refs.append({"kind": "image", "latent_h": c["height"], "latent_w": c["width"]})
            elif ck == "audio":
                refs.append({"kind": "audio", "ref_audio_t": c["frames"]})
            elif ck == "video":
                refs.append(
                    {
                        "kind": "video_audio" if c["audio_frames"] else "video",
                        "latent_t": c["frames"],
                        "latent_h": c["height"],
                        "latent_w": c["width"],
                        "ref_audio_t": c["audio_frames"],
                    }
                )
        v_rows_exp = (
            load_file(str(src_case / "visual-condition.safetensors"))["input"].to(device)
            if (src_case / "visual-condition.safetensors").is_file()
            else None
        )
        a_rows_exp = (
            load_file(str(src_case / "audio-condition.safetensors"))["input"].to(device)
            if (src_case / "audio-condition.safetensors").is_file()
            else None
        )
        conditioning_seconds = None
        cached_text = True
        cond_video_latents: list[Any] = []
        cond_audio_latents: list[Any] = []
        sync()
        started_total = time.perf_counter()
    elif args.encode_conditions:
        # Full E2E: run online Qwen3-VL 32B `Q4_K_M.gguf` via ComfyUI-GGUF + condition VAE encoding
        gguf_dir = comfy_root / "custom_nodes/ComfyUI-GGUF"
        if not (gguf_dir / "nodes.py").is_file():
            raise RuntimeError(f"ComfyUI-GGUF plugin not found at {gguf_dir}")
        gguf_nodes = importlib.import_module("ComfyUI-GGUF.nodes")
        plugin_loaded.append(str(gguf_dir))
        v_rows_exp = None
        a_rows_exp = None

        started_total = time.perf_counter()
        print("H3_STAGE conditioning", file=sys.stderr, flush=True)
        sync()
        t_cond0 = time.perf_counter()
        conditions_cfg = req.get("conditions", [])
        keyframes = []
        refs = []
        cond_video_latents = []
        cond_audio_latents = []

        cached_text = False
        images: list[Any] = []
        ref_items: list[dict[str, Any]] = []

        needs_v_vae = any(c["kind"] in ("first_frame", "last_frame", "image", "video") for c in conditions_cfg)
        needs_a_vae = any(
            c["kind"] == "audio" or (c["kind"] == "video" and c.get("soundtrack")) for c in conditions_cfg
        )
        v_vae_enc = None
        a_vae_enc = None
        if needs_v_vae:
            v_vae_enc = MiniMaxH3VideoVAE().to(device=device, dtype=torch.float32)
            v_vae_enc.load_state_dict(load_file(req["video_vae"]), strict=True)
            v_vae_enc.requires_grad_(False)
        if needs_a_vae:
            a_vae_enc = MiniMaxH3AudioVAE().to(device=device, dtype=torch.float32)
            a_vae_enc.load_state_dict(load_file(req["audio_vae"]), strict=True)
            a_vae_enc.requires_grad_(False)

        for c in conditions_cfg:
            ck = c["kind"]
            if ck in ("first_frame", "last_frame"):
                img = _ffmpeg_decode_frames(ffmpeg_bin, c["path"], req["width"], req["height"], 1, torch)
                images.append(img)
                pix_5d = img.permute(3, 0, 1, 2).unsqueeze(0).to(device) * 2.0 - 1.0
                z = v_vae_enc.encode(pix_5d).cpu()
                cond_video_latents.append(z)
                keyframes.append({"resolved_frame_index": 0 if ck == "first_frame" else req["frames"] - 1})
            elif ck == "image":
                cw, ch = int(c["width"]), int(c["height"])
                img = _ffmpeg_decode_frames(ffmpeg_bin, c["path"], cw, ch, 1, torch)
                ref_items.append({"type": "image", "data": img})
                pix_5d = img.permute(3, 0, 1, 2).unsqueeze(0).to(device) * 2.0 - 1.0
                z = v_vae_enc.encode(pix_5d).cpu()
                cond_video_latents.append(z)
                refs.append({"kind": "image", "latent_h": ch // 16, "latent_w": cw // 16})
            elif ck == "audio":
                wav = _ffmpeg_decode_audio(ffmpeg_bin, c["path"], 15.0, torch).to(device)
                az = a_vae_enc.encode(wav).cpu()
                cond_audio_latents.append(az)
                ref_items.append({"type": "audio"})
                refs.append({"kind": "audio", "ref_audio_t": int(az.shape[-1])})
            elif ck == "video":
                cw, ch = int(c["width"]), int(c["height"])
                vid = _ffmpeg_decode_frames(ffmpeg_bin, c["path"], cw, ch, 360, torch)
                n = int(vid.shape[0])
                while n % 17 != 5:
                    n -= 1
                vid = vid[:n]
                pix_5d = vid.permute(3, 0, 1, 2).unsqueeze(0).to(device) * 2.0 - 1.0
                vz = v_vae_enc.encode(pix_5d).cpu()
                cond_video_latents.append(vz)
                ref_audio_t = 0
                if c.get("soundtrack"):
                    wav = _ffmpeg_decode_audio(ffmpeg_bin, c["soundtrack"], 15.0, torch).to(device)
                    az = a_vae_enc.encode(wav).cpu()
                    cond_audio_latents.append(az)
                    ref_audio_t = int(az.shape[-1])
                    ref_items.append({"type": "audio"})
                sample_idx = list(range(0, n, 12))
                qwen_frames = vid[sample_idx]
                ref_items.append(
                    {
                        "type": "video",
                        "data": qwen_frames,
                        "timestamps": [i / 2.0 for i in range(len(sample_idx))],
                    }
                )
                refs.append(
                    {
                        "kind": "video_audio" if ref_audio_t else "video",
                        "latent_t": int(vz.shape[2]),
                        "latent_h": ch // 16,
                        "latent_w": cw // 16,
                        "ref_audio_t": ref_audio_t,
                    }
                )

        del v_vae_enc, a_vae_enc
        torch.mps.empty_cache()

        enc_path = str(Path(req["text_encoder"]).resolve())
        token_options = ({"minimax_ref_items": ref_items} if req.get("family") == "ref2va"
                         else {"images": images})
        text_2d, tags, text_encoder_precision = _encode_qwen_fp32(
            gguf_nodes, enc_path, req["tokenizer"], req["prompt"], token_options,
        )
        gc.collect()
        torch.mps.empty_cache()

        sync()
        conditioning_seconds = time.perf_counter() - t_cond0
        save_file({"output": text_2d}, str(out_case / "text.safetensors"))

        tensors = {"tags": tags.cpu().contiguous()}
        tensors.update({f"v{i}": z.cpu().contiguous() for i, z in enumerate(cond_video_latents)})
        tensors.update({f"a{i}": z.cpu().contiguous() for i, z in enumerate(cond_audio_latents)})
        save_file(tensors, str(args.condition_dir / "conditions.safetensors"))
        (args.condition_dir / "layout.json").write_text(json.dumps({
            "keyframes": keyframes, "refs": refs, "videos": len(cond_video_latents),
            "audios": len(cond_audio_latents), "seconds": conditioning_seconds,
            "text_encoder_precision": text_encoder_precision,
        }))
        return
    else:
        info = json.loads((args.condition_dir / "layout.json").read_text())
        observed["text_encoder"] = info["text_encoder_precision"]
        encoded = load_file(str(args.condition_dir / "conditions.safetensors"))
        text_2d = load_file(str(out_case / "text.safetensors"))["output"]
        tags = encoded["tags"]
        keyframes, refs = info["keyframes"], info["refs"]
        cond_video_latents = [encoded[f"v{i}"] for i in range(info["videos"])]
        cond_audio_latents = [encoded[f"a{i}"] for i in range(info["audios"])]
        cached_text = False
        conditioning_seconds = info["seconds"]
        started_total = time.perf_counter() - conditioning_seconds
        plugin_loaded.append(str(comfy_root / "custom_nodes/ComfyUI-GGUF"))

    print("H3_STAGE weight_load", file=sys.stderr, flush=True)
    sync()
    t_load0 = time.perf_counter()
    model = MiniMaxH3Model(
        time_embed_dim=8,
        adaln_curve_grid=1025,
        dtype=dtype,
        device="meta",
        operations=comfy.ops.disable_weight_init,
    )
    desired = {k: v.dtype for k, v in model.state_dict().items()}
    if any(d.is_floating_point and d != torch.float32 for d in desired.values()):
        raise ValueError("DiT was constructed with non-FP32 parameters")
    ckpt = CheckpointReader(req["dit"], torch)
    state = {}
    for index, (name, target_dtype) in enumerate(desired.items()):
        if stream and name.startswith("blocks."):
            continue
        state[name] = ckpt.get_tensor(name).to(device=device, dtype=target_dtype)
        # Complete each transfer before mapping another host tensor, including on
        # machines where one full BF16 checkpoint occupies most of unified memory.
        sync()
        if index % 100 == 0:
            print(f"H3_STAGE loaded {index + 1}/{len(desired)} DiT tensors "
                  f"(MPS {torch.mps.driver_allocated_memory() / 2**30:.1f} GiB)", file=sys.stderr, flush=True)
    missing, unexpected = model.load_state_dict(state, strict=not stream, assign=True)
    assert not unexpected and all(k.startswith("blocks.") for k in missing)
    del state

    if not stream:
        ckpt.close()

    if stream:
        templates = list(model.blocks)

        class StreamBlock(torch.nn.Module):
            def __init__(self, index: int) -> None:
                super().__init__()
                self.index = index

            def forward(
                self, x: Any, t_emb: Any, mod_segments: Any, rope_freqs: Any, transformer_options: Any = None
            ) -> Any:
                prefix = f"blocks.{self.index}."
                b_state = {
                    k.removeprefix(prefix): ckpt.get_tensor(k).to(device=device, dtype=desired[k])
                    for k in desired
                    if k.startswith(prefix)
                }
                blk = copy.deepcopy(templates[self.index])
                blk.load_state_dict(b_state, strict=True, assign=True)
                blk.requires_grad_(False)
                if self.index == 0 and "dit_qkv_input_weight_output" not in observed:
                    blk.attn.qkv_proj.register_forward_hook(check_projection)
                y = blk(x, t_emb, mod_segments, rope_freqs, transformer_options or {})
                sync()
                return y

        model.blocks = torch.nn.ModuleList([StreamBlock(i) for i in range(len(templates))])
    else:
        model.blocks[0].attn.qkv_proj.register_forward_hook(check_projection)

    if kind_mode == "dit":
        for tag_name, rows_val in [("video", v_rows_exp), ("audio", a_rows_exp)]:
            def exported_rows(self: Any, pld: Any, dev: Any, r: Any = rows_val) -> Any:
                return r
            setattr(model, f"_cond_{tag_name}_rows", types.MethodType(exported_rows, model))

    model.eval()
    model.requires_grad_(False)
    sync()
    weight_load_seconds = time.perf_counter() - t_load0

    text = text_2d.unsqueeze(0).to(device, dtype)
    layout = PackedLayout(
        text.shape[1],
        vt,
        h,
        w,
        audio.shape[-1],
        keyframes=keyframes,
        refs=refs,
        frame_count=req["frames"],
    )
    payload = {
        "layout": layout,
        "text_token_tags": tags.to(device),
        "cond_video_latents": [z.to(device) for z in cond_video_latents],
        "cond_audio_latents": [z.to(device) for z in cond_audio_latents],
        "seed": int(req.get("seed", 42)),
    }

    print("H3_STAGE refiner", file=sys.stderr, flush=True)
    sync()
    t_ref0 = time.perf_counter()
    text = model.preprocess_text_embeds(text)
    sync()
    refiner_seconds = time.perf_counter() - t_ref0

    if req.get("trace_steps"):
        if text.ndim != 3 or text.shape[0] != 1:
            raise ValueError("expected a single refined-text sequence")
        (out_case / "steps").mkdir(exist_ok=True)
        save_file({"output": text[0].float().cpu().contiguous()}, str(out_case / "steps/refined-text.safetensors"))
        for modality, rows in (("visual", model._cond_video_rows(payload, device)), ("audio", model._cond_audio_rows(payload, device))):
            if rows is not None:
                save_file({"input": rows.detach().float().cpu().contiguous()}, str(out_case / f"steps/{modality}-condition.safetensors"))
        (out_case / "steps/conditioning.json").write_text(json.dumps({
            "conditions": req["conditions"], "tags": tags.cpu().tolist()
        }))

    base = torch.linspace(1, 0, req["steps"], dtype=torch.float32)
    vs = 12 * base / (1 + 11 * base)
    aus = 3 * base / (1 + 2 * base)
    if req.get("trace_steps"):
        (out_case / "steps/sigmas.json").write_text(json.dumps([vs.tolist(), aus.tolist()]))

    def euler_step(sample: Any, neg_vel: Any, sigma: Any, nxt: Any) -> Any:
        timestep = 1 - sigma
        x0 = sample - (1 - timestep).to(device) * neg_vel
        ratio = (nxt / sigma).to(device)
        return ratio * sample + (1 - ratio) * x0

    print("H3_STAGE denoise", file=sys.stderr, flush=True)
    timings: list[float] = []
    n_evals = req["steps"] - 1
    for i in range(n_evals):
        sync()
        t_step0 = time.perf_counter()
        v, a = model._forward(
            [video, audio],
            torch.tensor([vs[i] * 1000], device=device),
            text,
            minimax_payload=payload,
        )
        video = euler_step(video, v, vs[i], vs[i + 1])
        audio = euler_step(audio, a, aus[i], aus[i + 1])
        sync()
        dt_s = time.perf_counter() - t_step0
        timings.append(dt_s)
        print(f"denoise {i + 1}/{n_evals}: {dt_s:.3f}s", file=sys.stderr, flush=True)
        assert torch.isfinite(video).all() and torch.isfinite(audio).all(), f"non-finite ComfyUI step {i}"
        if req.get("trace_steps"):
            (out_case / "steps").mkdir(exist_ok=True)
            save_file({"output": v.float().cpu().contiguous()}, str(out_case / f"steps/{i}-video-velocity.safetensors"))
            save_file({"output": a.float().cpu().contiguous()}, str(out_case / f"steps/{i}-audio-velocity.safetensors"))
            save_file({"output": video.float().cpu().contiguous()}, str(out_case / f"steps/{i}-video.safetensors"))
            save_file({"output": audio.float().cpu().contiguous()}, str(out_case / f"steps/{i}-audio.safetensors"))

    if "dit_qkv_input_weight_output" not in observed:
        raise RuntimeError("missing FP32 DiT execution evidence")
    if kind_mode == "dit":
        total_seconds = time.perf_counter() - started_total
        save_file({"output": video.float().cpu().contiguous()}, str(out_case / "video-latent.safetensors"))
        save_file({"output": audio.float().cpu().contiguous()}, str(out_case / "audio-latent.safetensors"))
        report = {
            "backend": "ComfyUI PyTorch MPS" + (" + AppleSilicon-FP8" if args.apple_plugin else ""),
            "kind": "dit",
            "family": req.get("family", "fl2va"),
            "canvas": [req["width"], req["height"]],
            "frames": req["frames"],
            "requested_frames": req["frames"],
            "stream_weights": stream,
            "sampler": "official dual-schedule Euler",
            "grid_points": req["steps"],
            "model_evaluations": n_evals,
            "weight_load_seconds": weight_load_seconds,
            "refiner_seconds": refiner_seconds,
            "denoise_seconds": timings,
            "total_seconds": total_seconds,
            "precision": {"dit": dtype_str, "adaln_input_output": "f32"},
            "observed_dtypes": observed,
        }
        (out_case / "run.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        return

    save_file({"output": video.float().cpu().contiguous()}, str(out_case / "video-latent.safetensors"))
    save_file({"output": audio.float().cpu().contiguous()}, str(out_case / "audio-latent.safetensors"))
    del model, text, payload
    gc.collect()
    torch.mps.empty_cache()

    video_decode_seconds = None
    audio_decode_seconds = None
    print("H3_STAGE video_decode", file=sys.stderr, flush=True)
    v_vae = MiniMaxH3VideoVAE().to(device=device, dtype=torch.float32)
    v_vae.load_state_dict(load_file(req["video_vae"]), strict=True)
    v_vae.requires_grad_(False)
    sync()
    tv0 = time.perf_counter()
    v_pix = v_vae.decode(video)
    v_pix = (v_pix + 1.0) * 0.5
    sync()
    video_decode_seconds = time.perf_counter() - tv0
    check_f32("video_vae_input_parameter_output", video, next(v_vae.parameters()), v_pix)
    assert torch.isfinite(v_pix).all()
    v_pix_cpu = v_pix.float().cpu().contiguous()
    save_file({"output": v_pix_cpu}, str(out_case / "pixels.safetensors"))
    del v_vae, v_pix
    torch.mps.empty_cache()

    print("H3_STAGE audio_decode", file=sys.stderr, flush=True)
    a_vae = MiniMaxH3AudioVAE().to(device=device, dtype=torch.float32)
    a_vae.load_state_dict(load_file(req["audio_vae"]), strict=True)
    a_vae.requires_grad_(False)
    sync()
    ta0 = time.perf_counter()
    a_wav = a_vae.decode(audio)
    sync()
    audio_decode_seconds = time.perf_counter() - ta0
    check_f32("audio_vae_input_parameter_output", audio, next(a_vae.parameters()), a_wav)
    assert torch.isfinite(a_wav).all()
    a_wav_cpu = a_wav.float().cpu().contiguous()
    save_file({"output": a_wav_cpu}, str(out_case / "audio.safetensors"))
    del a_vae, a_wav
    torch.mps.empty_cache()

    print("H3_STAGE mux", file=sys.stderr, flush=True)
    _ffmpeg_mux_mp4(ffmpeg_bin, out_case / "output.mp4", v_pix_cpu, a_wav_cpu, torch)

    report = {
        "backend": "ComfyUI PyTorch MPS + ComfyUI-GGUF" + (" + AppleSilicon-FP8" if args.apple_plugin else ""),
        "kind": "e2e",
        "torch": torch.__version__,
        "custom_nodes_loaded": plugin_loaded,
        "family": req.get("family", "fl2va"),
        "output_file": "output.mp4",
        "canvas": [req["width"], req["height"]],
        "frames": req["frames"],
        "requested_frames": req["frames"],
        "stream_weights": stream,
        "sampler": "official dual-schedule Euler",
        "grid_points": req["steps"],
        "model_evaluations": n_evals,
        "denoise_seconds": timings,
        "conditioning_seconds": conditioning_seconds,
        "cached_text": cached_text,
        "refiner_seconds": refiner_seconds,
        "weight_load_seconds": weight_load_seconds,
        "video_decode_seconds": video_decode_seconds,
        "audio_decode_seconds": audio_decode_seconds,
        "total_seconds": time.perf_counter() - started_total,
        "precision": {"dit": dtype_str, "adaln_input_output": "f32", "vae": "f32", "text_encoder": "f32"},
        "observed_dtypes": observed,
    }
    (out_case / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--worker-src", type=Path, required=True)
    parser.add_argument("--worker-out", type=Path, required=True)
    parser.add_argument("--worker-kind", choices=["e2e", "dit", "video-vae", "operators"], required=True)
    parser.add_argument("--apple-plugin", type=Path)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--encode-conditions", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--condition-dir", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_kind == "e2e" and not args.encode_conditions:
        # ComfyUI retains loaded models in process-wide caches. Exit the encoding
        # process before allocating the resident DiT on the same physical GPU.
        with tempfile.TemporaryDirectory(dir=args.worker_out) as tmp:
            subprocess.run([sys.executable, __file__, *sys.argv[1:], "--encode-conditions",
                            "--condition-dir", tmp], check=True)
            args.condition_dir = Path(tmp)
            run_comfy_worker(args)
    else:
        run_comfy_worker(args)
