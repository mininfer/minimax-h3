#!/usr/bin/env python3
"""Smoke and integration test suite for `ComfyUI-mininfer` and `_minimax_h3`."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import struct
import sys
from unittest.mock import Mock, patch


def load_plugin_package(plugin_dir: Path):
    parent = str(plugin_dir.parent.resolve())
    if parent not in sys.path:
        sys.path.insert(0, parent)
    return importlib.import_module(plugin_dir.name)


def verify_node_schemas(pkg) -> None:
    assert not hasattr(pkg, "NODE_CLASS_MAPPINGS"), "transparent entry point registered nodes"
    assert callable(pkg.comfy_entrypoint)
    legacy_nodes = importlib.import_module(f"{pkg.__name__}.nodes")
    mappings = legacy_nodes.NODE_CLASS_MAPPINGS
    names = legacy_nodes.NODE_DISPLAY_NAME_MAPPINGS
    expected_nodes = {
        "MininferH3ModelLoader",
        "MininferH3ReferenceMedia",
        "MininferH3GenerateAV",
        "MininferH3GenerateImage",
        "MininferH3ConditionAV",
        "MininferH3ConditionImage",
        "MininferH3SamplerAV",
        "MininferH3SamplerImage",
        "MininferH3VideoVAEDecode",
        "MininferH3VideoVAEEncode",
        "MininferH3AudioVAEDecode",
        "MininferH3AudioVAEEncode",
        "MininferH3ImageVAEDecode",
        "MininferH3ImageVAEEncode",
        "MininferH3MuxMP4",
    }
    legacy = {key.replace("MininferH3", "NeptuneH3"): key for key in expected_nodes}
    for old, new in legacy.items():
        assert mappings[old].DEPRECATED and issubclass(mappings[old], mappings[new])
    assert set(mappings.keys()) == expected_nodes | legacy.keys(), f"unexpected node set: {set(mappings.keys())}"
    assert names.keys() == mappings.keys(), "display name keys mismatch"

    for key, cls in mappings.items():
        spec = cls.INPUT_TYPES()
        assert "required" in spec, f"{key} missing 'required' INPUT_TYPES"
        assert hasattr(cls, "RETURN_TYPES") and isinstance(cls.RETURN_TYPES, tuple), f"{key} invalid RETURN_TYPES"
        assert hasattr(cls, "FUNCTION") and hasattr(cls, cls.FUNCTION), f"{key} missing FUNCTION={getattr(cls, 'FUNCTION', None)}"
        assert getattr(cls, "CATEGORY", "").startswith("mininfer/H3"), f"{key} invalid CATEGORY"


def verify_native_extension(pkg, run_metal: bool) -> None:
    backend = importlib.import_module(f"{pkg.__name__}.backend")
    nodes = importlib.import_module(f"{pkg.__name__}.nodes")
    panic = type("PanicException", (BaseException,), {"__module__": "pyo3_runtime"})
    fake_native = Mock()
    models = {"video_vae": "weights"}
    latent = {"bytes": b"", "shape": [1, 24, 1, 1, 1]}
    with patch.object(nodes, "load_native", return_value=fake_native), patch.object(nodes, "release_torch_mps"):
        fake_native.decode_video.side_effect = panic("Metal allocation failed")
        try:
            nodes.MininferH3VideoVAEDecode().decode(models, latent)
        except RuntimeError as error:
            assert isinstance(error.__cause__, panic)
        else:
            raise AssertionError("PyO3 panic escaped the workflow error handler")
        fake_native.decode_video.side_effect = KeyboardInterrupt()
        try:
            nodes.MininferH3VideoVAEDecode().decode(models, latent)
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError("workflow interrupt was swallowed")

    native = backend.load_native()
    for name in ("ComfyDit", "comfy_encode_text", "encode_video", "decode_video", "encode_audio", "decode_audio"):
        assert callable(getattr(native, name)), f"missing native component {name}"
    info = native.runtime_info()
    assert info["neptune_enabled"] is True, f"expected neptune_enabled=True, got {info}"
    assert native.align_frames(1) == 5
    assert native.align_frames(49) == 56
    assert native.align_frames(73) == 73

    if run_metal:
        msg = native.check_kernels()
        assert "Metal" in msg, f"unexpected check_kernels output: {msg}"
        native.cleanup_memory()


def verify_torch_bridges(pkg) -> None:
    import torch  # type: ignore

    backend = importlib.import_module(f"{pkg.__name__}.backend")
    nodes = importlib.import_module(f"{pkg.__name__}.nodes")

    # 1. ComfyUI IMAGE `[F, H, W, 3]` <-> `[1, 3, F, H, W]` roundtrip
    fake_frames = torch.rand(3, 64, 96, 3, dtype=torch.float32)
    raw, shape = backend.comfy_image_to_pixels_5d(fake_frames)
    assert shape == [1, 3, 3, 64, 96], f"bad 5D shape: {shape}"
    restored = backend.pixels_5d_to_comfy_image(raw, shape)
    assert list(restored.shape) == [3, 64, 96, 3]
    assert torch.allclose(fake_frames, restored, atol=1e-6)

    # 2. ComfyUI AUDIO `48 kHz mono` -> `32 kHz stereo` + WAV/PNG staging
    mono_48k = {"waveform": torch.sin(torch.linspace(0, 100, 48000 * 3)).reshape(1, 1, -1), "sample_rate": 48000}
    stereo_32k = backend.comfy_audio_to_32k_stereo(mono_48k)
    assert list(stereo_32k.shape) == [1, 2, 96000], f"unexpected resampled shape: {stereo_32k.shape}"

    with backend.StagedMediaContext() as ctx:
        png_path, w, h = ctx.stage_image(fake_frames[0])
        assert (w, h) == (96, 64)
        hdr = Path(png_path).read_bytes()[:24]
        assert hdr[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", hdr[16:24]) == (96, 64)

        wav_path = ctx.stage_audio(mono_48k)
        assert Path(wav_path).stat().st_size > 380000

        ref_node = nodes.MininferH3ReferenceMedia()
        (refs1,) = ref_node.add_ref("image", 0, 0, True, image=fake_frames[0])
        (refs2,) = ref_node.add_ref("audio", 0, 0, True, prev_refs=refs1, audio=mono_48k)
        built = nodes._build_av_conditions(ctx, "ref2va", refs=refs2)
        assert len(built) == 2 and built[0]["kind"] == "image" and built[1]["kind"] == "audio"
        assert built[0]["width"] == 96 and built[0]["height"] == 64


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--plugin-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "comfyui",
    )
    parser.add_argument("--skip-torch", action="store_true", help="Skip PyTorch tensor bridge checks")
    parser.add_argument("--skip-metal", action="store_true", help="Skip live Metal GPU kernel check")
    args = parser.parse_args()

    pkg = load_plugin_package(args.plugin_dir.resolve())
    verify_node_schemas(pkg)
    verify_native_extension(pkg, run_metal=not args.skip_metal)
    if not args.skip_torch:
        verify_torch_bridges(pkg)

    print("OK: verified transparent entry point, legacy schemas and native extension.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
