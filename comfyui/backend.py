"""Runtime bridge between ComfyUI (PyTorch) and the native `_minimax_h3` PyO3 Metal extension."""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import os
from pathlib import Path
import struct
import sys
import tempfile
from typing import Any
import wave
import zlib

PACKAGE_DIR = Path(__file__).resolve().parent
_NATIVE_MOD: Any = None


def load_native() -> Any:
    """Loads the compiled `_minimax_h3` PyO3 ABI3 extension from the plugin folder or site-packages."""
    global _NATIVE_MOD
    if _NATIVE_MOD is not None:
        return _NATIVE_MOD

    if sys.platform != "darwin":
        raise RuntimeError(
            "ComfyUI-mininfer requires macOS on Apple Silicon (Metal). "
            f"Current platform: {sys.platform}"
        )

    # 1. Prefer a bundled `_minimax_h3*.so` shipped directly inside the custom_nodes directory.
    candidates: list[Path] = []
    for sub in (PACKAGE_DIR, PACKAGE_DIR / "lib"):
        if sub.is_dir():
            candidates.extend(sorted(sub.glob("_minimax_h3*.so")))
            candidates.extend(sorted(sub.glob("lib_minimax_h3*.dylib")))

    for path in candidates:
        loader = importlib.machinery.ExtensionFileLoader("_minimax_h3", str(path))
        spec = importlib.util.spec_from_loader("_minimax_h3", loader)
        if spec is not None:
            mod = importlib.util.module_from_spec(spec)
            sys.modules["_minimax_h3"] = mod
            loader.exec_module(mod)
            _NATIVE_MOD = mod
            return _NATIVE_MOD

    # 2. Fall back to an environment-installed wheel (`pip install minimax-h3-py`).
    try:
        _NATIVE_MOD = importlib.import_module("_minimax_h3")
        return _NATIVE_MOD
    except ImportError as exc:
        raise RuntimeError(
            "Native Metal extension `_minimax_h3` was not found in ComfyUI-mininfer or Python site-packages.\n"
            "Install the prebuilt macOS arm64 plugin archive from GitHub Releases, or build locally with:\n"
            "  maturin build --release -m crates/minimax_h3_py/Cargo.toml"
        ) from exc


def call_native(function, *args):
    """Keep a PyO3 panic on the normal ComfyUI error path; let interrupts propagate."""
    try:
        return function(*args)
    except BaseException as error:
        if (type(error).__module__, type(error).__name__) != ("pyo3_runtime", "PanicException"):
            raise
        raise RuntimeError(str(error)) from error


def release_torch_mps() -> None:
    """Flushes idle PyTorch MPS cache pages before Burn/Metal stages allocate unified memory."""
    try:
        import comfy.model_management as mm  # type: ignore

        mm.soft_empty_cache()
    except Exception:
        pass
    try:
        import torch  # type: ignore

        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.synchronize()
            torch.mps.empty_cache()
    except Exception:
        pass


def make_comfy_callback(default_total: int = 1) -> Any:
    """Builds a `(stage, step, total)` callback wired to ComfyUI's progress bar and cancel button."""
    pbar_state: dict[str, Any] = {"pbar": None, "total": max(1, int(default_total))}

    def _callback(stage: str, step: int, total: int) -> None:
        try:
            import comfy.model_management as mm  # type: ignore

            mm.throw_exception_if_processing_interrupted()
        except ImportError:
            pass

        if stage == "denoise" and total > 0:
            try:
                import comfy.utils  # type: ignore

                if pbar_state["pbar"] is None or pbar_state["total"] != total:
                    pbar_state["pbar"] = comfy.utils.ProgressBar(total)
                    pbar_state["total"] = total
                pbar_state["pbar"].update_absolute(step, total)
            except ImportError:
                pass

    return _callback


def make_e2e_comfy_callback(expected_denoise_steps: int, has_audio: bool = True) -> Any:
    """Builds a unified multi-stage progress callback across conditioning, denoise, and VAE decode."""
    extra_stages = 3 if has_audio else 2  # conditioning + visual_decode (+ audio_decode)
    state: dict[str, Any] = {
        "denoise_total": max(1, int(expected_denoise_steps)),
        "pbar": None,
        "pbar_max": max(1, int(expected_denoise_steps)) + extra_stages,
    }

    def _ensure_pbar(total_units: int) -> Any:
        try:
            import comfy.utils  # type: ignore

            if state["pbar"] is None or state["pbar_max"] != total_units:
                state["pbar"] = comfy.utils.ProgressBar(total_units)
                state["pbar_max"] = total_units
            return state["pbar"]
        except ImportError:
            return None

    def _callback(stage: str, step: int, total: int) -> None:
        try:
            import comfy.model_management as mm  # type: ignore

            mm.throw_exception_if_processing_interrupted()
        except ImportError:
            pass

        if stage == "denoise" and total > 0:
            state["denoise_total"] = total
        d_tot = state["denoise_total"]
        total_units = 1 + d_tot + (2 if has_audio else 1)
        pbar = _ensure_pbar(total_units)
        if pbar is None:
            return

        if stage == "conditioning":
            pbar.update_absolute(min(step, 1), total_units)
        elif stage == "refiner":
            pbar.update_absolute(1, total_units)
        elif stage == "denoise":
            pbar.update_absolute(1 + min(step, d_tot), total_units)
        elif stage in ("video_decode", "image_decode"):
            pbar.update_absolute(1 + d_tot + min(step, 1), total_units)
        elif stage == "audio_decode":
            pbar.update_absolute(2 + d_tot + min(step, 1), total_units)

    return _callback


# ==============================================================================
# Tensor <-> Raw IEEE-754 Little-Endian F32 Marshaling
# ==============================================================================


def tensor_to_f32_bytes(tensor: Any) -> tuple[bytes, list[int]]:
    """Converts a PyTorch tensor into `(little_endian_f32_bytes, shape)`."""
    import torch  # type: ignore

    cpu = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
    return cpu.numpy().tobytes(), [int(d) for d in cpu.shape]


def f32_bytes_to_tensor(raw: bytes, shape: list[int] | tuple[int, ...]) -> Any:
    """Reconstructs a contiguous CPU `torch.float32` tensor from raw bytes without disk I/O."""
    import torch  # type: ignore

    if not raw:
        return torch.empty(tuple(shape), dtype=torch.float32)
    return torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(tuple(int(d) for d in shape))


def pixels_5d_to_comfy_image(raw: bytes, shape: list[int]) -> Any:
    """Converts `[1, 3, F, H, W]` RGB pixels in `[0, 1]` to ComfyUI `IMAGE` `[F, H, W, 3]`."""
    pix = f32_bytes_to_tensor(raw, shape)
    return pix.squeeze(0).permute(1, 2, 3, 0).clamp(0.0, 1.0).contiguous()


def comfy_image_to_pixels_5d(images: Any) -> tuple[bytes, list[int]]:
    """Converts ComfyUI `IMAGE` `[F, H, W, 3]` (or `[H, W, 3]`) into `[1, 3, F, H, W]` F32 bytes."""
    import torch  # type: ignore

    x = images.detach().to(device="cpu", dtype=torch.float32)
    if x.ndim == 3:
        x = x.unsqueeze(0)
    if x.ndim != 4 or x.shape[-1] < 3:
        raise ValueError(f"Expected ComfyUI IMAGE [F, H, W, C>=3], got shape {tuple(x.shape)}")
    x = x[..., :3].clamp(0.0, 1.0).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
    return tensor_to_f32_bytes(x)


def audio_3d_to_comfy_audio(raw: bytes, shape: list[int]) -> dict[str, Any]:
    """Converts `[1, 2, samples]` 32 kHz stereo PCM into a ComfyUI `AUDIO` dictionary."""
    waveform = f32_bytes_to_tensor(raw, shape)
    return {"waveform": waveform, "sample_rate": 32000}


def comfy_audio_to_32k_stereo(audio: dict[str, Any]) -> Any:
    """Normalizes a ComfyUI `AUDIO` dict (`{'waveform': [B, C, S], 'sample_rate': sr}`) to `[1, 2, L]` @ 32 kHz."""
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    if not isinstance(audio, dict) or "waveform" not in audio:
        raise ValueError("Expected ComfyUI AUDIO dict containing 'waveform' and 'sample_rate'")
    wave = audio["waveform"].detach().to(device="cpu", dtype=torch.float32)
    sr = int(audio.get("sample_rate", 32000))
    if wave.ndim == 2:
        wave = wave.unsqueeze(0)
    if wave.ndim != 3 or wave.shape[0] < 1:
        raise ValueError(f"Expected AUDIO waveform [B, C, S], got {tuple(wave.shape)}")
    wave = wave[:1]
    if wave.shape[1] == 1:
        wave = wave.repeat(1, 2, 1)
    elif wave.shape[1] > 2:
        wave = wave[:, :2, :]

    if sr != 32000 and sr > 0 and wave.shape[-1] > 1:
        target_len = max(1, round(wave.shape[-1] * 32000.0 / float(sr)))
        wave = F.interpolate(wave, size=target_len, mode="linear", align_corners=False)
    return wave.clamp(-1.0, 1.0).contiguous()


# ==============================================================================
# Zero-Dependency Lossless PNG & WAV Staging for Multimodal Conditioning
# ==============================================================================


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag)
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def write_comfy_image_png(image_hwc: Any, out_path: Path) -> tuple[int, int]:
    """Writes a single `[H, W, C]` (or `[1, H, W, C]`) ComfyUI tensor as an 8-bit RGB PNG."""
    import torch  # type: ignore

    x = image_hwc.detach().to(device="cpu", dtype=torch.float32)
    if x.ndim == 4:
        x = x[0]
    if x.ndim != 3 or x.shape[-1] < 3:
        raise ValueError(f"Expected image tensor [H, W, C>=3], got {tuple(x.shape)}")
    h, w, _ = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    rgb = (x[..., :3].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).contiguous().numpy()
    # Prepend filter byte 0 to each scanline
    import numpy as np  # type: ignore

    scanlines = np.concatenate([np.zeros((h, 1), dtype=np.uint8), rgb.reshape(h, w * 3)], axis=1)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    compressed = zlib.compress(scanlines.tobytes(), level=1)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )
    out_path.write_bytes(png_bytes)
    return w, h


def write_comfy_audio_wav(audio: dict[str, Any], out_path: Path) -> int:
    """Writes a ComfyUI `AUDIO` dict as a 16-bit 32 kHz stereo WAV file and returns sample count."""
    import torch  # type: ignore

    stereo = comfy_audio_to_32k_stereo(audio)  # [1, 2, samples]
    samples = int(stereo.shape[-1])
    pcm16 = (
        (stereo[0].transpose(0, 1).clamp(-1.0, 1.0) * 32767.0)
        .round()
        .to(torch.int16)
        .contiguous()
        .numpy()
    )
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(32000)
        wf.writeframes(pcm16.tobytes())
    return samples


class StagedMediaContext:
    """Manages temporary PNG/WAV files staged from in-memory ComfyUI tensors for conditioning."""

    def __init__(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="mininfer_h3_comfy_")
        self.root = Path(self._tmp.name)
        self._counter = 0

    def close(self) -> None:
        self._tmp.cleanup()

    def __enter__(self) -> "StagedMediaContext":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def stage_image(self, image_tensor: Any) -> tuple[str, int, int]:
        self._counter += 1
        p = self.root / f"img_{self._counter:02d}.png"
        w, h = write_comfy_image_png(image_tensor, p)
        return str(p), w, h

    def stage_audio(self, audio_dict: dict[str, Any]) -> str:
        self._counter += 1
        p = self.root / f"aud_{self._counter:02d}.wav"
        samples = write_comfy_audio_wav(audio_dict, p)
        if samples < 64000:
            raise ValueError(
                f"Reference audio must be at least 2.0 seconds (64,000 samples @ 32 kHz); got {samples / 32000.0:.2f}s"
            )
        return str(p)


# ==============================================================================
# ComfyUI Model Discovery & Output Path Helpers
# ==============================================================================


def _search_roots(category: str) -> list[Path]:
    roots: list[Path] = []
    try:
        import folder_paths  # type: ignore

        for p in folder_paths.get_folder_paths(category):
            rp = Path(p)
            if rp.is_dir() and rp not in roots:
                roots.append(rp)
    except Exception:
        pass

    comfy_env = Path(os.environ.get("COMFYUI_ROOT", "~/ComfyUI")).expanduser() / "models" / category
    if comfy_env.is_dir() and comfy_env not in roots:
        roots.append(comfy_env)
    return roots


def list_model_candidates(
    categories: tuple[str, ...],
    extensions: tuple[str, ...],
    include_sharded_dirs: bool = False,
    fallback_placeholder: str = "(select or enter path)",
) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()

    try:
        import folder_paths  # type: ignore

        for cat in categories:
            try:
                for name in folder_paths.get_filename_list(cat):
                    if name.lower().endswith(extensions) and name not in seen:
                        seen.add(name)
                        found.append(name)
            except Exception:
                pass
    except Exception:
        pass

    for cat in categories:
        for root in _search_roots(cat):
            for p in sorted(root.rglob("*")):
                rel = str(p.relative_to(root))
                if p.is_file() and p.name.lower().endswith(extensions) and rel not in seen:
                    seen.add(rel)
                    found.append(rel)
                elif include_sharded_dirs and p.is_dir():
                    has_index = (
                        (p / "model.safetensors.index.json").is_file()
                        or (p / "diffusion_pytorch_model.safetensors.index.json").is_file()
                        or (p / "transformer").is_dir()
                        or (p / "transformer_diffusers").is_dir()
                    )
                    if has_index and rel not in seen:
                        seen.add(rel)
                        found.append(rel)

    return found if found else [fallback_placeholder]


def list_dit_models() -> list[str]:
    return list_model_candidates(
        ("diffusion_models", "unet"),
        (".safetensors", ".gguf", ".index.json"),
        include_sharded_dirs=True,
    )


def list_text_encoders() -> list[str]:
    return list_model_candidates(
        ("text_encoders", "clip"),
        (".gguf", ".safetensors", ".index.json"),
        include_sharded_dirs=True,
    )


def list_tokenizers() -> list[str]:
    items = list_model_candidates(("text_encoders", "clip"), ("tokenizer.json",))
    return items


def list_vaes() -> list[str]:
    return ["(none)"] + list_model_candidates(("vae",), (".safetensors",), include_sharded_dirs=True)


def resolve_model_selection(selection: str, categories: tuple[str, ...], allow_empty: bool = False) -> str:
    s = (selection or "").strip()
    if not s or s in ("(none)", "(select or enter path)"):
        if allow_empty:
            return ""
        raise ValueError(f"Model path not configured for {categories[0]}")

    expanded = Path(s).expanduser()
    if expanded.exists():
        return str(expanded.resolve())

    try:
        import folder_paths  # type: ignore

        for cat in categories:
            try:
                full = folder_paths.get_full_path(cat, s)
                if full and Path(full).exists():
                    return str(Path(full).resolve())
            except Exception:
                pass
    except Exception:
        pass

    for cat in categories:
        for root in _search_roots(cat):
            cand = root / s
            if cand.exists():
                return str(cand.resolve())

    raise FileNotFoundError(f"Could not find model '{s}' in {categories} or on disk")


def next_comfy_mp4_path(filename_prefix: str = "mininfer_H3") -> Path:
    """Allocates a non-colliding `.mp4` path inside ComfyUI's output directory."""
    try:
        import folder_paths  # type: ignore

        out_root = Path(folder_paths.get_output_directory())
    except Exception:
        out_root = Path.cwd() / "output"

    out_root.mkdir(parents=True, exist_ok=True)
    safe_prefix = (filename_prefix or "mininfer_H3").strip().strip("/\\")
    target_parent = (out_root / safe_prefix).parent
    stem = Path(safe_prefix).name
    target_parent.mkdir(parents=True, exist_ok=True)
    idx = 1
    while True:
        cand = target_parent / f"{stem}_{idx:05d}.mp4"
        if not cand.exists():
            return cand
        idx += 1
