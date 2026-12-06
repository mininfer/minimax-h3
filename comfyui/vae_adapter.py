"""Route stock VAELoader checkpoints to the H3 VAE at ComfyUI's public tensor boundary."""

import copy
from functools import lru_cache, wraps
from pathlib import Path
from threading import RLock

from .backend import call_native, f32_bytes_to_tensor, load_native, tensor_to_f32_bytes
from .routing import record


def _file_version(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


@lru_cache(maxsize=64)
def _checkpoint_kind(path, version):
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as tensors:
        keys = set(tensors.keys())
        if {"pre_block.attn.zero_k_bias", "mean_proj.weight", "latents_std"} <= keys:
            kind = "audio"
        elif {"decoder.transformer_blocks.0.scale1", "encoder.down.5.block.0.conv1.weight",
              "post_quant_conv.weight", "latents_std"} <= keys:
            if tensors.get_slice("post_quant_conv.weight").get_shape() != [24, 24, 1, 1, 1]:
                return None
            kind = "video"
        else:
            return None
        if any(tensors.get_slice(key).get_dtype() not in {"F32", "F16", "BF16"} for key in keys):
            return None
        return kind


class _LazyPatcher:
    """Realize a Torch patcher only when a consumer reads or edits its model state."""

    def __init__(self, vae):
        object.__setattr__(self, "_vae", vae)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self._vae._original().patcher, name)

    def __setattr__(self, name, value):
        setattr(self._vae._original().patcher, name, value)


class _NativeVAE:
    """Keep only a path until a consumer explicitly needs Torch weights or model state."""

    def __init__(self, path, version, kind, stock_loader):
        object.__setattr__(self, "_path", path)
        object.__setattr__(self, "_kind", kind)
        object.__setattr__(self, "_version", version)
        object.__setattr__(self, "_load", stock_loader)
        object.__setattr__(self, "_stock", None)
        object.__setattr__(self, "_lock", RLock())

    def _check_version(self):
        if _file_version(self._path) != self._version:
            raise RuntimeError(f"H3 VAE checkpoint changed during execution. Requeue the workflow: {self._path}")

    def _original(self):
        with self._lock:
            if self._stock is None:
                self._check_version()
                object.__setattr__(self, "_stock", self._load()[0])
            return self._stock

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        if self._stock is None:
            if name == "patcher":
                # PromptModelTracker probes this on every graph edge before execution.
                return _LazyPatcher(self)
            if name == "get_models":
                # Plain ComfyUI VAEs have no additional model list.
                raise AttributeError(name)
            if self._kind == "audio" and name in ("audio_sample_rate", "audio_sample_rate_output"):
                return 32000
            # These are used by the host's own vae_encode_crop_pixels implementation.
            if name == "crop_input":
                return True
            if name == "output_channels":
                return 2 if self._kind == "audio" else 3
            if name == "pad_channel_value":
                return "replicate" if self._kind == "audio" else None
        return getattr(self._original(), name)

    def __setattr__(self, name, value):
        if name == "patcher" and isinstance(value, _LazyPatcher):
            value = value._vae._original().patcher
        setattr(self._original(), name, value)

    def __copy__(self):
        # SelectVAEDevice and other patching nodes copy the VAE before editing its patcher.
        return copy.copy(self._original())

    def is_dynamic(self):
        # The RAM cache asks this about every node output, including disk-only VAEs.
        return self._stock is not None and self._stock.is_dynamic()

    def spacial_compression_encode(self):
        if self._stock is not None:
            return self._stock.spacial_compression_encode()
        return 800 if self._kind == "audio" else 16

    def spacial_compression_decode(self):
        if self._stock is not None:
            return self._stock.spacial_compression_decode()
        return 800 if self._kind == "audio" else 16

    def temporal_compression_decode(self):
        if self._stock is not None:
            return self._stock.temporal_compression_decode()
        return None if self._kind == "audio" else 3

    def _fallback(self, method, reason, *args, **kwargs):
        component = self._kind + "_" + method.removesuffix("_tiled")
        record(component, "fallback", reason)
        return getattr(self._original(), method)(*args, **kwargs)

    def encode(self, pixel_samples):
        return self._run("encode", pixel_samples)

    def decode(self, samples_in, vae_options=None):
        if vae_options:
            return self._fallback("decode", "VAE options", samples_in, vae_options=vae_options)
        return self._run("decode", samples_in)

    def encode_tiled(self, pixel_samples, *args, **kwargs):
        # The H3 video VAE owns its tiling and ignores external tile parameters in ComfyUI.
        if self._kind == "video" and self._stock is None:
            return self.encode(pixel_samples)
        return self._fallback("encode_tiled", "stock tiling", pixel_samples, *args, **kwargs)

    def decode_tiled(self, samples, *args, **kwargs):
        if self._kind == "video" and self._stock is None:
            return self.decode(samples)
        return self._fallback("decode_tiled", "stock tiling", samples, *args, **kwargs)

    def _run(self, operation, value):
        from comfy import model_management as mm
        from comfy.sd import VAE

        with self._lock:
            if self._stock is not None:
                return self._fallback(operation, "Torch model requested", value)
            self._check_version()
            mm.throw_exception_if_processing_interrupted()
            encode = operation == "encode"
            video = self._kind == "video"
            if encode:
                tensor = VAE.vae_encode_crop_pixels(self, value).movedim(-1, 1)
                if video and tensor.ndim == 4:
                    tensor = tensor.movedim(1, 0).unsqueeze(0)
            else:
                tensor = value
                if not video and tensor.ndim == 5:
                    tensor = tensor[:, :, 0]
            rank = (5 if video else 3) if encode else (5 if video else 4)
            channels = (3 if video else 2) if encode else (24 if video else 32)
            if (tensor.ndim != rank or tensor.shape[1] != channels or 0 in tensor.shape
                    or (not encode and not video and tensor.shape[2] != 2)):
                return self._fallback(operation, "tensor shape", value)

            # Rust reloads only for this operation. Ask ComfyUI to offload idle models
            # before allocating weights and temporary activations outside its allocator.
            estimate = self._version[2]
            mm.free_memory(estimate + mm.minimum_inference_memory(), mm.vae_device())
            try:
                result = self._execute(operation, tensor)
            except RuntimeError as error:
                reason = f"native VAE unavailable: {error}"
            else:
                self._check_version()
                record(self._kind + "_" + operation, "native")
                return result
            # Drop the native exception and partial outputs before loading Torch weights.
            mm.throw_exception_if_processing_interrupted()
            return self._fallback(operation, reason, value)

    def _execute(self, operation, tensor):
        from comfy import model_management as mm

        fn = getattr(load_native(), operation + "_" + self._kind)

        def check_interrupt(stage, step, total):
            mm.throw_exception_if_processing_interrupted()

        raw, shape = call_native(fn, str(self._path), *tensor_to_f32_bytes(tensor), check_interrupt)
        out = f32_bytes_to_tensor(raw, shape)
        if operation == "decode":
            out = out.movedim(1, -1)
        return out.to(device=mm.intermediate_device(), dtype=mm.intermediate_dtype())


def install():
    import folder_paths
    import nodes
    from comfy import model_management as mm

    original = nodes.VAELoader.load_vae
    if getattr(original, "_mininfer_vae", False):
        return

    # Respect other extensions that replaced this loader to alter the checkpoint.
    if getattr(original, "__wrapped__", None) or original.__module__ != nodes.__name__:
        return

    def descriptor(vae_name):
        if not vae_name.lower().endswith(".safetensors") or mm.vae_device().type != "mps":
            return None
        filename = folder_paths.get_full_path("vae", vae_name)
        if filename:
            path = Path(filename)
            version = _file_version(path)
            kind = _checkpoint_kind(path, version)
            if kind:
                return path, version, kind
        return None

    @wraps(original)
    def load_vae(loader, vae_name):
        info = descriptor(vae_name)
        if info is not None:
            return (_NativeVAE(*info, lambda: original(loader, vae_name)),)
        return original(loader, vae_name)

    previous_fingerprint = getattr(nodes.VAELoader, "IS_CHANGED", None)

    def fingerprint(vae_name):
        previous = previous_fingerprint(vae_name) if previous_fingerprint else False
        info = descriptor(vae_name)
        return (previous, str(info[0]), info[1]) if info is not None else previous

    nodes.VAELoader.IS_CHANGED = staticmethod(fingerprint)
    load_vae._mininfer_vae = True
    nodes.VAELoader.load_vae = load_vae
