"""Run the AV DiT inside ComfyUI's own sampling loop."""
from contextvars import ContextVar
from functools import wraps
import json
from pathlib import Path
import logging
import sys
from threading import RLock

import torch

from .backend import call_native, f32_bytes_to_tensor, load_native, tensor_to_f32_bytes
from .routing import record

_session = ContextVar("mininfer_comfy_dit", default=None)
_loading = ContextVar("mininfer_comfy_dit_loading", default=False)
_DTYPES = {torch.bfloat16: "bf16", torch.float32: "f32", torch.float16: "f16"}


def _checkpoint_identity(path):
    try:
        st = Path(path).stat()
    except OSError:
        return None
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _release_runner(state):
    runner_was_loaded = state.pop("runner", None) is not None
    if state.pop("started", False) or runner_was_loaded:
        try:
            call_native(load_native().cleanup_memory)
        except RuntimeError as error:
            logging.getLogger("mininfer").warning("DiT cleanup failed: %s", error)


class _FallbackBlock(torch.nn.Module):
    """Keep original block weights on disk-backed CPU storage during native sampling."""

    def __init__(self, block):
        super().__init__()
        # Exclude the CPU module from ModelPatcher.load()'s recursive MPS transfer.
        object.__setattr__(self, "block", block)

    def forward(self, x, *args, **kwargs):
        block = self.block
        weights = {
            name: value.to(x.device)
            for named in (block.named_parameters(), block.named_buffers())
            for name, value in named
        }
        return torch.func.functional_call(block, weights, (x, *args), kwargs)


def _conditions(payload):
    conditions = []
    for frame in payload.get("keyframes") or ():
        i = frame["resolved_frame_index"]
        if i == 0:
            conditions.append({"kind": "first_frame"})
        elif i == payload.get("frame_count", 0) - 1:
            conditions.append({"kind": "last_frame"})
        else:
            return None
    for ref in payload.get("refs") or ():
        kind = ref["kind"]
        if kind == "image":
            conditions.append({"kind": kind, "height": ref["latent_h"], "width": ref["latent_w"]})
        elif kind == "audio":
            if ref["ref_audio_t"]:
                conditions.append({"kind": kind, "frames": ref["ref_audio_t"]})
        elif kind in {"video", "video_audio"}:
            conditions.append({"kind": "video", "frames": ref["latent_t"], "height": ref["latent_h"],
                               "width": ref["latent_w"], "audio_frames": ref["ref_audio_t"]})
        else:
            return None
    return conditions


def _forward(executor, x, timestep, context, transformer_options, minimax_payload=None, **kwargs):
    from comfy.ldm.common_dit import pad_to_patch_size
    from comfy.ldm.minimax.model import time_shift_sigma

    state = _session.get()
    model = executor.class_obj
    payload = minimax_payload or {}
    reason = None
    conditions = _conditions(payload)
    if state is None or state["model"] is not model:
        reason = "ordinary ComfyUI model execution"
    elif state.get("disabled"):
        reason = state["disabled"]
    elif (executor.idx + 1 != len(executor.wrappers) or transformer_options.get("patches_replace")
          or transformer_options.get("patches") or transformer_options.get("optimized_attention_override")
          or kwargs.get("control") is not None):
        reason = "active model patch or nested diffusion wrapper"
    elif (len(x) != 2 or x[0].ndim != 5 or x[1].ndim != 4 or x[0].shape[:2] != (1, 24)
          or x[1].shape[:3] != (1, 32, 2) or context.ndim != 3 or context.shape[0] != 1
          or context.shape[-1] != model.hidden_size or context.dtype not in _DTYPES):
        reason = "unsupported H3 AV tensor signature"
    elif (conditions is None or float(payload.get("visual_cond_noise_aug", 0.999)) != 0.999
          or float(payload.get("audio_cond_noise_aug", 1.0)) != 1.0):
        reason = "nonstandard reference conditioning"
    if reason:
        record("dit", "fallback", reason)
        return executor(x, timestep, context, transformer_options, minimax_payload=minimax_payload, **kwargs)

    v, a = x
    padded = pad_to_patch_size(v, model.patch_size)
    sv = (timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6)
    sa = time_shift_sigma(sv, float(transformer_options.get("minimax_h3_sigma_shift_video", model.sigma_shift_video)),
                          float(transformer_options.get("minimax_h3_sigma_shift_audio", model.sigma_shift_audio)))
    tags = payload.get("text_token_tags")
    visual = model._cond_video_rows(payload, v.device)
    audio = model._cond_audio_rows(payload, a.device)
    fallback = None
    try:
        if state["runner"] is None:
            identity = state["identity"]
            if identity != _checkpoint_identity(state["path"]):
                raise RuntimeError("cached H3 checkpoint changed before native load")
            state["started"] = True
            state["runner"] = call_native(load_native().ComfyDit, state["path"], _DTYPES[context.dtype])
            if identity != _checkpoint_identity(state["path"]):
                raise RuntimeError("cached H3 checkpoint changed during native load")
        velocity_v, velocity_a = call_native(state["runner"].forward,
            tensor_to_f32_bytes(padded), tensor_to_f32_bytes(a), tensor_to_f32_bytes(context[0]),
            (float(sv), float(sa)), json.dumps(conditions), tags.flatten().tolist() if tags is not None else None,
            tensor_to_f32_bytes(visual) if visual is not None else None,
            tensor_to_f32_bytes(audio) if audio is not None else None,
        )
    except RuntimeError as error:
        fallback = f"native DiT unavailable: {error}"
    if fallback is not None:
        # Leave the exception handler before retrying to drop the failed call's frames.
        _release_runner(state)
        state["disabled"] = fallback
        record("dit", "fallback", fallback)
        return executor(x, timestep, context, transformer_options, minimax_payload=minimax_payload, **kwargs)
    out_v = f32_bytes_to_tensor(velocity_v, padded.shape).to(v)
    out_a = f32_bytes_to_tensor(velocity_a, a.shape).to(a)
    record("dit", "native")
    return [out_v[:, :, :v.shape[2], :v.shape[3], :v.shape[4]], out_a]


def _install_mapped_model_factory():
    """Keep the stock architecture available to patched workflows with mmap-backed parameters."""
    from comfy import supported_models

    original = supported_models.MiniMaxH3.get_model

    @wraps(original)
    def get_model(config, state_dict, prefix="", device=None):
        if (not _loading.get() or config.quant_config is not None or config.custom_operations is not None
                or prefix or "blocks.0.attn.qkv_proj.weight" not in state_dict):
            return original(config, state_dict, prefix, device=device)
        model = original(config, state_dict, prefix, device=torch.device("meta"))
        schema = model.diffusion_model.state_dict()
        if not all(k in state_dict and state_dict[k].shape == v.shape and state_dict[k].dtype in _DTYPES
                   for k, v in schema.items()):
            return original(config, state_dict, prefix, device=device)
        model.device = torch.device("cpu")
        model._mininfer_mapped_dit = True

        def assign_weights(sd, unet_prefix="", assign=False):
            del model.load_model_weights
            for key, target in schema.items():
                # e.g. AdaLN parameters are often stored in fp16 but used in fp32.
                name = unet_prefix + key
                sd[name] = sd[name].to(dtype=target.dtype)
            return model.load_model_weights(sd, unet_prefix, assign=True)

        model.load_model_weights = assign_weights
        return model

    supported_models.MiniMaxH3.get_model = get_model


def _wrap_sampling(path, identity):
    from comfy import model_management

    # Clones share the same torch model and object-patch backup dictionary.
    lock = RLock()

    def sample(executor, *args, **kwargs):
        with lock:
            return run(executor, *args, **kwargs)

    def run(executor, *args, **kwargs):
        guider = executor.class_obj
        original = guider.model_patcher
        options = guider.model_options.get("transformer_options", {})
        if identity != _checkpoint_identity(path):
            token = _session.set({"model": original.model.diffusion_model, "disabled": "cached H3 checkpoint changed"})
            try:
                return executor(*args, **kwargs)
            finally:
                _session.reset(token)
        if (model_management.in_training or original.patches or original.weight_wrapper_patches
                or original.hook_patches or original.injections or original.additional_models
                or set(original.object_patches) - {"model_sampling"}
                or options.get("patches") or options.get("patches_replace") or options.get("optimized_attention_override")
                or any(c.get("hooks") or c.get("control") for group in guider.conds.values() for c in group)):
            return executor(*args, **kwargs)
        model_management.unload_model_and_clones(original, unload_additional_models=False)
        model = original.model.diffusion_model
        blocks = model.blocks
        reduced = original.clone()
        reduced.add_object_patch("diffusion_model.blocks", torch.nn.ModuleList(_FallbackBlock(b) for b in blocks))
        # The clone keeps the full model-size estimate while Comfy loads only the shell.
        guider.model_patcher = reduced
        state = {"runner": None, "path": str(path), "model": model, "identity": identity}
        token = _session.set(state)
        try:
            return executor(*args, **kwargs)
        finally:
            _session.reset(token)
            guider.model_patcher = original
            unwinding = sys.exc_info()[0] is not None
            try:
                model_management.unload_model_and_clones(reduced, unload_additional_models=False)
            except Exception:
                if not unwinding:
                    raise
                logging.getLogger("mininfer").exception("DiT offload failed while unwinding sampling")
            finally:
                _release_runner(state)
    return sample


def install():
    from comfy import model_base, sd
    from comfy.patcher_extension import WrappersMP

    original = sd.load_diffusion_model
    if getattr(original, "_mininfer_dit", False):
        return

    _install_mapped_model_factory()

    @wraps(original)
    def load(unet_path, *args, **kwargs):
        from comfy import model_management

        path = Path(unet_path)
        options = kwargs.get("model_options", args[0] if args else {}) or {}
        eligible = (path.suffix.lower() == ".safetensors" and not options.get("custom_operations")
                    and options.get("load_device", model_management.get_torch_device()).type == "mps"
                    and options.get("offload_device", model_management.unet_offload_device()).type == "cpu")
        identity = _checkpoint_identity(path) if eligible else None
        token = _loading.set(eligible)
        try:
            patcher = original(unet_path, *args, **kwargs)
        finally:
            _loading.reset(token)
        if not isinstance(patcher.model, model_base.MiniMaxH3):
            return patcher
        if not getattr(patcher.model, "_mininfer_mapped_dit", False) or identity != _checkpoint_identity(path):
            record("dit", "fallback", "checkpoint format, weights or device")
            return patcher
        patcher.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, "mininfer", _wrap_sampling(path, identity))
        patcher.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "mininfer", _forward)
        return patcher

    load._mininfer_dit = True
    sd.load_diffusion_model = load
