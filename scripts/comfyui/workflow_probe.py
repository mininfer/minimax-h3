"""Verification-only observer, loaded from verify_workflow's temporary custom_nodes directory."""
from functools import wraps
import inspect
import json
import resource
import os
from pathlib import Path

import nodes
import torch
from safetensors.torch import save_file


def capture_inputs(node_id, capture):
    cls = nodes.NODE_CLASS_MAPPINGS[node_id]
    method = "execute" if node_id == "CreateVideo" else cls.FUNCTION
    descriptor = inspect.getattr_static(cls, method)
    bound = isinstance(descriptor, classmethod)
    original = descriptor.__func__ if bound else descriptor

    @wraps(original)
    def execute(cls, *args, **kwargs):
        inputs = inspect.signature(original).bind(cls, *args, **kwargs).arguments
        folder = Path(os.environ["MININFER_VERIFY_DIR"])
        if node_id == "CreateVideo":
            (folder / "memory.json").write_text(json.dumps({"server_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))
        for name, tensor in capture(inputs).items():
            value = tensor.detach().float().cpu().contiguous()
            if not torch.isfinite(value).all():
                raise ValueError(f"Non-finite values in {name}")
            save_file({"value": value},
                      str(folder / (name + ".safetensors")))
        return original(cls, *args, **kwargs)
    setattr(cls, method, classmethod(execute) if bound else execute)


def av_samples(inputs):
    streams = inputs["samples"]["samples"]
    if streams.is_nested:
        video, audio = streams.unbind()
        return {"video_latent": video, "audio_latent": audio}
    return {}


capture_inputs("VAEDecode", av_samples)
capture_inputs("CreateVideo", lambda v: {"frames": v["images"], "waveform": v["audio"]["waveform"]})
NODE_CLASS_MAPPINGS = {}


if os.getenv("MININFER_VERIFY_TRACE") == "1":
    from comfy.ldm.minimax.model import MiniMaxH3Model
    import torch
    trace = Path(os.environ["MININFER_VERIFY_DIR"]).parent / "steps"
    trace.mkdir()
    original_forward = MiniMaxH3Model._forward
    original_refine = MiniMaxH3Model.preprocess_text_embeds
    step_index = 0

    @wraps(original_refine)
    def refine(model, text):
        output = original_refine(model, text)
        save_file({"input": text.detach().cpu().contiguous(), "output": output.detach().cpu().contiguous()},
                  str(trace / "text.safetensors"))
        return output

    @wraps(original_forward)
    def forward(model, x, timestep, context, transformer_options, minimax_payload=None, **kwargs):
        global step_index
        payload = minimax_payload or {}
        result = original_forward(model, x, timestep, context, transformer_options,
                                  minimax_payload=minimax_payload, **kwargs)
        tensors = {"video": x[0], "audio": x[1], "timestep": timestep, "context": context,
                   "video_velocity": result[0], "audio_velocity": result[1]}
        if payload.get("text_token_tags") is not None:
            tensors["tags"] = payload["text_token_tags"]
        for name, get in (("visual", model._cond_video_rows), ("audio_condition", model._cond_audio_rows)):
            rows = get(payload, x[0].device)
            if rows is not None:
                tensors[name] = rows
        save_file({k: v.detach().cpu().contiguous() for k, v in tensors.items()}, str(trace / f"{step_index}.safetensors"))
        metadata = {"audio_scale": float(payload.get("audio_scale", 1)),
                    "video_shift": float(transformer_options.get("minimax_h3_sigma_shift_video", model.sigma_shift_video)),
                    "audio_shift": float(transformer_options.get("minimax_h3_sigma_shift_audio", model.sigma_shift_audio)),
                    "weight_dtype": str(next(model.parameters()).dtype),
                    "payload_keys": sorted(payload), "option_keys": sorted(transformer_options)}
        (trace / f"{step_index}.json").write_text(json.dumps(metadata, indent=2))
        step_index += 1
        return result

    MiniMaxH3Model.preprocess_text_embeds = refine
    MiniMaxH3Model._forward = forward
