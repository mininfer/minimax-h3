"""Use the native Qwen backbone for unpatched MiniMax H3 GGUF clips."""

from functools import wraps
from pathlib import Path
from threading import RLock

import comfy.model_management as mm
import comfy.sd
import torch
from comfy.text_encoders.minimax import MiniMaxH3TEModel, process_video_block, token_tags_from_embeds_info
from comfy.text_encoders.qwen_vl import process_qwen2vl_images, qwen2vl_mrope_position_ids

from . import backend
from .routing import record


# GGUF's staging/prefetch queue is shared by native encodes. Keep the stock
# fallback inside this lock too: it can put the very same CLIP clone back on MPS.
_encode_lock = RLock()


def _version(path):
    stat = Path(path).stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


class _TextClip(comfy.sd.CLIP):
    def clone(self, *args, **kwargs):
        clone = super().clone(*args, **kwargs)
        return _attach(clone, self._mininfer_gguf)

    def encode_from_tokens_scheduled(self, tokens, *args, **kwargs):
        if self.patcher.forced_hooks is not None and self.use_clip_schedule:
            with _encode_lock:
                record("text", "fallback", "scheduled CLIP hooks")
                return super().encode_from_tokens_scheduled(tokens, *args, **kwargs)
        return super().encode_from_tokens_scheduled(tokens, *args, **kwargs)

    def encode_from_tokens(self, tokens, return_pooled=False, return_dict=False):
        with _encode_lock:
            return self._encode(tokens, return_pooled, return_dict)

    def _encode(self, tokens, return_pooled, return_dict):
        if self._mininfer_gguf is None:
            record("text", "fallback", "native H3 text adapter requires GGUF")
            return super().encode_from_tokens(tokens, return_pooled, return_dict)
        entries = self._entries(tokens)
        reason = "unsupported tokens, modified clip, or unsupported device"
        if entries is not None:
            try:
                path, expected = self._mininfer_gguf
                if _version(path) != expected:
                    raise RuntimeError("GGUF file changed since this CLIP was loaded")
                result, tags = self._encode_native(entries, path)
                if _version(path) != expected:
                    del result, tags
                    raise RuntimeError("GGUF file changed during native encoding")
            except (RuntimeError, OSError, AttributeError) as exc:
                reason = str(exc)
            else:
                record("text", "native")
                if return_dict:
                    return self.add_hooks_to_dict({
                        "cond": result, "pooled_output": None,
                        "minimax_token_tags": tags,
                    })
                return (result, None) if return_pooled else result
        mm.throw_exception_if_processing_interrupted()
        record("text", "fallback", reason)
        return super().encode_from_tokens(tokens, return_pooled=return_pooled, return_dict=return_dict)

    def _entries(self, tokens):
        patcher = self.patcher
        if (mm.in_training or mm.get_torch_device().type != "mps" or patcher.load_device.type not in ("mps", "cpu")
                or self.layer_idx is not None
                or patcher.forced_hooks is not None or patcher.patches or patcher.hook_patches
                or patcher.injections or patcher.wrappers or patcher.callbacks
                or patcher.weight_wrapper_patches or patcher.additional_models
                or patcher.object_patches != {"manual_cast_dtype": torch.float32}
                or patcher.model_options != {"transformer_options": {}}):
            return None
        if not isinstance(tokens, dict) or set(tokens) != {"qwen3vl_32b"}:
            return None
        sections = tokens["qwen3vl_32b"]
        if len(sections) != 1 or not sections[0]:
            return None
        entries = []
        for token in sections[0]:
            if not isinstance(token, (list, tuple)) or len(token) not in (2, 3) or token[1] != 1.0:
                return None
            entry = token[0]
            if type(entry) is not int and not (
                    isinstance(entry, dict) and entry.get("type") == "image"
                    and torch.is_tensor(entry.get("data")) and entry["data"].ndim == 4
                    and entry["data"].shape[-1] == 3
                    and (not entry.get("minimax_video_block") or entry["data"].shape[0] == 2)):
                return None
            entries.append(entry)
        return entries

    def _encode_native(self, entries, path):
        native = backend.load_native()
        mm.throw_exception_if_processing_interrupted()
        mm.unload_model_and_clones(self.patcher)
        backend.release_torch_mps()
        ids, images, positions, tags = _presentation(entries)
        embedding = self.cond_stage_model.qwen3vl_32b.transformer.get_input_embeddings()
        rows = _embedding_rows(embedding, ids)
        packed, _ = backend.tensor_to_f32_bytes(rows)
        raw = backend.call_native(native.comfy_encode_text, path, packed, len(ids), images, positions)
        mm.throw_exception_if_processing_interrupted()
        return backend.f32_bytes_to_tensor(raw, (1, len(tags), 5120)).to(mm.intermediate_device()), tags


def _embedding_rows(embedding, ids):
    table = embedding.weight
    if table.device.type != "cpu":
        raise RuntimeError("H3 token embedding table is still on the accelerator")
    # Select physical rows before dequantization so GGUF never expands its whole
    # vocabulary. Calling the original layer's get_weight preserves its rounding.
    data = table.detach().as_subclass(torch.Tensor)
    selected = data.index_select(0, torch.tensor(ids, dtype=torch.long))
    if data.dtype in (torch.float16, torch.bfloat16, torch.float32):
        return selected
    if hasattr(table, "tensor_type") and hasattr(embedding, "get_weight"):
        subset = type(table)(selected, tensor_type=table.tensor_type, tensor_shape=(len(ids), 5120))
        return embedding.get_weight(subset, torch.float32)
    raise RuntimeError("unsupported H3 token embedding storage")


def _presentation(entries):
    ids, images, info = [], [], []
    length = 0
    for entry in entries:
        if type(entry) is int:
            ids.append(entry)
            length += 1
            continue
        pixels = entry["data"]
        if entry.get("minimax_video_block"):
            patches, grid = process_video_block(pixels)
        else:
            patches, grid = process_qwen2vl_images(
                pixels, patch_size=16, image_mean=[0.5] * 3, image_std=[0.5] * 3)
        grid = grid.cpu()
        size = patches.shape[0] // 4
        images.append((len(ids), grid[0].tolist(), backend.tensor_to_f32_bytes(patches)[0]))
        info.append({"type": "image", "index": length, "size": size, "extra": {"grid": grid}})
        length += size
    positions = qwen2vl_mrope_position_ids(info, length, "cpu")
    tags = token_tags_from_embeds_info(length, info)
    return ids, images, positions.T.tolist() if positions is not None else None, tags


def _attach(clip, source):
    if type(clip) is comfy.sd.CLIP and isinstance(clip.cond_stage_model, MiniMaxH3TEModel):
        clip.__class__ = _TextClip
        clip._mininfer_gguf = source
    return clip


def attach_gguf_loader(cls):
    if getattr(cls.load_patcher, "_mininfer_text", False):
        return
    original = cls.load_patcher
    read = cls.load_data

    class CheckpointData(list):
        source = None

    @wraps(read)
    def load_data(self, clip_paths):
        if len(clip_paths) != 1 or Path(clip_paths[0]).suffix.lower() != ".gguf":
            return read(self, clip_paths)
        path = str(clip_paths[0])
        before = _version(path)
        weights = CheckpointData(read(self, clip_paths))
        try:
            if _version(path) == before:
                weights.source = (path, before)
        except FileNotFoundError:
            pass  # Torch still owns the just-loaded checkpoint.
        return weights

    @wraps(original)
    def load_patcher(self, clip_paths, clip_type, clip_data):
        clip = original(self, clip_paths, clip_type, clip_data)
        source = clip_data.source if isinstance(clip_data, CheckpointData) else None
        return _attach(clip, source)

    load_patcher._mininfer_text = True
    cls.load_data = load_data
    cls.load_patcher = load_patcher


def install():
    import nodes

    # The stock CLIPLoader passes SafeTensors to ComfyUI. Keep H3 NVFP4/AWQ
    # with its Comfy quantization implementation and expose the fallback route.
    stock = comfy.sd.load_clip
    if not getattr(stock, "_mininfer_text", False):
        @wraps(stock)
        def load_clip(*args, **kwargs):
            return _attach(stock(*args, **kwargs), None)

        load_clip._mininfer_text = True
        comfy.sd.load_clip = load_clip

    cls = nodes.NODE_CLASS_MAPPINGS.get("CLIPLoaderGGUF")
    if cls is not None:
        attach_gguf_loader(cls)
        return
    original = nodes.load_custom_node
    if getattr(original, "_mininfer_text", False):
        return

    @wraps(original)
    async def load_custom_node(*args, **kwargs):
        success = await original(*args, **kwargs)
        cls = nodes.NODE_CLASS_MAPPINGS.get("CLIPLoaderGGUF")
        if cls is not None:
            attach_gguf_loader(cls)
            if nodes.load_custom_node is load_custom_node:
                nodes.load_custom_node = original
        return success

    load_custom_node._mininfer_text = True
    nodes.load_custom_node = load_custom_node
