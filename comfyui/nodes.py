"""ComfyUI custom node definitions for mininfer MiniMax H3 (`FL2VA`, `Ref2VA`, `HyperFlow`, `H3-Image`).

Provides both:
1. **Turnkey All-in-One Nodes** (`MininferH3GenerateAV`, `MininferH3GenerateImage`) for 1-node workflows.
2. **Modular Stage Nodes** (`Condition -> DiT Sampler -> Video/Audio/Image VAE Encode/Decode`) for
   custom latent pipelines, cached prompt sweeps, and multi-stage inspection.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .backend import (
    StagedMediaContext,
    audio_3d_to_comfy_audio,
    call_native,
    comfy_audio_to_32k_stereo,
    comfy_image_to_pixels_5d,
    f32_bytes_to_tensor,
    list_dit_models,
    list_text_encoders,
    list_tokenizers,
    list_vaes,
    load_native,
    make_comfy_callback,
    make_e2e_comfy_callback,
    next_comfy_mp4_path,
    pixels_5d_to_comfy_image,
    release_torch_mps,
    resolve_model_selection,
    tensor_to_f32_bytes,
)

CAT_MAIN = "mininfer/H3"
CAT_LOADERS = "mininfer/H3/Loaders"
CAT_STAGES = "mininfer/H3/Stages"


def _round_mod32(v: int) -> int:
    return max(32, ((int(v) + 16) // 32) * 32)


def _build_av_conditions(
    ctx: StagedMediaContext,
    family: str,
    first_frame: Any = None,
    last_frame: Any = None,
    refs: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    conds: list[dict[str, Any]] = []
    if family == "fl2va":
        if first_frame is not None:
            p, _, _ = ctx.stage_image(first_frame)
            conds.append({"kind": "first_frame", "path": p})
        if last_frame is not None:
            p, _, _ = ctx.stage_image(last_frame)
            conds.append({"kind": "last_frame", "path": p})
        return conds

    if refs:
        if len(refs) > 12:
            raise ValueError(f"Ref2VA supports at most 12 reference items, got {len(refs)}")
        for item in refs:
            kind = item["kind"]
            if kind == "image":
                p, orig_w, orig_h = ctx.stage_image(item["image"])
                w = _round_mod32(item["width"]) if item.get("width", 0) > 0 else _round_mod32(orig_w)
                h = _round_mod32(item["height"]) if item.get("height", 0) > 0 else _round_mod32(orig_h)
                conds.append({"kind": "image", "path": p, "width": w, "height": h})
            elif kind == "audio":
                p = ctx.stage_audio(item["audio"])
                conds.append({"kind": "audio", "path": p})
            elif kind == "video":
                vpath = str(Path(item["video_path"]).expanduser().resolve())
                if not Path(vpath).is_file():
                    raise FileNotFoundError(f"Reference video not found: {vpath}")
                w = _round_mod32(item.get("width", 512) or 512)
                h = _round_mod32(item.get("height", 288) or 288)
                entry: dict[str, Any] = {"kind": "video", "path": vpath, "width": w, "height": h}
                if item.get("audio") is not None:
                    entry["soundtrack"] = ctx.stage_audio(item["audio"])
                elif item.get("use_soundtrack", True):
                    entry["soundtrack"] = vpath
                conds.append(entry)
    return conds


def _build_image_conditions(
    ctx: StagedMediaContext,
    ref_image: Any = None,
    refs: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    conds: list[dict[str, Any]] = []
    if ref_image is not None:
        # Support a batch `[B, H, W, 3]` of reference images from LoadImage / ImageBatch
        batch = ref_image.shape[0] if getattr(ref_image, "ndim", 0) == 4 else 1
        for i in range(batch):
            frame = ref_image[i] if getattr(ref_image, "ndim", 0) == 4 else ref_image
            p, _, _ = ctx.stage_image(frame)
            conds.append({"kind": "image", "path": p, "width": 0, "height": 0})
    if refs:
        for item in refs:
            if item["kind"] != "image":
                raise ValueError(f"H3-Image only accepts image references, got '{item['kind']}'")
            p, _, _ = ctx.stage_image(item["image"])
            w = _round_mod32(item["width"]) if item.get("width", 0) > 0 else 0
            h = _round_mod32(item["height"]) if item.get("height", 0) > 0 else 0
            conds.append({"kind": "image", "path": p, "width": w, "height": h})
    if len(conds) > 16:
        raise ValueError(f"H3-Image accepts at most 16 reference images, got {len(conds)}")
    return conds


# ==============================================================================
# 1. Loaders & Reference Builders
# ==============================================================================


class MininferH3ModelLoader:
    """Resolves MiniMax H3 / HyperFlow / H3-Image model checkpoints from ComfyUI model folders."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "dit_model": (list_dit_models(),),
                "text_encoder": (list_text_encoders(),),
                "tokenizer": (list_tokenizers(),),
                "video_vae": (list_vaes(),),
                "image_vae": (list_vaes(),),
                "audio_vae": (list_vaes(),),
            },
            "optional": {
                "custom_dit_path": ("STRING", {"default": "", "multiline": False}),
                "custom_text_encoder_path": ("STRING", {"default": "", "multiline": False}),
                "custom_tokenizer_path": ("STRING", {"default": "", "multiline": False}),
            },
        }

    RETURN_TYPES = ("NEPTUNE_H3_MODELS",)
    RETURN_NAMES = ("models",)
    FUNCTION = "load_bundle"
    CATEGORY = CAT_LOADERS

    def load_bundle(
        self,
        dit_model: str,
        text_encoder: str,
        tokenizer: str,
        video_vae: str,
        image_vae: str,
        audio_vae: str,
        custom_dit_path: str = "",
        custom_text_encoder_path: str = "",
        custom_tokenizer_path: str = "",
    ) -> tuple[dict[str, str]]:
        dit = resolve_model_selection(custom_dit_path.strip() or dit_model, ("diffusion_models", "unet"))
        te = resolve_model_selection(custom_text_encoder_path.strip() or text_encoder, ("text_encoders", "clip"))
        tok = resolve_model_selection(custom_tokenizer_path.strip() or tokenizer, ("text_encoders", "clip"))
        vv = resolve_model_selection(video_vae, ("vae",), allow_empty=True)
        iv = resolve_model_selection(image_vae, ("vae",), allow_empty=True)
        av = resolve_model_selection(audio_vae, ("vae",), allow_empty=True)
        return (
            {
                "dit": dit,
                "text_encoder": te,
                "tokenizer": tok,
                "video_vae": vv,
                "image_vae": iv or vv,
                "audio_vae": av,
            },
        )


class MininferH3ReferenceMedia:
    """Appends an image, stereo audio clip, or reference video clip onto a `NEPTUNE_H3_REFS` list."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "kind": (["image", "audio", "video"], {"default": "image"}),
                "ref_width": ("INT", {"default": 0, "min": 0, "max": 2048, "step": 32}),
                "ref_height": ("INT", {"default": 0, "min": 0, "max": 2048, "step": 32}),
                "use_soundtrack": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "prev_refs": ("NEPTUNE_H3_REFS",),
                "image": ("IMAGE",),
                "audio": ("AUDIO",),
                "video_path": ("STRING", {"default": "", "multiline": False}),
            },
        }

    RETURN_TYPES = ("NEPTUNE_H3_REFS",)
    RETURN_NAMES = ("refs",)
    FUNCTION = "add_ref"
    CATEGORY = CAT_LOADERS

    def add_ref(
        self,
        kind: str,
        ref_width: int,
        ref_height: int,
        use_soundtrack: bool,
        prev_refs: list[dict[str, Any]] | None = None,
        image: Any = None,
        audio: dict[str, Any] | None = None,
        video_path: str = "",
    ) -> tuple[list[dict[str, Any]]]:
        out = list(prev_refs) if prev_refs else []
        if kind == "image":
            if image is None:
                raise ValueError("MininferH3ReferenceMedia: connect an IMAGE input when kind='image'")
            out.append({"kind": "image", "image": image, "width": ref_width, "height": ref_height})
        elif kind == "audio":
            if audio is None:
                raise ValueError("MininferH3ReferenceMedia: connect an AUDIO input when kind='audio'")
            out.append({"kind": "audio", "audio": audio})
        elif kind == "video":
            if not video_path.strip():
                raise ValueError("MininferH3ReferenceMedia: provide video_path when kind='video'")
            out.append(
                {
                    "kind": "video",
                    "video_path": video_path.strip(),
                    "width": ref_width or 512,
                    "height": ref_height or 288,
                    "use_soundtrack": use_soundtrack,
                    "audio": audio,
                }
            )
        return (out,)


# ==============================================================================
# 2. Turnkey All-in-One Generation Nodes
# ==============================================================================


class MininferH3GenerateAV:
    """End-to-end MiniMax H3 / HyperFlow joint Video + Stereo Audio generator (`fl2va` & `ref2va`)."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "models": ("NEPTUNE_H3_MODELS",),
                "family": (["fl2va", "ref2va"], {"default": "fl2va"}),
                "prompt": (
                    "STRING",
                    {
                        "default": "A small red toy car drives slowly across a sunlit wooden table, soft rolling wheel sounds.",
                        "multiline": True,
                    },
                ),
                "width": ("INT", {"default": 512, "min": 64, "max": 2048, "step": 32}),
                "height": ("INT", {"default": 288, "min": 64, "max": 2048, "step": 32}),
                "frames": ("INT", {"default": 73, "min": 5, "max": 257, "step": 1}),
                "steps": ("INT", {"default": 10, "min": 0, "max": 100, "step": 1}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "dtype": (["bf16", "f32"], {"default": "bf16"}),
                "stream_weights": ("BOOLEAN", {"default": True}),
                "save_mp4": ("BOOLEAN", {"default": False}),
                "filename_prefix": ("STRING", {"default": "mininfer_H3"}),
            },
            "optional": {
                "first_frame": ("IMAGE",),
                "last_frame": ("IMAGE",),
                "refs": ("NEPTUNE_H3_REFS",),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING")
    RETURN_NAMES = ("images", "audio", "mp4_path")
    FUNCTION = "generate"
    CATEGORY = CAT_MAIN

    def generate(
        self,
        models: dict[str, str],
        family: str,
        prompt: str,
        width: int,
        height: int,
        frames: int,
        steps: int,
        seed: int,
        dtype: str,
        stream_weights: bool,
        save_mp4: bool,
        filename_prefix: str,
        first_frame: Any = None,
        last_frame: Any = None,
        refs: list[dict[str, Any]] | None = None,
    ) -> tuple[Any, dict[str, Any], str]:
        native = load_native()
        if not models.get("video_vae") or not models.get("audio_vae"):
            raise ValueError("Video+Audio generation requires both video_vae and audio_vae in MininferH3ModelLoader")

        release_torch_mps()
        expected_evals = max(1, steps - 1) if steps >= 2 else 9
        cb = make_e2e_comfy_callback(expected_evals, has_audio=True)

        with StagedMediaContext() as ctx:
            cond_inputs = _build_av_conditions(ctx, family, first_frame=first_frame, last_frame=last_frame, refs=refs)
            cond = call_native(
                native.encode_conditioning,
                family,
                prompt,
                models["text_encoder"],
                models["tokenizer"],
                width,
                height,
                seed,
                models["video_vae"],
                models["audio_vae"],
                json.dumps(cond_inputs),
                cb,
            )

        latents = call_native(
            native.sample_av,
            models["dit"],
            cond,
            width,
            height,
            frames,
            steps,
            seed,
            dtype,
            stream_weights,
            None,
            None,
            cb,
        )
        del cond

        pix_bytes, pix_shape = call_native(
            native.decode_video,
            models["video_vae"],
            latents["video_bytes"],
            latents["video_shape"],
            cb,
        )
        aud_bytes, aud_shape = call_native(
            native.decode_audio,
            models["audio_vae"],
            latents["audio_bytes"],
            latents["audio_shape"],
            cb,
        )
        del latents

        mp4_path_str = ""
        if save_mp4:
            out_mp4 = next_comfy_mp4_path(filename_prefix)
            mp4_path_str = call_native(native.mux_mp4, str(out_mp4), pix_bytes, pix_shape, aud_bytes, aud_shape)

        images = pixels_5d_to_comfy_image(pix_bytes, pix_shape)
        audio = audio_3d_to_comfy_audio(aud_bytes, aud_shape)
        return (images, audio, mp4_path_str)


class MininferH3GenerateImage:
    """End-to-end MiniMax-H3-Image generator supporting T2I and multi-reference image editing."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "models": ("NEPTUNE_H3_MODELS",),
                "prompt": (
                    "STRING",
                    {
                        "default": "Editorial studio portrait of a ceramic artisan holding a celadon bowl by a sunlit window.",
                        "multiline": True,
                    },
                ),
                "width": ("INT", {"default": 1024, "min": 0, "max": 4096, "step": 32}),
                "height": ("INT", {"default": 1024, "min": 0, "max": 4096, "step": 32}),
                "steps": ("INT", {"default": 7, "min": 0, "max": 50, "step": 1}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "dtype": (["f32", "bf16"], {"default": "f32"}),
                "stream_weights": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "ref_image": ("IMAGE",),
                "refs": ("NEPTUNE_H3_REFS",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "generate"
    CATEGORY = CAT_MAIN

    def generate(
        self,
        models: dict[str, str],
        prompt: str,
        width: int,
        height: int,
        steps: int,
        seed: int,
        dtype: str,
        stream_weights: bool,
        ref_image: Any = None,
        refs: list[dict[str, Any]] | None = None,
    ) -> tuple[Any]:
        native = load_native()
        vae_path = models.get("image_vae") or models.get("video_vae") or ""
        if not vae_path:
            raise ValueError("H3-Image generation requires image_vae (or video_vae) in MininferH3ModelLoader")

        release_torch_mps()
        expected_evals = max(1, steps - 1) if steps >= 2 else 6
        cb = make_e2e_comfy_callback(expected_evals, has_audio=False)

        with StagedMediaContext() as ctx:
            cond_inputs = _build_image_conditions(ctx, ref_image=ref_image, refs=refs)
            cond = call_native(
                native.encode_image_conditioning,
                prompt,
                models["text_encoder"],
                models["tokenizer"],
                vae_path,
                seed,
                json.dumps(cond_inputs),
                cb,
            )

        sampled = call_native(
            native.sample_image,
            models["dit"],
            cond,
            width,
            height,
            steps,
            seed,
            dtype,
            stream_weights,
            None,
            cb,
        )
        del cond

        pix_bytes, pix_shape = call_native(
            native.decode_image,
            vae_path,
            sampled["image_bytes"],
            sampled["image_shape"],
            cb,
        )
        return (pixels_5d_to_comfy_image(pix_bytes, pix_shape),)


# ==============================================================================
# 3. Granular Modular Stage Nodes (Condition / Sampler / VAE / Mux)
# ==============================================================================


class MininferH3ConditionAV:
    """Modular Stage 1 (AV): Runs Qwen3-VL 32B + optional keyframe/reference VAE encoding."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "models": ("NEPTUNE_H3_MODELS",),
                "family": (["fl2va", "ref2va"], {"default": "fl2va"}),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "width": ("INT", {"default": 512, "min": 64, "max": 2048, "step": 32}),
                "height": ("INT", {"default": 288, "min": 64, "max": 2048, "step": 32}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            },
            "optional": {
                "first_frame": ("IMAGE",),
                "last_frame": ("IMAGE",),
                "refs": ("NEPTUNE_H3_REFS",),
            },
        }

    RETURN_TYPES = ("NEPTUNE_H3_COND",)
    RETURN_NAMES = ("cond",)
    FUNCTION = "encode"
    CATEGORY = CAT_STAGES

    def encode(
        self,
        models: dict[str, str],
        family: str,
        prompt: str,
        width: int,
        height: int,
        seed: int,
        first_frame: Any = None,
        last_frame: Any = None,
        refs: list[dict[str, Any]] | None = None,
    ) -> tuple[dict[str, Any]]:
        native = load_native()
        release_torch_mps()
        cb = make_comfy_callback(1)
        with StagedMediaContext() as ctx:
            cond_inputs = _build_av_conditions(ctx, family, first_frame=first_frame, last_frame=last_frame, refs=refs)
            cond = call_native(
                native.encode_conditioning,
                family,
                prompt,
                models["text_encoder"],
                models["tokenizer"],
                width,
                height,
                seed,
                models.get("video_vae", ""),
                models.get("audio_vae", ""),
                json.dumps(cond_inputs),
                cb,
            )
        return (cond,)


class MininferH3ConditionImage:
    """Modular Stage 1 (Image): Runs Qwen3-VL 32B + optional reference ImageVAE encoding."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "models": ("NEPTUNE_H3_MODELS",),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            },
            "optional": {
                "ref_image": ("IMAGE",),
                "refs": ("NEPTUNE_H3_REFS",),
            },
        }

    RETURN_TYPES = ("NEPTUNE_H3_COND",)
    RETURN_NAMES = ("cond",)
    FUNCTION = "encode"
    CATEGORY = CAT_STAGES

    def encode(
        self,
        models: dict[str, str],
        prompt: str,
        seed: int,
        ref_image: Any = None,
        refs: list[dict[str, Any]] | None = None,
    ) -> tuple[dict[str, Any]]:
        native = load_native()
        release_torch_mps()
        vae_path = models.get("image_vae") or models.get("video_vae") or ""
        cb = make_comfy_callback(1)
        with StagedMediaContext() as ctx:
            cond_inputs = _build_image_conditions(ctx, ref_image=ref_image, refs=refs)
            cond = call_native(
                native.encode_image_conditioning,
                prompt,
                models["text_encoder"],
                models["tokenizer"],
                vae_path,
                seed,
                json.dumps(cond_inputs),
                cb,
            )
        return (cond,)


class MininferH3SamplerAV:
    """Modular Stage 2 (AV): Runs `TokenRefiner` + dual-schedule Euler DiT denoising."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "models": ("NEPTUNE_H3_MODELS",),
                "cond": ("NEPTUNE_H3_COND",),
                "width": ("INT", {"default": 512, "min": 64, "max": 2048, "step": 32}),
                "height": ("INT", {"default": 288, "min": 64, "max": 2048, "step": 32}),
                "frames": ("INT", {"default": 73, "min": 5, "max": 257, "step": 1}),
                "steps": ("INT", {"default": 10, "min": 0, "max": 100, "step": 1}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "dtype": (["bf16", "f32"], {"default": "bf16"}),
                "stream_weights": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "video_latent": ("NEPTUNE_H3_VIDEO_LATENT",),
                "audio_latent": ("NEPTUNE_H3_AUDIO_LATENT",),
            },
        }

    RETURN_TYPES = ("NEPTUNE_H3_VIDEO_LATENT", "NEPTUNE_H3_AUDIO_LATENT")
    RETURN_NAMES = ("video_latent", "audio_latent")
    FUNCTION = "sample"
    CATEGORY = CAT_STAGES

    def sample(
        self,
        models: dict[str, str],
        cond: dict[str, Any],
        width: int,
        height: int,
        frames: int,
        steps: int,
        seed: int,
        dtype: str,
        stream_weights: bool,
        video_latent: dict[str, Any] | None = None,
        audio_latent: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        native = load_native()
        release_torch_mps()
        v_in = (video_latent["bytes"], video_latent["shape"]) if video_latent else None
        a_in = (audio_latent["bytes"], audio_latent["shape"]) if audio_latent else None
        cb = make_comfy_callback(max(1, steps - 1) if steps >= 2 else 9)

        res = call_native(
            native.sample_av,
            models["dit"],
            cond,
            width,
            height,
            frames,
            steps,
            seed,
            dtype,
            stream_weights,
            v_in,
            a_in,
            cb,
        )
        v_lat = {
            "bytes": res["video_bytes"],
            "shape": res["video_shape"],
            "frames": res["frames"],
            "width": width,
            "height": height,
        }
        a_lat = {
            "bytes": res["audio_bytes"],
            "shape": res["audio_shape"],
            "frames": res["frames"],
        }
        return (v_lat, a_lat)


class MininferH3SamplerImage:
    """Modular Stage 2 (Image): Runs `TokenRefiner` + PDD multi-head Euler DiT denoising."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "models": ("NEPTUNE_H3_MODELS",),
                "cond": ("NEPTUNE_H3_COND",),
                "width": ("INT", {"default": 1024, "min": 0, "max": 4096, "step": 32}),
                "height": ("INT", {"default": 1024, "min": 0, "max": 4096, "step": 32}),
                "steps": ("INT", {"default": 7, "min": 0, "max": 50, "step": 1}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "dtype": (["f32", "bf16"], {"default": "f32"}),
                "stream_weights": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "image_latent": ("NEPTUNE_H3_IMAGE_LATENT",),
            },
        }

    RETURN_TYPES = ("NEPTUNE_H3_IMAGE_LATENT",)
    RETURN_NAMES = ("image_latent",)
    FUNCTION = "sample"
    CATEGORY = CAT_STAGES

    def sample(
        self,
        models: dict[str, str],
        cond: dict[str, Any],
        width: int,
        height: int,
        steps: int,
        seed: int,
        dtype: str,
        stream_weights: bool,
        image_latent: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any]]:
        native = load_native()
        release_torch_mps()
        i_in = (image_latent["bytes"], image_latent["shape"]) if image_latent else None
        cb = make_comfy_callback(max(1, steps - 1) if steps >= 2 else 6)

        res = call_native(
            native.sample_image,
            models["dit"],
            cond,
            width,
            height,
            steps,
            seed,
            dtype,
            stream_weights,
            i_in,
            cb,
        )
        return (
            {
                "bytes": res["image_bytes"],
                "shape": res["image_shape"],
                "width": res["width"],
                "height": res["height"],
            },
        )


class MininferH3VideoVAEDecode:
    """Modular Stage 3: Decodes `NEPTUNE_H3_VIDEO_LATENT` into ComfyUI `IMAGE` frames `[F, H, W, 3]`."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "models": ("NEPTUNE_H3_MODELS",),
                "video_latent": ("NEPTUNE_H3_VIDEO_LATENT",),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "decode"
    CATEGORY = CAT_STAGES

    def decode(self, models: dict[str, str], video_latent: dict[str, Any]) -> tuple[Any]:
        native = load_native()
        if not models.get("video_vae"):
            raise ValueError("video_vae is not set in MininferH3ModelLoader")
        release_torch_mps()
        cb = make_comfy_callback(1)
        raw, shape = call_native(native.decode_video, models["video_vae"], video_latent["bytes"], video_latent["shape"], cb)
        return (pixels_5d_to_comfy_image(raw, shape),)


class MininferH3VideoVAEEncode:
    """Modular Stage 3: Encodes ComfyUI `IMAGE` frames `[F, H, W, 3]` into `NEPTUNE_H3_VIDEO_LATENT`."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "models": ("NEPTUNE_H3_MODELS",),
                "images": ("IMAGE",),
            }
        }

    RETURN_TYPES = ("NEPTUNE_H3_VIDEO_LATENT",)
    RETURN_NAMES = ("video_latent",)
    FUNCTION = "encode"
    CATEGORY = CAT_STAGES

    def encode(self, models: dict[str, str], images: Any) -> tuple[dict[str, Any]]:
        native = load_native()
        if not models.get("video_vae"):
            raise ValueError("video_vae is not set in MininferH3ModelLoader")
        release_torch_mps()
        pix_bytes, pix_shape = comfy_image_to_pixels_5d(images)
        raw, shape = call_native(native.encode_video, models["video_vae"], pix_bytes, pix_shape)
        return ({"bytes": raw, "shape": shape, "frames": pix_shape[2], "height": pix_shape[3], "width": pix_shape[4]},)


class MininferH3AudioVAEDecode:
    """Modular Stage 3: Decodes `NEPTUNE_H3_AUDIO_LATENT` into a 32 kHz stereo ComfyUI `AUDIO` dict."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "models": ("NEPTUNE_H3_MODELS",),
                "audio_latent": ("NEPTUNE_H3_AUDIO_LATENT",),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "decode"
    CATEGORY = CAT_STAGES

    def decode(self, models: dict[str, str], audio_latent: dict[str, Any]) -> tuple[dict[str, Any]]:
        native = load_native()
        if not models.get("audio_vae"):
            raise ValueError("audio_vae is not set in MininferH3ModelLoader")
        release_torch_mps()
        cb = make_comfy_callback(1)
        raw, shape = call_native(native.decode_audio, models["audio_vae"], audio_latent["bytes"], audio_latent["shape"], cb)
        return (audio_3d_to_comfy_audio(raw, shape),)


class MininferH3AudioVAEEncode:
    """Modular Stage 3: Encodes a ComfyUI `AUDIO` dict into `NEPTUNE_H3_AUDIO_LATENT`."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "models": ("NEPTUNE_H3_MODELS",),
                "audio": ("AUDIO",),
            }
        }

    RETURN_TYPES = ("NEPTUNE_H3_AUDIO_LATENT",)
    RETURN_NAMES = ("audio_latent",)
    FUNCTION = "encode"
    CATEGORY = CAT_STAGES

    def encode(self, models: dict[str, str], audio: dict[str, Any]) -> tuple[dict[str, Any]]:
        native = load_native()
        if not models.get("audio_vae"):
            raise ValueError("audio_vae is not set in MininferH3ModelLoader")
        release_torch_mps()
        stereo = comfy_audio_to_32k_stereo(audio)
        wave_bytes, wave_shape = tensor_to_f32_bytes(stereo)
        raw, shape = call_native(native.encode_audio, models["audio_vae"], wave_bytes, wave_shape)
        return ({"bytes": raw, "shape": shape},)


class MininferH3ImageVAEDecode:
    """Modular Stage 3: Decodes `NEPTUNE_H3_IMAGE_LATENT` into a ComfyUI `IMAGE` `[1, H, W, 3]`."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "models": ("NEPTUNE_H3_MODELS",),
                "image_latent": ("NEPTUNE_H3_IMAGE_LATENT",),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "decode"
    CATEGORY = CAT_STAGES

    def decode(self, models: dict[str, str], image_latent: dict[str, Any]) -> tuple[Any]:
        native = load_native()
        vae_path = models.get("image_vae") or models.get("video_vae") or ""
        if not vae_path:
            raise ValueError("image_vae (or video_vae) is not set in MininferH3ModelLoader")
        release_torch_mps()
        cb = make_comfy_callback(1)
        raw, shape = call_native(native.decode_image, vae_path, image_latent["bytes"], image_latent["shape"], cb)
        return (pixels_5d_to_comfy_image(raw, shape),)


class MininferH3ImageVAEEncode:
    """Modular Stage 3: Encodes a ComfyUI `IMAGE` `[1, H, W, 3]` into `NEPTUNE_H3_IMAGE_LATENT`."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "models": ("NEPTUNE_H3_MODELS",),
                "image": ("IMAGE",),
                "sample_posterior": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("NEPTUNE_H3_IMAGE_LATENT",)
    RETURN_NAMES = ("image_latent",)
    FUNCTION = "encode"
    CATEGORY = CAT_STAGES

    def encode(self, models: dict[str, str], image: Any, sample_posterior: bool) -> tuple[dict[str, Any]]:
        native = load_native()
        vae_path = models.get("image_vae") or models.get("video_vae") or ""
        if not vae_path:
            raise ValueError("image_vae (or video_vae) is not set in MininferH3ModelLoader")
        release_torch_mps()
        first = image[:1] if getattr(image, "ndim", 0) == 4 else image
        pix_bytes, pix_shape = comfy_image_to_pixels_5d(first)
        raw, shape = call_native(native.encode_image, vae_path, pix_bytes, pix_shape, sample_posterior)
        return ({"bytes": raw, "shape": shape, "height": pix_shape[3], "width": pix_shape[4]},)


class MininferH3MuxMP4:
    """Muxes decoded ComfyUI `IMAGE` frames (24 fps) and `AUDIO` into an H.264 + AAC `.mp4` file."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "images": ("IMAGE",),
                "audio": ("AUDIO",),
                "filename_prefix": ("STRING", {"default": "mininfer_H3"}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("mp4_path",)
    OUTPUT_NODE = True
    FUNCTION = "mux"
    CATEGORY = CAT_STAGES

    def mux(self, images: Any, audio: dict[str, Any], filename_prefix: str) -> tuple[str]:
        native = load_native()
        pix_bytes, pix_shape = comfy_image_to_pixels_5d(images)
        stereo = comfy_audio_to_32k_stereo(audio)
        aud_bytes, aud_shape = tensor_to_f32_bytes(stereo)
        out_mp4 = next_comfy_mp4_path(filename_prefix)
        saved = call_native(native.mux_mp4, str(out_mp4), pix_bytes, pix_shape, aud_bytes, aud_shape)
        return (saved,)


NODE_CLASS_MAPPINGS: dict[str, Any] = {
    "MininferH3ModelLoader": MininferH3ModelLoader,
    "MininferH3ReferenceMedia": MininferH3ReferenceMedia,
    "MininferH3GenerateAV": MininferH3GenerateAV,
    "MininferH3GenerateImage": MininferH3GenerateImage,
    "MininferH3ConditionAV": MininferH3ConditionAV,
    "MininferH3ConditionImage": MininferH3ConditionImage,
    "MininferH3SamplerAV": MininferH3SamplerAV,
    "MininferH3SamplerImage": MininferH3SamplerImage,
    "MininferH3VideoVAEDecode": MininferH3VideoVAEDecode,
    "MininferH3VideoVAEEncode": MininferH3VideoVAEEncode,
    "MininferH3AudioVAEDecode": MininferH3AudioVAEDecode,
    "MininferH3AudioVAEEncode": MininferH3AudioVAEEncode,
    "MininferH3ImageVAEDecode": MininferH3ImageVAEDecode,
    "MininferH3ImageVAEEncode": MininferH3ImageVAEEncode,
    "MininferH3MuxMP4": MininferH3MuxMP4,
}

NODE_DISPLAY_NAME_MAPPINGS: dict[str, str] = {
    "MininferH3ModelLoader": "mininfer H3 Model Bundle",
    "MininferH3ReferenceMedia": "mininfer H3 Add Reference",
    "MininferH3GenerateAV": "mininfer H3 Video+Audio Generate",
    "MininferH3GenerateImage": "mininfer H3-Image Generate",
    "MininferH3ConditionAV": "mininfer H3 Condition (FL2VA / Ref2VA)",
    "MininferH3ConditionImage": "mininfer H3-Image Condition",
    "MininferH3SamplerAV": "mininfer H3 DiT Sampler (AV)",
    "MininferH3SamplerImage": "mininfer H3-Image PDD Sampler",
    "MininferH3VideoVAEDecode": "mininfer H3 Video VAE Decode",
    "MininferH3VideoVAEEncode": "mininfer H3 Video VAE Encode",
    "MininferH3AudioVAEDecode": "mininfer H3 Audio VAE Decode",
    "MininferH3AudioVAEEncode": "mininfer H3 Audio VAE Encode",
    "MininferH3ImageVAEDecode": "mininfer H3-Image VAE Decode",
    "MininferH3ImageVAEEncode": "mininfer H3-Image VAE Encode",
    "MininferH3MuxMP4": "mininfer H3 Save MP4 (24fps + AAC)",
}

# Saved workflows use class IDs and socket types. Keep the old IDs out of node search.
for node_id, node_class in list(NODE_CLASS_MAPPINGS.items()):
    legacy_id = node_id.replace("MininferH3", "NeptuneH3", 1)
    NODE_CLASS_MAPPINGS[legacy_id] = type(legacy_id, (node_class,), {"DEPRECATED": True})
    NODE_DISPLAY_NAME_MAPPINGS[legacy_id] = NODE_DISPLAY_NAME_MAPPINGS[node_id]
