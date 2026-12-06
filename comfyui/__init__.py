"""Transparent MiniMax H3 acceleration for ComfyUI on Apple Silicon."""
import logging
import os
import platform
import sys


def _install():
    if os.getenv("MININFER_DISABLE") == "1" or sys.platform != "darwin" or platform.machine() != "arm64":
        return
    import torch

    if not torch.backends.mps.is_available():
        return
    from . import dit_adapter, text_adapter, vae_adapter
    from .backend import load_native

    load_native()
    text_adapter.install()
    vae_adapter.install()
    dit_adapter.install()
    logging.getLogger("mininfer").info("mininfer H3 adapters installed")


def comfy_entrypoint():
    from comfy_api.latest import ComfyExtension

    class MininferExtension(ComfyExtension):
        async def on_load(self):
            _install()

        async def get_node_list(self):
            return []

    return MininferExtension()


# Existing graphs with explicit mininfer nodes can opt into ComfyUI's V1 loader.
if os.getenv("MININFER_LEGACY_NODES") == "1":
    from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

    if "comfy.model_management" in sys.modules:
        _install()
