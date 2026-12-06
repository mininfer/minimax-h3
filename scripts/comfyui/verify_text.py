"""Replay stock H3 GGUF conditioning with the original Comfy tokenizer and compare native output."""
import argparse
import importlib
import importlib.machinery
import importlib.util
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy-root", required=True, type=Path)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Run the native adapter and compare with this stock artifact")
    parser.add_argument("--apple-silicon-fp8", action="store_true", help="Enable the installed ComfyUI-AppleSilicon-FP8 plugin on both arms")
    parser.add_argument("--native-library", type=Path, help="Select a local PyO3 build explicitly")
    args = parser.parse_args()
    root = args.comfy_root.resolve()
    repo = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(repo), str(root), str(root / "custom_nodes")]
    import numpy as np
    import torch
    from PIL import Image
    from safetensors.torch import load_file, save_file
    from comfy_extras.nodes_minimax_h3 import _resize

    if args.apple_silicon_fp8:
        importlib.import_module("ComfyUI-AppleSilicon-FP8")
    gguf = importlib.import_module("ComfyUI-GGUF.nodes")
    case = json.loads(args.case.read_text())
    from comfyui import text_adapter as adapter
    routes = []
    if args.reference:
        if args.native_library:
            path = str(args.native_library.resolve())
            loader = importlib.machinery.ExtensionFileLoader("_minimax_h3", path)
            spec = importlib.util.spec_from_loader("_minimax_h3", loader)
            module = importlib.util.module_from_spec(spec)
            loader.exec_module(module)
            adapter.backend._NATIVE_MOD = module
        adapter.attach_gguf_loader(gguf.CLIPLoaderGGUF)
        def record(*event):
            routes.append(event)
            print(event, flush=True)
        adapter.record = record

    clip, = gguf.CLIPLoaderGGUF().load_clip(Path(case["text_encoder"]).name, "minimax")
    images = []
    for cond in case["conditions"]:
        crop = {"first_frame": "disabled", "last_frame": "center"}[cond["kind"]]
        with Image.open(repo / cond["path"]) as image:
            pixels = torch.from_numpy(np.array(image.convert("RGB"), dtype=np.float32)).unsqueeze(0) / 255
        images.append(_resize(pixels, case["width"], case["height"], crop))
    tokens = clip.tokenize(case["prompt"], images=images)
    with torch.inference_mode():
        ((hidden, metadata),) = clip.encode_from_tokens_scheduled(tokens)
    assert metadata["pooled_output"] is None
    tensors = {"hidden": hidden.cpu().contiguous(), "tags": metadata["minimax_token_tags"].cpu().contiguous()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, args.output)
    if args.reference:
        assert routes == [("text", "native")], routes
        reference = load_file(args.reference)
        assert torch.equal(tensors["tags"], reference["tags"]), "token tags differ"
        actual, expected = tensors["hidden"].double().flatten(), reference["hidden"].double().flatten()
        cosine = torch.nn.functional.cosine_similarity(actual, expected, dim=0).item()
        rel_l2 = (torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected)).item()
        print(json.dumps({"shape": list(hidden.shape), "equal_tags": True, "cosine": cosine, "relative_l2": rel_l2}), flush=True)
        if cosine < 0.98 or rel_l2 > 0.25:
            raise SystemExit("text comparison failed the benchmark default tolerances")


if __name__ == "__main__":
    main()
