#!/usr/bin/env python3
"""Compare mininfer DiT velocities with same-input ComfyUI reference steps."""
import argparse
import importlib
import json
from pathlib import Path
import sys


def checkpoint(reference):
    if (reference / "prompt.json").is_file():
        import folder_paths
        graph = json.loads((reference / "prompt.json").read_text())
        names = [n["inputs"]["unet_name"] for n in graph.values() if n["class_type"] == "UNETLoader"]
        if len(names) != 1:
            raise ValueError("expected one UNETLoader in the captured graph")
        return folder_paths.get_full_path_or_raise("diffusion_models", names[0])
    return json.loads((reference / "request.json").read_text())["dit"]


def read_step(reference, i):
    """Read inputs at the inner DIFFUSION_MODEL boundary (after host audio rescaling)."""
    import torch
    from safetensors.torch import load_file

    trace = reference / "steps"
    if (reference / "prompt.json").is_file():
        data = load_file(str(trace / f"{i}.safetensors"))
        meta = json.loads((trace / f"{i}.json").read_text())
        if "visual" in data or "audio_condition" in data:
            raise ValueError("reference replay requires an unconditioned T2VA trace")
        shifts = {"minimax_h3_sigma_shift_video": meta["video_shift"], "minimax_h3_sigma_shift_audio": meta["audio_shift"]}
        return data, shifts

    run = json.loads((reference / "run.json").read_text())
    cond = json.loads((trace / "conditioning.json").read_text())
    if run["precision"]["dit"] != "f32" or cond["conditions"]:
        raise ValueError("expected an unconditioned T2VA FP32 reference trace")
    sv, sa = json.loads((trace / "sigmas.json").read_text())
    if not 0 < i < len(sv) - 1:
        raise ValueError("step needs a previous reference latent and a subsequent sigma")
    timestep = torch.tensor([sv[i] * 1000.0])
    from comfy.ldm.minimax.model import time_shift_sigma
    torch.testing.assert_close(time_shift_sigma(timestep[0] / 1000, 12, 3), torch.tensor(sa[i]), atol=2e-6, rtol=0)
    data = {"timestep": timestep, "tags": torch.tensor(cond["tags"]),
            "context": load_file(str(trace / "refined-text.safetensors"))["output"].unsqueeze(0).bfloat16()}
    for m in ("video", "audio"):
        data[m] = load_file(str(trace / f"{i-1}-{m}.safetensors"))["output"].bfloat16()
        data[f"{m}_velocity"] = load_file(str(trace / f"{i}-{m}-velocity.safetensors"))["output"]
    return data, {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path, nargs="+", help="MININFER_VERIFY_TRACE=1 baseline or FP32 bench trace directories")
    parser.add_argument("--plugin-dir", type=Path, default=Path(__file__).resolve().parents[2] / "comfyui")
    parser.add_argument("--comfy", type=Path, default=Path("~/ComfyUI").expanduser())
    parser.add_argument("--steps", nargs="+", type=int, default=[1, 5], help="Zero-based denoiser calls")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.comfy.resolve()))
    plugin = args.plugin_dir.resolve()
    sys.path.insert(0, str(plugin.parent))
    import torch
    from comfy import sd
    from comfy.patcher_extension import WrappersMP

    adapter = importlib.import_module(plugin.name + ".dit_adapter")
    adapter.install()
    paths = {Path(checkpoint(r)).expanduser().resolve() for r in args.references}
    if len(paths) != 1:
        raise ValueError("all traces must use the same DiT checkpoint")
    path = paths.pop()
    patcher = sd.load_diffusion_model(str(path))
    model = patcher.model.diffusion_model

    def forbid_stock(*args, **kwargs):
        raise RuntimeError("the captured DiT call fell back to stock ComfyUI")
    model._forward = forbid_stock
    state = {"model": model, "runner": None, "path": str(path), "identity": adapter._checkpoint_identity(path)}
    if not patcher.wrappers.get(WrappersMP.DIFFUSION_MODEL):
        raise RuntimeError("host loader did not attach the mininfer diffusion-model wrapper")
    token = adapter._session.set(state)
    results = []
    try:
        with torch.inference_mode():
            for reference in args.references:
                for i in args.steps:
                    data, shifts = read_step(reference, i)
                    x = [data[m].to("mps") for m in ("video", "audio")]
                    # All saved velocities are measured inside _forward, before Comfy rescales audio again.
                    payload = {"text_token_tags": data.get("tags"), "audio_scale": 1.0}
                    out = model.forward(x, data["timestep"].to("mps"), data["context"].to("mps"),
                                        transformer_options={"wrappers": patcher.wrappers, **shifts}, minimax_payload=payload)
                    if state["runner"] is None:
                        raise RuntimeError("diffusion model fell back to Torch")
                    for m, velocity in zip(("video", "audio"), out):
                        expected = data[f"{m}_velocity"].flatten().double()
                        actual = velocity.cpu().flatten().double()
                        rel_l2 = ((actual - expected).norm() / expected.norm()).item()
                        cosine = torch.nn.functional.cosine_similarity(actual, expected, dim=0).item()
                        results.append({"reference": str(reference.resolve()), "step": i, "modality": m,
                                        "rel_l2": rel_l2, "cosine": cosine, "pass": rel_l2 <= 0.05 and cosine >= 0.999})
    finally:
        adapter._session.reset(token)
        adapter._release_runner(state)
    report = json.dumps(results, indent=2)
    print(report)
    if args.out:
        args.out.write_text(report + "\n")
    return 0 if all(v["pass"] for v in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
