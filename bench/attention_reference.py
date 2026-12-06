"""Capture block 0 of the first DiT evaluation and replay its BF16 inputs in ComfyUI FP32."""
import argparse
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

from comfy_worker import run_comfy_worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True,
                        help="AV E2E run containing request.json, text, noise and conditioning")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--comfy", type=Path, default=Path.home() / "ComfyUI")
    args = parser.parse_args()
    src = args.source_run.resolve()
    dst = args.out.resolve()
    dst.mkdir(parents=True, exist_ok=True)
    req = json.loads((src / "request.json").read_text())
    req.update(dtype="f32", stream_weights=True)
    request = dst / "reference-request.json"
    request.write_text(json.dumps(req, indent=2))
    os.environ["PYTORCH_MPS_FAST_MATH"] = "0"
    sys.argv = sys.argv[:1]
    sys.path.insert(0, str(args.comfy.resolve()))
    import torch
    import comfy.sd
    import comfy.quant_ops
    import comfy.ldm.minimax.model as h3
    from safetensors.torch import save_file

    class Captured(Exception):
        pass

    attention = h3.optimized_attention
    forward = h3.DiTBlock.forward

    def capture(q, k, v, heads, *, mask=None, skip_reshape=False, **kwargs):
        if mask is not None or not skip_reshape or q.shape != k.shape or q.shape != v.shape:
            raise ValueError("expected unmasked BHSD self-attention")
        if q.shape[1] != heads or q.shape[3] != 128 or any(x.dtype != torch.float32 for x in (q,k,v)):
            raise ValueError("expected ComfyUI FP32 D128 Q/K/V")
        # Burn receives these exact BF16 values. Comfy widens them before attention.
        inputs = [x.to(torch.bfloat16).float().contiguous() for x in (q, k, v)]
        y = attention(*inputs, heads, mask=None, skip_reshape=True, **kwargs)
        batch, _, seq, dim = q.shape
        y = y.reshape(batch, seq, heads, dim).transpose(1, 2)
        for name, tensor in zip(("q", "k", "v", "fp32"), [*inputs, y]):
            if not torch.isfinite(tensor).all():
                raise ValueError(f"non-finite {name}")
            save_file({"output": tensor.detach().cpu().contiguous()}, str(dst / f"{name}.safetensors"))
        (dst / "shape.json").write_text(json.dumps(list(q.shape)))
        raise Captured

    def first_block(block, *inputs, **kwargs):
        with patch.object(h3, "optimized_attention", capture):
            return forward(block, *inputs, **kwargs)

    worker = argparse.Namespace(comfy=args.comfy, request=request, worker_src=src, worker_out=dst,
                                worker_kind="dit", apple_plugin=None, warmup=0, repeats=1,
                                encode_conditions=False, condition_dir=None)
    with patch.object(h3.DiTBlock, "forward", first_block):
        try:
            run_comfy_worker(worker)
        except Captured:
            return
    raise RuntimeError("no DiT attention observed")


if __name__ == "__main__":
    main()
