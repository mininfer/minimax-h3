"""Compare the stock and transparent H3 VAE paths on the same inputs and real weights."""

import argparse
import gc
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import Mock, patch


def check_lifecycle(adapter, loader):
    import folder_paths
    import torch
    from safetensors.torch import save_file

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory, "model.safetensors")
        header = {key: torch.zeros(1) for key in ("pre_block.attn.zero_k_bias", "mean_proj.weight", "latents_std")}
        save_file(header, str(path))
        with patch.object(folder_paths, "get_full_path", return_value=str(path)):
            version = loader.IS_CHANGED(path.name)
            obj, = loader.load_vae(path.name)
            from comfy.model_patcher import PromptModelTracker
            PromptModelTracker().add([obj])
            assert not obj.is_dynamic() and obj._stock is None
            assert obj.audio_sample_rate_output == 32000
            # The host cache invalidates an outer VAE object after a checkpoint is replaced.
            fresh = path.with_name("fresh.safetensors")
            save_file(header, str(fresh))
            fresh.replace(path)
            assert loader.IS_CHANGED(path.name) != version
            try:
                obj.encode(torch.zeros(1, 1600, 2))
            except RuntimeError as error:
                assert "changed during execution" in str(error)
            else:
                raise AssertionError("stale VAE accepted replacement weights")

        stock = Mock()
        proxy = adapter._NativeVAE(path, adapter._file_version(path), "audio", lambda: (stock,))
        value = torch.zeros(1, 32, 2, 3)
        proxy.patcher.test_patch = True
        assert stock.patcher.test_patch is True
        assert proxy.patcher is stock.patcher
        with patch.object(adapter, "load_native", side_effect=AssertionError("ignored Torch model patch")):
            assert proxy.decode(value) is stock.decode.return_value
            stock.decode.assert_called_once_with(value)
            assert proxy.decode_tiled(value, tile_x=3) is stock.decode_tiled.return_value
            stock.decode_tiled.assert_called_once_with(value, tile_x=3)
        fresh_proxy = adapter._NativeVAE(path, adapter._file_version(path), "audio", lambda: (stock,))
        from comfy import model_management as mm
        with patch.object(adapter, "load_native", side_effect=AssertionError("ignored cancellation")):
            mm.interrupt_current_processing()
            try:
                fresh_proxy.decode(value)
            except mm.InterruptProcessingException:
                pass
            else:
                raise AssertionError("a cancelled request reached native inference")
        with patch.object(adapter, "load_native", side_effect=RuntimeError("unsupported weights")), \
                patch.object(adapter, "record") as record:
            assert fresh_proxy.decode(value) is stock.decode.return_value
            record.assert_called_once_with("audio_decode", "fallback",
                                           "native VAE unavailable: unsupported weights")

        # A single native call receives the batch in host order, then restores channels last.
        batch = torch.arange(2 * 32 * 2 * 3, dtype=torch.float32).reshape(2, 32, 2, 3)
        waveform = batch[:, 0]
        def decode_batch(filename, data, shape, progress):
            assert filename == str(path)
            torch.testing.assert_close(adapter.f32_bytes_to_tensor(data, shape), batch)
            progress("audio_decode", 1, 2)
            return adapter.tensor_to_f32_bytes(waveform)
        native = Mock()
        native.decode_audio.side_effect = decode_batch
        batch_proxy = adapter._NativeVAE(path, adapter._file_version(path), "audio", lambda: (stock,))
        with patch.object(adapter, "load_native", return_value=native):
            result = batch_proxy.decode(batch)
        native.decode_audio.assert_called_once()
        torch.testing.assert_close(result.cpu(), waveform.movedim(1, -1).to(result.dtype))


def compare(kind, operation, expected, actual, filename):
    import torch

    if expected.shape != actual.shape:
        raise ValueError(f"{kind}_{operation} output shape {actual.shape}, expected {expected.shape}")
    x = actual.detach().cpu().double().flatten()
    y = expected.detach().cpu().double().flatten()
    rel_l2 = float(torch.linalg.vector_norm(x - y) / torch.linalg.vector_norm(y).clamp_min(1e-20))
    cosine = float(torch.nn.functional.cosine_similarity(x, y, dim=0))
    print(f"{kind}_{operation} {tuple(expected.shape)} cosine={cosine:.8f} rel_l2={rel_l2:.8f}", flush=True)
    max_l2 = 0.01 if kind == "video" else 0.001
    return {
        "checkpoint": filename, "shape": list(expected.shape), "cosine": cosine, "relative_l2": rel_l2,
        "cosine_min": 0.9999, "relative_l2_max": max_l2, "pass": cosine >= 0.9999 and rel_l2 <= max_l2,
    }


def replay_capture(directory, kind, loader, adapter):
    import nodes
    from comfy_extras.nodes_audio import vae_decode_audio
    from safetensors.torch import load_file

    graph = json.loads((directory / "prompt.json").read_text())
    routes = json.loads((directory / "result.json").read_text())["routes"]
    if any(count for key, count in routes.items() if key.endswith(".native")):
        raise ValueError(f"Expected a stock reference workflow, saw native routes: {routes}")
    source, = (node for node in graph.values() if node["class_type"] == "CreateVideo")
    video = kind == "video"
    socket = "images" if video else "audio"
    decoder = graph[source["inputs"][socket][0]]
    if decoder["class_type"] != ("VAEDecode" if video else "VAEDecodeAudio"):
        raise ValueError(f"{socket} did not come directly from a stock VAE decoder")
    vae_node = graph[decoder["inputs"]["vae"][0]]
    if vae_node["class_type"] != "VAELoader":
        raise ValueError("Expected stock VAELoader")
    filename = vae_node["inputs"]["vae_name"]
    samples = {"samples": load_file(directory / f"{kind}_latent.safetensors")["value"]}
    vae, = loader.load_vae(filename)
    with patch.object(adapter, "record") as record:
        if video:
            actual, = nodes.VAEDecode().decode(vae, samples)
        else:
            actual = vae_decode_audio(vae, samples)["waveform"]
        record.assert_called_once_with(kind + "_decode", "native")
    artifact = "frames" if video else "waveform"
    expected = load_file(directory / f"{artifact}.safetensors")["value"]
    return {**compare(kind, "decode", expected, actual, filename), "reference_run": str(directory.resolve())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy-root", type=Path, required=True)
    parser.add_argument("--video-vae", default="minimax_h3_video_vae_fp16.safetensors")
    parser.add_argument("--audio-vae", default="minimax_h3_audio_vae_fp32.safetensors")
    parser.add_argument("--workflow-reference", type=Path, help="Replay exact stock pre-decode captures from verify_workflow")
    parser.add_argument("--output", type=Path, help="Save the measured component metrics as JSON")
    parser.add_argument("--kind", choices=("video", "audio", "both"), default="both")
    parser.add_argument("--reference-precision", choices=("fp32", "stock"), default="fp32")
    parser.add_argument("--lifecycle-only", action="store_true")
    args = parser.parse_args()
    sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(args.comfy_root.resolve())]
    sys.argv[1:] = ["--fp32-vae"] if args.reference_precision == "fp32" else []
    from comfy.options import enable_args_parsing
    enable_args_parsing()
    import nodes
    import torch
    import comfy.model_management as mm

    from comfyui import vae_adapter as adapter
    loader = nodes.VAELoader()
    stock_loader = loader.load_vae
    adapter.install()
    check_lifecycle(adapter, loader)
    if args.lifecycle_only:
        print("VAE cache, patch fallback, tiling fallback and interruption checks passed")
        return
    torch.manual_seed(123)
    metrics = {}
    for kind in ("audio", "video"):
        if args.kind not in ("both", kind):
            continue
        if args.workflow_reference:
            with torch.inference_mode():
                metrics[kind + "_decode"] = replay_capture(args.workflow_reference, kind, loader, adapter)
            continue
        filename = getattr(args, kind + "_vae")
        # Exercise host-side centering and channel trimming at real node boundaries.
        pixels = (torch.rand(1, 3211, 2) * 0.2 - 0.1 if kind == "audio"
                  else torch.rand(1, 66, 68, 4))
        with torch.inference_mode():
            stock, = stock_loader(filename)
            dtype = str(stock.vae_dtype)
            print(f"{kind} reference dtype {dtype}", flush=True)
            z = stock.encode(pixels).cpu()
            target = stock.decode(z).cpu()
            del stock
            mm.unload_all_models()
            gc.collect()
            mm.soft_empty_cache()

            native, = loader.load_vae(filename)
            with patch.object(adapter, "record") as record:
                actual_z = native.encode(pixels).cpu()
                actual = native.decode(z).cpu()
                assert [c.args for c in record.call_args_list] == [
                    (kind + "_encode", "native"), (kind + "_decode", "native")
                ], record.call_args_list
            # A consumer requesting Torch model state must see the stock model and all
            # subsequent computation must use its patcher.
            assert not native.is_dynamic() and native._stock is None
            assert native.patcher.model is native._original().patcher.model
            del native
            mm.unload_all_models()
            gc.collect()
            mm.soft_empty_cache()
            for op, expected, output in (("encode", z, actual_z), ("decode", target, actual)):
                metrics[f"{kind}_{op}"] = {**compare(kind, op, expected, output, filename), "reference_dtype": dtype}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(metrics, indent=2) + "\n")
    if not all(entry["pass"] for entry in metrics.values()):
        raise RuntimeError("VAE component exceeded its numerical tolerance")


if __name__ == "__main__":
    main()
