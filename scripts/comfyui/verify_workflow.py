"""Run a stock API workflow on an isolated ComfyUI server and verify its native routes."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def request(base, path, data=None):
    body = json.dumps(data).encode() if data is not None else None
    req = Request(base + path, data=body, headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=15) as response:
            return json.load(response)
    except HTTPError as error:
        raise RuntimeError(error.read().decode()) from error


def compare_outputs(actual, reference):
    import numpy as np
    from safetensors.numpy import load_file

    if json.loads((reference / "prompt.json").read_text()) != json.loads((actual / "prompt.json").read_text()):
        raise ValueError("Reference prompt differs from the executed workflow")
    result = {}
    for name in ("frames", "waveform", "video_latent", "audio_latent"):
        path = name + ".safetensors"
        a = load_file(actual / path)["value"]
        b = load_file(reference / path)["value"]
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"Shape or finite-value mismatch for {name}")
        a, b = a.flatten(), b.flatten()
        denom = np.linalg.norm(b)
        rel = float(np.linalg.norm(a - b) / max(denom, 1e-20))
        cosine = float(np.dot(a, b) / max(np.linalg.norm(a) * denom, 1e-20))
        result[name] = {"cosine": cosine, "relative_l2": rel, "pass": cosine >= 0.98 and rel <= 0.25}
    return result


def change_seed(graph):
    seed_inputs = [
        (key, field) for key, node in graph.items()
        for field in ("noise_seed", "seed") if type(node["inputs"].get(field)) is int
    ]
    if len(seed_inputs) != 1:
        raise ValueError("Cache lifecycle needs exactly one literal noise seed in the workflow")
    seed_node, field = seed_inputs[0]
    changed = copy.deepcopy(graph)
    changed[seed_node]["inputs"][field] = (changed[seed_node]["inputs"][field] + 1) % (2 ** 64)
    affected = {seed_node}
    while True:
        downstream = {
            key for key, node in graph.items()
            if any(isinstance(value, list) and len(value) == 2 and isinstance(value[0], str)
                   and value[0] in affected for value in node["inputs"].values())
        }
        if downstream <= affected:
            return changed, affected
        affected.update(downstream)


def process_rss(pid):
    # macOS ps reports resident pages in KiB, including ComfyUI and its in-process extension.
    return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)]).strip()) * 1024


def output_videos(history, media):
    paths = []
    for node in history["outputs"].values():
        for items in node.values():
            if not isinstance(items, list):
                continue
            for item in items:
                if isinstance(item, dict) and item.get("type") == "output" and item.get("filename", "").endswith(".mp4"):
                    paths.append(media / item.get("subfolder", "") / item["filename"])
    if not paths or not all(path.is_file() and path.stat().st_size for path in paths):
        raise RuntimeError("No readable output MP4 in ComfyUI history")
    return sorted(paths)


def check_cache(phase, graph, affected, cached, routes, videos, new_videos, previous_videos):
    if phase == "first":
        if cached:
            raise RuntimeError(f"Fresh server unexpectedly reused nodes: {sorted(cached)}")
        return
    if phase == "identical":
        output_ids = {key for key, node in graph.items() if node["class_type"] == "SaveVideo"}
        if not output_ids or not output_ids <= cached or routes or new_videos or videos != previous_videos:
            raise RuntimeError(f"Identical prompt failed to reuse its saved video: cached={cached}, routes={routes}")
        return
    reused = set(graph) - affected
    # A memory-pressure cache may evict an unused leaf, but the loaded models
    # and upstream H3 conditioning must survive to demonstrate the intended reuse.
    required = {key for key in reused if graph[key]["class_type"].endswith("Loader")
                or "LoaderGGUF" in graph[key]["class_type"] or graph[key]["class_type"].startswith("MiniMaxH3")}
    if not required <= cached or affected & cached:
        raise RuntimeError(f"Seed invalidation mismatch: missing upstream={required-cached}, cached downstream={affected&cached}")
    if any(key.split(".")[0] in {"text", "audio_encode", "video_encode"} for key in routes):
        raise RuntimeError(f"Seed change re-encoded cached conditions: {routes}")
    if not new_videos or videos == previous_videos:
        raise RuntimeError("Seed change did not generate a new video")


def run_prompt(base, proc, graph, out, log, captures, media, args, *, phase=None, affected=None,
               previous_videos=None):
    log_position = log.stat().st_size
    existing = set(media.rglob("*.mp4"))
    (out / "prompt.json").write_text(json.dumps(graph, indent=2))
    rss_before = process_rss(proc.pid) if phase else None
    rss_peak = rss_before
    start = time.monotonic()
    job = request(base, "/prompt", {"prompt": graph})["prompt_id"]
    while proc.poll() is None and time.monotonic() - start < 3600:
        if shutil.disk_usage(out).free < 2 * 1024**3:
            raise RuntimeError("Less than 2 GiB of disk left for swap; stopped this verification server")
        if phase:
            rss_peak = max(rss_peak, process_rss(proc.pid))
        history = request(base, "/history/" + job)
        if job in history:
            break
        time.sleep(1)
    else:
        raise RuntimeError(f"Server exited or timed out. See {log}")
    elapsed = time.monotonic() - start
    result = history[job]
    (out / "history.json").write_text(json.dumps(result, indent=2))
    if result["status"]["status_str"] != "success":
        raise RuntimeError(f"Workflow failed. See {out / 'history.json'}")
    routes = {}
    with log.open() as log_file:
        log_file.seek(log_position)
        lines = log_file.readlines()
    for line in lines:
        if "mininfer.route " in line:
            component, route, *_ = line.split("mininfer.route ", 1)[1].split()
            key = f"{component}.{route}"
            routes[key] = routes.get(key, 0) + 1
    new_videos = sorted(path for path in media.rglob("*.mp4") if path not in existing)
    videos = output_videos(result, media)
    cached = {key for event, data in result["status"]["messages"] if event == "execution_cached"
              for key in data["nodes"]}
    summary = {"seconds": elapsed, "routes": routes, "videos": [str(v) for v in videos]}
    if phase:
        rss_after = process_rss(proc.pid)
        summary["cache_phase"] = phase
        summary["cached_nodes"] = sorted(cached)
        summary["memory"] = {"rss_before_bytes": rss_before, "rss_after_bytes": rss_after,
                             "sampled_peak_rss_bytes": max(rss_after, rss_peak),
                             "rss_delta_bytes": rss_after - rss_before}
    if phase != "identical":
        if not new_videos:
            raise RuntimeError("Workflow did not produce a new MP4")
        for artifact in ("frames", "waveform", "video_latent", "audio_latent"):
            path = captures / (artifact + ".safetensors")
            if not path.is_file():
                raise RuntimeError(f"Missing pre-encode capture: {artifact}")
            path.rename(out / path.name)
        (captures / "memory.json").rename(out / "memory.json")
    elif any(captures.iterdir()):
        raise RuntimeError("The identical prompt reran a decode or CreateVideo capture")
    if args.reference and phase in (None, "first"):
        summary["parity"] = compare_outputs(out, args.reference)
    (out / "result.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)
    if phase:
        check_cache(phase, graph, affected, cached, routes, videos, new_videos, previous_videos)
    if "parity" in summary and not all(item["pass"] for item in summary["parity"].values()):
        raise RuntimeError(f"Workflow exceeded numerical tolerances. See {out / 'result.json'}")
    if not args.baseline and phase != "identical":
        expected = set(args.expect)
        if phase == "new-seed":
            expected -= {"text", "audio_encode", "video_encode"}
        for name in expected:
            if not routes.get(f"{name}.native") or routes.get(f"{name}.fallback"):
                raise RuntimeError(f"Incomplete native coverage for {name}: {routes}")
    return videos


def verify_cache_lifecycle(base, proc, graph, out, log, captures, args):
    changed, affected = change_seed(graph)
    videos = None
    for phase, prompt in (("first", graph), ("identical", graph), ("new-seed", changed)):
        run_dir = out if phase == "first" else out / phase
        run_dir.mkdir(exist_ok=True)
        videos = run_prompt(base, proc, prompt, run_dir, log, captures, out, args, phase=phase,
                            affected=affected, previous_videos=videos)
    for stem in ("video_latent", "audio_latent"):
        name = stem + ".safetensors"
        with (out / name).open("rb") as first, (out / "new-seed" / name).open("rb") as changed:
            if hashlib.file_digest(first, "sha256").digest() == hashlib.file_digest(changed, "sha256").digest():
                raise RuntimeError(f"The changed seed produced identical {stem}")


def main():
    plugin = Path(__file__).resolve().parents[2] / "comfyui"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy-root", type=Path, required=True)
    parser.add_argument("--plugin-dir", type=Path, default=plugin)
    parser.add_argument("--workflow", type=Path, default=plugin / "examples/h3_stock_api.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, help="ComfyUI input media directory for this graph")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--expect", nargs="+", default=["text", "dit", "video_decode", "audio_decode"])
    parser.add_argument("--reference", type=Path, help="Baseline directory from this exact workflow")
    parser.add_argument("--repeat", type=int, default=1, help="Repeat on the same server with the node cache disabled")
    parser.add_argument("--cache-lifecycle", action="store_true",
                        help="Use ComfyUI's default cache and smart memory. Submit the same graph twice, then change its seed.")
    args = parser.parse_args()
    if args.cache_lifecycle and args.repeat != 1:
        parser.error("--cache-lifecycle and --repeat use different cache settings")
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    root = args.comfy_root.expanduser().resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    graph = json.loads(args.workflow.read_text())
    (out / "prompt.json").write_text(json.dumps(graph, indent=2))
    with tempfile.TemporaryDirectory() as temporary:
        tmp = Path(temporary)
        captures = out / ".captures"
        captures.mkdir()
        nodes = tmp / "custom_nodes"
        nodes.mkdir()
        (nodes / "ComfyUI-mininfer").symlink_to(args.plugin_dir.resolve(), target_is_directory=True)
        probe_name = "workflow_probe.py"
        (nodes / probe_name).symlink_to(Path(__file__).resolve().with_name(probe_name))
        extra = tmp / "paths.yaml"
        extra.write_text(f"mininfer_test:\n  custom_nodes: {json.dumps(str(nodes))}\n")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        cmd = [str(root / ".venv/bin/python"), "main.py", "--listen", "127.0.0.1", "--port", str(port),
               "--disable-auto-launch", "--disable-all-custom-nodes", "--whitelist-custom-nodes",
               "ComfyUI-AppleSilicon-FP8", "ComfyUI-GGUF", probe_name]
        if not args.baseline:
            cmd.append("ComfyUI-mininfer")
        cmd += ["--extra-model-paths-config", str(extra), "--output-directory", str(out),
                "--preview-method", "none"]
        if args.input_dir:
            cmd += ["--input-directory", str(args.input_dir.resolve())]
        if not args.cache_lifecycle:
            cmd += ["--cache-none", "--disable-smart-memory"]
        log = out / "server.log"
        with log.open("w") as stream:
            proc = subprocess.Popen(cmd, cwd=root, stdout=stream, stderr=subprocess.STDOUT,
                                    env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTORCH_ENABLE_MPS_FALLBACK": "1",
                                         "MININFER_VERIFY_DIR": str(captures), "MININFER_LEGACY_NODES": "0", "MININFER_DISABLE": "0"})
            try:
                for _ in range(180):
                    if proc.poll() is not None:
                        raise RuntimeError(f"ComfyUI exited during startup. See {log}")
                    try:
                        request(base, "/system_stats")
                        break
                    except (URLError, TimeoutError):
                        time.sleep(1)
                else:
                    raise TimeoutError("ComfyUI startup timed out")
                registered = request(base, "/object_info")
                if any(name.startswith(("MininferH3", "NeptuneH3")) for name in registered):
                    raise RuntimeError("The transparent plugin registered workflow nodes")
                if args.cache_lifecycle:
                    verify_cache_lifecycle(base, proc, graph, out, log, captures, args)
                    return
                for index in range(args.repeat):
                    run_dir = out if index == 0 else out / f"repeat-{index + 1}"
                    run_dir.mkdir(exist_ok=True)
                    run_prompt(base, proc, graph, run_dir, log, captures, out, args)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()


if __name__ == "__main__":
    main()
