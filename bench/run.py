#!/usr/bin/env python3
"""Run fixed MiniMax H3 benchmark cases and compare against a published reference."""
from __future__ import annotations

import argparse
from array import array
from contextlib import closing, contextmanager
import copy
import datetime as dt
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shutil
import sqlite3
import statistics
import struct
import subprocess
import sys
import tempfile
import uuid
from typing import Any, Callable

if __package__:
    from . import compare
    from .prepare_assets import find_ffmpeg
else:
    import compare
    from prepare_assets import find_ffmpeg

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
CASES_DIR = BENCH_DIR / "cases"
RESULTS_DIR = BENCH_DIR / "results"
DEFAULT_COMFY = Path(os.environ.get("COMFYUI_ROOT", "~/ComfyUI")).expanduser()
WORKER = BENCH_DIR / "comfy_worker.py"

MODEL_FIELDS = ("dit", "video_vae", "image_vae", "audio_vae", "text_encoder", "tokenizer")
NOISE_GENERATOR = "python-mt19937-gauss-f32-v1"

CAPABILITY_TITLES: dict[str, str] = {
    "01_t2va": "Text -> Video+Audio (T2VA)",
    "02_i2va_first": "First-Frame -> Video+Audio (I2VA)",
    "03_fl2va_pair": "First+Last Keyframes -> Video+Audio (FL2VA)",
    "04_ref_image": "Reference Image -> Video+Audio (Ref2VA-Img)",
    "05_ref_audio": "Reference Audio -> Video+Audio (Ref2VA-Aud)",
    "06_ref_video": "Reference Video+Sound -> Video+Audio (Ref2VA-Vid)",
    "07_ref_combo": "Multimodal Image+Audio -> Video+Audio (Ref2VA-Combo)",
    "08_t2i": "H3-Image Text -> Image (T2I)",
    "09_i2i_edit": "H3-Image Reference Edit -> Image (I2I)",
}


def align_frames(frames: int) -> int:
    n = max(5, frames)
    return 5 + ((n - 5 + 16) // 17) * 17


def approx_av_tokens(width: int, height: int, frames: int, is_image: bool) -> int:
    if is_image:
        return (height // 32) * (width // 32)
    f = align_frames(frames)
    vt = (f - 5) // 17 * 5 + 2
    at = round(f / 24.0 * 40.0)
    return vt * (height // 32) * (width // 32) + 2 * at


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def run_text(cmd: list[str], cwd: Path | None = None) -> str:
    try:
        res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    except FileNotFoundError:
        return ""
    return res.stdout.strip() if res.returncode == 0 else ""


def sample_macos_vm() -> dict[str, Any]:
    if sys.platform != "darwin":
        return {}
    swap_raw = run_text(["sysctl", "-n", "vm.swapusage"])
    used_mb = None
    m = re.search(r"used\s*=\s*([0-9.]+)M", swap_raw)
    if m:
        used_mb = float(m.group(1))

    vm_raw = run_text(["vm_stat"])
    page_size = 16384
    pm = re.search(r"page size of (\d+) bytes", vm_raw)
    if pm:
        page_size = int(pm.group(1))

    def stat_val(key: str) -> int:
        sm = re.search(rf"^{re.escape(key)}:\s+(\d+)\.", vm_raw, flags=re.MULTILINE)
        return int(sm.group(1)) if sm else 0

    return {
        "swap_used_mb": used_mb,
        "page_size": page_size,
        "pageins": stat_val("Pageins"),
        "swapins": stat_val("Swapins"),
        "swapouts": stat_val("Swapouts"),
        "compressor_pages": stat_val("Pages occupied by compressor"),
    }


def parse_time_l(stderr_text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    tm = re.search(r"([0-9.]+)\s+real\s+([0-9.]+)\s+user\s+([0-9.]+)\s+sys", stderr_text)
    if tm:
        out["wall_real_s"] = float(tm.group(1))
        out["cpu_user_s"] = float(tm.group(2))
        out["cpu_sys_s"] = float(tm.group(3))

    for key, label in [
        ("max_rss_bytes", "maximum resident set size"),
        ("peak_footprint_bytes", "peak memory footprint"),
        ("page_faults", "page faults"),
        ("instructions_retired", "instructions retired"),
        ("cycles_elapsed", "cycles elapsed"),
    ]:
        m = re.search(rf"^\s*(\d+)\s+{re.escape(label)}\s*$", stderr_text, flags=re.MULTILINE)
        if m:
            out[key] = int(m.group(1))
    return out


def resolve_path(p_str: str) -> Path:
    p = Path(p_str).expanduser()
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


# Fixed cases and input fixtures


def _local_path(value: str, root: Path) -> str:
    if not isinstance(value, str) or not value or "://" in value:
        raise ValueError(f"expected a local file path, got {value!r}")
    # Preserve symlink names: the Rust loader resolves named sidecars alongside that name.
    return os.path.abspath(root / Path(value).expanduser())


def _dimension(value: int, name: str) -> None:
    if type(value) is not int or value <= 0 or value % 32:
        raise ValueError(f"{name} must be a positive multiple of 32, got {value!r}")


def load_request(case_json: Path, repo_root: Path) -> dict:
    req = json.loads(case_json.read_text())
    if not isinstance(req, dict):
        raise ValueError(f"{case_json}: expected a JSON object")
    req.pop("output", None)
    if "text" in req or "noise" in req:
        raise ValueError(f"{case_json}: E2E uses the case prompt, assets and fixed noise fixture")
    required = {"dit", "family", "prompt", "width", "height", "frames", "steps", "seed", "dtype",
                "text_encoder", "tokenizer"}
    allowed = required | set(MODEL_FIELDS) | {"stream_weights", "trace_steps", "conditions"}
    if req.keys() - allowed or required - req.keys():
        raise ValueError(f"{case_json}: unknown fields {sorted(req.keys() - allowed)}, "
                         f"missing fields {sorted(required - req.keys())}")
    family = req["family"]
    if family not in ("fl2va", "ref2va", "image") or req["dtype"] not in ("f32", "bf16"):
        raise ValueError(f"{case_json}: unknown family or dtype")
    if not isinstance(req["prompt"], str):
        raise ValueError(f"{case_json}: prompt must be a string")
    for key in ("width", "height"):
        _dimension(req[key], key)
    frames = req["frames"]
    valid_frames = type(frames) is int and (
        frames == 1 if family == "image" else frames >= 5 and (frames - 5) % 17 == 0
    )
    if not valid_frames:
        raise ValueError(f"{case_json}: image frames must be 1; video frames must be 17k+5, got {frames!r}")
    if type(req["steps"]) is not int or req["steps"] < 2:
        raise ValueError(f"{case_json}: fixed cases need an explicit steps value >= 2")
    if type(req["seed"]) is not int or not 0 <= req["seed"] < 2**64:
        raise ValueError(f"{case_json}: seed must be an unsigned 64-bit integer")
    for key, default in [("trace_steps", False), ("stream_weights", True)]:
        if type(req.setdefault(key, default)) is not bool:
            raise ValueError(f"{case_json}: {key} must be boolean")
    for key in MODEL_FIELDS:
        if req.get(key):
            req[key] = _local_path(req[key], repo_root)
    required_paths = ["dit", "text_encoder", "tokenizer"]
    if family == "image":
        required_paths.append("image_vae" if req.get("image_vae") else "video_vae")
    else:
        required_paths.extend(("audio_vae", "video_vae"))
    for key in required_paths:
        if not req.get(key):
            raise ValueError(f"{case_json}: missing {key} path")

    kinds = {"fl2va": {"first_frame", "last_frame"}, "ref2va": {"image", "video", "audio"}, "image": {"image"}}
    if not isinstance(req.setdefault("conditions", []), list):
        raise ValueError(f"{case_json}: conditions must be an array")
    for cond in req["conditions"]:
        if not isinstance(cond, dict) or cond.get("kind") not in kinds[family]:
            raise ValueError(f"{case_json}: invalid {family} condition {cond!r}")
        kind = cond["kind"]
        keys = {"kind", "path"}
        if kind in ("video", "image"):
            keys.update(("width", "height"))
            if family != "image" or cond.get("width", 0) != 0 or cond.get("height", 0) != 0:
                for dim in ("width", "height"):
                    _dimension(cond.get(dim), f"{kind}.{dim}")
        if kind == "video":
            keys.add("soundtrack")
        if cond.keys() - keys:
            raise ValueError(f"{case_json}: unknown {kind} fields {sorted(cond.keys() - keys)}")
        cond["path"] = _local_path(cond.get("path"), repo_root)
        if cond.get("soundtrack"):
            cond["soundtrack"] = _local_path(cond["soundtrack"], repo_root)
    return req


def _stat_key(stat: os.stat_result) -> tuple:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _cached_digest(path: Path, db: sqlite3.Connection) -> str:
    before = _stat_key(path.stat())
    if before[2] < 16 * 1024 * 1024:
        return sha256_file(path)
    row = db.execute("SELECT sha FROM files WHERE dev=? AND ino=? AND size=? AND mtime=? AND ctime=?", before).fetchone()
    if row:
        return row[0]
    digest = sha256_file(path)
    if _stat_key(path.stat()) != before:
        raise ValueError(f"file changed while computing SHA-256: {path}")
    db.execute("INSERT OR IGNORE INTO files VALUES (?, ?, ?, ?, ?, ?)", (*before, digest))
    return digest


def _checkpoint(path: Path, db: sqlite3.Connection) -> dict:
    if path.is_dir():
        # Keep relative names for multi-file models (indexes refer to shards by name).
        contents = {str(p.relative_to(path)): _cached_digest(p, db)
                    for p in sorted(path.rglob("*"))
                    if p.is_file() and p.suffix in (".json", ".safetensors", ".gguf", ".bin")}
        if not contents:
            raise ValueError(f"empty checkpoint directory: {path}")
        model = {"files": contents}
    else:
        model = {"file": _cached_digest(path, db)}
        if path.name.endswith(".safetensors.index.json"):
            index = json.loads(path.read_text())
            model["shards"] = {name: _cached_digest(path.parent / name, db)
                               for name in sorted(set(index["weight_map"].values()))}
        sidecar = path.with_suffix(".config.json")
        if sidecar.is_file():
            model["config"] = _cached_digest(sidecar, db)
        config = path.parent / "config.json"
        if config.is_file() and (path.name in ("model.safetensors", "diffusion_pytorch_model.safetensors")
                                 or path.name.endswith(".safetensors.index.json") or '"dit_layers"' in config.read_text()):
            model["directory_config"] = _cached_digest(config, db)
    root = path if path.is_dir() else path.parent
    if root.name in ("transformer", "transformer_diffusers"):
        for name in ("pdd_config.json", "pdd_fused_heads.safetensors"):
            extra = root.parent / name
            if extra.is_file():
                model[name] = _cached_digest(extra, db)
    elif not path.is_dir() and (path.name in ("model.safetensors", "diffusion_pytorch_model.safetensors")
                                or path.name.endswith(".safetensors.index.json")):
        for name in ("pdd_config.json", "pdd_fused_heads.safetensors"):
            extra = root / name
            if extra.is_file():
                model[name] = _cached_digest(extra, db)
    return model


def case_identity(req: dict, results_root: Path) -> str:
    material = copy.deepcopy(req)
    material.pop("output", None)
    if material["family"] == "image":
        material.pop("audio_vae", None)
        # The image loader accepts either field for the same VAE.
        fallback_vae = material.pop("video_vae", None)
        material["image_vae"] = material.get("image_vae") or fallback_vae
    else:
        material.pop("image_vae", None)
    material["noise_generator"] = NOISE_GENERATOR
    results_root.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(results_root / ".file-hashes.sqlite", isolation_level=None, timeout=60)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS files "
                   "(dev INTEGER, ino INTEGER, size INTEGER, mtime INTEGER, ctime INTEGER, sha TEXT,"
                   " PRIMARY KEY(dev, ino, size, mtime, ctime))")
        for key in MODEL_FIELDS:
            if material.get(key):
                path = Path(material[key])
                material[key] = _cached_digest(path, db) if key == "tokenizer" else _checkpoint(path, db)
        for cond in material["conditions"]:
            for key in ("path", "soundtrack"):
                if cond.get(key):
                    cond[key] = _cached_digest(Path(cond[key]), db)
    return fingerprint(material)


def _noise_shapes(req: dict) -> dict[str, list[int]]:
    h, w = req["height"] // 16, req["width"] // 16
    if req["family"] == "image":
        return {"image.safetensors": [1, 24, 1, h, w]}
    frames = req["frames"]
    return {"video.safetensors": [1, 24, (frames - 5) // 17 * 5 + 2, h, w],
            "audio.safetensors": [1, 32, 2, (frames * 5 + 1) // 3]}


def _write_gaussian(path: Path, shape: list[int], rng: random.Random) -> None:
    count = math.prod(shape)
    header = json.dumps({"input": {"dtype": "F32", "shape": shape, "data_offsets": [0, count * 4]}},
                        separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header)) + header)
        for start in range(0, count, 65536):
            block = array("f", (rng.gauss(0., 1.) for _ in range(min(count - start, 65536))))
            if sys.byteorder != "little":
                block.byteswap()
            block.tofile(f)


def prepare_inputs(req: dict, case_dir: Path, input_id: str) -> Path:
    shapes = _noise_shapes(req)
    fixtures = case_dir / "fixtures"
    target = fixtures / input_id
    if not target.exists():
        fixtures.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(dir=fixtures, prefix=".creating-"))
        try:
            (stage / "noise").mkdir()
            rng = random.Random(req["seed"])
            hashes = {}
            for name, shape in shapes.items():
                noise = stage / "noise" / name
                _write_gaussian(noise, shape, rng)
                hashes[name] = sha256_file(noise)
            manifest = {"input_id": input_id, "generator": NOISE_GENERATOR, "shapes": shapes, "noise_sha256": hashes}
            (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            try:
                stage.rename(target)
            except OSError as exc:
                if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                    raise
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    if any(path.is_symlink() for path in (target, target / "noise", target / "manifest.json")):
        raise ValueError(f"noise fixture must own its files: {target}")
    manifest = json.loads((target / "manifest.json").read_text())
    if (manifest.get("input_id") != input_id or manifest.get("generator") != NOISE_GENERATOR
            or manifest.get("shapes") != shapes or set(manifest.get("noise_sha256", {})) != set(shapes)):
        raise ValueError(f"incomplete or mismatched noise fixture: {target}")
    for name in shapes:
        noise = target / "noise" / name
        if noise.is_symlink() or sha256_file(noise) != manifest["noise_sha256"][name]:
            raise ValueError(f"invalid noise fixture: {noise}")
    return target


def check_case_readiness(req: dict[str, Any]) -> list[str]:
    missing: list[str] = []
    fam = req.get("family", "fl2va")

    dit = req.get("dit", "")
    if not dit or not resolve_path(dit).exists():
        missing.append(f"dit ({Path(dit).name if dit else 'unset'})")

    if not req.get("text"):
        for k in ("text_encoder", "tokenizer"):
            v = req.get(k, "")
            if not v or not resolve_path(v).is_file():
                missing.append(k)

    if fam == "image":
        ivae = req.get("image_vae") or req.get("video_vae") or ""
        if not ivae or not resolve_path(ivae).exists():
            missing.append("image_vae/video_vae")
    else:
        for k in ("video_vae", "audio_vae"):
            v = req.get(k, "")
            if not v or not resolve_path(v).is_file():
                missing.append(k)

    for cond in req.get("conditions", []):
        cp = cond.get("path", "")
        if not cp or not resolve_path(cp).is_file():
            missing.append(f"asset:{cp}")
        st = cond.get("soundtrack")
        if st and not resolve_path(st).is_file():
            missing.append(f"soundtrack:{st}")

    return missing


def select_cases(
    all_cases: list[tuple[str, Path, dict[str, Any]]], selector: str | None
) -> list[tuple[str, Path, dict[str, Any]]]:
    if not selector or selector == "ready":
        return [(cid, p, r) for cid, p, r in all_cases if not check_case_readiness(r)]
    if selector == "all":
        return all_cases

    tokens = [t.strip() for t in selector.split(",") if t.strip()]
    chosen = []
    for tok in tokens:
        matches = [(cid, p, r) for cid, p, r in all_cases if cid == tok or cid.startswith(tok)]
        if not matches:
            raise SystemExit(f"Unknown case selector '{tok}'. Run `python3 bench/run.py --list` to inspect cases.")
        for m in matches:
            if all(x[0] != m[0] for x in chosen):
                chosen.append(m)
    return chosen


def print_case_table(cases: list[tuple[str, Path, dict[str, Any]]]) -> None:
    header = f"{'Case ID':<16} {'Family':<7} {'Shape (WxHxF, steps)':<24} {'AV/Img Toks':>11}  {'Native':<18} {'ComfyUI':<14} Capability"
    print(header)
    print("-" * len(header))
    for cid, _, req in cases:
        fam = req.get("family", "fl2va")
        is_img = fam == "image"
        f_disp = 1 if is_img else align_frames(req["frames"])
        shape_s = f"{req['width']}x{req['height']}x{f_disp}f, s={req['steps']}"
        toks = approx_av_tokens(req["width"], req["height"], req.get("frames", 1), is_img)
        missing = check_case_readiness(req)
        n_status = "READY" if not missing else f"SKIP ({missing[0]})"
        c_status = "UNSUPPORTED" if is_img else "SUPPORTED"
        title = CAPABILITY_TITLES.get(cid, cid)
        print(f"{cid:<16} {fam:<7} {shape_s:<24} {toks:>11,}  {n_status:<18} {c_status:<14} {title}")


def compute_case_metrics(
    case_id: str,
    run_report: dict[str, Any],
    rusage: dict[str, Any],
    vm_before: dict[str, Any],
    vm_after: dict[str, Any],
) -> dict[str, Any]:
    denoise: list[float] = [float(x) for x in run_report.get("denoise_seconds", [])]
    step1 = denoise[0] if denoise else None
    warm = denoise[1:]
    warm_mean = float(statistics.mean(warm)) if warm else None
    warm_median = float(statistics.median(warm)) if warm else None
    warm_std = float(statistics.stdev(warm)) if len(warm) > 1 else 0.0

    frames = int(run_report.get("frames", 1))
    v_dec = run_report.get("video_decode_seconds")
    a_dec = run_report.get("audio_decode_seconds")
    i_dec = run_report.get("image_decode_seconds")

    video_ms_per_frame = (float(v_dec) * 1000.0 / frames) if (v_dec is not None and frames > 0) else None
    duration_s = frames / 24.0 if frames > 0 else None
    audio_rtf = (float(a_dec) / duration_s) if (a_dec is not None and duration_s and duration_s > 0) else None

    pageins = swap_io_mb = comp_delta_mb = swap_used_delta_mb = None
    if vm_before and vm_after:
        bytes_per_page = vm_after.get("page_size", 16384)
        swap_pages = sum(max(0, vm_after[k] - vm_before[k]) for k in ("swapins", "swapouts"))
        swap_io_mb = swap_pages * bytes_per_page / 2**20
        comp_delta_mb = (vm_after["compressor_pages"] - vm_before["compressor_pages"]) * bytes_per_page / 2**20
        pageins = max(0, vm_after["pageins"] - vm_before["pageins"])
        if vm_after["swap_used_mb"] is not None and vm_before["swap_used_mb"] is not None:
            swap_used_delta_mb = vm_after["swap_used_mb"] - vm_before["swap_used_mb"]

    peak_fp_gib = (
        rusage["peak_footprint_bytes"] / (1024 ** 3) if "peak_footprint_bytes" in rusage else None
    )
    max_rss_gib = rusage["max_rss_bytes"] / (1024 ** 3) if "max_rss_bytes" in rusage else None

    return {
        "case_id": case_id,
        "kind": run_report.get("kind", "e2e"),
        "capability": CAPABILITY_TITLES.get(case_id, case_id),
        "family": run_report.get("family"),
        "canvas": run_report.get("canvas"),
        "frames": frames,
        "requested_frames": run_report.get("requested_frames", frames),
        "stream_weights": run_report.get("stream_weights"),
        "dtype": run_report.get("precision", {}).get("dit"),
        "cached_text": run_report.get("cached_text", False),
        "model_evaluations": run_report.get("model_evaluations"),
        "total_seconds": run_report.get("total_seconds"),
        "conditioning_seconds": run_report.get("conditioning_seconds"),
        "weight_load_seconds": run_report.get("weight_load_seconds"),
        "refiner_seconds": run_report.get("refiner_seconds"),
        "step1_cold_seconds": step1,
        "warm_step_mean_seconds": warm_mean,
        "warm_step_median_seconds": warm_median,
        "warm_step_std_seconds": warm_std,
        "denoise_seconds": denoise,
        "video_decode_seconds": v_dec,
        "video_ms_per_frame": video_ms_per_frame,
        "audio_decode_seconds": a_dec,
        "audio_rtf": audio_rtf,
        "image_decode_seconds": i_dec,
        "peak_footprint_gib": peak_fp_gib,
        "max_rss_gib": max_rss_gib,
        "wall_seconds": rusage.get("wall_real_s"),
        "cpu_user_seconds": rusage.get("cpu_user_s"),
        "cpu_sys_seconds": rusage.get("cpu_sys_s"),
        "pageins_delta": pageins,
        "compressor_delta_mb": comp_delta_mb,
        "swap_io_mb": swap_io_mb,
        "swap_used_delta_mb": swap_used_delta_mb,
    }


def render_summary_markdown(run_dir: Path, manifest: dict[str, Any], metrics_list: list[dict[str, Any]]) -> str:
    def fmt(v: float | None, digits: int = 2, suffix: str = "") -> str:
        return f"{v:.{digits}f}{suffix}" if v is not None else "—"

    commit = manifest.get("git_commit") or manifest.get("comfy_commit") or "unknown"
    engine_label = manifest.get("engine", "minimax_h3")
    kind_label = manifest.get("kind", "e2e")
    lines = [
        f"# MiniMax H3 Benchmark Summary — `{run_dir.name}` ({engine_label} · `{kind_label}`)",
        "",
        f"- **Device**: {manifest.get('cpu_brand', 'Apple Silicon')} ({manifest.get('mem_gib', '?')} GiB Unified Memory)",
        f"- **Commit**: `{commit}`",
        f"- **Started (UTC)**: `{manifest.get('started_utc', '')}`",
        "",
        "## 1. Stage Breakdown",
        "",
        "| Case | Family | Shape | Mode | Total (s) | Cond (s) | Load (s) | Cold 1st (s) | Warm Med ± Std (s) | Video VAE (ms/f) | Audio RTF |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in metrics_list:
        w, h = m.get("canvas") or [0, 0]
        shape = f"`{w}x{h}x{m['frames']}f`" if m.get("family") != "image" else f"`{w}x{h}`"
        mode = f"`{m.get('dtype')}` / `{'stream' if m.get('stream_weights') else 'resident'}`"
        warm_str = (
            f"{m['warm_step_median_seconds']:.3f} ± {m['warm_step_std_seconds']:.3f}"
            if m.get("warm_step_median_seconds") is not None
            else "—"
        )
        vae_v = fmt(m.get("video_ms_per_frame"), 1) if m.get("family") != "image" else fmt(m.get("image_decode_seconds"), 2, "s")
        lines.append(
            f"| `{m['case_id']}` | `{m['family']}` | {shape} | {mode} | "
            f"**{fmt(m.get('total_seconds'), 2)}** | {fmt(m.get('conditioning_seconds'), 2)} | "
            f"{fmt(m.get('weight_load_seconds'), 2)} | {fmt(m.get('step1_cold_seconds'), 2)} | "
            f"**{warm_str}** | {vae_v} | {fmt(m.get('audio_rtf'), 4)} |"
        )

    lines.extend(
        [
            "",
            "## 2. Unified Memory & Swap Watermark",
            "",
            "| Case | Peak Footprint (GiB) | Max RSS (GiB) | CPU User+Sys (s) | OS Pageins Δ | Compressor Δ (MB) | Swap I/O (MB) | Swap Used Δ (MB) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for m in metrics_list:
        cpu_tot = (
            (m["cpu_user_seconds"] + m["cpu_sys_seconds"])
            if (m.get("cpu_user_seconds") is not None and m.get("cpu_sys_seconds") is not None)
            else None
        )
        lines.append(
            f"| `{m['case_id']}` | **{fmt(m.get('peak_footprint_gib'), 2)}** | {fmt(m.get('max_rss_gib'), 2)} | "
            f"{fmt(cpu_tot, 2)} | {fmt(m.get('pageins_delta'), 0)} | {fmt(m.get('compressor_delta_mb'), 1)} | "
            f"**{fmt(m.get('swap_io_mb'), 1)}** | {fmt(m.get('swap_used_delta_mb'), 1)} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_summary(run_dir: Path) -> None:
    if run_dir.parent == RESULTS_DIR / "batches":
        batch = json.loads((run_dir / "summary.json").read_text())
        rows = ["| Case | Run | Comparison |", "| --- | --- | --- |"]
        for cid, case in batch["cases"].items():
            result = RESULTS_DIR / case["run"]
            rows.append(f"| {cid} | [{batch['run_id']}]({os.path.relpath(result, run_dir)}/summary.md) | {case['status']} |")
        (run_dir / "summary.md").write_text("\n".join(rows) + "\n")
        return
    manifest_p = run_dir / "manifest.json"
    manifest = json.loads(manifest_p.read_text()) if manifest_p.is_file() else {}
    metrics_list = []
    if (run_dir / "metrics.json").is_file():
        metrics_list.append(json.loads((run_dir / "metrics.json").read_text()))
    for sub in sorted(run_dir.iterdir()):
        mp = sub / "metrics.json"
        if sub.is_dir() and mp.is_file():
            metrics_list.append(json.loads(mp.read_text()))

    (run_dir / "summary.json").write_text(json.dumps({"manifest": manifest, "cases": metrics_list}, indent=2) + "\n")
    md = render_summary_markdown(run_dir, manifest, metrics_list)
    (run_dir / "summary.md").write_text(md)
    print("\n" + md)


def ensure_release_binary(no_build: bool, example_perf_bench: bool = False) -> Path:
    target = Path(os.environ.get("CARGO_TARGET_DIR", REPO_ROOT / "target")).expanduser()
    if not target.is_absolute():
        target = REPO_ROOT / target
    name = "perf_bench" if example_perf_bench else "minimax_h3"
    directory = target / "release"
    binary = (directory / "examples" if example_perf_bench else directory) / name
    if no_build and binary.is_file():
        return binary
    cmd = ["cargo", "build", "--release", "--locked", "--target-dir", str(target), "-p", "minimax_h3",
           "--no-default-features", "--features", "neptune", "--example" if example_perf_bench else "--bin", name]
    print(f"[bench] Building {name}", flush=True)
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)
    return binary


def execute_monitored_case(cmd: list[str], case_id: str, banner: str, case_out: Path) -> dict[str, Any]:
    case_out.mkdir(parents=True, exist_ok=True)
    print(f"\n=== [{banner}] {CAPABILITY_TITLES.get(case_id, case_id)} ===", flush=True)
    vm_before = sample_macos_vm()
    stderr_path = case_out / "stderr.log"
    with stderr_path.open("w", buffering=1) as log, (case_out / "stdout.log").open("w") as stdout, subprocess.Popen(
        cmd,
        cwd=REPO_ROOT,
        stdout=stdout,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    ) as proc:
        assert proc.stderr is not None
        for line in proc.stderr:
            log.write(line)
            if line.startswith(("H3_", "denoise ")) or "warm_med=" in line:
                print(f"  {line.rstrip()}", flush=True)
        ret = proc.wait()

    vm_after = sample_macos_vm()
    stderr_full = stderr_path.read_text()

    if ret != 0:
        raise RuntimeError(f"Case `{banner}` failed (exit {ret}). Check {case_out / 'stderr.log'}")

    run_report = json.loads((case_out / "run.json").read_text())
    rusage = parse_time_l(stderr_full)
    metrics = compute_case_metrics(case_id, run_report, rusage, vm_before, vm_after)
    (case_out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    warm_median = metrics["warm_step_median_seconds"]
    warm_text = f"{warm_median:.2f}s" if warm_median is not None else "—"
    peak = metrics["peak_footprint_gib"]
    swap = metrics["swap_io_mb"]
    memory = f" | PeakMem={peak:.2f} GiB | SwapIO={swap:.1f} MB" if peak is not None and swap is not None else ""
    print(
        f"  -> Done in {metrics['total_seconds']:.2f}s | "
        f"Cold1st={metrics['step1_cold_seconds'] or 0.0:.2f}s | "
        f"WarmMed={warm_text}"
        f"{memory}",
        flush=True,
    )
    return metrics


def select_parity_thresholds(kind: str, req: dict[str, Any]) -> tuple[float, float]:
    if kind == "video-vae":
        return 0.9999, 0.01
    if req["dtype"] == "f32":
        return 0.9999, 1e-3
    max_evals = req["steps"] - 1
    if max_evals <= 1:
        return 0.999, 0.05
    if max_evals <= 3:
        return 0.995, 0.10
    return 0.98, 0.25


def dump_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def timed_command(cmd: list[str]) -> list[str]:
    return ["/usr/bin/time", "-l", *cmd] if sys.platform == "darwin" else cmd


def find_source(value: str, cid: str, input_id: str | None, req: dict) -> Path:
    """Accept a case run, a batch run ID, or the previous suite layout."""
    root = Path(value).expanduser()
    candidates = [root, root / cid, root / "native" / cid]
    if root.name == value:
        candidates.insert(0, RESULTS_DIR / cid / "runs" / value)
    for path in candidates:
        if not (path / "request.json").is_file() or not (path / "run.json").is_file():
            continue
        if json.loads((path / "run.json").read_text()).get("kind", "e2e") != "e2e":
            continue
        manifest_path = path / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text())
            if (manifest.get("case_id"), manifest.get("kind")) != (cid, "e2e"):
                continue
            if input_id is not None and manifest.get("input_id") != input_id:
                continue
        else:
            previous = json.loads((path / "request.json").read_text())
            # Legacy runs did not record a content identity. Check the resolved request
            # and bind the new component reference to the actual exported tensors.
            if path.name != cid or any(previous.get(k) != v for k, v in req.items()):
                continue
        return path.resolve()
    raise ValueError(f"{cid}: --source-run {value} is not a matching completed E2E run")


def component_fixture(case_dir: Path, input_id: str, kind: str, req: dict, source: Path) -> tuple[Path, dict]:
    if kind == "video-vae":
        files = ["video-latent.safetensors"]
    else:
        files = compare.required_inputs("dit", req["family"], source)
    digests = {name: compare.input_digest(source / name) for name in files}
    parent = case_dir / "fixtures" / input_id / "components" / kind
    parent.mkdir(parents=True, exist_ok=True)
    target = parent / fingerprint(digests)
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            stage = Path(tmp) / "fixture"
            stage.mkdir()
            for name, digest in digests.items():
                dest = stage / name
                dest.parent.mkdir(exist_ok=True)
                shutil.copyfile(source / name, dest)
                if compare.input_digest(dest) != digest:
                    raise ValueError(f"component input changed while copying: {name}")
            try:
                stage.rename(target)
            except OSError as exc:
                if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not target.is_dir():
                    raise
    if any(compare.input_digest(target / name) != digest for name, digest in digests.items()):
        raise ValueError(f"damaged component fixture: {target}")
    return target, digests


def record_shared_inputs(out: Path, fixture: Path, files: dict[str, str], kind: str, *, native: bool) -> None:
    for name, digest in files.items():
        output_name = "input-video-latent.safetensors" if kind == "video-vae" else name
        dest = out / output_name
        if not dest.exists():
            if native and name.startswith("noise/") and kind in ("e2e", "dit"):
                raise ValueError(f"native did not export its consumed noise: {dest}")
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(fixture / name, dest)
        if compare.input_digest(dest) != digest:
            raise ValueError(f"{dest}: benchmark used different input data")


def run_component(binary: Path, req: dict, fixture: Path, files: dict, out: Path, args: argparse.Namespace) -> None:
    # perf_bench reads request.json from its input directory. Keep machine-specific
    # paths out of the immutable tensors so fixtures can move between machines.
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        view = Path(tmp)
        dump_json(view / "request.json", req | {"output": str(out)})
        for name in files:
            dst = view / name
            dst.parent.mkdir(exist_ok=True)
            dst.symlink_to(fixture / name)
        cmd = [str(binary), "--run", str(view), "--out", str(out), "--kind", args.kind,
               "--repeats", str(args.repeats), "--warmup", str(args.warmup)]
        if req["trace_steps"]:
            cmd.append("--trace-steps")
        execute_monitored_case(timed_command(cmd), out.parents[1].name, f"native {args.kind}", out)


# ComfyUI reference cache


def _source_version(root: Path) -> dict:
    """Record the pinned revision and content of local implementation changes."""
    if not root.is_dir():
        raise ValueError(f"reference implementation missing: {root}")
    patterns = ["*.py", "*.json", "*.yaml", "*.yml", "*.toml", "*.txt", "*.c", "*.cpp",
                "*.h", "*.cu", "*.m", "*.mm", "*.metal", "*.so", "*.dylib"]
    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.DEVNULL)
    try:
        top = Path(os.fsdecode(git("rev-parse", "--show-toplevel")).strip()).resolve()
    except subprocess.CalledProcessError:
        top = None
    if top == root.resolve():
        revision = git("rev-parse", "HEAD").decode().strip()
        tracked = git("diff", "--name-only", "-z", "HEAD", "--", ".")
        added = git("ls-files", "--others", "--exclude-standard", "-z", "--", *patterns)
        names = sorted(set(os.fsdecode(tracked + added).split("\0")) - {""})
    else:
        revision = None
        names = []
        for directory, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if d not in {".git", ".venv", "venv", "__pycache__", "models", "input", "output", "temp", "user", "custom_nodes"}]
            for name in files:
                path = Path(directory) / name
                if any(path.match(pattern) for pattern in patterns):
                    names.append(path.relative_to(root).as_posix())
    changes = {n: sha256_file(root / n) if (root / n).is_file() else None for n in names}
    return {"commit": revision, "working_tree_sha256": fingerprint(changes)}


def reference_environment(comfy_root: Path, python_bin: Path, apple_plugin: Path | None,
                          worker_path: Path, kind: str) -> dict:
    comfy_root, worker_path = Path(comfy_root), Path(worker_path)
    ffmpeg = Path(find_ffmpeg())
    probe = """import importlib.metadata as m, json, platform, torch
packages = {}
for name in ('torch','numpy','safetensors','transformers','tokenizers','gguf','torchaudio','torchvision'):
    try: packages[name] = m.version(name)
    except m.PackageNotFoundError: pass
print(json.dumps(dict(python=platform.python_version(),packages=packages,torch_git=torch.version.git_version)))"""
    env = json.loads(subprocess.check_output([str(python_bin), "-c", probe], text=True))
    env.update({
        "comfyui": _source_version(comfy_root),
        "apple_plugin": _source_version(Path(apple_plugin)) if apple_plugin else None,
        "worker_sha256": sha256_file(worker_path),
        "ffmpeg_sha256": sha256_file(ffmpeg),
        "ffmpeg_version": subprocess.check_output([str(ffmpeg), "-version"], text=True).splitlines()[0],
        "backend": "mps", "platform": platform.platform(), "machine": platform.machine(),
        "mps_settings": {k: v for k, v in os.environ.items() if k.startswith("PYTORCH_MPS_") or k == "PYTORCH_ENABLE_MPS_FALLBACK"},
    })
    if kind != "operators":
        env["mps_settings"]["PYTORCH_MPS_FAST_MATH"] = "0"
        env["float32_matmul_precision"] = "highest"
    if platform.system() == "Darwin":
        env["processor"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    if kind == "e2e":
        env["gguf_plugin"] = _source_version(comfy_root / "custom_nodes" / "ComfyUI-GGUF")
    return env


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object in {path}")
    return value


# Stages that actually execute for each numerical comparison. Output files are
# always serialized as F32, including those produced by a BF16 computation.
_REFERENCE_STAGES = {
    "e2e": ("text_encoder", "dit", "vae"),
    "dit": ("dit",),
    "video-vae": ("vae",),
}


def _artifacts(directory: Path, kind: str) -> tuple[list[str], list[str]]:
    run = _read_json(directory / "run.json")
    request = _read_json(directory / "request.json")
    _read_json(directory / "metrics.json")
    family = request["family"]
    if run.get("kind", "e2e") != kind or run.get("family") != family:
        raise ValueError(f"{directory}: reference run does not match request family/kind")
    precision = run.get("precision")
    expected = {stage: "f32" for stage in _REFERENCE_STAGES.get(kind, ())}
    if kind == "operators":
        expected["dit"] = request.get("dtype", "bf16")
    for stage, dtype in expected.items():
        if not isinstance(precision, dict) or precision.get(stage) != dtype:
            raise ValueError(f"{directory}: {kind} reference requires {stage} compute dtype {dtype}, got {precision}")
    if kind == "operators" and not run.get("operators"):
        raise ValueError(f"{directory}: missing operator measurements")
    inputs = compare.required_inputs(kind, family, directory)
    files = ["request.json", "run.json", "metrics.json", *inputs, *compare.required_outputs(kind, family)]
    if kind == "e2e" and run.get("output_file"):
        media = run["output_file"]
        if media != Path(media).name:
            raise ValueError(f"invalid reference output filename: {media}")
        files.append(media)
    if request.get("trace_steps") and kind in ("e2e", "dit"):
        evaluations = int(run["model_evaluations"])
        modalities = ["image"] if family == "image" else ["video", "audio"]
        files.extend(f"steps/{i}-{m}.safetensors" for i in range(evaluations) for m in modalities)
    return inputs, files


def _checked(directory: Path, slot: dict, ref_id: str) -> Path:
    """Verify an active pointer and every required artifact before returning a hit."""
    try:
        manifest = _read_json(directory / "manifest.json")
        if manifest["slot"] != slot or fingerprint([slot, manifest["environment"]]) != ref_id:
            raise ValueError("reference identity mismatch")
        _, files = _artifacts(directory, slot["kind"])
        checksums = manifest["sha256"]
        if set(checksums) != set(files):
            raise ValueError("required artifact list mismatch")
        for name in files:
            path = directory / name
            if path.is_symlink() or sha256_file(path) != checksums[name]:
                raise ValueError(f"checksum mismatch for {name}")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"invalid cached reference {directory}: {exc}") from exc
    return directory


def _slot(input_id: str, kind: str, fixture_id: str) -> dict:
    slot = {"input_id": input_id, "kind": kind, "fixture_id": fixture_id}
    if kind in _REFERENCE_STAGES:
        slot["reference_compute_dtype"] = "f32"
    return slot


def lookup_reference(case_dir: Path, input_id: str, kind: str, fixture_id: str = "") -> Path | None:
    root = Path(case_dir) / "references" / "comfy"
    slot = _slot(input_id, kind, fixture_id)
    pointer = root / "active" / (fingerprint(slot) + ".json")
    if not pointer.is_file():
        return None
    ref_id = _read_json(pointer)["ref_id"]
    if not isinstance(ref_id, str) or len(ref_id) != 64 or any(c not in "0123456789abcdef" for c in ref_id):
        raise ValueError(f"invalid active reference ID in {pointer}")
    return _checked(root / ref_id, slot, ref_id)


@contextmanager
def _keep_failure_logs(stage: Path, root: Path, ref_id: str):
    try:
        yield
    except Exception as exc:
        failure = root / "failed" / f"{ref_id}-{uuid.uuid4().hex}"
        failure.mkdir(parents=True)
        (failure / "error.txt").write_text(f"{type(exc).__name__}: {exc}\n")
        for name in ("stdout.log", "stderr.log"):
            path = stage / name
            if path.is_file() and not path.is_symlink():
                with path.open("rb") as log:
                    log.seek(max(0, os.fstat(log.fileno()).st_size - 256 * 1024))
                    (failure / name).write_bytes(log.read())
        raise ValueError(f"reference build failed: {exc}; diagnostics in {failure}") from exc


def prepare_reference(case_dir: Path, input_id: str, kind: str, environment: dict,
                      build: Callable[[Path], None], fixture_id: str = "") -> Path:
    """Build once for a slot+environment; only complete versions can become active."""
    root = Path(case_dir) / "references" / "comfy"
    active = root / "active"
    import fcntl  # Only the reference builder (ComfyUI/MPS) needs the POSIX write lock.

    active.mkdir(parents=True, exist_ok=True)
    slot = _slot(input_id, kind, fixture_id)
    slot_key = fingerprint(slot)
    ref_id = fingerprint([slot, environment])
    destination = root / ref_id
    pointer = active / (slot_key + ".json")
    with (active / (slot_key + ".lock")).open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        valid = False
        if destination.is_dir():
            try:
                _checked(destination, slot, ref_id)
                valid = True
            except ValueError:
                pass
        if not valid:
            with tempfile.TemporaryDirectory(prefix=".building-", dir=root) as tmp:
                stage = Path(tmp) / "artifacts"
                stage.mkdir()
                with _keep_failure_logs(stage, root, ref_id):
                    build(stage)
                    inputs, files = _artifacts(stage, kind)
                    checksums = {}
                    for name in files:
                        path = stage / name
                        if path.is_symlink():
                            source = path.resolve(strict=True)
                            path.unlink()
                            shutil.copyfile(source, path)
                        if not path.is_file() or not path.stat().st_size:
                            raise ValueError(f"incomplete {kind} reference: missing or empty {name}")
                        if name.endswith(".safetensors"):
                            compare.validate_f32_tensor(path)
                        if kind == "e2e" and name in inputs:
                            fixture = Path(case_dir) / "fixtures" / input_id / name
                            if compare.input_digest(path) != compare.input_digest(fixture):
                                raise ValueError(f"reference consumed different fixture: {name}")
                        checksums[name] = sha256_file(path)
                    manifest = {"slot": slot, "environment": environment, "sha256": checksums,
                                "created_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
                    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
                if destination.exists():
                    destination.rename(Path(tmp) / "corrupt")
                stage.rename(destination)
        temporary = active / (slot_key + "." + uuid.uuid4().hex + ".tmp")
        temporary.write_text(json.dumps({"ref_id": ref_id}) + "\n")
        os.replace(temporary, pointer)
    return destination


def prepare_comfy(case_dir: Path, input_id: str, req: dict, fixture: Path, files: dict,
                  fixture_id: str, args: argparse.Namespace) -> Path:
    root = args.comfy.expanduser().resolve()
    python = (args.python or root / ".venv/bin/python").expanduser().absolute()
    if args.apple_plugin and args.kind != "operators":
        raise ValueError("the Apple FP8 performance plugin is available for --kind operators; numeric references use FP32")
    plugin = None
    if args.kind == "operators" and not args.no_apple_plugin:
        plugin = args.apple_plugin or root / "custom_nodes/ComfyUI-AppleSilicon-FP8"
    if args.apple_plugin and not (args.apple_plugin / "__init__.py").is_file():
        raise ValueError(f"missing requested plugin: {args.apple_plugin}")
    plugin = plugin.resolve() if plugin and (plugin / "__init__.py").is_file() else None
    env = reference_environment(root, python, plugin, WORKER, args.kind)

    def build(out: Path) -> None:
        path = out / "request.json"
        reference_req = dict(req)
        if args.kind != "operators":
            reference_req["dtype"] = "f32"
            if args.kind in ("dit", "e2e"):
                reference_req["stream_weights"] = True
        dump_json(path, reference_req)
        cmd = [str(python), str(WORKER), "--comfy", str(root), "--request", str(path),
               "--worker-kind", args.kind, "--worker-src", str(fixture), "--worker-out", str(out),
               "--warmup", str(args.warmup), "--repeats", str(args.repeats)]
        if plugin:
            cmd.extend(["--apple-plugin", str(plugin)])
        execute_monitored_case(timed_command(cmd), case_dir.name, f"ComfyUI {args.kind}", out)
        record_shared_inputs(out, fixture, files, args.kind, native=False)
        if case_identity(req, RESULTS_DIR) != input_id:
            raise ValueError(f"{case_dir.name}: input files changed while preparing the reference")

    return prepare_reference(case_dir, input_id, args.kind, env, build, fixture_id=fixture_id)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--cases", default="ready", help="case IDs/prefixes, ready, or all")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--summarize", type=Path, help="rebuild a run summary")
    parser.add_argument("--kind", choices=["e2e", "dit", "video-vae", "operators"], default="e2e")
    parser.add_argument("--engine", choices=["native", "comfy", "both"], default="native",
                        help="run native, prepare a reference, or do both")
    parser.add_argument("--source-run", "--native-run", help="component fixture source: E2E run ID or directory")
    parser.add_argument("--tag", help="optional human-readable run label")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--cooldown", type=int, default=15)
    parser.add_argument("--no-build", action="store_true")
    parser.add_argument("--comfy", type=Path, default=DEFAULT_COMFY)
    parser.add_argument("--python", type=Path)
    plugins = parser.add_mutually_exclusive_group()
    plugins.add_argument("--apple-plugin", type=Path)
    plugins.add_argument("--no-apple-plugin", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        write_summary(args.summarize)
        return
    all_cases = [(p.stem, p, load_request(p, REPO_ROOT)) for p in sorted(CASES_DIR.glob("*.json"))]
    if args.list:
        print_case_table(all_cases)
        return
    if (args.kind == "e2e") == bool(args.source_run):
        parser.error("component kinds require --source-run; E2E reads the case JSON and its noise fixture")
    if args.repeats < 1 or args.warmup < 0 or args.cooldown < 0:
        parser.error("repeats must be positive and warmup/cooldown nonnegative")
    selected = select_cases(all_cases, args.cases)
    if args.source_run and args.cases == "ready":
        source = Path(args.source_run).expanduser()
        if (source / "request.json").is_file():
            manifest = source / "manifest.json"
            cid = json.loads(manifest.read_text())["case_id"] if manifest.is_file() else source.name
            selected = select_cases(all_cases, cid)
        else:
            selected = [(cid, path, req) for cid, path, req in selected if any(
                p.is_file() for p in [source / cid / "run.json", source / "native" / cid / "run.json",
                                      RESULTS_DIR / cid / "runs" / source.name / "run.json"]
            )]
    if not selected:
        parser.error("no cases selected")
    if args.kind == "video-vae" and any(req["family"] == "image" for _, _, req in selected):
        parser.error("video-vae requires an audio-video case with a video-latent fixture")
    for cid, _, req in selected:
        missing = check_case_readiness(req)
        if missing:
            parser.error(f"{cid}: missing {', '.join(missing)}")
    if args.dry_run:
        if args.source_run:
            for cid, _, req in selected:
                find_source(args.source_run, cid, None, req)
        print_case_table(selected)
        return

    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:12]
    suite = {"run_id": run_id, "tag": args.tag, "kind": args.kind, "cases": {}}
    binary = None
    failed = False
    for i, (cid, _, req) in enumerate(selected):
        if args.engine == "comfy" and req["family"] == "image":
            print(f"[unsupported] {cid}: no ComfyUI reference for H3-Image")
            continue
        if i and args.cooldown:
            time.sleep(args.cooldown)
        case_dir = RESULTS_DIR / cid
        input_id = case_identity(req, RESULTS_DIR)
        if args.kind == "e2e":
            fixture = prepare_inputs(req, case_dir, input_id)
            files = {name: compare.input_digest(fixture / name)
                     for name in compare.required_inputs("e2e", req["family"], fixture)}
        else:
            source = find_source(args.source_run, cid, input_id, req)
            fixture, files = component_fixture(case_dir, input_id, args.kind, req, source)
        bench_settings = {"warmup": args.warmup, "repeats": args.repeats} if args.kind in ("video-vae", "operators") else {}
        fixture_id = fingerprint({"files": files, **bench_settings})
        supported = req["family"] != "image"
        reference_error = None
        if args.engine in ("comfy", "both") and supported:
            ref = prepare_comfy(case_dir, input_id, req, fixture, files, fixture_id, args)
        else:
            try:
                ref = lookup_reference(case_dir, input_id, args.kind, fixture_id) if supported else None
            except (OSError, KeyError, ValueError) as exc:
                ref = None
                reference_error = str(exc)
                print(f"[invalid_reference] {cid}: {exc}", flush=True)
        if ref:
            print(f"[reference] {cid}: {ref}", flush=True)
        if args.engine == "comfy":
            continue
        if binary is None:
            binary = ensure_release_binary(args.no_build, args.kind != "e2e")
            binary_sha = sha256_file(binary)
        out = case_dir / "runs" / run_id
        out.mkdir(parents=True, exist_ok=False)
        manifest = {"case_id": cid, "input_id": input_id, "fixture_id": fixture_id, "kind": args.kind,
                    "ref_id": ref.name if ref else None, "run_id": run_id, "tag": args.tag,
                    "engine": "minimax_h3", "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "host": platform.platform(), "cpu_brand": (run_text(["sysctl", "-n", "machdep.cpu.brand_string"])
                        if sys.platform == "darwin" else platform.processor() or platform.machine()),
                    "git_commit": run_text(["git", "rev-parse", "HEAD"], REPO_ROOT),
                    "git_dirty": bool(run_text(["git", "status", "--porcelain"], REPO_ROOT)),
                    "binary_sha256": binary_sha, "binary_path": str(binary), **bench_settings,
                    "neptune_enabled": "MINIMAX_NO_NEPTUNE" not in os.environ,
                    "neptune_commit": run_text(["git", "rev-parse", "HEAD"], REPO_ROOT.parent / "mini-neptune"),
                    "neptune_dirty": bool(run_text(["git", "status", "--porcelain"], REPO_ROOT.parent / "mini-neptune")),
                    "engine_env": {k: v for k, v in os.environ.items() if k in
                                   {"MINIMAX_NO_NEPTUNE", "MINIMAX_NO_FUSED_QKV_SDPA", "MINIMAX_FP32_ROPE"}}}
        if sys.platform == "darwin":
            manifest["mem_gib"] = round(int(run_text(["sysctl", "-n", "hw.memsize"])) / 2**30, 1)
        dump_json(out / "manifest.json", manifest)
        resolved = req | {"output": str(out)}
        if args.kind == "e2e":
            resolved["noise"] = str(fixture / "noise")
            resolved["save_intermediates"] = True
        dump_json(out / "resolved_request.json", resolved)
        if args.kind == "e2e":
            execute_monitored_case(timed_command([str(binary), "generate", str(out / "resolved_request.json")]), cid, f"native {cid}", out)
        else:
            run_component(binary, req, fixture, files, out, args)
        record_shared_inputs(out, fixture, files, args.kind, native=True)
        if case_identity(req, RESULTS_DIR) != input_id:
            raise ValueError(f"{cid}: input files changed during the run")
        if not ref:
            for name in compare.required_outputs(args.kind, req["family"]):
                compare.validate_f32_tensor(out / name)
        status = "missing_reference" if supported else "unsupported_reference"
        report = {"parity_pass": None}
        if reference_error:
            status = "invalid_reference"
            report["error"] = reference_error
        if ref:
            cosine, rel_l2 = select_parity_thresholds(args.kind, req)
            report = compare.compare_case_dirs(out, ref, cosine, rel_l2, kind=args.kind, family=req["family"])
            status = {True: "pass", False: "fail", None: "timing_only"}[report["parity_pass"]]
            (out / "comparison.md").write_text(compare.format_markdown({cid: report}, "minimax_h3", "ComfyUI reference"))
        report.update(status=status, ref_id=manifest["ref_id"], input_id=input_id, fixture_id=fixture_id,
                      native_precision=json.loads((out / "run.json").read_text()).get("precision"),
                      reference_precision=json.loads((ref / "run.json").read_text()).get("precision") if ref else None)
        dump_json(out / "comparison.json", report)
        suite["cases"][cid] = {"run": str(out.relative_to(RESULTS_DIR)), "status": status, "ref_id": manifest["ref_id"]}
        print(f"[{status}] {out}", flush=True)
        failed |= status in ("fail", "invalid_reference")
        write_summary(out)
        index = RESULTS_DIR / "batches" / run_id
        index.mkdir(parents=True, exist_ok=True)
        dump_json(index / "summary.json", suite)
        write_summary(index)
    if failed:
        raise SystemExit("Numerical parity failed; see the per-case comparison.json")


if __name__ == "__main__":
    main()
