#!/usr/bin/env python3
"""Compare two benchmark runs (`minimax_h3` vs `ComfyUI`, `bf16` vs `f32`, or before/after)
across all benchmark kinds (`e2e`, `dit`, `video-vae`, and `operators`).
"""
from __future__ import annotations

import argparse
from array import array
import hashlib
import json
import math
import os
import sys
from pathlib import Path
import statistics
import struct
from typing import Any


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _f32_header(stream) -> list[int]:
    prefix = stream.read(8)
    if len(prefix) != 8:
        raise ValueError(f"{stream.name}: missing SafeTensors header")
    length = struct.unpack("<Q", prefix)[0]
    size = os.fstat(stream.fileno()).st_size
    if length > min(100_000_000, size - 8):
        raise ValueError(f"{stream.name}: invalid header length")
    try:
        header = json.loads(stream.read(length))
        tensors = [v for k, v in header.items() if k != "__metadata__"]
        if len(tensors) != 1:
            raise ValueError("expected one benchmark tensor")
        meta = tensors[0]
        shape = meta["shape"]
        if meta["dtype"] != "F32" or not isinstance(shape, list) or not all(type(d) is int and d >= 0 for d in shape):
            raise ValueError("expected an F32 tensor with a valid shape")
        payload_size = 4 * math.prod(shape)
        if meta["data_offsets"] != [0, payload_size] or size != stream.tell() + payload_size:
            raise ValueError("tensor payload does not match shape and offsets")
    except (ValueError, AttributeError, KeyError, TypeError) as exc:
        raise ValueError(f"{stream.name}: invalid SafeTensors: {exc}") from exc
    return shape


def _values(raw: bytes) -> array:
    values = array("f")
    values.frombytes(raw)
    if sys.byteorder != "little":
        values.byteswap()
    return values


def read_safetensors_f32(path: Path) -> tuple[list[int], array]:
    with path.open("rb") as stream:
        return _f32_header(stream), _values(stream.read())


_CHUNK_BYTES = 1024 * 1024


def _numpy():
    try:
        import numpy
        return numpy
    except ImportError:
        return None


def _scan_f32(path: Path, digest=None) -> None:
    np = _numpy()
    with path.open("rb") as stream:
        shape = _f32_header(stream)
        if not math.prod(shape):
            raise ValueError(f"{path}: empty tensor")
        if digest is not None:
            digest.update(json.dumps(["F32", shape], separators=(",", ":")).encode())
        while raw := stream.read(_CHUNK_BYTES):
            finite = (np.isfinite(np.frombuffer(raw, dtype="<f4")).all() if np is not None
                      else all(map(math.isfinite, _values(raw))))
            if not finite:
                raise ValueError(f"{path}: non-finite tensor values")
            if digest is not None:
                digest.update(raw)


def validate_f32_tensor(path: Path) -> None:
    _scan_f32(path)


def input_digest(path: Path) -> str:
    digest = hashlib.sha256()
    if path.suffix == ".json":
        doc = json.loads(path.read_text())
        digest.update(json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
    else:
        _scan_f32(path, digest)
    return digest.hexdigest()


def tensor_metrics(actual_path: Path, ref_path: Path) -> dict[str, Any]:
    np = _numpy()
    aa = bb = ab = sq_err = max_abs = 0.0
    with actual_path.open("rb") as actual, ref_path.open("rb") as reference:
        shape = _f32_header(actual)
        ref_shape = _f32_header(reference)
        if shape != ref_shape:
            raise ValueError(f"shape mismatch: {shape} vs {ref_shape}")
        n = math.prod(shape)
        if not n:
            raise ValueError("empty tensor")
        while raw := actual.read(_CHUNK_BYTES):
            other = reference.read(len(raw))
            if len(other) != len(raw):
                raise ValueError("reference tensor was truncated")
            if np is None:
                x, y = _values(raw), _values(other)
                for a, b in zip(x, y):
                    d = a - b
                    aa += a * a
                    bb += b * b
                    ab += a * b
                    sq_err += d * d
                    max_abs = max(max_abs, abs(d))
            else:
                x = np.frombuffer(raw, dtype="<f4").astype(np.float64)
                y = np.frombuffer(other, dtype="<f4").astype(np.float64)
                if not (np.isfinite(x).all() and np.isfinite(y).all()):
                    raise ValueError("non-finite values in tensor comparison")
                d = x - y
                aa += float(np.einsum("i,i->", x, x))
                bb += float(np.einsum("i,i->", y, y))
                ab += float(np.einsum("i,i->", x, y))
                sq_err += float(np.einsum("i,i->", d, d))
                max_abs = max(max_abs, float(np.abs(d).max()))
    if not all(map(math.isfinite, (aa, bb, ab, sq_err))):
        raise ValueError("non-finite values in tensor comparison")
    norm = math.sqrt(aa * bb)
    return {
        "shape": shape,
        "elements": n,
        "max_abs": max_abs,
        "rmse": math.sqrt(sq_err / n),
        "relative_l2": math.sqrt(sq_err / max(bb, 1e-30)),
        "cosine": ab / norm if norm else float(aa == bb),
    }


def required_outputs(kind: str, family: str) -> list[str]:
    """Numerical products required by the benchmark contract, independent of run success."""
    if kind == "operators":
        return []
    if kind == "video-vae":
        return ["pixels.safetensors"]
    if kind not in ("dit", "e2e"):
        raise ValueError(f"unknown benchmark kind: {kind}")
    modalities = ["image"] if family == "image" else ["video", "audio"]
    outputs = [f"{m}-latent.safetensors" for m in modalities]
    if kind == "e2e":
        outputs.extend(["text.safetensors", "pixels.safetensors"])
        if family != "image":
            outputs.append("audio.safetensors")
    return outputs


def required_inputs(kind: str, family: str, case_dir: Path) -> list[str]:
    if kind == "operators":
        return []
    if kind == "video-vae":
        return ["input-video-latent.safetensors"]
    modalities = ["image"] if family == "image" else ["video", "audio"]
    inputs = [f"noise/{m}.safetensors" for m in modalities]
    if kind == "dit":
        inputs.extend(["text.safetensors", "conditioning.json"])
        path = case_dir / "conditioning.json"
        doc = json.loads(path.read_text()) if path.is_file() else {"tags": []}
        if not isinstance(doc, dict) or not isinstance(doc.get("tags"), list):
            raise ValueError(f"{path}: expected conditioning token tags")
        conds = doc.get("conditions", [])
        if not isinstance(conds, list) or any(not isinstance(c, dict) or "kind" not in c for c in conds):
            raise ValueError(f"{path}: expected a list of conditions with kinds")
        visual = bool(doc.get("ref_latents")) or any(
            c["kind"] in ("first_frame", "last_frame", "image", "video") for c in conds
        )
        audio = any(c["kind"] == "audio" or c.get("audio_frames", 0) for c in conds)
        for needed, name in [(visual, "visual-condition.safetensors"), (audio, "audio-condition.safetensors")]:
            if needed or (case_dir / name).is_file():
                inputs.append(name)
    return inputs


def warm_median(denoise_seconds: list[float]) -> float | None:
    warm = denoise_seconds[1:]
    return float(statistics.median(warm)) if warm else None


def safe_ratio(num: float | None, den: float | None) -> float | None:
    if num is not None and den is not None and den > 0:
        return float(num) / float(den)
    return None


def load_opt_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text()) if path.is_file() else {}


def compare_case_dirs(actual_dir: Path, ref_dir: Path, cosine_min: float, rel_l2_max: float,
                      *, kind: str | None = None, family: str | None = None) -> dict[str, Any]:
    actual_run = json.loads((actual_dir / "run.json").read_text())
    ref_run = json.loads((ref_dir / "run.json").read_text())
    actual_met = load_opt_json(actual_dir / "metrics.json")
    ref_met = load_opt_json(ref_dir / "metrics.json")

    kind = kind or actual_run.get("kind", "e2e")
    family = family or actual_run.get("family") or ref_run.get("family")
    for report in (actual_run, ref_run):
        if report.get("kind", "e2e") != kind or report.get("family") != family:
            raise ValueError("benchmark kind or family mismatch")
    if family not in ("image", "fl2va", "ref2va"):
        raise ValueError(f"unknown model family: {family}")
    if kind == "operators":
        a_ops = actual_run.get("operators", {})
        r_ops = ref_run.get("operators", {})
        op_comp: dict[str, Any] = {}
        for op_name in a_ops:
            if op_name in r_ops:
                am, rm = a_ops[op_name], r_ops[op_name]
                op_comp[op_name] = {
                    "actual_first_ms": am.get("first_ms"),
                    "ref_first_ms": rm.get("first_ms"),
                    "actual_median_ms": am.get("median_ms"),
                    "actual_p10_ms": am.get("p10_ms"),
                    "actual_p90_ms": am.get("p90_ms"),
                    "ref_median_ms": rm.get("median_ms"),
                    "ref_p10_ms": rm.get("p10_ms"),
                    "ref_p90_ms": rm.get("p90_ms"),
                    "speedup_ref_over_actual": safe_ratio(rm.get("median_ms"), am.get("median_ms")),
                }
        return {
            "kind": "operators",
            "sequence_len": actual_run.get("sequence_len"),
            "dtype": actual_run.get("precision", {}).get("dit"),
            "operators": op_comp,
            "parity_pass": None,
        }

    shared_inputs = {}
    inputs = set()
    for side in (actual_dir, ref_dir):
        try:
            inputs.update(required_inputs(kind, family, side))
        except (OSError, ValueError):
            shared_inputs["conditioning.json"] = False
    for rel in sorted(inputs):
        try:
            shared_inputs[rel] = shared_inputs.get(rel, True) and (
                input_digest(actual_dir / rel) == input_digest(ref_dir / rel)
            )
        except (OSError, ValueError):
            shared_inputs[rel] = False
    parity = {}
    for rel in required_outputs(kind, family):
        key = Path(rel).stem
        ref_file = ref_dir / rel
        # Older Comfy workers used video.safetensors for decoded pixels.
        if key == "pixels" and not ref_file.is_file() and (ref_dir / "video.safetensors").is_file():
            ref_file = ref_dir / "video.safetensors"
        try:
            parity[key] = tensor_metrics(actual_dir / rel, ref_file)
        except (OSError, ValueError) as exc:
            parity[key] = {"error": str(exc)}

    a_den = [float(x) for x in actual_run.get("denoise_seconds", [])]
    r_den = [float(x) for x in ref_run.get("denoise_seconds", [])]
    a_warm = warm_median(a_den)
    r_warm = warm_median(r_den)
    a_cond = actual_run.get("conditioning_seconds")
    r_cond = ref_run.get("conditioning_seconds")
    a_tot = actual_run.get("total_seconds")
    r_tot = ref_run.get("total_seconds")
    a_vdec = actual_run.get("video_decode_seconds")
    r_vdec = ref_run.get("video_decode_seconds")

    timing = {
        "actual_total_s": a_tot,
        "ref_total_s": r_tot,
        "total_speedup_ref_over_actual": safe_ratio(r_tot, a_tot),
        "actual_cond_s": a_cond,
        "ref_cond_s": r_cond,
        "cond_speedup_ref_over_actual": safe_ratio(r_cond, a_cond),
        "actual_load_s": actual_run.get("weight_load_seconds"),
        "ref_load_s": ref_run.get("weight_load_seconds"),
        "actual_step1_s": a_den[0] if a_den else None,
        "ref_step1_s": r_den[0] if r_den else None,
        "step1_speedup_ref_over_actual": safe_ratio(r_den[0] if r_den else None, a_den[0] if a_den else None),
        "actual_warm_median_s": a_warm,
        "ref_warm_median_s": r_warm,
        "warm_speedup_ref_over_actual": safe_ratio(r_warm, a_warm),
        "actual_video_decode_s": a_vdec,
        "ref_video_decode_s": r_vdec,
        "video_decode_speedup_ref_over_actual": safe_ratio(r_vdec, a_vdec),
        "actual_peak_footprint_gib": actual_met.get("peak_footprint_gib"),
        "ref_peak_footprint_gib": ref_met.get("peak_footprint_gib"),
        "actual_swap_io_mb": actual_met.get("swap_io_mb"),
        "ref_swap_io_mb": ref_met.get("swap_io_mb"),
    }

    reference_dtype = load_opt_json(ref_dir / "manifest.json").get("slot", {}).get("reference_compute_dtype")
    if reference_dtype:
        timing = {k: v for k, v in timing.items() if "speedup" not in k}

    passed = all(shared_inputs.values()) and all(
        "error" not in m and m["cosine"] >= cosine_min and m["relative_l2"] <= rel_l2_max
        for m in parity.values()
    )

    return {
        "kind": kind,
        "actual": str(actual_dir),
        "reference": str(ref_dir),
        "shared_input_sha256_match": shared_inputs,
        "timing": timing,
        "reference_compute_dtype": reference_dtype,
        "parity": parity,
        "thresholds": {"cosine_min": cosine_min, "relative_l2_max": rel_l2_max},
        "parity_pass": passed,
    }


def format_markdown(results: dict[str, dict[str, Any]], actual_label: str, ref_label: str) -> str:
    def f2(v: float | None, sfx: str = "") -> str:
        return f"{v:.2f}{sfx}" if v is not None else "—"

    def fx(v: float | None) -> str:
        return f"**{v:.2f}x**" if v is not None else "—"

    first_res = next(iter(results.values()), {})
    kind = first_res.get("kind", "e2e")

    if kind == "operators":
        lines = [
            f"# Operator Micro-Benchmark: `{actual_label}` vs `{ref_label}`",
            "",
            "> Speedup = `Reference / Actual` (`> 1.00x` means `Actual` is faster). Values are Warm Median `[P10, P90]` in **ms**.",
            "",
            "| Case (Seq) | Operator | `Actual` Cold (ms) | `Ref` Cold (ms) | `Actual` Warm `[P10, P90]` (ms) | `Ref` Warm `[P10, P90]` (ms) | Speedup |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | :---: |",
        ]
        for case_name, res in results.items():
            seq = res.get("sequence_len", "?")
            first = True
            for op_name, m in res.get("operators", {}).items():
                c_col = f"`{case_name}` (`S={seq}`)" if first else ""
                a_w = f"{m['actual_median_ms']:.2f} `[{m['actual_p10_ms']:.2f}, {m['actual_p90_ms']:.2f}]`"
                r_w = f"{m['ref_median_ms']:.2f} `[{m['ref_p10_ms']:.2f}, {m['ref_p90_ms']:.2f}]`"
                lines.append(
                    f"| {c_col} | `{op_name}` | {m['actual_first_ms']:.2f} | {m['ref_first_ms']:.2f} | "
                    f"{a_w} | {r_w} | {fx(m['speedup_ref_over_actual'])} |"
                )
                first = False
        lines.append("")
        return "\n".join(lines)

    if first_res.get("reference_compute_dtype"):
        lines = [f"# {actual_label} vs {ref_label}", "",
                 f"Numerical reference compute dtype: `{first_res['reference_compute_dtype']}`."]
    else:
        lines = [
            f"# Benchmark Comparison (`{kind}`): `{actual_label}` (Actual) vs `{ref_label}` (Reference)",
            "",
            "> Speedup = `Reference / Actual` (`> 1.00x` means `Actual` is faster).",
            "",
            "## 1. Performance & Unified Memory",
            "",
            "| Case | Cold 1st (`Act` / `Ref`) | Warm Med (`Act` / `Ref`) | Warm Speedup | Total (`Act` / `Ref`) | Total Speedup | Peak Mem GiB (`Act` / `Ref`) | Swap I/O MB (`Act` / `Ref`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for case_name, res in results.items():
            t = res["timing"]
            c1_pair = f"{f2(t['actual_step1_s'], 's')} / {f2(t['ref_step1_s'], 's')}"
            warm_pair = f"{f2(t['actual_warm_median_s'], 's')} / {f2(t['ref_warm_median_s'], 's')}"
            tot_pair = f"{f2(t['actual_total_s'], 's')} / {f2(t['ref_total_s'], 's')}"
            mem_pair = f"{f2(t['actual_peak_footprint_gib'])} / {f2(t['ref_peak_footprint_gib'])}"
            swp_pair = f"{f2(t['actual_swap_io_mb'])} / {f2(t['ref_swap_io_mb'])}"
            lines.append(
                f"| `{case_name}` | {c1_pair} | {warm_pair} | {fx(t['warm_speedup_ref_over_actual'])} | "
                f"{tot_pair} | {fx(t['total_speedup_ref_over_actual'])} | {mem_pair} | {swp_pair} |"
            )

    lines.extend(
        [
            "",
            "## Numerical parity",
            "",
            "| Case | Artifact | Cosine | Rel L2 | RMSE | Max Abs | Shared Input | Gate |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: |",
        ]
    )
    for case_name, res in results.items():
        inp_ok = all(res["shared_input_sha256_match"].values()) if res["shared_input_sha256_match"] else True
        inp_str = "YES" if inp_ok else "MISMATCH"
        status = "**PASS**" if res["parity_pass"] else "**FAIL**"
        if not res["parity"]:
            lines.append(f"| `{case_name}` | — | — | — | — | — | {inp_str} | — |")
            continue
        first = True
        for art, m in res["parity"].items():
            case_col = f"`{case_name}`" if first else ""
            if "error" in m:
                lines.append(f"| {case_col} | `{art}` | — | — | — | — | {inp_str if first else ''} | `{m['error']}` |")
            else:
                lines.append(
                    f"| {case_col} | `{art}` | {m['cosine']:.6f} | {m['relative_l2']:.3e} | "
                    f"{m['rmse']:.3e} | {m['max_abs']:.3e} | {inp_str if first else ''} | {status if first else ''} |"
                )
            first = False
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actual", type=Path, help="Actual case run dir or batch `bench/runs/<tag>` dir")
    parser.add_argument("reference", type=Path, help="Reference case run dir or batch `bench/runs/<tag>` dir")
    parser.add_argument("--cosine-min", type=float, default=0.98, help="Minimum cosine similarity (default: 0.98)")
    parser.add_argument("--rel-l2-max", type=float, default=0.25, help="Maximum relative L2 error (default: 0.25)")
    parser.add_argument("--out", type=Path, help="Optional output directory for `comparison.json` and `comparison.md`")
    args = parser.parse_args()

    results: dict[str, dict[str, Any]] = {}
    if (args.actual / "run.json").is_file() and (args.reference / "run.json").is_file():
        results[args.actual.name] = compare_case_dirs(args.actual, args.reference, args.cosine_min, args.rel_l2_max)
    else:
        sub_a = {d.name: d for d in sorted(args.actual.iterdir()) if d.is_dir() and (d / "run.json").is_file()}
        sub_b = {d.name: d for d in sorted(args.reference.iterdir()) if d.is_dir() and (d / "run.json").is_file()}
        unmatched = sorted(sub_a.keys() ^ sub_b.keys())
        if unmatched:
            raise SystemExit(f"Missing comparison case(s) on one side: {unmatched}")
        common = sorted(sub_a)
        if not common:
            raise SystemExit(f"No matching case subdirectories with `run.json` found between {args.actual} and {args.reference}")
        for name in common:
            results[name] = compare_case_dirs(sub_a[name], sub_b[name], args.cosine_min, args.rel_l2_max)

    md = format_markdown(results, args.actual.name, args.reference.name)
    print(md)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "comparison.json").write_text(json.dumps(results, indent=2) + "\n")
        (args.out / "comparison.md").write_text(md)
    if any(result["parity_pass"] is False for result in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
