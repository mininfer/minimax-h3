"""Interleave isolated Attention runs against the same captured Q/K/V and FP32 reference."""

import argparse
import json
import os
import statistics
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-bin", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--audit", action="store_true", help="profile a separate warmed call")
    parser.add_argument("routes", nargs="+", choices=("metal", "fuser", "stock"))
    args = parser.parse_args()
    if args.rounds < 1 or len(set(args.routes)) != len(args.routes):
        parser.error("provide at least one round and unique routes")

    args.out.mkdir(parents=True)
    by_route = {route: {"runs": [], "failed": []} for route in args.routes}
    for round_number in range(1, args.rounds + 1):
        for route in args.routes:
            log = args.out / f"{round_number:02d}-{route}"
            report_path = log.with_suffix(".json").resolve()
            env = os.environ.copy()
            for name in ("MINIMAX_NO_NEPTUNE", "MINIMAX_ATTENTION_AUDIT", "NEPTUNE_TRACE_DISPATCH"):
                env.pop(name, None)
            env.update(
                MINIMAX_ATTENTION_IMPL="metal" if route == "metal" else "burn",
                MINIMAX_ATTENTION_FIXTURE=str(args.fixture.resolve()),
                MINIMAX_ATTENTION_REPORT=str(report_path),
            )
            if route == "stock":
                env["MINIMAX_NO_NEPTUNE"] = "1"
            if args.audit:
                env["MINIMAX_ATTENTION_AUDIT"] = "1"

            with log.with_suffix(".log").open("w") as output:
                result = subprocess.run(
                    [
                        str(args.test_bin.resolve()),
                        "--ignored",
                        "--exact",
                        "same_qkv_against_comfy_fp32",
                        "--nocapture",
                    ],
                    env=env,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            report = json.loads(report_path.read_text()) if report_path.is_file() else {}
            if result.returncode or not report.get("pass"):
                by_route[route]["failed"].append(round_number)
                print(f"{round_number:02d} {route}: failed route or accuracy gate", flush=True)
                continue
            ms = report["median_ms"]
            by_route[route]["runs"].append(ms)
            print(f"{round_number:02d} {route}: {ms:.3f} ms", flush=True)

    for summary in by_route.values():
        if sample := summary["runs"]:
            summary.update(median_ms=statistics.median(sample), range_ms=[min(sample), max(sample)])
    (args.out / "summary.json").write_text(json.dumps(by_route, indent=2) + "\n")
    return int(any(row["failed"] for row in by_route.values()))


if __name__ == "__main__":
    raise SystemExit(main())
