#!/usr/bin/env python3
"""Builds and packages macOS arm64 release artifacts for mininfer / MiniMax H3:

1. ComfyUI custom-node zip (`ComfyUI-mininfer-v<ver>-macos-arm64.zip`) bundling `_minimax_h3.abi3.so`
   plus a PEP 427 ABI3 wheel (`minimax_h3_py-<pep440>-cp310-abi3-macosx_14_0_arm64.whl`).
2. Headless CLI archive (`minimax-h3-cli-v<ver>-macos-arm64.tar.gz`).
3. Native Slint desktop GUI app (`mininfer-Studio-v<ver>-macos-arm64.dmg` & `.app.zip`).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import plistlib
import re
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import zipfile
import zlib

REPO_ROOT = Path(__file__).resolve().parent.parent
PLUGIN_SRC = REPO_ROOT / "comfyui"


def run_cmd(cmd: list[str], *, env: dict[str, str] | None = None, cwd: Path = REPO_ROOT) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def cargo_artifact(package: str, target: str, kind: str, *options: str, env: dict[str, str] | None = None) -> Path:
    select = ["--bin", target] if kind == "bin" else ["--lib"]
    cmd = ["cargo", "build", "--release", "--locked", "-p", package, *select, *options,
           "--message-format=json-render-diagnostics"]
    print(f"+ {' '.join(cmd)}", flush=True)
    output = subprocess.check_output(cmd, cwd=REPO_ROOT, env=env, text=True)
    for line in output.splitlines():
        artifact = json.loads(line)
        if artifact["reason"] != "compiler-artifact" or artifact["target"]["name"] != target:
            continue
        if kind not in artifact["target"]["crate_types"]:
            continue
        if kind == "bin":
            return Path(artifact["executable"])
        for name in artifact["filenames"]:
            if Path(name).suffix == ".dylib":
                return Path(name)
    raise RuntimeError(f"Cargo did not report a {kind} for {package}/{target}")


def detect_version(explicit: str | None) -> str:
    if explicit:
        return explicit.lstrip("v").strip()
    ref_name = os.environ.get("GITHUB_REF_NAME", "").strip()
    if ref_name.startswith("v") and len(ref_name) > 1:
        return ref_name[1:]
    for candidate in (
        REPO_ROOT / "crates" / "minimax_h3" / "Cargo.toml",
        REPO_ROOT / "Cargo.toml",
    ):
        if candidate.is_file():
            cargo_toml = candidate.read_text(encoding="utf-8")
            m = re.search(r'^version\s*=\s*"([^"]+)"', cargo_toml, flags=re.MULTILINE)
            if m:
                return m.group(1)
    return "0.1.0"


def pep440_version(ver: str) -> str:
    """Normalizes a semver tag like `0.1.0-rc.1` into PEP 440 (`0.1.0rc1`) for `.whl` filenames."""
    m = re.match(r"^(\d+\.\d+\.\d+)(?:[-.]?(alpha|a|beta|b|rc|dev)\.?(\d+))?$", ver)
    if not m:
        return re.sub(r"[^A-Za-z0-9.]+", ".", ver)
    base, pre, num = m.groups()
    if not pre:
        return base
    short = {"alpha": "a", "beta": "b"}.get(pre, pre)
    return f"{base}{short}{num}"


def strip_and_sign(binary: Path, *, deep_bundle: bool = False) -> None:
    if not deep_bundle and binary.is_file():
        subprocess.run(["strip", "-x", str(binary)], check=False)
    cmd = ["codesign", "--force"]
    if deep_bundle:
        cmd.append("--deep")
    cmd.extend(["--sign", "-", str(binary)])
    run_cmd(cmd)


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag)
    crc = zlib.crc32(payload, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def render_app_icon_png(size: int, out_path: Path) -> None:
    """Synthesizes a crisp RGBA PNG icon (dark rounded squircle + luminous planetary ring)."""
    rows = bytearray()
    cx = (size - 1) * 0.5
    cy = (size - 1) * 0.5
    half = size * 0.44
    corner = size * 0.22
    ring_r = size * 0.24
    ring_w = max(1.5, size * 0.032)
    planet_r = size * 0.135

    for y in range(size):
        rows.append(0)  # PNG filter type 0
        dy = y - cy
        for x in range(size):
            dx = x - cx
            # Signed distance to rounded squircle
            qx = abs(dx) - (half - corner)
            qy = abs(dy) - (half - corner)
            outside = math.hypot(max(qx, 0.0), max(qy, 0.0)) + min(max(qx, qy), 0.0) - corner
            if outside > 1.0:
                rows.extend((0, 0, 0, 0))
                continue
            alpha = 1.0 if outside < 0.0 else max(0.0, 1.0 - outside)

            # Subtle deep-slate radial gradient background
            dist_norm = math.hypot(dx, dy) / (size * 0.65)
            base = int(max(14.0, min(38.0, 34.0 - 18.0 * dist_norm)))
            r, g, b = base, base + 3, base + 10

            # Tilted elliptical planetary ring
            tx = dx * 0.88 + dy * 0.47
            ty = (-dx * 0.47 + dy * 0.88) * 2.35
            r_ell = math.hypot(tx, ty)
            ring_dist = abs(r_ell - ring_r * 1.28)

            # Central sphere
            d_sphere = math.hypot(dx, dy)
            if d_sphere <= planet_r:
                shade = 0.55 + 0.45 * max(0.0, (-dx * 0.6 - dy * 0.8) / max(1e-6, planet_r))
                sr = int(68 + 135 * shade)
                sg = int(130 + 105 * shade)
                sb = int(215 + 40 * shade)
                edge = min(1.0, (planet_r - d_sphere) * 1.5)
                r = int(r * (1.0 - edge) + sr * edge)
                g = int(g * (1.0 - edge) + sg * edge)
                b = int(b * (1.0 - edge) + sb * edge)

            # Draw front/full subtle glowing orbital ring (occluded behind upper-left hemisphere)
            behind_planet = d_sphere < planet_r * 0.94 and ty < 0.0
            if not behind_planet and ring_dist < ring_w * 1.6:
                glow = max(0.0, 1.0 - ring_dist / (ring_w * 1.6)) ** 1.6
                r = min(255, int(r + 175 * glow))
                g = min(255, int(g + 205 * glow))
                b = min(255, int(b + 245 * glow))

            rows.extend((r, g, b, int(round(alpha * 255.0))))

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(rows), level=6))
        + _png_chunk(b"IEND", b"")
    )
    out_path.write_bytes(png)


def build_icns(staging_dir: Path) -> Path | None:
    iconutil = shutil.which("iconutil")
    if not iconutil:
        return None
    iconset = staging_dir / "AppIcon.iconset"
    shutil.rmtree(iconset, ignore_errors=True)
    iconset.mkdir(parents=True, exist_ok=True)
    specs = [
        ("icon_16x16.png", 16),
        ("icon_16x16@2x.png", 32),
        ("icon_32x32.png", 32),
        ("icon_32x32@2x.png", 64),
        ("icon_128x128.png", 128),
        ("icon_128x128@2x.png", 256),
        ("icon_256x256.png", 256),
        ("icon_256x256@2x.png", 512),
        ("icon_512x512.png", 512),
        ("icon_512x512@2x.png", 1024),
    ]
    for filename, px in specs:
        render_app_icon_png(px, iconset / filename)
    icns_path = staging_dir / "AppIcon.icns"
    run_cmd([iconutil, "-c", "icns", str(iconset), "-o", str(icns_path)])
    return icns_path


def _record_entry(rel_path: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
    return f"{rel_path},sha256={digest},{len(data)}"


def build_pep427_wheel(so_path: Path, version: str, out_dir: Path) -> Path:
    """Packs `_minimax_h3.abi3.so` into a PEP 427 `cp310-abi3` wheel for `pip`/`uv` installs."""
    pver = pep440_version(version)
    tag = "cp310-abi3-macosx_14_0_arm64"
    dist_info = f"minimax_h3_py-{pver}.dist-info"
    whl_path = out_dir / f"minimax_h3_py-{pver}-{tag}.whl"

    metadata = (
        "Metadata-Version: 2.1\n"
        "Name: minimax-h3-py\n"
        f"Version: {pver}\n"
        "Summary: Native Burn / Metal 4 / Mini-Neptune runtime extension for MiniMax H3 and ComfyUI\n"
        "License: MIT\n"
        "Requires-Python: >=3.10\n"
    ).encode("utf-8")
    wheel_meta = (
        "Wheel-Version: 1.0\n"
        "Generator: package_macos.py\n"
        "Root-Is-Purelib: false\n"
        f"Tag: {tag}\n"
    ).encode("utf-8")

    so_bytes = so_path.read_bytes()
    records = [
        _record_entry("_minimax_h3.abi3.so", so_bytes),
        _record_entry(f"{dist_info}/METADATA", metadata),
        _record_entry(f"{dist_info}/WHEEL", wheel_meta),
        f"{dist_info}/RECORD,,",
    ]
    record_bytes = ("\n".join(records) + "\n").encode("utf-8")

    with zipfile.ZipFile(whl_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        so_info = zipfile.ZipInfo("_minimax_h3.abi3.so")
        so_info.external_attr = 0o755 << 16
        so_info.compress_type = zipfile.ZIP_DEFLATED
        zf.writestr(so_info, so_bytes)
        zf.writestr(f"{dist_info}/METADATA", metadata)
        zf.writestr(f"{dist_info}/WHEEL", wheel_meta)
        zf.writestr(f"{dist_info}/RECORD", record_bytes)

    return whl_path


def package_plugin(version: str, staging: Path, out_dir: Path, install_local: bool) -> list[Path]:
    env = os.environ.copy()
    env.setdefault("PYO3_USE_ABI3_FORWARD_COMPATIBILITY", "1")
    dylib = cargo_artifact("minimax_h3_py", "_minimax_h3", "cdylib", env=env)

    so_staged = staging / "_minimax_h3.abi3.so"
    shutil.copy2(dylib, so_staged)
    so_staged.chmod(0o755)
    strip_and_sign(so_staged)

    if install_local:
        local_so = PLUGIN_SRC / "_minimax_h3.abi3.so"
        shutil.copy2(so_staged, local_so)
        local_so.chmod(0o755)
        strip_and_sign(local_so)

    whl_path = build_pep427_wheel(so_staged, version, out_dir)

    plugin_stage_root = staging / "plugin_zip" / "ComfyUI-mininfer"
    shutil.rmtree(plugin_stage_root.parent, ignore_errors=True)
    shutil.copytree(
        PLUGIN_SRC,
        plugin_stage_root,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "*.so", "*.dylib", ".DS_Store"),
    )
    shutil.copy2(so_staged, plugin_stage_root / "_minimax_h3.abi3.so")

    # Sync version inside staged pyproject.toml
    pyproject_file = plugin_stage_root / "pyproject.toml"
    if pyproject_file.is_file():
        txt = pyproject_file.read_text(encoding="utf-8")
        txt = re.sub(r'^version\s*=\s*"[^"]+"', f'version = "{version}"', txt, count=1, flags=re.MULTILINE)
        pyproject_file.write_text(txt, encoding="utf-8")

    zip_path = out_dir / f"ComfyUI-mininfer-v{version}-macos-arm64.zip"
    zip_path.unlink(missing_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(plugin_stage_root.rglob("*")):
            if p.is_dir():
                continue
            rel = p.relative_to(plugin_stage_root.parent)
            info = zipfile.ZipInfo(str(rel))
            mode = 0o755 if p.suffix == ".so" else 0o644
            info.external_attr = (stat.S_IFREG | mode) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, p.read_bytes())

    return [zip_path, whl_path]


def package_cli(version: str, staging: Path, out_dir: Path) -> list[Path]:
    bin_src = cargo_artifact("minimax_h3", "minimax_h3", "bin", "--no-default-features", "--features", "neptune")

    folder_name = f"minimax-h3-cli-v{version}-macos-arm64"
    cli_stage = staging / folder_name
    shutil.rmtree(cli_stage, ignore_errors=True)
    cli_stage.mkdir(parents=True, exist_ok=True)

    cli_bin = cli_stage / "minimax_h3"
    shutil.copy2(bin_src, cli_bin)
    cli_bin.chmod(0o755)
    strip_and_sign(cli_bin)
    shutil.copy2(REPO_ROOT / "README.md", cli_stage / "README.md")

    tar_path = out_dir / f"{folder_name}.tar.gz"
    tar_path.unlink(missing_ok=True)
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(cli_stage, arcname=folder_name)

    return [tar_path]


def package_gui(version: str, staging: Path, out_dir: Path) -> list[Path]:
    bin_src = cargo_artifact("minimax_h3", "minimax_h3", "bin")

    gui_stage = staging / "gui_bundle"
    shutil.rmtree(gui_stage, ignore_errors=True)
    app_dir = gui_stage / "mininfer Studio.app"
    macos_dir = app_dir / "Contents" / "MacOS"
    res_dir = app_dir / "Contents" / "Resources"
    macos_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    app_bin = macos_dir / "minimax_h3"
    shutil.copy2(bin_src, app_bin)
    app_bin.chmod(0o755)
    subprocess.run(["strip", "-x", str(app_bin)], check=False)

    icns = build_icns(staging)
    if icns and icns.is_file():
        shutil.copy2(icns, res_dir / "AppIcon.icns")

    info_plist: dict[str, object] = {
        "CFBundleName": "mininfer Studio",
        "CFBundleDisplayName": "mininfer Studio",
        "CFBundleIdentifier": "io.github.mininfer.studio",
        "CFBundleVersion": version,
        "CFBundleShortVersionString": version,
        "CFBundlePackageType": "APPL",
        "CFBundleExecutable": "minimax_h3",
        "CFBundleIconFile": "AppIcon",
        "LSMinimumSystemVersion": "14.0",
        "NSHighResolutionCapable": True,
        "NSSupportsAutomaticGraphicsSwitching": True,
    }
    with (app_dir / "Contents" / "Info.plist").open("wb") as pf:
        plistlib.dump(info_plist, pf)

    strip_and_sign(app_dir, deep_bundle=True)

    app_zip = out_dir / f"mininfer-Studio-v{version}-macos-arm64.app.zip"
    app_zip.unlink(missing_ok=True)
    run_cmd(["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", str(app_dir), str(app_zip)])

    outputs = [app_zip]
    hdiutil = shutil.which("hdiutil")
    if hdiutil:
        dmg_src = staging / "dmg_root"
        shutil.rmtree(dmg_src, ignore_errors=True)
        dmg_src.mkdir(parents=True, exist_ok=True)
        run_cmd(["ditto", str(app_dir), str(dmg_src / "mininfer Studio.app")])
        (dmg_src / "Applications").symlink_to("/Applications")

        dmg_path = out_dir / f"mininfer-Studio-v{version}-macos-arm64.dmg"
        dmg_path.unlink(missing_ok=True)
        run_cmd(
            [
                hdiutil,
                "create",
                "-volname",
                "mininfer Studio",
                "-srcfolder",
                str(dmg_src),
                "-ov",
                "-format",
                "UDZO",
                str(dmg_path),
            ]
        )
        outputs.append(dmg_path)

    return outputs


def write_checksums(artifacts: list[Path], out_dir: Path) -> Path:
    sums_path = out_dir / "SHA256SUMS.txt"
    lines: list[str] = []
    for p in artifacts:
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        lines.append(f"{digest}  {p.name}")
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sums_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Build & package mininfer ComfyUI plugin, CLI, and Studio GUI.")
    parser.add_argument("--version", default=None, help="Release version string (defaults to Cargo.toml / git tag)")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "dist", help="Output directory for release archives")
    parser.add_argument(
        "--only",
        choices=("all", "plugin", "cli", "gui"),
        default="all",
        help="Build all artifacts or a single target",
    )
    parser.add_argument(
        "--install-local-plugin",
        action="store_true",
        help="Also copy `_minimax_h3.abi3.so` into `comfyui/` for local ComfyUI development",
    )
    args = parser.parse_args()

    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise SystemExit(
            f"Packaging requires macOS arm64 (Apple Silicon Metal); detected {sys.platform}/{platform.machine()}"
        )

    version = detect_version(args.version)
    out_dir = args.out_dir.resolve()
    staging = out_dir / ".staging"
    out_dir.mkdir(parents=True, exist_ok=True)
    staging.mkdir(parents=True, exist_ok=True)

    built: list[Path] = []
    try:
        # Build CLI before GUI because both produce `target/release/minimax_h3` with distinct features.
        if args.only in ("all", "cli"):
            built.extend(package_cli(version, staging, out_dir))
        if args.only in ("all", "gui"):
            built.extend(package_gui(version, staging, out_dir))
        if args.only in ("all", "plugin"):
            built.extend(package_plugin(version, staging, out_dir, args.install_local_plugin))
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    sums = write_checksums(built, out_dir)
    print("\nPackaged release artifacts:")
    for item in [*built, sums]:
        size_mb = item.stat().st_size / (1024.0 * 1024.0)
        print(f"  - {item.name} ({size_mb:.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
