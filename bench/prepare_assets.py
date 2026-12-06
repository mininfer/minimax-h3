#!/usr/bin/env python3
"""Generate and verify deterministic reference media fixtures under `bench/assets/`.

All fixtures satisfy `crates/minimax_h3/src/conditioning.rs` invariants:
- `first.png` / `last.png`: 512x288 RGB PNGs (multiples of 32) with clear left->right motion.
- `ref_audio.wav`: 3.0s stereo 32 kHz waveform (96,000 samples >= 64,000 2s minimum).
- `ref_video.mp4`: 73 frames (3.04s @ 24 fps, 17*4+5 grid, >= 48 frames minimum), 320x192 + stereo soundtrack.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import wave
import zlib

BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_ASSETS = BENCH_DIR / "assets"


def find_ffmpeg() -> str:
    for env_key in ("MINIMAX_H3_FFMPEG", "NEPTUNE_H3_FFMPEG"):
        val = os.environ.get(env_key)
        if val and Path(val).is_file():
            return val
    for candidate in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"):
        if Path(candidate).is_file():
            return candidate
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise RuntimeError("ffmpeg not found; install ffmpeg or set MINIMAX_H3_FFMPEG")


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def write_scene_png(path: Path, width: int, height: int, car_x: float) -> None:
    """Render a deterministic sunlit wooden-table + red toy car frame to an RGB PNG."""
    raw = bytearray()
    car_w, car_h = int(width * 0.18), int(height * 0.18)
    cx0 = int(car_x)
    cy0 = int(height * 0.56)
    table_y = int(height * 0.62)
    wheel_r = max(6, int(height * 0.045))

    for y in range(height):
        raw.append(0)  # PNG filter type 0 (None)
        for x in range(width):
            if y < table_y:
                # Warm daylight sky/wall gradient with sunbeam
                t = y / max(table_y, 1)
                beam = max(0.0, 1.0 - abs((x / width) - 0.35 - 0.15 * t) * 2.2)
                r = min(255, int(215 + 30 * (1.0 - t) + 18 * beam))
                g = min(255, int(208 + 28 * (1.0 - t) + 15 * beam))
                b = min(255, int(192 + 25 * (1.0 - t) + 6 * beam))
            else:
                # Wooden tabletop with subtle grain lines
                grain = int(8.0 * math.sin(y * 0.45 + x * 0.03))
                r = max(0, min(255, 168 + grain))
                g = max(0, min(255, 118 + grain))
                b = max(0, min(255, 74 + grain // 2))

            # Car body + cabin
            in_body = (cx0 <= x < cx0 + car_w) and (cy0 <= y < cy0 + car_h)
            cabin_x0 = cx0 + int(car_w * 0.22)
            cabin_x1 = cx0 + int(car_w * 0.78)
            cabin_y0 = cy0 - int(car_h * 0.55)
            in_cabin = (cabin_x0 <= x < cabin_x1) and (cabin_y0 <= y < cy0)
            if in_body or in_cabin:
                r, g, b = (214, 46, 42)
                if in_cabin and (cabin_x0 + 6 <= x < cabin_x1 - 6) and (cabin_y0 + 5 <= y < cy0 - 3):
                    r, g, b = (182, 220, 238)

            # Two wheels
            for wx in (cx0 + int(car_w * 0.24), cx0 + int(car_w * 0.76)):
                wy = cy0 + car_h
                if (x - wx) ** 2 + (y - wy) ** 2 <= wheel_r ** 2:
                    r, g, b = (36, 38, 42)

            raw.extend((r, g, b))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    compressed = zlib.compress(bytes(raw), level=6)
    png = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", compressed) + _png_chunk(b"IEND", b"")
    path.write_bytes(png)


def write_stereo_wav(path: Path, duration_sec: float = 3.0, sample_rate: int = 32000) -> None:
    """Write a clean 3.0s 32 kHz stereo chord progression WAV (>= 2.0s H3 requirement)."""
    total_samples = int(round(duration_sec * sample_rate))
    frames = bytearray()
    freqs_l = (261.63, 329.63, 392.00)  # C4-E4-G4
    freqs_r = (261.63, 392.00, 523.25)  # C4-G4-C5

    for i in range(total_samples):
        t = i / sample_rate
        # Smooth 0.15s fade-in and fade-out envelope
        env = min(1.0, t / 0.15, (duration_sec - t) / 0.15)
        pulse = 0.75 + 0.25 * math.sin(2.0 * math.pi * 2.0 * t)
        val_l = sum(math.sin(2.0 * math.pi * f * t) for f in freqs_l) / len(freqs_l)
        val_r = sum(math.sin(2.0 * math.pi * f * t) for f in freqs_r) / len(freqs_r)
        s_l = int(max(-1.0, min(1.0, val_l * env * pulse * 0.28)) * 32767.0)
        s_r = int(max(-1.0, min(1.0, val_r * env * pulse * 0.28)) * 32767.0)
        frames.extend(struct.pack("<hh", s_l, s_r))

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))


def write_reference_mp4(path: Path, wav_path: Path, width: int = 320, height: int = 192, num_frames: int = 73) -> None:
    """Render a 73-frame (3.04s @ 24fps) moving-car MP4 with stereo 32 kHz AAC audio."""
    ffmpeg = find_ffmpeg()
    raw_rgb = bytearray()
    start_x = width * 0.12
    end_x = width * 0.70

    for idx in range(num_frames):
        alpha = idx / max(num_frames - 1, 1)
        car_x = start_x + (end_x - start_x) * alpha
        car_w, car_h = int(width * 0.18), int(height * 0.18)
        cx0 = int(car_x)
        cy0 = int(height * 0.56)
        table_y = int(height * 0.62)
        wheel_r = max(4, int(height * 0.045))

        for y in range(height):
            for x in range(width):
                if y < table_y:
                    t = y / max(table_y, 1)
                    r = int(218 - 22 * t)
                    g = int(210 - 20 * t)
                    b = int(195 - 18 * t)
                else:
                    grain = int(6.0 * math.sin(y * 0.5 + x * 0.04))
                    r, g, b = 166 + grain, 116 + grain, 74 + grain // 2

                if (cx0 <= x < cx0 + car_w) and (cy0 <= y < cy0 + car_h):
                    r, g, b = 214, 46, 42
                for wx in (cx0 + int(car_w * 0.24), cx0 + int(car_w * 0.76)):
                    wy = cy0 + car_h
                    if (x - wx) ** 2 + (y - wy) ** 2 <= wheel_r ** 2:
                        r, g, b = 36, 38, 42
                raw_rgb.extend((r, g, b))

    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        "24",
        "-i",
        "pipe:0",
        "-i",
        str(wav_path),
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-ar",
        "32000",
        "-ac",
        "2",
        "-b:a",
        "192k",
        "-frames:v",
        str(num_frames),
        str(path),
    ]
    res = subprocess.run(cmd, input=bytes(raw_rgb), capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg MP4 generation failed: {res.stderr.decode(errors='replace')}")


def verify_assets(assets_dir: Path = DEFAULT_ASSETS) -> list[str]:
    """Return a list of validation errors (empty list means all assets are valid)."""
    errors: list[str] = []
    ffmpeg = find_ffmpeg()

    for png_name in ("first.png", "last.png"):
        p = assets_dir / png_name
        if not p.is_file():
            errors.append(f"missing {p}")
            continue
        hdr = p.read_bytes()[:24]
        if len(hdr) < 24 or hdr[:8] != b"\x89PNG\r\n\x1a\n" or hdr[12:16] != b"IHDR":
            errors.append(f"{p}: invalid PNG header")
            continue
        w, h = struct.unpack(">II", hdr[16:24])
        if w == 0 or h == 0 or w % 32 != 0 or h % 32 != 0:
            errors.append(f"{p}: dimensions {w}x{h} must be positive multiples of 32")

    wav_p = assets_dir / "ref_audio.wav"
    if not wav_p.is_file():
        errors.append(f"missing {wav_p}")
    else:
        out = subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(wav_p), "-vn", "-ar", "32000", "-ac", "2", "-f", "f32le", "pipe:1"],
            capture_output=True,
        )
        samples = len(out.stdout) // 8
        if out.returncode != 0 or samples < 64000:
            errors.append(f"{wav_p}: decoded {samples} samples at 32 kHz (< 64000 minimum for 2.0s)")

    mp4_p = assets_dir / "ref_video.mp4"
    if not mp4_p.is_file():
        errors.append(f"missing {mp4_p}")
    else:
        out = subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(mp4_p), "-an", "-vf", "fps=24,scale=64:64", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
            capture_output=True,
        )
        n_frames = len(out.stdout) // (64 * 64 * 3)
        if out.returncode != 0 or n_frames < 48:
            errors.append(f"{mp4_p}: decoded {n_frames} frames at 24 fps (< 48 minimum for 2.0s)")

    return errors


def ensure_assets(assets_dir: Path = DEFAULT_ASSETS, force: bool = False) -> None:
    assets_dir.mkdir(parents=True, exist_ok=True)
    if not force and not verify_assets(assets_dir):
        return

    write_scene_png(assets_dir / "first.png", 512, 288, car_x=512 * 0.14)
    write_scene_png(assets_dir / "last.png", 512, 288, car_x=512 * 0.68)
    write_stereo_wav(assets_dir / "ref_audio.wav", duration_sec=3.042, sample_rate=32000)
    write_reference_mp4(assets_dir / "ref_video.mp4", assets_dir / "ref_audio.wav", width=320, height=192, num_frames=73)

    errs = verify_assets(assets_dir)
    if errs:
        raise RuntimeError("Asset verification failed:\n  - " + "\n  - ".join(errs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--force", action="store_true", help="Regenerate assets even if already valid")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing assets without generating")
    args = parser.parse_args()

    if args.verify_only:
        errs = verify_assets(args.assets_dir)
        if errs:
            raise SystemExit("Invalid assets:\n  - " + "\n  - ".join(errs))
        print(f"Verified all benchmark assets in {args.assets_dir}")
        return

    ensure_assets(args.assets_dir, force=args.force)
    print(f"Prepared and verified benchmark assets in {args.assets_dir}:")
    for name in ("first.png", "last.png", "ref_audio.wav", "ref_video.mp4"):
        p = args.assets_dir / name
        print(f"  - {name:<16} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
