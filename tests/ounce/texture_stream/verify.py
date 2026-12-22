#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: MIT
"""Check a texture_stream --ctest screenshot using the guest's procedural scene."""
import argparse
from collections import Counter
import math
from pathlib import Path
import re

from PIL import Image


PALETTE = ((224, 32, 48), (32, 208, 64), (32, 80, 224), (224, 192, 32))


def check_log(path, frame, tiles, dense, cube_mip, length):
    log = path.read_text(errors="replace")
    if re.search(r"Validation Error|VUID-|run-nro: FAIL", log):
        raise ValueError("host or Vulkan validation failed")
    if not re.search(rf"run-nro: PASS .* presents={frame}\b", log):
        raise ValueError(f"missing successful host result for {frame} presents")
    pattern = r"nx2:vi2: Present #(\d+) \| passes=(\d+) draws=(\d+) macros=(\d+)"
    samples = [tuple(map(int, match)) for match in re.findall(pattern, log)]
    # Present summaries cover 1–10, then every 30th present. The longest
    # --ctest sequence ends before the first 30-frame boundary.
    if [s[0] for s in samples] != list(range(1, min(frame, 10) + 1)):
        raise ValueError("missing, duplicate or out-of-order present summaries")
    expected_draws = tiles * (49 if dense else 3)
    for seq, passes, draws, macros in samples:
        # The explicit LOD variant clears mip 0 magenta on each new resource set.
        expected_passes = tiles + 1 + int(cube_mip and (seq - 1) % length == 0)
        if passes != expected_passes or draws != expected_draws:
            raise ValueError(f"unexpected work at present {seq}, {passes} passes, {draws} draws")
        if dense and tiles == 192 and not 45000 <= macros <= 65000:
            raise ValueError(f"MME count outside dense target at present {seq}, got {macros}")
    histogram = dict(sorted(Counter(s[3] for s in samples).items()))
    print(f"{len(samples)}/{frame} sampled, {sorted({s[1] for s in samples})} passes, {expected_draws} draws, "
          f"MME calls to sample count {histogram}")


def probes(tile, tiles, frame, scene_length, blocks, stripes, dense, first_layer=0):
    scene = frame // scene_length
    angle = frame * math.pi / 4 + (tile % 2) * math.pi
    c, s = math.cos(angle), math.sin(angle)

    for foreground in (False, True):
        layer = (tile + scene + (0 if foreground else 2)) % 4

        def material(source):
            uploaded = frame if tiles == 4 else max(scene * scene_length, frame - (source + frame) % 4)
            phase = uploaded + 2 * scene
            return PALETTE[(layer + phase) % 4], ((phase + source + layer + first_layer) % blocks + 0.5) / blocks

        def place(u, v):
            if not foreground:
                return u, v
            # Transform in texture space before scaling the tile to the screen.
            x, y = 0.51 * (u - 0.5), 0.51 * (v - 0.5)
            return 0.5 + 0.145 * c + x * c - y * s, 0.5 + 0.085 * s + x * s + y * c

        # Check the overdrawn background corners and the moving foreground
        # extremities. Pick rows away from this layer's horizontal stripe.
        if dense:
            for col in range(6) if foreground else (0, 5):
                for row in range(4) if foreground else (0, 3):
                    patch = col + row * 6 + (0 if foreground else 24)
                    rgb, stripe = material((tile + patch) % tiles)
                    u, v = (col + 0.5) / 6, (row + 0.5) / 4
                    y = v + (0.06 if v > stripe else -0.06)
                    yield f"patch {patch}", place(u, y), rgb
            continue
        rgb, stripe = material(tile)
        border = 0.15 if foreground else 0.075
        for u in (border, 1 - border):
            for v in (border, 1 - border):
                near = v + (0.10 if v < 0.5 else -0.10)
                row = max((v, near), key=lambda y: abs(y - stripe))
                yield "foreground" if foreground else "background", place(u, row), rgb
        if stripes and foreground:
            yield "horizontal stripe", place(0.25, stripe), rgb
            yield "vertical stripe", place(0.5 + 0.5 / blocks, 0.75), rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--log", type=Path, help="also check one host run's work counts and validation")
    parser.add_argument("--grid", help="columns x rows, e.g. 3x2 for any cube variant")
    parser.add_argument("--cube-mip", action="store_true")
    parser.add_argument("--stress", action="store_true")
    parser.add_argument("--wide-array", action="store_true")
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--frame", type=int, help="one-based present index, defaults to final frame")
    args = parser.parse_args()
    grid = args.grid or ("16x12" if args.stress or args.dense else "2x2")
    try:
        cols, rows = map(int, grid.split("x"))
        if min(cols, rows) <= 0 or cols * rows > 192:
            raise ValueError
    except ValueError:
        parser.error("expected a positive grid with at most 192 tiles")
    length, blocks = (8, 128) if args.stress else (3, 288 if args.wide_array else 32)
    frame = args.frame if args.frame is not None else length * 3
    if not 1 <= frame <= length * 3:
        parser.error("frame outside --ctest sequence")
    if args.log:
        try:
            check_log(args.log, frame, cols * rows, args.dense, args.cube_mip, length)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    with Image.open(args.image) as image:
        pixels = image.convert("RGB")
    width, height = pixels.size
    edge = min(width / cols, height / rows)
    if edge < 80:
        parser.error("need at least 80 output pixels per tile in each dimension")
    # A one-block stripe can be subpixel after composition and display scaling.
    stripes = not args.dense and edge * 0.51 / blocks >= 8
    checked = failures = bad_tiles = 0
    for tile in range(cols * rows):
        row, col = divmod(tile, cols)
        before = failures
        for kind, (u, v), expected in probes(tile, cols * rows, frame - 1, length, blocks, stripes, args.dense,
                                                   first_layer=172 if args.wide_array else 0):
            x, y = int((col + u) * width / cols), int((row + v) * height / rows)
            actual = pixels.getpixel((x, y))
            if kind.endswith("stripe"):
                # Resampling can blend a narrow stripe with the adjacent
                # material. Require at least half the authored contrast,
                # preserving the same hue across all three channels.
                scale = min(0.75, max(128 / 257, max(actual) / max(expected)))
                expected = tuple(round(channel * scale) for channel in expected)
            checked += 1
            if any(abs(a - b) > 6 for a, b in zip(actual, expected)):
                if failures < 8:
                    print(f"tile {tile} {kind} ({x},{y}) expected {expected}, got {actual}")
                failures += 1
        bad_tiles += failures != before
    stripe_status = "checked" if stripes else "excluded in dense mode" if args.dense else "too small"
    print(f"frame {frame}, {grid}, {bad_tiles}/{cols * rows} tiles failed, "
          f"{failures}/{checked} probes failed, stripes {stripe_status}")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
