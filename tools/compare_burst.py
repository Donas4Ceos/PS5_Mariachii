#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Measure adjacent and even/odd RGB differences in a numbered TCP burst."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def temporal_changes(region, threshold):
    """Flag candidate one-frame reversals and persistent two-frame oscillation."""
    delta = np.abs(np.diff(region, axis=0)).max(axis=-1)
    changes = (delta > threshold).sum(axis=1)
    if len(region) < 4:
        return changes, None, None
    # The neighbors must agree. Edges sweeping through a pixel usually have
    # only one large step, or keep moving between the two outer samples.
    returned = np.abs(region[2:] - region[:-2]).max(axis=-1) <= threshold // 4
    reversals = (delta[1:] > threshold) & (delta[:-1] > threshold) & returned
    persistent = reversals.all(axis=0)
    return changes, reversals.sum(axis=1), persistent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--threshold", type=int, default=32)
    parser.add_argument("--region", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"))
    parser.add_argument("--exclude", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"))
    args = parser.parse_args()
    files = sorted(args.directory.glob("frame_*.png"), key=lambda p: int(p.stem[6:]))
    ids = [int(p.stem[6:]) for p in files]
    if len(ids) < 2 or len(ids) % 2 or ids != list(range(ids[0], ids[0] + len(ids))):
        parser.error("need an even number of consecutive frame IDs")
    if not 0 <= args.threshold <= 255:
        parser.error("threshold must be in 0..255")
    frames = []
    for path in files:
        with Image.open(path) as im:
            frames.append(np.asarray(im.convert("RGB"), dtype=np.int16))
    pixels = np.stack(frames)
    height, width = pixels.shape[1:3]
    mask = np.zeros((height, width), dtype=bool)
    for box, include in [(args.region or (0, 0, width, height), True), (args.exclude, False)]:
        if box is None:
            continue
        x, y, w, h = box
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > width or y + h > height:
            parser.error("rectangle outside frame")
        mask[y:y+h, x:x+w] = include
    if not mask.any():
        parser.error("empty measurement region")
    region = pixels[:, mask]
    changes, reversals, persistent = temporal_changes(region, args.threshold)
    alternating = np.abs(region[::2].mean(axis=0) - region[1::2].mean(axis=0)).max(axis=-1)
    print(f"frames {ids[0]}..{ids[-1]}, {mask.sum()} pixels, threshold >{args.threshold}")
    print(f"peak adjacent changes {changes.max()}, even/odd mean changes {(alternating > args.threshold).sum()}")
    identical = [ids[i + 1] for i in np.flatnonzero((region[1:] == region[:-1]).all(axis=(1, 2)))]
    print(f"identical to preceding frame in region: {identical}")
    if reversals is not None:
        print(f"peak reversals {reversals.max()} at frame {ids[1 + np.argmax(reversals)]}, "
              f"persistent alternating pixels {persistent.sum()}")
        if persistent.any():
            y, x = np.nonzero(mask)
            print(f"alternating bounds ({x[persistent].min()}, {y[persistent].min()}).."
                  f"({x[persistent].max()}, {y[persistent].max()})")


if __name__ == "__main__":
    main()
