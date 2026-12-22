#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Build Mariachii Sans from the Medium source in sources/fonts (fontTools and zstd)."""

import argparse
import hashlib
import io
from pathlib import Path
import subprocess

from fontTools.pens.reverseContourPen import ReverseContourPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont

ORIGINAL = "635d93d1131d791f2576de90b3bb0f7cdf61929906e8420a61b5f7f8e76420bb"


def box(pen, x, y, w, h, r):
    # Clockwise contour, with two quadratic arcs per corner.
    a, b = w / 2, h / 2
    pen.moveTo((x - a, y + b - r))
    for cx, cy, u, v in ((x-a+r, y+b-r, -r, 0), (x+a-r, y+b-r, 0, r),
                         (x+a-r, y-b+r, r, 0), (x-a+r, y-b+r, 0, -r)):
        if (v and a != r) or (u > 0 and b != r):
            pen.lineTo((cx+u, cy+v))
        k = 0.414214
        pen.qCurveTo((cx+u+k*v, cy+v-k*u), (cx+k*u+v, cy+k*v-u), (cx+v, cy-u))
    pen.closePath()


def label(pen, font, text, x, y, limit):
    if text in "↑↓←→":
        dx, dy = [(0, 1), (0, -1), (-1, 0), (1, 0)]["↑↓←→".index(text)]
        points = [(-69, -223), (-69, 39), (-211, 39), (0, 241), (211, 39), (69, 39), (69, -223)]
        for i, (a, b) in enumerate(points):
            (pen.lineTo if i else pen.moveTo)((x + a*dy + b*dx, y - a*dx + b*dy))
        pen.closePath()
        return
    cmap, glyf = font.getBestCmap(), font["glyf"]
    chars = [glyf[cmap[ord(ch)]] for ch in text]
    width = sum(g.xMax - g.xMin for g in chars) + (len(chars)-1)*97
    scale = min(limit / width, 0.64)
    left = x - width * scale / 2
    for g in chars:
        drawing = TransformPen(pen, (scale, 0, 0, scale, left - scale*g.xMin,
                                     y - scale*(g.yMin + g.yMax)/2))
        g.draw(drawing, glyf)
        left += (g.xMax - g.xMin + 97)*scale


def button(font, text, filled, width, radius, limit=460):
    pen = TTGlyphPen(None)
    reverse = ReverseContourPen(pen)
    x, y = width / 2, 356
    box(pen, x, y, width-88, 872, radius)
    if not filled:
        box(reverse, x, y, width-228, 732, radius-70)
    label(reverse if filled else pen, font, text, x, y, limit)
    return pen.glyph(), width


def cluster(active):
    pen = TTGlyphPen(None)
    for i, (x, y) in enumerate(((805, 356), (510, 61), (510, 651), (215, 356))):
        box(pen, x, y, 364, 364, 182)
        if i not in active:
            box(ReverseContourPen(pen), x, y, 232, 232, 116)
    return pen.glyph(), 1020


def dpad(active, filled):
    pen = TTGlyphPen(None)
    reverse = ReverseContourPen(pen)
    for target, a, b in [(pen, 451, 161)] + ([] if filled else [(reverse, 389, 99)]):
        for i, (x, y) in enumerate(((-b, a), (b, a), (b, b), (a, b), (a, -b), (b, -b),
                                    (b, -a), (-b, -a), (-b, -b), (-a, -b), (-a, b), (-b, b))):
            (target.lineTo if i else target.moveTo)((510+x, 356+y))
        target.closePath()
    for direction in active:
        dx, dy = ((0, 1), (0, -1), (-1, 0), (1, 0))[direction]
        target = TransformPen(reverse if filled else pen, (0.32, 0, 0, 0.32, 510+dx*265, 356+dy*265))
        label(target, None, "↑↓←→"[direction], 0, 0, 0)
    return pen.glyph(), 1020


def symbols(font):
    # Public input assignments, no firmware font data:
    # https://gist.github.com/offalynne/74445027027fc8dd0e789ba42f143470
    for base, filled in ((0xE0A0, False), (0xE0E0, True)):
        for i, code in enumerate(("A", "B", "X", "Y", "L", "R", "ZL", "ZR", "SL", "SR")):
            width = 960 if i < 4 else 1100 if i < 6 else 1320
            yield base+i, button(font, code, filled, width, 436 if i < 4 else 190, width-500)
        for i, arrow in enumerate("↑↓←→"):
            yield (0xE0EB if filled else 0xE0AF)+i, button(font, arrow, filled, 960, 436)
        for i, code in enumerate(("+", "−", "+", "−")):
            yield (0xE0EF if filled else 0xE0B3)+i, button(font, code, filled, 960, 436)
        for i, code in enumerate(("•", "L", "R", "↓", "L", "R")):
            yield (0xE100 if filled else 0xE0C0)+i, button(font, code, filled, 960, 436)
        for i, active in enumerate(((), (0,), (1,), (2,), (3,), (0, 1), (2, 3))):
            yield (0xE110 if filled else 0xE0D0)+i, dpad(active, filled)
    for i, active in enumerate(((), (0,), (1,), (2,), (3,))):
        yield 0xE0AA+i, cluster(active)
    for code, active in ((0xE0EA, range(4)), (0xE0CB, (0, 3)), (0xE0CE, (1, 2))):
        yield code, cluster(active)


def generate(source):
    if hashlib.sha256(source).hexdigest() != ORIGINAL:
        raise ValueError("Expected the unmodified Noto Sans Medium 2.015 from the source package")
    font = TTFont(io.BytesIO(source), recalcTimestamp=False)
    names = {1: "Mariachii Sans", 2: "Regular", 3: "Mariachii Sans 1.0", 4: "Mariachii Sans",
             6: "MariachiiSans", 16: "Mariachii Sans", 17: "Regular"}
    for record in font["name"].names:
        if record.nameID in names:
            record.string = names[record.nameID].encode(record.getEncoding())
    for code, (glyph, advance) in symbols(font):
        name = f"uni{code:04X}"
        glyph.recalcBounds(font["glyf"])
        font["glyf"][name] = glyph
        font["hmtx"][name] = (advance, glyph.xMin)
        for table in font["cmap"].tables:
            if table.isUnicode() and table.format in (4, 12):
                if code in table.cmap and table.cmap[code] != name:
                    raise ValueError(f"Existing mapping for {name}")
                table.cmap[code] = name
    output = io.BytesIO()
    font.save(output)
    return output.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("medium", type=Path)
    parser.add_argument("out", type=Path)
    options = parser.parse_args()
    result = generate(options.medium.read_bytes())
    # Both consumers check the declared size before allocating the output.
    options.out.write_bytes(subprocess.run(["zstd", "-q", "-19", "-c", f"--stream-size={len(result)}"], input=result,
                                           check=True, stdout=subprocess.PIPE).stdout)
