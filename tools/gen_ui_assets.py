#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Generate self-contained C++ headers for PS5_Mariachii's native Vulkan frontend:
  1. ui/generated/ui_shaders_spv.h  (compiled SPIR-V from ui/shaders/*.{vert,frag})
  2. ui/generated/font_atlas.h      (zstd-compressed NotoSans Black 86px + Bold 44px + Medium 26px R8 atlas + glyph metrics)
  3. ui/generated/mariachii_logo.h  (zstd-compressed RGBA8 sticker from ui/sources/launcher-logo.png)
"""
import os, struct, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN_DIR = os.path.join(ROOT, "ui", "generated")
SHADER_DIR = os.path.join(ROOT, "ui", "shaders")
os.makedirs(GEN_DIR, exist_ok=True)


def zstd_compress(raw: bytes) -> bytes:
    proc = subprocess.run(["zstd", "-19", "-c"], input=raw, capture_output=True, check=True)
    return proc.stdout


def fmt_u8_array(name: str, data: bytes) -> str:
    lines = [f"static constexpr uint8_t {name}[{len(data)}] = {{"]
    for i in range(0, len(data), 16):
        chunk = ", ".join(f"0x{b:02x}" for b in data[i : i + 16])
        lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)


def fmt_u32_array(name: str, raw: bytes) -> str:
    words = struct.unpack(f"<{len(raw) // 4}I", raw)
    lines = [f"static constexpr uint32_t {name}[{len(words)}] = {{"]
    for i in range(0, len(words), 8):
        chunk = ", ".join(f"0x{w:08x}u" for w in words[i : i + 8])
        lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)


def build_shaders():
    specs = [
        ("kUiBgVertSpv", "ui_bg.vert"),
        ("kUiBgFragSpv", "ui_bg.frag"),
        ("kUiQuadVertSpv", "ui_quad.vert"),
        ("kUiQuadFragSpv", "ui_quad.frag"),
    ]
    out = [
        "#pragma once",
        "#include <cstdint>",
        "",
        "namespace mariachii::ui::gen {",
        "",
    ]
    for sym, fname in specs:
        src = os.path.join(SHADER_DIR, fname)
        tmp = os.path.join(GEN_DIR, fname + ".spv")
        subprocess.run(["glslc", "-O", "--target-env=vulkan1.3", src, "-o", tmp], check=True)
        with open(tmp, "rb") as f:
            raw = f.read()
        os.remove(tmp)
        out.append(fmt_u32_array(sym, raw))
        out.append("")
        print(f"  shader {fname}: {len(raw)} bytes ({len(raw)//4} words)")
    out.append("} // namespace mariachii::ui::gen\n")
    with open(os.path.join(GEN_DIR, "ui_shaders_spv.h"), "w") as f:
        f.write("\n".join(out))


def build_font_atlas():
    atlas_w, atlas_h = 2048, 1024
    # Keep ASCII at the beginning for the fast path. Local package titles can
    # also contain accents, punctuation, and trademark symbols.
    codes = [*range(32, 127), *range(160, 256)]
    codes += sorted(set(map(ord, "ŒœŠšŸŽž–—‘’“”…™")))
    atlas = Image.new("L", (atlas_w, atlas_h), 0)
    draw = ImageDraw.Draw(atlas)

    font_dir = os.path.join(ROOT, "sources", "fonts")
    if not os.path.isdir(font_dir):
        font_dir = "/usr/share/fonts/noto"
    fonts = [
        ("Bold", os.path.join(font_dir, "NotoSans-Bold.ttf"), 44),
        ("Med", os.path.join(font_dir, "NotoSans-Medium.ttf"), 26),
        ("Display", os.path.join(font_dir, "NotoSans-Black.ttf"), 86),
    ]
    all_glyphs = []
    cx, cy, row_h = 2, 2, 0
    pad = 3

    for label, fpath, px in fonts:
        font = ImageFont.truetype(fpath, px)
        ascent, descent = font.getmetrics()
        glyphs = []
        for code in codes:
            ch = chr(code)
            adv = float(font.getlength(ch))
            bbox = font.getbbox(ch, anchor="ls")  # baseline-aligned
            if bbox is None or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                glyphs.append((0, 0, 0, 0, 0.0, 0.0, adv))
                continue
            gw = bbox[2] - bbox[0]
            gh = bbox[3] - bbox[1]
            if cx + gw + pad >= atlas_w:
                cx = 2
                cy += row_h + pad
                row_h = 0
            if cy + gh + pad >= atlas_h:
                raise RuntimeError(f"Font atlas overflow at {label} char {ch}")
            # Draw with baseline at (cx - bbox[0], cy - bbox[1])
            draw.text((cx - bbox[0], cy - bbox[1]), ch, fill=255, font=font, anchor="ls")
            glyphs.append((cx, cy, cx + gw, cy + gh, float(bbox[0]), float(bbox[1]), adv))
            cx += gw + pad
            row_h = max(row_h, gh)
        all_glyphs.append((label, px, ascent, descent, glyphs))
        # Start next font on a fresh row
        cx = 2
        cy += row_h + pad * 2
        row_h = 0

    raw = atlas.tobytes()
    comp = zstd_compress(raw)
    print(f"  font atlas {atlas_w}x{atlas_h} R8: {len(raw)} -> {len(comp)} bytes (zstd-19)")

    out = [
        "#pragma once",
        "#include <cstdint>",
        "",
        "namespace mariachii::ui::gen {",
        "",
        f"static constexpr uint32_t kFontAtlasW = {atlas_w};",
        f"static constexpr uint32_t kFontAtlasH = {atlas_h};",
        f"static constexpr uint32_t kFontAtlasRawBytes = {len(raw)};",
        "",
        "struct BakedGlyph {",
        "    uint16_t x0, y0, x1, y1;",
        "    float xoff, yoff, advance;",
        "};",
        "",
    ]
    out.append("static constexpr uint16_t kFontCodepoints[] = {")
    for i in range(0, len(codes), 16):
        out.append("    " + ", ".join(str(c) for c in codes[i : i + 16]) + ",")
    out.append("};")
    for label, px, ascent, descent, glyphs in all_glyphs:
        out.append(f"static constexpr float kFont{label}Px = {px}.0f;")
        out.append(f"static constexpr float kFont{label}Ascent = {ascent}.0f;")
        out.append(f"static constexpr float kFont{label}LineH = {ascent + descent}.0f;")
        out.append(f"static constexpr BakedGlyph kFont{label}Glyphs[{len(glyphs)}] = {{")
        for x0, y0, x1, y1, xo, yo, adv in glyphs:
            out.append(f"    {{{x0}u, {y0}u, {x1}u, {y1}u, {xo:.2f}f, {yo:.2f}f, {adv:.2f}f}},")
        out.append("};")
        out.append("")
    out.append(fmt_u8_array("kFontAtlasZstd", comp))
    out.append("")
    out.append("} // namespace mariachii::ui::gen\n")
    with open(os.path.join(GEN_DIR, "font_atlas.h"), "w") as f:
        f.write("\n".join(out))


def build_logo():
    # The in-app sticker is intentionally independent of the current console icon.
    src = os.path.join(ROOT, "ui", "sources", "launcher-logo.png")
    im = Image.open(src).convert("RGBA")
    # Remove the solid dark #121218 background via corner flood-fill so the white sticker floats cleanly!
    arr = np.array(im, dtype=np.uint8)
    h, w, _ = arr.shape
    bg = arr[0, 0, :3].astype(np.int32)
    dist = np.abs(arr[:, :, :3].astype(np.int32) - bg).max(axis=2)
    # BFS flood fill from all 4 edges for pixels close to the dark canvas background
    visited = np.zeros((h, w), dtype=bool)
    q = []
    for x in range(w):
        if dist[0, x] < 24:
            visited[0, x] = True; q.append((0, x))
        if dist[h - 1, x] < 24:
            visited[h - 1, x] = True; q.append((h - 1, x))
    for y in range(h):
        if dist[y, 0] < 24 and not visited[y, 0]:
            visited[y, 0] = True; q.append((y, 0))
        if dist[y, w - 1] < 24 and not visited[y, w - 1]:
            visited[y, w - 1] = True; q.append((y, w - 1))
    qi = 0
    while qi < len(q):
        cy, cx = q[qi]; qi += 1
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and dist[ny, nx] < 28:
                visited[ny, nx] = True
                q.append((ny, nx))
    arr[visited, 3] = 0
    # Soft feather 1px edge next to background
    im_clean = Image.fromarray(arr, "RGBA")
    # Crop tightly to non-transparent bounding box with small padding
    bbox = im_clean.getbbox()
    if bbox:
        im_clean = im_clean.crop(bbox)
    # Preserve the source proportions at the standard texture width.
    target_w = 256
    target_h = max(64, int(round(im_clean.height * (target_w / im_clean.width))))
    im_clean = im_clean.resize((target_w, target_h), Image.Resampling.LANCZOS)
    raw = im_clean.tobytes()
    comp = zstd_compress(raw)
    print(f"  Mariachii logo {target_w}x{target_h} RGBA8: {len(raw)} -> {len(comp)} bytes (zstd-19)")

    out = [
        "#pragma once",
        "#include <cstdint>",
        "",
        "namespace mariachii::ui::gen {",
        "",
        f"static constexpr uint32_t kMariachiiLogoW = {target_w};",
        f"static constexpr uint32_t kMariachiiLogoH = {target_h};",
        f"static constexpr uint32_t kMariachiiLogoRawBytes = {len(raw)};",
        "",
        fmt_u8_array("kMariachiiLogoZstd", comp),
        "",
        "} // namespace mariachii::ui::gen\n",
    ]
    with open(os.path.join(GEN_DIR, "mariachii_logo.h"), "w") as f:
        f.write("\n".join(out))


if __name__ == "__main__":
    build_shaders()
    build_font_atlas()
    build_logo()
    print("Generated all Mariachii UI assets cleanly!")
