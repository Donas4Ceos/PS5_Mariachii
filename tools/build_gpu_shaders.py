#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Build the embedded graphics shaders. Default to a read-only, byte-for-byte check."""
import argparse
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# source, destination, array, compiler, Vulkan target, extra flags
GLSL = "glslangValidator"
TEXTURES = "gpu/astc_gpu_shaders.h"
TEST = "gpu/test_shaders.h"
STUDIO = "ui/generated/studio_shaders.h"
UI = "ui/generated/ui_shaders_spv.h"
SHADERS = (
    ("gpu/shaders/astc_decoder.comp", TEXTURES, "kAstcDecoderSpv", GLSL, "1.2", []),
    ("gpu/shaders/bc_encoder.comp", TEXTURES, "kBcEncoderSpv", GLSL, "1.2", ["-Os"]),
    ("gpu/shaders/mesh_ind_prep.comp", "gpu/parallel_recorder_init.cpp", "kMeshIndPrepSpv", GLSL, "1.2", []),
    ("gpu/shaders/mesh_dist_atomic.comp", "gpu/mesh_dist_atomic_spv.h", "kMeshDistAtomicSpv", GLSL, "1.3", ["-Os"]),
    ("gpu/shaders/test.vert", TEST, "kTestVertSpv", "glslc", "1.0", []),
    ("gpu/shaders/test.frag", TEST, "kTestFragSpv", "glslc", "1.0", []),
    ("gpu/indirect_governor.comp", "gpu/indirect_governor_spv.h", "kIndClampSpv", GLSL, "1.2", ["-Os", "-g0"]),
    ("gpu/ssbo_block_hash.comp", "gpu/ssbo_block_hash_spv.h", "kSsboBlockHashSpv", GLSL, "1.2", ["-Os", "-g0"]),
    ("ui/shaders/studio.vert", STUDIO, "kStudioVS", GLSL, "1.2", []),
    ("ui/shaders/studio.frag", STUDIO, "kStudioFS", GLSL, "1.2", []),
    ("ui/shaders/studio_bg.frag", STUDIO, "kStudioBackFS", GLSL, "1.2", []),
    ("ui/shaders/ui_bg.vert", UI, "kUiBgVertSpv", "glslc", "1.3", ["-O"]),
    ("ui/shaders/ui_bg.frag", UI, "kUiBgFragSpv", "glslc", "1.3", ["-O"]),
    ("ui/shaders/ui_quad.vert", UI, "kUiQuadVertSpv", "glslc", "1.3", ["-O"]),
    ("ui/shaders/ui_quad.frag", UI, "kUiQuadFragSpv", "glslc", "1.3", ["-O"]),
)


def build(source, compiler, version, flags):
    env = "vulkan" + version
    cmd = [GLSL, "-V", "--target-env", env] if compiler == GLSL else [compiler, "--target-env=" + env]
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "shader.spv"
        subprocess.run([*cmd, *flags, ROOT / source, "-o", path], check=True)
        subprocess.run(["spirv-val", "--target-env", env, path], check=True)
        return path.read_bytes()


def compare(path, name, compiled, write):
    # One shader lives inside a C++ function. Never regenerate the surrounding file.
    original = path.read_bytes()
    text = original.decode()
    pattern = (rf"\buint32_t {name}\[(?P<size>\d*)\] = \{{\n"
               r"(?P<body>(?:[ \t]+(?:0x[\da-fA-F]+u,? *)+\n)+)[ \t]*\};")
    matches = list(re.finditer(pattern, text))
    if len(matches) != 1:
        raise ValueError(f"Expected one literal array for {name} in {path}")
    match = matches[0]
    body, size = match["body"], match["size"]
    words = [int(w, 16) for w in re.findall(r"0x[\da-fA-F]+", body)]
    if struct.pack(f"<{len(words)}I", *words) == compiled and (not size or int(size) == len(words)):
        return True
    if not write:
        return False
    indent = body[:body.index("0x")]
    fmt = "08X" if name == "kMeshDistAtomicSpv" else "08x"
    new = [f"0x{w:{fmt}}u" for (w,) in struct.iter_unpack("<I", compiled)]
    rows = "".join(indent + ", ".join(new[i:i+8]) + ",\n" for i in range(0, len(new), 8))
    updated = text[:match.start("body")] + rows + text[match.end("body"):]
    if size:
        updated = updated[:match.start("size")] + str(len(new)) + updated[match.end("size"):]
    if path.is_symlink() or path.read_bytes() != original:
        raise ValueError(f"Refusing to overwrite linked or changed file {path}")
    path.write_bytes(updated.encode())
    print(f"Updated {name} in {path.name}")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="check all embedded modules (default)")
    group.add_argument("--write", choices=[row[2] for row in SHADERS], help="rebuild just this array")
    args = parser.parse_args()
    stale = []
    for source, relative, name, *recipe in SHADERS:
        if args.write and args.write != name:
            continue
        if not compare(ROOT / relative, name, build(source, *recipe), args.write):
            stale.append(name)
    if stale:
        sys.exit("Different shader bytes for " + ", ".join(stale) + ". Check tool versions in gpu/shaders/README.md.")
    if not args.write:
        print(f"All {len(SHADERS)} embedded shaders validated and matched byte for byte.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Shader build failed: {exc}")
