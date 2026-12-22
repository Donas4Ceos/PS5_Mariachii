#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Build a matching source and PS5 ZIP pair locally from a trusted source archive."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile

from package_homebrew import ARCHIVE, MEMBERS, RUNTIME, SOURCES, TITLE
from package_source import DOWNLOADS, TOP
from release_inputs import check_release_tree
from runtime_sources import BUILTIN_FILES, check_runtime_sources
from source_notices import check_source_tree
from standalone_inputs import check_standalone_build

# Review the source path and binary notices when the linker starts using a new library.
LIBRARIES = set("""avcodec avutil bz2 c++ c++abi clang_rt.builtins-x86_64 curl dav1d expat
fmt freetype fribidi mbedcrypto mbedtls mbedx509 minizip opus png16 ps5platform shader_recompiler
sirit swscale unwind vulkan_radeon.ps5 zstd""".split())
BINARY = f"{TITLE}.zip"
SOURCE = "Mariachii-Source.tar.gz"
MEDIA = {"avcodec", "avutil", "swscale", "dav1d"}
# These hashes apply to the reference pair builder only. Private relinks may
# substitute the SDK and compiler objects as documented in docs/releasing.md.
RUNTIME_LIBS = {
    "libc++.a": "b8737e6bd1be50dcd8a79efe1747c63171cd6c93a9d1d93f4aafe23d1335e2c4",
    "libc++abi.a": "74eab105ded284d755d2ec16aeedfcc55e1956c39f8906ad52bb1533b5c2757c",
    "libunwind.a": "0e7f2f52b269889a520325cccfe0f04191dc78217c5f8a1f39765aeac2dc12f9",
    "libclang_rt.builtins-x86_64.a": "6c59653355e9daef762cf379559c04d4487c9c7498d1135423a80c3f3f201a53",
}


def check_link_map(text):
    found = set(re.findall(r"(?:^|[/\s])lib([^/\s()]+)\.a\(", text, re.MULTILINE))
    if found != LIBRARIES:
        raise ValueError(f"Review changed dependencies and notices. Added {sorted(found - LIBRARIES)}, "
                         f"missing {sorted(LIBRARIES - found)}")


def check_media(root, settings, link_map):
    # The pair must be built from the libraries whose sources and config we review.
    # A developer can still use a separate prefix for a private relink.
    prefix = root / "build/media/install"
    if f"MARIACHII_FFMPEG_PREFIX:PATH={prefix}" not in settings:
        raise ValueError("Unexpected media prefix for a release pair")
    pattern = r"(?<!\S)(\S*lib(?:avcodec|avutil|swscale|dav1d)\.a)\("
    linked = {Path(path) for path in re.findall(pattern, link_map)}
    expected = {prefix / f"lib/lib{name}.a" for name in MEDIA}
    if linked != expected:
        raise ValueError("Release media archives differ from the reviewed prefix")
    config = (root / "build/media/ffmpeg-build/config.h").read_text().splitlines()
    for option in ("GPL", "VERSION3", "NONFREE"):
        if f"#define CONFIG_{option} 0" not in config:
            raise ValueError(f"Review the FFmpeg configuration and license for {option}")


def check_runtime_link(link_map):
    names = "|".join(map(re.escape, RUNTIME_LIBS))
    matches = re.findall(rf"(?<!\S)(\S*/(?:{names}))\(([^)]+)\)", link_map)
    archives = {Path(filename) for filename, _ in matches}
    if len(archives) != len(RUNTIME_LIBS) or {p.name for p in archives} != RUNTIME_LIBS.keys():
        raise ValueError("Missing or mixed runtime libraries in release link")
    builtins = {unit for filename, unit in matches if filename.endswith("/libclang_rt.builtins-x86_64.a")}
    if builtins != {Path(src).name + ".o" for src in BUILTIN_FILES}:
        raise ValueError(f"Review the compiler-rt source selection for {sorted(builtins)}")
    for path in archives:
        if hashlib.sha256(path.read_bytes()).hexdigest() != RUNTIME_LIBS[path.name]:
            raise ValueError(f"Review the runtime sources and notices for {path.name} before release")


def check_recording_paths(executable):
    for name in (b"record_inputs.flag", b"recorded_script.txt", b"capture.flag", b"burst.flag", b"pass_dump.flag",
                 b"crop_f%", b"shot_%", b"ui_check_%", b"ui_preview.ppm", b"ui_export_", b"ui_05_loader.ppm"):
        if b"/data/mariachii/" + name in executable:
            raise ValueError(f"Developer recording path in public executable: {name.decode()}")


def check_staged_inputs(root):
    # Source-backed entries have already been verified against the extracted
    # archive. The rest come from the link or the source preparation steps.
    generated = {
        "ui/ca-bundle.crt": DOWNLOADS["curl-ca-bundle-50e4b600ae53.crt"],
        "ui/LICENSE-artwork-tools.txt": "84eb9ae4a76a57e8e3097488181318fc14ee440bbcdada2b6ba7ca5e204047ba",
        "sce_module/libc.prx": (root / "sources/PS5_Vulkan/runtime/libc.prx.sha256").read_text().split()[0],
    }
    if set(RUNTIME) != generated.keys() | {"eboot.bin"} or set(MEMBERS) != SOURCES.keys() | set(RUNTIME):
        raise ValueError("Review the new runtime entries and their corresponding source")
    for name, digest in generated.items():
        if hashlib.sha256((root / "dist" / TITLE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Review generated release file {name}")


def check_public_build(root):
    build = root / "build/ps5-public"
    settings = (build / "CMakeCache.txt").read_text().splitlines()
    if "MARIACHII_PUBLIC_BUILD:BOOL=1" not in settings or "MARIACHII_PGO_MODE:STRING=off" not in settings:
        raise ValueError("Expected a standalone public build without a private profile")
    link_map = (build / "bin/link/llvm-pie.map").read_text()
    check_link_map(link_map)
    check_media(root, settings, link_map)
    check_runtime_link(link_map)
    check_standalone_build(root)
    check_staged_inputs(root)
    binary = build / "bin/mariachii-ps5"
    symbols = subprocess.check_output(["llvm-nm", "-C", binary])
    if b"DebugServer::Start(" in symbols:
        raise ValueError("The developer listener is still linked")
    stamp = (root / "dist" / TITLE / ".mariachii_sha").read_text().strip()
    executable = binary.read_bytes()
    check_recording_paths(executable)
    if stamp != hashlib.sha256(executable).hexdigest():
        raise ValueError("The staged build does not match the public executable")


def package(source, dest, sdk_archive, jobs):
    if dest.exists():
        raise FileExistsError(f"Choose a new directory to preserve {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp)
        pair = work / "pair"
        pair.mkdir()
        shutil.copyfile(source, pair / SOURCE)
        with tarfile.open(pair / SOURCE, "r:gz") as archive:
            archive.extractall(work / "build", filter="data")
        root = work / "build" / TOP
        if (root / "build").exists() or (root / "dist").exists():
            raise ValueError("Build outputs in source archive")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("PS5_", "MARIACHII_"))}
        env.update(JOBS=str(jobs), CCACHE_DIR=str(work / "ccache"), MARIACHII_PUBLIC_BUILD="1")
        env.pop("MEDIA_ARCHIVES", None)

        def run(*argv):
            subprocess.run(argv, cwd=root, env=env, check=True)

        run("sha256sum", "--check", "--quiet", "SOURCE.sha256")
        check_release_tree(root)
        check_source_tree(root)
        check_runtime_sources(root)
        if sdk_archive:
            shutil.copyfile(sdk_archive, root / "sources/ps5-payload-sdk.zip")
        run("./tools/prepare-source.sh")
        run("./tools/build-media.sh", "--prepare")
        run("./tools/build-media.sh", "--build")
        run("./tools/build.sh", f"-j{jobs}")
        run("python3", "-B", "tools/package_homebrew.py", "--check")
        check_public_build(root)
        run("sha256sum", "--check", "--quiet", "SOURCE.sha256")
        shutil.copyfile(root / "dist" / ARCHIVE.name, pair / BINARY)
        sums = subprocess.check_output(["sha256sum", BINARY, SOURCE], cwd=pair)
        (pair / "SHA256SUMS").write_bytes(sums)
        subprocess.run(["sha256sum", "--check", "SHA256SUMS"], cwd=pair, check=True)
        pair.rename(dest)
        print(f"Local release pair verified in {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Trusted source archive from tools/package_source.py")
    parser.add_argument("output", type=Path, help="New directory for the ZIP, matching source and SHA256SUMS")
    parser.add_argument("--sdk-archive", type=Path, help="Optional local copy of the original v0.45 SDK ZIP")
    parser.add_argument("-j", "--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("Select at least one build job")
    try:
        package(args.source, args.output.resolve(), args.sdk_archive, args.jobs)
    except (OSError, ValueError, subprocess.CalledProcessError, tarfile.TarError) as exc:
        raise SystemExit(f"Release build failed. {exc}") from exc
