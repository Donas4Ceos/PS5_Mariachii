#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Make a source-only companion to the PS5 ZIP from a reviewed Git revision."""
import argparse
import gzip
import hashlib
import io
import os
import posixpath
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import tempfile

from release_inputs import ReleaseInputs
from standalone_inputs import ARCHIVES as STANDALONE, standalone_inputs
from runtime_sources import ARCHIVES, runtime_sources
from source_notices import SourceNotices, excluded, restore

ROOT = Path(__file__).resolve().parents[1]
TOP = "PS5_Mariachii"
LICHII = "e1965a896c635da36e8e59dc4b2bb1f863859ba5"
RECOMPILER_PATCH = "shader/config/recompiler.patch"
SDK = "88d6e41ec7ee7e76d871ff14cd78b5cc4c8e5989"
BASE_SDK = "a7685ce8e97ce1f8a4f38253a41d54241c9124f1"
VULKAN = "6224e4cb925d7b16d751e4063787b0895d8afa68"
MESA = "25771336e69cad54f8d8a6dacdfa198fd00cf9a9"
COMMON = """alignment.h assert.h bit_field.h common_funcs.h common_types.h
container/unordered_map.h container/unordered_set.h container_hash.h div_ceil.h
hash.h log_classes.inc logging.h polyfill_thread.h scope_exit.h swap.h thread.h
thread_worker.h unique_function.h zbic_compression.cpp zbic_compression.h"""
TREES = (
    ("PS5_Lichii", LICHII, """LICENSE LICENSES externals/stb/stb_image.h
    externals/stb/stb_image_resize.h src/shader_recompiler
    src/video_core/textures/astc.cpp src/video_core/textures/astc.h
    src/video_core/textures/workers.cpp src/video_core/textures/workers.h""".split()
     + ["src/common/" + f for f in COMMON.split()]),
    ("PS5_PayloadSDK", SDK, """LICENSE Makefile.inc platform/src platform/include
    platform/Makefile platform/tools/setup-sdk.sh include host/bin/prospero-clang
    host/bin/prospero-clang++""".split()),
    ("PS5_Vulkan", VULKAN, """LICENSE tooling/native tooling/psbc/ps5-pie-unwind.ld
    tooling/prospero-clang18 tooling/radv/ps5-cross.ini tools/radv-link.sh
    tools/rebuild-libc.sh tools/setup-native-dependencies.sh runtime/README.md
    runtime/libc.prx.sha256 vendor/ps5/sdk/stubs/agc_canary_link_stub.c
    vendor/ps5/sdk/stubs/agc_driver_canary_link_stub.c""".split()),
    ("PS5_Mesa", MESA, """VERSION meson.build meson.options bin include licenses
    docs/license.rst docs/isaspec.rst subprojects/zlib.wrap src/meson.build src/amd src/util src/c11
    src/compiler src/poly src/android_stub src/vulkan src/gtest src/getopt src/virtio
    src/tool src/loader src/mesa/main src/mesa/program src/mesa/glapi src/gallium/include""".split()),
)

# Export only the selected library code. Never copy an entire dependency cache.
BOOST = "assert config container container_hash core describe intrusive move mp11 predef throw_exception unordered"
SNAPSHOTS = {
    "boost/1.92.0": ["LICENSE_1_0.txt"] + [f"libs/{lib}/include/**/*" for lib in BOOST.split()],
    "fmt/12.1.0": ["LICENSE", "include/**/*.h", "src/format.cc", "src/os.cc"],
    "spirv-headers/vulkan-sdk-1.4.341.0": ["LICENSE", "LICENSES/*", "include/spirv/unified1/*.h",
                                             "include/spirv/unified1/spirv.hpp*"],
    "zstd/33618c8": ["LICENSE", "COPYING", "lib/**/*", "build/cmake/**/*"],
    "opus/a3f0ec02b3": ["AUTHORS", "COPYING", "LICENSE_PLEASE_READ.txt", "CMakeLists.txt", "cmake/**/*",
                       "configure.ac", "Makefile.am", "*.mk", "opus.pc.in", "opus.m4", "include/*.h",
                       *[f"{folder}/**/*.{ext}" for folder in ("celt", "silk", "src", "dnn")
                         for ext in ("c", "h")]],
}

# Hash the ordered list of relative file names, NULs and raw file digests.
# A new or missing header should trigger a review before it is redistributed.
SNAPSHOT_DIGESTS = {
    "boost": "a63c61afefdb7ecab2fc14a4e2120885a4477c5095171e17c3ab556eb23d867c",
    "fmt": "fa4c0b23ded400a27a7030a8edcb55afd6db1a287beb33fe8a0f2f8731cc1e28",
    "spirv-headers": "366d6d1021fcc719efc86e6bfd24f5d75c117b5ed5628b0478c281ed6f71ece9",
    "zstd": "76bd16330a2bd0ca45265ec1b012afb1220c54dbeb434d84f8d81df60da46911",
    "opus": "873bb8f7339e551ca185b82a974f6c853c4d3960278fc66ecf03a55c93a03d4a",
}

# Existing downloads can be reused. The release step itself has no network access.
DOWNLOADS = {
    "ffmpeg-9.0.2.tar.xz": "8c3850283eb25fa026482078a04051e0be17347b09ef81a0849bec15a96e002e",
    "dav1d-1.5.4.tar.gz": "a1d5b63d2d38ec9bd03acf643caa51fa22edd1e89c5a109c4807717216bbec07",
    "curl-8.22.0.tar.bz2": "5d956a6a22b3c279f50c421ee5d3c9e9d660cb6f115dcf881b579e952130549c",
    "curl-ca-bundle-50e4b600ae53.crt": "f66dff1bdf8f96060b8177976f8b7d9254bc89bc4db933d769f7384d28480bc9",
    "mbedtls-3.6.7.tar.bz2": "a7e8bcbec0e6f761b4af24f25677626b35f762f68eef79c08677a363212d11f6",
    "freetype-2.14.3.tar.xz": "36bc4f1cc413335368ee656c42afca65c5a3987e8768cc28cf11ba775e785a5f",
    "fribidi-1.0.18.tar.xz": "1de5e8073d035388b71d0b2d452b1da1f8caeea8a7702997b401fe1b6250727f",
    "libpng-1.6.59.tar.xz": "d80dd2a38a37f803cb9b6ac7b14bd6e74ddc3b654780a8380bdf93523fdb4389",
    "bzip2-1.0.8.tar.gz": "ab5a03176ee106d3f0fa90e381da478ddae405918153cca248e682cd0c4a2269",
    "expat-2.11.0.tar.xz": "61e7614b602201c28a189dafee78f5bceaee192bbde46a930752ff09cf5542fa",
    "zlib-1.3.2.tar.gz": "bb329a0a2cd0274d05519d61c667c062e06990d72e125ee2dfa8de64f0119d16",
    "zlib-1.3.1.tar.gz": "9a93b2b7dfdac77ceba5a558a580e74667dd6fede4585b91eefb60f03b72df23",
    "zlib_1.3.1-1_patch.zip": "e79b98eb24a75392009cec6f99ca5cdca9881ff20bfa174e8b8926d5c7a47095",
}


# Unmodified SIL OFL faces for the UI atlas and compressed Arabic font.
FONTS = {
    "NotoSansArabicUI-Medium.ttf": "d8f4ed3443a3822687edd7e7fb73dcc31f594720c69805217ec8f3ceb0ba1e1a",
    "NotoSans-Black.ttf": "5d4d9e0ded710a4603e10afebfce2c2d56fa0d216890e8915511d2a53a004c1c",
    "NotoSans-Bold.ttf": "1df075a380fc7cb898acf64c1f7b3b4dd780de3caa860178bf929de35817a913",
    "NotoSans-Medium.ttf": "635d93d1131d791f2576de90b3bb0f7cdf61929906e8420a61b5f7f8e76420bb",
}


def patched_shader_archive(repo, ref, paths, patch):
    """Export the pinned tree plus Mariachii's edits without writing to the companion checkout."""
    git = ["git", "--no-optional-locks", "-C", repo]
    objects = subprocess.check_output(git + ["rev-parse", "--path-format=absolute", "--git-path",
                                              "objects"], text=True).strip()
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / "index"),
                   GIT_OBJECT_DIRECTORY=tmp, GIT_ALTERNATE_OBJECT_DIRECTORIES=objects)

        def run(*args, **kwargs):
            return subprocess.check_output([*git, *args], env=env, **kwargs)

        run("read-tree", ref)
        run("apply", "--cached", "--whitespace=error-all", "-", input=patch)
        changes = run("diff-index", "--cached", "--name-status", "--no-renames", ref, "--").splitlines()
        if not changes or any(not re.fullmatch(rb"M\tsrc/shader_recompiler/[\w./-]+\.(cpp|h)", c)
                              for c in changes):
            raise ValueError(f"Unexpected paths or operations in {RECOMPILER_PATCH}")
        tree = run("write-tree").strip()
        return run("archive", "--format=tar", tree, "--", *paths)


def git_tree(repo, ref, paths, patch=None):
    if patch is not None:
        data = patched_shader_archive(repo, ref, paths, patch)
    else:
        data = subprocess.check_output(["git", "--no-optional-locks", "-C", repo, "archive",
                                        "--format=tar", ref, "--", *paths])
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        for entry in archive:
            if entry.isfile():
                yield entry.name, archive.extractfile(entry).read(), entry.mode
            elif entry.issym():
                yield entry.name, entry.linkname, entry.mode
            elif not entry.isdir():
                raise ValueError(f"Unexpected Git member {entry.name}")


def project_file(name, data):
    # Personal machine paths and test-console defaults are not public examples.
    if name.endswith((".md", ".py", ".sh")):
        data = re.sub(rb"/home/[^/\s]+/Desktop/PS5_Homebrews/", b"~/projects/", data)
        data = re.sub(rb"\b192\.168\.\d+\.\d+\b", b"192.0.2.1", data)
    return data


def valid_path(name):
    p = PurePosixPath(name)
    return (name and not p.is_absolute() and p.as_posix() == name and
            not {".", "..", ".git", "__pycache__"}.intersection(p.parts) and
            not any(ch in name for ch in "\\\r\n\t\0"))


class SourceTar:
    def __init__(self, out):
        self.out = out
        self.paths = set()
        self.digests = []
        self.links = {}
        self.notices = SourceNotices()
        self.inputs = ReleaseInputs()

    def add(self, path, data, mode=0o644):
        if not valid_path(path) or path in self.paths:
            raise ValueError(f"Unexpected or duplicate path {path!r}")
        self.notices.check(path, data)
        self.paths.add(path)
        info = tarfile.TarInfo(f"{TOP}/{path}")
        if isinstance(data, str):
            # Preserve upstream header aliases only when they stay within their source tree.
            target = posixpath.normpath(posixpath.join(posixpath.dirname(path), data))
            tree = "/".join(path.split("/")[:2]) + "/"
            if (not path.startswith("sources/") or not valid_path(target) or
                    not target.startswith(tree) or data.startswith("/")):
                raise ValueError(f"Unexpected link {path} -> {data}")
            self.inputs.add(path, data)
            self.links[path] = target
            info.type, info.linkname, info.mode = tarfile.SYMTYPE, data, 0o777
            self.out.addfile(info)
            return
        if data.startswith((b"\x7fELF", b"!<arch>\n", b"\x03\x02#\x07")) or path.lower().endswith((
                ".a", ".o", ".so", ".bin", ".prx", ".profdata", ".profraw", ".ppm", ".mframe",
                ".rdc", ".lxtrace", ".nup", ".nro", ".spv")):
            raise ValueError(f"Unexpected build product or capture {path}")
        self.inputs.add(path, data)
        info.mode = 0o755 if mode & 0o111 else 0o644
        info.size = len(data)
        self.out.addfile(info, io.BytesIO(data))
        self.digests.append(f"{hashlib.sha256(data).hexdigest()}  {path}\n")

    def finish(self):
        if any(target not in self.paths or target in self.links for target in self.links.values()):
            raise ValueError("Missing symlink target in source distribution")
        for required in ("LICENSE", "NOTICE.md", "DOWNLOADS.md", "docs/releasing.md", "tools/prepare-source.sh",
                         "tools/build-ports.sh", "tools/build-media.sh", "tools/package_source.py",
                         "tools/package_release.py", "tools/source_notices.py", "tools/runtime_sources.py",
                         "tools/standalone_inputs.py", "sources/hexkyz-zstd/build/single_file_libs/combine.py",
                         "tools/build-runtimes.sh", "sources/PS5_PayloadSDK-base/libcxx.sh", "ui/sources/glyphs.svg",
                         "ui/sources/launcher-logo.png"):
            if required not in self.paths:
                raise ValueError(f"Missing {required}. Check the selected revision.")
        self.notices.finish(self.paths)
        self.inputs.check()
        self.add("SOURCE.sha256", "".join(sorted(self.digests)).encode())


def dependencies(out, root, siblings, downloads, shader_patch):
    for name, ref, paths in TREES:
        patch = shader_patch if name == "PS5_Lichii" else None
        for path, data, mode in git_tree(siblings / name, ref, paths, patch):
            if name == "PS5_Mesa" and ("ci" in PurePosixPath(path).parts or ".gitlab-ci" in path
                                       or path == "bin/people.csv" or path.endswith((".spv", ".png"))):
                continue
            if name == "PS5_Lichii" and ("/backend/glsl/" in path or "/backend/glasm/" in path):
                continue
            destination = f"sources/{name}/{path}"
            if excluded(destination):
                continue
            if destination in out.notices.lines:
                data = restore(destination, data, out.notices.lines[destination])
            out.add(destination, data, mode)

    # The toolchain and the overlay have different Git revisions.
    recipe = ["LICENSE", "libcxx.sh", "host/toolchain/prospero.sh", "host/toolchain/prospero.cmake",
              "host/bin/prospero-cmake", "host/bin/prospero-clang", "host/bin/prospero-clang++",
              "host/bin/prospero-lld"]
    for path, data, mode in git_tree(siblings / "PS5_PayloadSDK", BASE_SDK, recipe):
        out.add(f"sources/PS5_PayloadSDK-base/{path}", data, mode)
    runtime_sources(out, downloads)
    standalone_inputs(out, downloads)

    cpm = siblings / "PS5_Lichii/.cache/cpm"
    for package, patterns in SNAPSHOTS.items():
        src = cpm / package
        digest = hashlib.sha256()
        for f in sorted({f for pattern in patterns for f in src.glob(pattern) if not f.is_dir()}):
            if not f.is_file() or f.is_symlink() or not f.resolve().is_relative_to(src.resolve()):
                raise ValueError(f"Unexpected dependency entry {f}")
            data = f.read_bytes()
            digest.update(str(f.relative_to(src)).encode() + b"\0" + hashlib.sha256(data).digest())
            out.add(f"sources/PS5_Lichii/.cache/cpm/{f.relative_to(cpm)}", data, f.stat().st_mode)
        if digest.hexdigest() != SNAPSHOT_DIGESTS[package.split("/")[0]]:
            raise ValueError(f"Unexpected source snapshot for {package}")
    for font, digest in FONTS.items():
        f = downloads / font
        if not f.exists():
            f = Path("/usr/share/fonts/noto") / font
        data = f.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Supply the original matching {font} in {downloads}")
        out.add("sources/fonts/" + font, data)
    caches = (downloads, root / "build/artwork-http/downloads", siblings / "PS5_Lichii/.deps/downloads",
              siblings / "PS5_Vulkan/.deps/native/zlib", siblings / "PS5_Mesa/subprojects/packagecache",
              siblings / "PS5_Lichii/.deps/radv-pgo-src/subprojects/packagecache")
    for name, digest in DOWNLOADS.items():
        f = next((d / name for d in caches if (d / name).is_file()), None)
        if f is None:
            raise FileNotFoundError(f"Supply {name} in {downloads}. See docs/releasing.md.")
        data = f.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected digest of {f}")
        folder = "PS5_Mesa/subprojects/packagecache/" if name.startswith(("zlib-1.3.1", "zlib_")) else ""
        out.add(f"sources/{folder}{name}", data)


def write_source(destination, root, project, revision, siblings, downloads):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Select a new --output path to preserve {destination}")
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        path = Path(tmp) / "source.tar.gz"
        with gzip.GzipFile(path, mode="wb", mtime=0, compresslevel=6) as stream:
            with tarfile.open(fileobj=stream, mode="w|") as archive:
                out = SourceTar(archive)
                shader_patch = None
                for name, data, mode in project:
                    if not isinstance(data, bytes):
                        raise ValueError(f"Unexpected project link {name}")
                    if name == RECOMPILER_PATCH:
                        shader_patch = data
                    out.add(name, project_file(name, data), mode)
                if not shader_patch:
                    raise ValueError(f"Missing {RECOMPILER_PATCH} in the selected revision")
                dependencies(out, root, siblings, downloads, shader_patch)
                versions = [f"Mariachii {revision}", f"PS5 Payload SDK base v0.45 {BASE_SDK}"]
                versions.extend(f"{name} {ref}" for name, ref, _ in TREES)
                versions.append(f"Mariachii applied {RECOMPILER_PATCH} (2026-12-22, "
                                f"SHA-256 {hashlib.sha256(shader_patch).hexdigest()}) to PS5_Lichii.")
                versions.extend(SNAPSHOTS)
                versions.append("Mariachii exporter (2026-12-19) generalizes example host addresses and local paths.")
                versions.append("Mariachii exporter (2026-12-20) restores PS5_Lichii credits listed in LICENSES/Lichii-history.txt.")
                versions.append("The PS5 build omits the three Gallium-only AMD processing libraries, unused DRM interfaces and legacy RPC services.")
                versions.extend(f"LLVM runtime subset from llvm-project-{v}.src.tar.xz (SHA-256 {h})"
                                for v, h in ARCHIVES.items())
                versions.extend(f"{name} {rev} (archive SHA-256 {digest})"
                                for name, (rev, digest) in STANDALONE.items())
                versions.append("sirit uses the v1.0.5 include layout. The format-specific Zstandard source is built from hexkyz/zstd.")
                versions.append("See NOTICE.md for credits, file-specific terms and relinking.")
                out.add("SOURCE-INPUTS.txt", ("\n".join(versions) + "\n").encode())
                out.finish()
        os.link(path, destination)
    print(f"Exported {len(out.paths)} files to {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist/Mariachii-Source.tar.gz")
    parser.add_argument("--downloads", type=Path, default=ROOT / ".deps/downloads")
    args = parser.parse_args()
    ref = subprocess.check_output(["git", "--no-optional-locks", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()
    write_source(args.output, ROOT, git_tree(ROOT, ref, []), ref, ROOT.parent, args.downloads)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Source export failed. {exc}") from exc
