# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Select the LLVM runtime sources used by the PS5 release link."""
from hashlib import file_digest, sha256
from pathlib import PurePosixPath
import tarfile

RUNTIMES = "18.1.8"
BUILTINS = "23.1.5"
ARCHIVES = {
    RUNTIMES: "0b58557a6d32ceee97c8d533a59b9212d87e0fc4d2833924eb6c611247db2f2a",
    BUILTINS: "fb50b1eac93ddeb3aa8dab4cfe324dff74f4a9c2bdee6160c9e36188f8d06a6e",
}
BUILTIN_FILES = ("emutls.c", "udivmodti4.c", "udivti3.c", "cpu_model/x86.c")
# Pinned, editable subset after selection. Each entry hashes a relative POSIX
# path, a NUL byte and a raw SHA-256 file digest, in path order.
SUBSETS = {
    RUNTIMES: "d4635c527bb68547af6ab803041d7ce9b75c453817579305dd72acf7fc9b65d8",
    BUILTINS: "e7ba0d5ef6d3f5d1bf2822961c5e9c5e230c099cd7f25da6eb7d4455650a1e8b",
}


def selected(version, path):
    if path in ("LICENSE.TXT", "llvm/LICENSE.TXT"):
        return True
    if version == RUNTIMES:
        if path in ("llvm/CMakeLists.txt", "libcxx/utils/CMakeLists.txt",
                    "libcxx/vendor/llvm/default_assertion_handler.in"):
            return True
        if path.startswith(("cmake/Modules/", "runtimes/", "llvm/cmake/", "llvm/include/llvm/Config/")):
            return True
        lib, _, sub = path.partition("/")
        return lib in ("libcxx", "libcxxabi", "libunwind") and (
            sub in ("LICENSE.TXT", "CREDITS.TXT", "CMakeLists.txt") or
            sub.startswith(("include/", "src/", "cmake/", "modules/")))
    if version == BUILTINS:
        if path in ("compiler-rt/LICENSE.TXT", "compiler-rt/CREDITS.TXT",
                    "compiler-rt/lib/builtins/cpu_model/cpu_model.h"):
            return True
        base = "compiler-rt/lib/builtins/"
        return path.startswith(base) and (path[len(base):] in BUILTIN_FILES or
            ("/" not in path[len(base):] and path.endswith((".h", ".inc"))))
    return False


def verify_subset(version, files):
    digest = sha256()
    for path, content_hash in sorted(files.items()):
        digest.update(path.encode() + b"\0" + content_hash)
    if digest.hexdigest() != SUBSETS[version]:
        raise ValueError(f"Review LLVM {version} runtime sources and notices")


def check_runtime_sources(root):
    for version in ARCHIVES:
        base = root / f"sources/llvm-project-{version}.src"
        files = {}
        for path in base.rglob("*"):
            if path.is_symlink():
                raise ValueError(f"Unexpected LLVM source link {path}")
            if path.is_file():
                files[path.relative_to(base).as_posix()] = sha256(path.read_bytes()).digest()
        verify_subset(version, files)


def runtime_sources(out, downloads):
    for version, expected in ARCHIVES.items():
        folder = f"llvm-project-{version}.src"
        src = downloads / (folder + ".tar.xz")
        if not src.is_file():
            raise FileNotFoundError(f"Supply {src.name} in {downloads}. See docs/releasing.md.")
        with src.open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected LLVM source snapshot {src.name}")
            f.seek(0)
            files = {}
            with tarfile.open(fileobj=f, mode="r|xz") as archive:
                for member in archive:
                    relative = str(PurePosixPath(member.name).relative_to(folder))
                    if member.isdir() or not selected(version, relative):
                        continue
                    if not member.isfile():
                        raise ValueError(f"Unexpected LLVM runtime entry {member.name}")
                    data = archive.extractfile(member).read()
                    files[relative] = sha256(data).digest()
                    out.add(f"sources/{folder}/{relative}", data, member.mode)
            verify_subset(version, files)
