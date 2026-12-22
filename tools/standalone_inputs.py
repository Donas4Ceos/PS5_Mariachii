# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Export the original, editable inputs for sirit and the format-specific Zstandard library."""
from hashlib import file_digest, sha256
from pathlib import PurePosixPath
import tarfile

SIRIT = "db1f1e8ab5e5c0ffd720f6d18f253978c37fb225"
ZSTD = "02a8f10c6f4acfcfba2e31e034fbae9f07938f96"
# Keep the existing include layout used by both host and console builds.
SIRIT_ROOT = "sources/PS5_Lichii/.cache/cpm/sirit/v1.0.5"
ZSTD_ROOT = "sources/hexkyz-zstd"
ARCHIVES = {
    "eden-emulator/sirit": (SIRIT, "6f987707c5a59d79d5e59d27bf87beb4b3d2f99a1b5132cb542b759064aa7833"),
    "hexkyz/zstd": (ZSTD, "2c8572f92870e5ccace85d6fbe045f42e124de20990745e5faf06de8a9a9be4f"),
}
SIRIT_FILES = "2c8b12d148dbae1bab67a49490dbeb6af37fb984f15831482c9d33ac124aa316"
ZSTD_OUTPUT = "6f8e89a93f760ab2e9e48f8bbac766e254aa748a343e495eaa896ac441772e1f"


def selected(repo, path):
    if repo == "eden-emulator/sirit":
        return (path == "LICENSE.txt" or (path.startswith("include/") and path.endswith(".h"))
                or (path.startswith("src/") and path.endswith((".cpp", ".h"))))
    if repo == "hexkyz/zstd":
        return (path in ("LICENSE", "COPYING", "build/single_file_libs/combine.py",
                         "build/single_file_libs/zstd-in.c", "lib/zdict.h", "lib/zstd.h", "lib/zstd_errors.h",
                         "lib/legacy/zstd_legacy.h")
                or (path.startswith(("lib/common/", "lib/compress/", "lib/decompress/", "lib/dictBuilder/"))
                    and path.endswith((".c", ".h"))))
    raise ValueError(f"Unreviewed input {repo}")


def standalone_inputs(out, downloads):
    for repo, (rev, expected) in ARCHIVES.items():
        name = f"{repo.split('/')[1]}-{rev}"
        path = downloads / (name + ".tar.gz")
        root = SIRIT_ROOT if rev == SIRIT else ZSTD_ROOT
        with path.open("rb") as raw:
            if file_digest(raw, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected archive for {repo} at {rev}")
            raw.seek(0)
            with tarfile.open(fileobj=raw, mode="r:gz") as archive:
                if archive.pax_headers.get("comment") != rev:
                    raise ValueError(f"Missing original revision for {repo}")
                files = {}
                for entry in archive:
                    rel = entry.name.removeprefix(name + "/")
                    if rel == entry.name or not selected(repo, rel):
                        continue
                    if not entry.isreg() or rel in files:
                        raise ValueError(f"Unexpected {repo} entry {rel}")
                    files[rel] = archive.extractfile(entry).read()
        digest = sha256()
        for rel in sorted(files, key=PurePosixPath):
            data = files[rel]
            if rev == SIRIT and rel != "LICENSE.txt":
                if data and b"3-Clause BSD License" not in data[:512]:
                    raise ValueError(f"Check sirit notice in {rel}")
                digest.update(rel.encode() + b"\0" + sha256(data).digest())
            out.add(f"{root}/{rel}", data)
        if rev == SIRIT and digest.hexdigest() != SIRIT_FILES:
            raise ValueError("Review changed sirit compiler inputs")


def check_standalone_build(root):
    combined = root / "build/ps5-public/hexkyz-zstd/zstd.c"
    if sha256(combined.read_bytes()).hexdigest() != ZSTD_OUTPUT:
        raise ValueError("Review the format-specific Zstandard sources and generated translation unit")
    for source, notice in ((f"{SIRIT_ROOT}/LICENSE.txt", "BSD-3-Clause.txt"),
                           (f"{ZSTD_ROOT}/LICENSE", "Zstandard.txt")):
        text = (root / source).read_bytes().strip()
        if not text or text not in (root / "LICENSES" / notice).read_bytes():
            raise ValueError(f"Missing upstream notice in {notice}")
