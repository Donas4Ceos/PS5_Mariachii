# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Detect changed release inputs. The checks apply to publishing, never to private relinks."""
from collections import defaultdict
from hashlib import sha256
import os
from pathlib import Path, PurePosixPath
import re

MANIFEST = "tools/release-inputs.tsv"
# A direct source file may change between versions. A new path, asset, shader,
# dependency or notice needs review before it enters a distribution.
SOURCE_EXTENSIONS = {".h", ".hpp", ".c", ".cpp", ".inc", ".cmake", ".sh", ".py", ".txt", ".md", ".yml"}
ASSET_DIRECTORIES = ("ui/assets/", "ui/sources/", "ui/generated/", "platform/ps5/sce_sys/", "docs/artwork/")
SHADER_EXTENSIONS = {".frag", ".vert", ".comp", ".glsl"}
RECORD_HEADER = "Input group\tFiles\tSHA-256"


def classify(name):
    p = PurePosixPath(name)
    if name.startswith("sources/PS5_Lichii/.cache/cpm/"):
        return "cpm/" + p.parts[4]
    if name.startswith("sources/PS5_Lichii/externals/"):
        return "externals/" + p.parts[3]
    if name.startswith("sources/PS5_Mesa/subprojects/packagecache/"):
        return "mesa/" + p.name
    if name.startswith("sources/"):
        return "sources/" + p.parts[1]
    if name.startswith("LICENSES/") or name in ("LICENSE", "NOTICE.md", "DOWNLOADS.md"):
        return "notices"
    if name == "tools/build_controller_marks.mjs":
        return "controller-labels"
    if name.startswith("ui/locales/"):
        return "locales"
    if (p.suffix in SHADER_EXTENSIONS or name.endswith(("_spv.h", "_shaders.h"))
            or name.startswith(("gpu/shaders/", "ui/shaders/"))):
        return "shaders"
    if name.startswith(ASSET_DIRECTORIES):
        return name
    if name in (MANIFEST, "SOURCE.sha256", "SOURCE-INPUTS.txt"):
        return None
    if p.suffix in SOURCE_EXTENSIONS or p.name in ("Makefile", ".gitignore"):
        return "project-paths"
    return "review/" + name


def read_manifest(data):
    lines = data.decode().splitlines()
    if not lines or lines[0] != RECORD_HEADER:
        raise ValueError("Missing release inventory header")
    result = {}
    for line in lines[1:]:
        group, count, digest = line.split("\t")
        if (not group or group in result or not re.fullmatch(r"[1-9][0-9]*", count)
                or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            raise ValueError(f"Invalid release inventory entry {group!r}")
        result[group] = (int(count), digest)
    if not result:
        raise ValueError("Empty release inventory")
    return result


class ReleaseInputs:
    def __init__(self):
        self.groups = defaultdict(dict)
        self.manifest = None

    def add(self, name, data):
        if name == MANIFEST:
            self.manifest = data
        group = classify(name)
        if group is None:
            return
        if name in self.groups[group]:
            raise ValueError(f"Duplicate release input {name}")
        if isinstance(data, str):
            if not name.startswith("sources/"):
                raise ValueError(f"Unexpected project symlink {name}")
            digest = b"link\0" + sha256(data.encode()).digest()
        elif group == "project-paths":
            if b"\0" in data:
                raise ValueError(f"Binary data in project text file {name}")
            digest = b""
        else:
            digest = sha256(data).digest()
        self.groups[group][name] = digest

    def records(self):
        result = {}
        for group, paths in sorted(self.groups.items()):
            h = sha256()
            for name, digest in sorted(paths.items()):
                h.update(name.encode() + b"\0" + digest)
            result[group] = (len(paths), h.hexdigest())
        return result

    def check(self):
        if self.manifest is None:
            raise ValueError(f"Missing {MANIFEST}")
        expected = read_manifest(self.manifest)
        actual = self.records()
        changed = []
        for group in sorted(actual.keys() | expected.keys()):
            if actual.get(group) != expected.get(group):
                size, digest = actual.get(group, (0, "missing"))
                changed.append(f"{group}\t{size}\t{digest}")
        if changed:
            raise ValueError(f"Review sources, terms and credits before updating {MANIFEST}.\n" + "\n".join(changed))


def check_release_tree(root):
    # Run only inside a fresh extraction, before compilers or SDK tools add files.
    inventory = ReleaseInputs()
    for path in root.rglob("*"):
        name = path.relative_to(root).as_posix()
        if path.is_symlink():
            inventory.add(name, os.readlink(path))
        elif path.is_file():
            inventory.add(name, path.read_bytes())
        elif not path.is_dir():
            raise ValueError(f"Unexpected release path {name}")
    # Use the publisher's copy to check the input archive, even when the archive
    # includes a revised inventory alongside revised files.
    if inventory.manifest != (Path(__file__).resolve().parents[1] / MANIFEST).read_bytes():
        raise ValueError("The source inventory differs from the publisher's checkout")
    inventory.check()
