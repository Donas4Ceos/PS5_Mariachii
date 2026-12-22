# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Offline checks for the corresponding-source and link-map guards."""
import io
import subprocess
import tarfile
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from package_release import (LIBRARIES, MEDIA, RUNTIME_LIBS, check_link_map, check_media,
                             check_recording_paths, check_runtime_link, check_staged_inputs)
from package_source import SourceTar, git_tree, project_file
from runtime_sources import BUILTINS, BUILTIN_FILES, RUNTIMES, check_runtime_sources, selected
from source_notices import BASE_SDK_ONLY, FREEBSD, LEDGER, OMIT, SHADER, UAPI, credits, restore
from standalone_inputs import (ARCHIVES, SIRIT_ROOT, ZSTD_ROOT, check_standalone_build,
                               selected as standalone_file, standalone_inputs)
from release_inputs import MANIFEST, RECORD_HEADER, ReleaseInputs, read_manifest


class SourcePackageTest(unittest.TestCase):
    def setUp(self):
        self.tar = tarfile.open(fileobj=io.BytesIO(), mode="w")
        self.addCleanup(self.tar.close)
        self.out = SourceTar(self.tar)

    def test_shader_export_uses_only_selected_tree_and_patch(self):
        path = "src/shader_recompiler/scalar.cpp"
        change = (f"--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-before\n+after\n").encode()
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)

            def git(*args):
                return subprocess.check_output(["git", "-C", repo, *args]).strip()

            git("init", "-q")
            target = repo / path
            target.parent.mkdir(parents=True)
            target.write_bytes(b"before\n")
            (repo / "other.cpp").write_bytes(b"before\n")
            git("add", path, "other.cpp")
            base = git("write-tree")
            target.write_bytes(b"staged\n")
            git("add", path)
            staged = git("write-tree")
            target.write_bytes(b"local\n")
            objects = repo / ".git" / "objects"
            original = set(objects.rglob("*"))
            files = {name: data for name, data, _ in git_tree(repo, base, [], change)}
            self.assertEqual(files, {path: b"after\n", "other.cpp": b"before\n"})
            with self.assertRaisesRegex(ValueError, "Unexpected paths"):
                list(git_tree(repo, base, [], change.replace(path.encode(), b"other.cpp")))
            self.assertEqual(git("write-tree"), staged)
            self.assertEqual(target.read_bytes(), b"local\n")
            self.assertEqual(set(objects.rglob("*")), original)

    def test_build_products(self):
        for name in ("private.MFRAME", "library.a", "sample.nro", "test.spv", "capture.rdc",
                     "private.profdata", "dump.ppm", "example.lxtrace"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.out.add(name, b"sample")
        with self.assertRaises(ValueError):
            self.out.add("dump.dat", b"\x03\x02#\x07binary")
        self.out.add("source.h", b"constexpr unsigned shader[] = {0x07230203u};")

    def test_paths(self):
        self.out.add("LICENSE", b"example")
        for name in ("LICENSE", "/root", "../bad", ".git/HEAD", "a\nb", "cache//file"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.out.add(name, b"sample")
        with self.assertRaises(ValueError):
            self.out.add("sources/library/alias.h", "../../other")
        self.out.add("sources/library/include/alias.h", "../missing.h")
        with self.assertRaisesRegex(ValueError, "symlink"):
            self.out.finish()

    def test_incomplete_archive(self):
        with self.assertRaisesRegex(ValueError, "LICENSE"):
            self.out.finish()

    def test_example_hosts(self):
        # Keep the input intact when this test is itself exported.
        data = b"192." b"168.1.10 /home/" b"user/Desktop/PS5_Homebrews/example"
        self.assertEqual(project_file("example.md", data), b"192.0.2.1 ~/projects/example")
        self.assertEqual(project_file("example.cpp", data), data)

    def test_attribution(self):
        root = Path(__file__).resolve().parents[1]
        data = (root / LEDGER).read_bytes()
        lines = credits(data)
        self.assertEqual(len(lines), 197)
        with self.assertRaises(ValueError):
            credits(data.replace(b"2021", b"2011", 1))
        shader = (root / SHADER).read_bytes()
        self.out.add(SHADER, shader)
        with self.assertRaisesRegex(ValueError, "credit"):
            self.out.notices.check(SHADER, shader.replace(lines[SHADER], b""))
        with self.assertRaisesRegex(ValueError, "credited file"):
            self.out.notices.finish(self.out.paths)

    def test_restore_headers(self):
        for path, line in self.out.notices.lines.items():
            if path == SHADER:
                continue
            prefix = b"# " if path.endswith("CMakeLists.txt") else b"// "
            original = prefix + b"Other contributor\n" + prefix + b"SPDX-License-Identifier: GPL-2.0-or-later\n"
            result = restore(path, original, line)
            self.assertTrue(result.startswith(prefix + b"Other contributor\n"))
            self.assertIn(line + b"\n" + original.splitlines(keepends=True)[1], result)
            self.out.add(path, result)
            with self.assertRaises(ValueError):
                restore(path, result, line)
            with self.assertRaises(ValueError):
                self.out.notices.check(path, result + line + b"\n")
        with self.assertRaisesRegex(ValueError, "changed PS5_Lichii"):
            self.out.notices.finish(self.out.paths | {SHADER, LEDGER})

    def test_base_sdk_headers(self):
        for path in BASE_SDK_ONLY:
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "Excluded source"):
                self.out.add(path, b"duplicate SDK header")
        for name in ("machine/param.h", "pthread.h", "sys/_pthreadtypes.h", "sys/sched.h",
                     "x86/_align.h", "x86/_stdint.h", "x86/_types.h", "machine/floatingpoint.h"):
            self.out.add(FREEBSD + name, b"required header")
        for name, target in (("sched.h", "sys/sched.h"), ("floatingpoint.h", "machine/floatingpoint.h")):
            self.out.add(FREEBSD + name, target)

    def test_omitted_driver_files(self):
        for name in ("default", "mask", "offset", "shift", "other"):
            with self.assertRaisesRegex(ValueError, "Excluded source"):
                self.out.add(OMIT[0] + f"chip_{name}.h", b"header")
        for path in OMIT:
            with self.assertRaisesRegex(ValueError, "Excluded source"):
                self.out.add(path + "unneeded.h", b"header")
        for name in ("rknpu_ioctl.h", "d3dkmthk.h", "pvr_drm.h", "tegra_drm.h", "new/other.h"):
            with self.assertRaisesRegex(ValueError, "Excluded source"):
                self.out.add(UAPI + name, b"header")
        for name in ("drm.h", "drm_mode.h", "drm_fourcc.h"):
            self.out.add(UAPI + name, b"interface")

    def test_original_editable_inputs(self):
        self.assertTrue(standalone_file("eden-emulator/sirit", "LICENSE.txt"))
        self.assertTrue(standalone_file("eden-emulator/sirit", "src/code.cpp"))
        self.assertFalse(standalone_file("eden-emulator/sirit", "tests/code.cpp"))
        for name in ("LICENSE", "COPYING", "lib/common/debug.c", "lib/decompress/zstd_decompress.c",
                     "lib/legacy/zstd_legacy.h", "build/single_file_libs/combine.py"):
            self.assertTrue(standalone_file("hexkyz/zstd", name))
        for name in ("build/single_file_libs/zstd.c", "lib/legacy/zstd_v01.c", "lib/common/stray.o"):
            self.assertFalse(standalone_file("hexkyz/zstd", name))
        with tempfile.TemporaryDirectory() as d:
            for repo, (rev, _) in ARCHIVES.items():
                name = f"{repo.split('/')[1]}-{rev}.tar.gz"
                (Path(d) / name).write_bytes(b"unverified source")
                with patch.dict(ARCHIVES, {repo: ARCHIVES[repo]}, clear=True):
                    with self.assertRaisesRegex(ValueError, "Unexpected archive"):
                        standalone_inputs(self.out, Path(d))

    def test_adapter_source_and_license(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            combined = root / "build/ps5-public/hexkyz-zstd/zstd.c"
            combined.parent.mkdir(parents=True)
            combined.write_bytes(b"unexpected code")
            with self.assertRaisesRegex(ValueError, "Zstandard"):
                check_standalone_build(root)
            (root / "LICENSES").mkdir()
            for path, notice in ((SIRIT_ROOT + "/LICENSE.txt", "BSD-3-Clause"), (ZSTD_ROOT + "/LICENSE", "Zstandard")):
                source = root / path
                source.parent.mkdir(parents=True)
                source.write_text(notice)
                (root / "LICENSES" / (notice + ".txt")).write_text("Original " + notice + "\n")
            with patch("standalone_inputs.ZSTD_OUTPUT", sha256(combined.read_bytes()).hexdigest()):
                check_standalone_build(root)
                (root / "LICENSES/BSD-3-Clause.txt").write_bytes(b"incomplete")
                with self.assertRaisesRegex(ValueError, "Missing upstream"):
                    check_standalone_build(root)

    def test_release_inventory(self):
        files = {"sources/lib/math.c": b"math", "sources/lib/alias": "math.c",
                 "ui/assets/cover.png": b"image", "LICENSES/example.txt": b"notice", "ui/app.cpp": b"app"}

        def inventory(entries):
            review = ReleaseInputs()
            for name, data in entries.items():
                review.add(name, data)
            return review

        records = inventory(files).records()
        lines = [RECORD_HEADER] + [f"{g}\t{n}\t{h}" for g, (n, h) in records.items()]
        files[MANIFEST] = "\n".join(lines).encode()
        inventory(files).check()
        inventory({**files, "ui/app.cpp": b"edited local code"}).check()
        for name in ("sources/lib/math.c", "sources/lib/alias", "ui/assets/cover.png", "LICENSES/example.txt",
                     "sources/new/LICENSE", "ui/assets/new.ogg", "vendor/new.h", "engine/model.fgw"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Review sources"):
                inventory({**files, name: b"changed"}).check()
        del files["ui/assets/cover.png"]
        with self.assertRaisesRegex(ValueError, "missing"):
            inventory(files).check()
        for malformed in (b"", RECORD_HEADER.encode(), files[MANIFEST] + b"\n" + lines[-1].encode()):
            with self.assertRaises(ValueError):
                read_manifest(malformed)
        with self.assertRaisesRegex(ValueError, "Binary data"):
            inventory({"ui/app.cpp": b"\0"})

    def test_unreviewed_runtime(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            module = root / "sources/PS5_Vulkan/runtime/libc.prx.sha256"
            module.parent.mkdir(parents=True)
            module.write_text("0" * 64 + " *libc.prx")
            with patch("package_release.RUNTIME", ("unreviewed.bin",)):
                with self.assertRaisesRegex(ValueError, "runtime entries"):
                    check_staged_inputs(root)
            bad = root / "dist/PPSA99021/ui/ca-bundle.crt"
            bad.parent.mkdir(parents=True)
            bad.write_text("unexpected")
            with self.assertRaisesRegex(ValueError, "ca-bundle"):
                check_staged_inputs(root)

    def test_link_map(self):
        example = "\n".join(f"  /tmp/lib{name}.a(file.o)" for name in LIBRARIES)
        check_link_map(example)
        for changed in [example + "\n  libunknown.a(file.o)", example.replace("libfmt.a", "fmt")]:
            with self.assertRaisesRegex(ValueError, "dependencies"):
                check_link_map(changed)

    def test_developer_recording_paths(self):
        check_recording_paths(b"/data/mariachii/launch.txt\0")
        for flag in ("capture.flag", "burst.flag", "pass_dump.flag", "record_inputs.flag", "recorded_script.txt",
                     "crop_f%llu_p%u.ppm", "shot_%04u_f%llu.ppm", "ui_preview.ppm", "ui_check_%s.ppm"):
            with self.assertRaisesRegex(ValueError, "Developer recording"):
                check_recording_paths(b"app\0/data/mariachii/" + flag.encode() + b"\0")

    def test_runtime_subset(self):
        self.assertTrue(selected(RUNTIMES, "libcxx/vendor/llvm/default_assertion_handler.in"))
        self.assertTrue(selected(RUNTIMES, "libunwind/src/dwarf2.h"))
        self.assertTrue(selected(RUNTIMES, "libcxxabi/LICENSE.TXT"))
        self.assertFalse(selected(RUNTIMES, "llvm/test/lit.cfg.py"))
        for unit in (*BUILTIN_FILES, "cpu_model/cpu_model.h"):
            self.assertTrue(selected(BUILTINS, "compiler-rt/lib/builtins/" + unit))
        self.assertFalse(selected(BUILTINS, "compiler-rt/lib/builtins/other.c"))
        with tempfile.TemporaryDirectory() as d, self.assertRaisesRegex(ValueError, "LLVM"):
            check_runtime_sources(Path(d))

    def test_runtime_link(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(RUNTIME_LIBS):
            root = Path(d)
            lines = []
            for name in RUNTIME_LIBS:
                path = root / name
                path.write_bytes(name.encode())
                RUNTIME_LIBS[name] = sha256(path.read_bytes()).hexdigest()
                members = BUILTIN_FILES if name.startswith("libclang_rt") else ["file.cpp"]
                lines.extend(f"  {path}({Path(m).name}.o)" for m in members)
            text = "\n".join(lines)
            check_runtime_link(text)
            with self.assertRaisesRegex(ValueError, "mixed"):
                check_runtime_link(text + "\n /elsewhere/libc++.a(extra.o)")
            with self.assertRaisesRegex(ValueError, "compiler-rt"):
                check_runtime_link(text.replace("x86.c.o", "extra.c.o"))
            (root / "libc++.a").write_bytes(b"unreviewed replacement")
            with self.assertRaisesRegex(ValueError, "before release"):
                check_runtime_link(text)

    def test_release_media_origin(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            config = root / "build/media/ffmpeg-build/config.h"
            config.parent.mkdir(parents=True)
            config.write_text("".join(f"#define CONFIG_{k} 0\n" for k in ("GPL", "VERSION3", "NONFREE")))
            prefix = root / "build/media/install"
            settings = [f"MARIACHII_FFMPEG_PREFIX:PATH={prefix}"]
            text = "\n".join(f"  {prefix}/lib/lib{k}.a(file.o)" for k in MEDIA)
            check_media(root, settings, text)
            with self.assertRaisesRegex(ValueError, "prefix"):
                check_media(root, [], text)
            with self.assertRaisesRegex(ValueError, "archives"):
                check_media(root, settings, text + "\n  /elsewhere/libavcodec.a(extra.o)")
            config.write_text(config.read_text().replace("NONFREE 0", "NONFREE 1"))
            with self.assertRaisesRegex(ValueError, "NONFREE"):
                check_media(root, settings, text)


if __name__ == "__main__":
    unittest.main()
