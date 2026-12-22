# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only

"""Offline checks for release provenance and cache isolation."""
import json
import re
import struct
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import gamedb_seed as seed
import package_homebrew as release
import package_release


def label(owner, tag, text):
    return {"game": {"value": "http://www.wikidata.org/entity/" + owner},
            "name": {"xml:lang": tag, "value": text}, "id": {"value": "0400000000000000"}}


class GameDBPackaging(unittest.TestCase):
    def test_audited_snapshot(self):
        data = seed.SEED.read_bytes()
        count, languages, native, works = seed.check(data)
        self.assertGreater(count, 100)
        self.assertGreater(native, 0)
        self.assertGreater(works, 100)
        self.assertTrue({"en", "fr", "ja", "zh-hans", "ko"} <= languages.keys())
        with self.assertRaises(ValueError):
            seed.check(data + b"private")
        with self.assertRaises(ValueError):
            seed.check(data[:-5], approved=False)

    def test_labels_only(self):
        rows = [label("Q1", "fr", "Nuages"), label("Q1", "ja", "雲の旅"), label("Q1", "de", "<img>")]
        for row in rows:
            row["image"] = {"value": "private"}
        data = seed.build(rows)
        self.assertEqual(seed.check(data, approved=False)[1], {"fr": 1, "ja": 1})
        self.assertEqual(seed.build(reversed(rows)), data)
        with self.assertRaises(ValueError):
            seed.build([*rows, label("Q2", "en", "Conflicting ID")])

    def test_launcher_assets(self):
        self.assertNotIn("sky.png", release.STATIC_UI)
        for name in ("flags.png", "LICENSE-flag-icons.txt", "titles-arabic.zst", "LICENSE-GameDB.txt",
                     "x-mark.png", "overlay.png", "LICENSE-bootstrap-icons.txt"):
            self.assertIn(name, release.STATIC_UI)
            self.assertTrue((release.ROOT / "ui/assets" / name).is_file())

    def test_overlay_version_without_notes(self):
        with tempfile.TemporaryDirectory() as d:
            for tag, expected in (("01.000.001", "Alpha 1"), ("01.000.002", "Alpha 1.1"),
                                  ("01.000.003", "Alpha 1.2"), ("01.000.004", "Alpha 1.3"),
                                  ("01.000.010", "Alpha 1.9"), ("01.000.011", "Alpha 1.10"),
                                  ("02.000.001", "Alpha 2"), ("01.000.000", "01.000.000"),
                                  ("01.002.003", "01.002.003")):
                with self.subTest(tag=tag):
                    self.assertEqual(release.display_version(tag, Path(d)), expected)

    def test_overlay_matches_only_the_named_package(self):
        with tempfile.TemporaryDirectory() as d:
            notes = Path(d)
            header = ("![Banner](banner.webp)\n\n# Mariachii Alpha 2\n\n"
                      "**PS5 and PS5 Pro · Prerelease · 01.000.004** · [Français](#fr)\n\n"
                      "Changes since 01.000.003.\n")
            (notes / "alpha-2.md").write_text(header, encoding="utf-8")
            self.assertEqual(release.display_version("01.000.003", notes), "Alpha 1.2")
            self.assertEqual(release.display_version("01.000.004", notes), "Alpha 2")
            self.assertEqual(release.display_version("01.000.005", notes), "Alpha 2.1")
            self.assertEqual(release.display_version("02.000.005", notes), "Alpha 2.4")
            later = header.replace("Alpha 2", "Alpha 2.9").replace("01.000.004", "01.000.008")
            (notes / "alpha-2.9.md").write_text(later, encoding="utf-8")
            self.assertEqual(release.display_version("01.000.005", notes), "Alpha 2.1")
            self.assertEqual(release.display_version("01.000.009", notes), "Alpha 2.10")
            (notes / "conflict.md").write_text(header.replace("Alpha 2", "Alpha 3"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Conflicting Alpha"):
                release.display_version("01.000.004", notes)

    def test_ps5_release_identity(self):
        self.assertEqual(release.TITLE, "PPSA99021")
        self.assertEqual(package_release.BINARY, release.TITLE + ".zip")
        source = (release.ROOT / release.SOURCES["sce_sys/param.json"]).read_bytes()
        release.check_title(source)
        meta = json.loads(source)
        self.assertGreaterEqual(meta["contentVersion"], "01.000.002")
        for key, value in (("contentId", "unrelated"), ("titleId", "PPSA00000"),
                           ("contentVersion", "1.0.1"), ("contentVersion", None)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                release.check_title(json.dumps({**meta, key: value}))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / release.TITLE
            param = root / "sce_sys/param.json"
            param.parent.mkdir(parents=True)
            param.write_bytes(source.replace(meta["contentVersion"].encode(), b"00.000.000"))
            release.stage(root)
            self.assertEqual(param.read_bytes(), source)

    def test_ps5_icon_refresh_without_relink(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / release.TITLE
            icon = root / "sce_sys/icon0.png"
            icon.parent.mkdir(parents=True)
            src = (release.ROOT / "platform/ps5/sce_sys/icon0.png").read_bytes()
            self.assertEqual(src[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(struct.unpack_from(">II", src, 16), (512, 512))
            self.assertLessEqual(len(src), 2 * 1024 * 1024)
            icon.write_bytes(bytes(len(src)))
            release.stage(root)
            self.assertEqual(icon.read_bytes(), src)
            self.assertEqual(release.MEMBERS.count("sce_sys/icon0.png"), 1)

    def test_ps5_backgrounds(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / release.TITLE
            (root / "sce_sys").mkdir(parents=True)
            # A replaced background has the same length as its predecessor.
            size = 148 + 3840 * 2160
            (root / "sce_sys/pic0.dds").write_bytes(bytes(size))
            release.stage(root)
            for name in ("sce_sys/pic0.dds", "sce_sys/pic1.dds"):
                self.assertIn(name, release.MEMBERS)
                data = release.read(root, name)
                self.assertEqual(data, (release.ROOT / "platform/ps5" / name).read_bytes())
                self.assertEqual(len(data), size)
                self.assertEqual(data[:4], b"DDS ")
                self.assertEqual(struct.unpack_from("<II", data, 12), (2160, 3840))
                self.assertEqual(struct.unpack_from("<I", data, 28), (1,))
                self.assertEqual(data[84:88], b"DX10")
                self.assertEqual(struct.unpack_from("<5I", data, 128), (98, 3, 0, 1, 1))
            self.assertEqual(release.read(root, "sce_sys/pic0.dds"), release.read(root, "sce_sys/pic1.dds"))
            (root / "sce_sys/pic1.dds").unlink()
            (root / "sce_sys/pic1.dds").symlink_to(root / "sce_sys/pic0.dds")
            with self.assertRaises(ValueError):
                release.stage(root)

    def test_license_inventory(self):
        notices = set((release.ROOT / "LICENSES").glob("*.txt"))
        expected = {release.ROOT / f"LICENSES/{name}.txt" for name in release.LICENSES}
        self.assertEqual(notices, expected)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / release.TITLE
            out = Path(d) / "test.zip"
            release.stage(root)
            for item in release.RUNTIME:
                path = root / item
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"test runtime")
            release.package(root, out)
            with zipfile.ZipFile(out) as z:
                credit = z.read(release.TITLE + "/NOTICE.md").decode()
                downloads = z.read(release.TITLE + "/DOWNLOADS.md").decode()
                # The PS5 ZIP and the companion source archive have different paths.
                for doc in (credit, downloads):
                    for target in re.findall(r"\]\(([^)]+)\)", doc):
                        if not target.startswith(("https://", "#")):
                            self.assertIn(release.TITLE + "/" + target.split("#", 1)[0], z.namelist())
                for phrase in ("/data/mariachii/offline.mode", "Offline mode", "Mode hors ligne",
                               "switchbrew.org", "gamesdb.launchbox-app.com", "images.launchbox-app.com"):
                    self.assertIn(phrase, downloads)
                for phrase in ("Clear artwork cache", "Vider le cache des images", "Circle", "Cercle", "L1/R1"):
                    self.assertIn(phrase, downloads)
                english, french = downloads.split("## Français\n")
                for version in (english, french):
                    for path in ("cold_swap.bin", "nup_cache/", "sdmc/", "config.ini", "play-diary.txt",
                                 "spirv_cache/", "mesa_cache_v2/", "save/", "backups/"):
                        self.assertIn(f"`{path}`", version)
                for entry in expected:
                    key = str(entry.relative_to(release.ROOT))
                    self.assertIn(key, credit)
                    self.assertEqual(z.read(release.TITLE + "/" + key), entry.read_bytes())
                for name in ("© 2000–2026 the FFmpeg developers", "Taohid Animation", "yuzu Emulator Project",
                             "Eden Emulator Project", "BlackBearReloaded", "Chris Provenzano",
                             "HD Associates, Inc and Jukka Antero Ukkonen", "hexkyz/zstd", "eden-emulator/sirit"):
                    self.assertIn(name, credit)
                for component, names in (
                        ("LLVM-runtimes", ("libcxxabi", "Free Standards Group", "Ulf Adams",
                                           "Microsoft Corporation", "Howard Hinnant", "LLVM Exceptions")),
                        ("Media-components", ("Two Orioles, LLC", "rav1e contributors", "Niklas Haas",
                                              "VideoLabs", "x264 project", "Matthias Dressel", "Nathan Egge",
                                              "MingXiang WeiZhou MinPeng YanWang", "Baptiste Coudurier",
                                              "Ganesh Ajjanagadde", "Independent JPEG Group", "Thomas G. Lane")),
                        ("Library-components", ("Snild Dolkow", "Internet Software Consortium", "The Open Group",
                                                "New Mexico State University", "Francesco Zappa Nardelli",
                                                "Unicode, Inc.", "WIDE Project", "Adobe Systems Incorporated",
                                                "Red Hat, Inc.", "Google, Inc.", "Boost 1.92.0 header credits",
                                                "ArmMotionEngine.100.h", "2022-2025 Arm Ltd."))):
                    text = z.read(f"{release.TITLE}/LICENSES/{component}.txt").decode()
                    for name in names:
                        self.assertIn(name, text)
            valid = out.read_bytes()
            missing = root / "LICENSES/LGPL-2.1.txt"
            missing.unlink()
            with self.assertRaisesRegex(ValueError, "Missing"):
                release.package(root, out)
            missing.write_bytes(b"stale")
            with self.assertRaisesRegex(ValueError, "Stale"):
                release.package(root, out)
            self.assertEqual(out.read_bytes(), valid)
            release.stage(root)
            release.verify(out, root)

    def test_zip_isolation(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / release.TITLE
            out = Path(d) / "test.zip"
            release.stage(root)
            for item in release.RUNTIME:
                p = root / item
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"app")
            private_marker = b"unapproved-local-cache-fixture-027"
            for unexpected in ("ui/applications.idx", "ui/obsolete.idx", "ui/catalog.idx", "ui/extra.png",
                               "ui/pocket-sky.ogg", "ui/sky.png", "artwork.img", "config.ini", "ui/gamedb.cc0.part",
                               "sce_sys/background-source.png", "sce_sys/launch-background-source.png"):
                (root / unexpected).write_bytes(private_marker)
            release.package(root, out)
            first = out.read_bytes()
            with zipfile.ZipFile(out) as z:
                self.assertTrue(all(private_marker not in z.read(key) for key in z.namelist()))
            release.package(root, out)
            self.assertEqual(out.read_bytes(), first)
            (root / "ui/gamedb.cc0").write_bytes(b"downloaded")
            with self.assertRaises(ValueError):
                release.package(root, out)
            self.assertEqual(out.read_bytes(), first)
            (root / "ui/gamedb.cc0").unlink()
            (root / "ui/gamedb.cc0").symlink_to(seed.SEED)
            with self.assertRaises(ValueError):
                release.package(root, out)
            self.assertEqual(out.read_bytes(), first)
            with zipfile.ZipFile(out, "a") as z:
                z.writestr("extra.idx", "Unexpected cache entry")
            with self.assertRaises(ValueError):
                release.verify(out, root)


if __name__ == "__main__":
    unittest.main()
