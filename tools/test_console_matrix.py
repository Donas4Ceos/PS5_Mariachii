#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for tools/console_matrix.py (Layer 4 unattended PS5 Fat/Slim matrix runner)."""

import ftplib
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import console_matrix as cm  # noqa: E402


def _make_burst_payload(frames_rgb, start_id=100):
    chunks = []
    png_blobs = []
    for arr in frames_rgb:
        buf = io.BytesIO()
        Image.fromarray(arr.astype(np.uint8), mode="RGB").save(buf, format="PNG")
        png_blobs.append(buf.getvalue())
    # Pad all PNG blobs to uniform stride (matches debug_server burst packing)
    max_len = max(len(b) for b in png_blobs)
    for idx, blob in enumerate(png_blobs):
        chunks.append(struct.pack("<Q", start_id + idx) + blob + b"\x00" * (max_len - len(blob)))
    return b"".join(chunks)


class FakeTransport:
    def __init__(self, *, fail_on=None, pass_dump=None, frame_stats=None, status=None, burst_frames=None,
                 burst_ids=None, cold_report=None, delete_fails=False, mframe_ok=True):
        self.calls = []
        self.fail_on = fail_on
        self.delete_fails = delete_fails
        self.mframe_ok = mframe_ok
        self.pass_dump_text = pass_dump or (
            "gpu_scan: PASS[10:0] slot=0 img=0x1 va=0x2 fmt=97 1920x1080x1 sh=(0x1,0x2) nan=0 inf=0\n"
            "gpu_scan:   DEPTH_ONLY PASS[11] zeta=0x3 3840x2160\n"
            "gpu_scan: PASS[12:0] slot=1 img=0x4 va=0x5 fmt=44 1920x1080x1 sh=(0x3,0x4) nan=0 inf=0\n"
            "gpu_scan: === SUMMARY nan_producers=0 inf_producers=0 mip_feedback=0 ===\n"
        )
        self.frame_stats_obj = frame_stats or {
            "frames": 300,
            "avg_fps": 60.0,
            "p95_ms": 16.67,
            "p99_ms": 16.72,
            "p99_fps": 59.81,
            "max_ms": 16.90,
            "drops": 0,
        }
        self.status_obj = status or {"present": 1200, "dm_free_mib": 2450, "draws": 2800, "passes": 128}
        self.cold_report_obj = cold_report or {
            "compile_stall_ms": 120.5,
            "sass_gfx_ms": 40.0,
            "gpl_vs_ms": 15.0,
            "gpl_fs_ms": 35.0,
            "aco_cs_ms": 12.0,
            "aco_mesh_ms": 18.5,
            "async_deferred_draws": 3,
        }
        if burst_frames is None:
            base = np.full((120, 200, 3), 100, dtype=np.uint8)
            burst_frames = [base.copy() for _ in range(4)]
        self.burst_frames = burst_frames
        self.burst_ids = burst_ids

    def upload_launch_txt(self, rom, remote_path=cm.DEFAULT_LAUNCH_PATH):
        self.calls.append(("upload_launch_txt", rom, remote_path))
        if self.fail_on == "upload":
            raise RuntimeError("ftp upload failed")

    def launch_title(self, spec):
        self.calls.append(("launch_title", spec.id))
        if self.fail_on == "launch":
            raise RuntimeError("ps5vkctl launch failed")
        return "launched"

    def wait_for_debug_server(self, timeout_s):
        self.calls.append(("wait_for_debug_server", timeout_s))
        return self.fail_on != "wait"

    def engage_ps5_fat(self):
        self.calls.append(("engage_ps5_fat",))
        return {"active": True, "sim_dm_ballast_actual_mib": 2048, "sim_gpu_scale_pct": 145}

    def clear_caches(self):
        self.calls.append(("clear_caches",))
        return {"ok": True, "deleted_count": 4}

    def soft_restart(self):
        self.calls.append(("soft_restart",))
        return {"ok": True, "soft_restart_ms": 10200.0}

    def cold_report(self):
        self.calls.append(("cold_report",))
        return dict(self.cold_report_obj)

    def send_cmd(self, cmd, timeout=20.0):
        self.calls.append(("send_cmd", cmd))
        if cmd == "frame_stats reset":
            return ("text", "ok\n")
        if cmd == "status":
            return ("text", json.dumps(self.status_obj))
        if cmd == "frame_stats dump":
            return ("text", json.dumps(self.frame_stats_obj))
        if cmd == "pass_dump":
            if self.fail_on == "pass_dump":
                raise RuntimeError("pass_dump timeout")
            return ("text", self.pass_dump_text)
        if cmd.startswith("burst "):
            count = int(cmd.split()[1])
            frames = self.burst_frames[:count]
            payload = _make_burst_payload(frames, start_id=50)
            if self.burst_ids is not None:
                # Patch frame IDs inside uniform-stride payload.
                stride = len(payload) // len(frames)
                patched = bytearray(payload)
                for idx, fid in enumerate(self.burst_ids[:len(frames)]):
                    struct.pack_into("<Q", patched, idx * stride, fid)
                payload = bytes(patched)
            return ("bin", payload)
        if cmd.startswith("pad "):
            return ("text", "pad ok\n")
        if cmd == "quit":
            return ("text", "quit sent\n")
        raise AssertionError(f"unexpected cmd: {cmd}")

    def kill_title(self):
        self.calls.append(("kill_title",))

    def delete_launch_txt(self, remote_path=cm.DEFAULT_LAUNCH_PATH):
        self.calls.append(("delete_launch_txt", remote_path))
        if self.delete_fails:
            raise RuntimeError("delete failed")

    def capture_mframe_bank(self, capture_id):
        self.calls.append(("capture_mframe_bank", capture_id))
        return {
            "requested": True,
            "id": capture_id,
            "ok": self.mframe_ok,
            "error": "" if self.mframe_ok else "capture failed",
        }


class ConsoleMatrixTests(unittest.TestCase):
    def test_manifest_init_parse_and_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "matrix_manifest.json"
            self.assertEqual(cm.main(["init-manifest", "--manifest", str(mpath)]), 0)
            self.assertTrue(mpath.is_file())
            # Refuses overwrite without --force
            self.assertEqual(cm.main(["init-manifest", "--manifest", str(mpath)]), 2)
            self.assertEqual(cm.main(["init-manifest", "--manifest", str(mpath), "--force"]), 0)

            specs, meta = cm.load_manifest(mpath)
            self.assertEqual(meta["title_id"], "PPSA99021")
            self.assertEqual(len(specs), 3)
            self.assertEqual(len(cm.filter_workloads(specs, tag="triad")), 3)
            self.assertEqual([s.id for s in cm.filter_workloads(specs, glob_pattern="*_02")], ["workload_02"])
            self.assertEqual([s.id for s in cm.filter_workloads(specs, tag="stress")], ["workload_03"])

    def test_manifest_validation_rejects_bad_entries(self):
        with self.assertRaises(ValueError):
            cm.parse_manifest({"workloads": []})
        with self.assertRaises(ValueError):
            cm.parse_manifest({"workloads": [{"id": "a", "rom": "a.nup"}, {"id": "a", "rom": "b.nup"}]})
        with self.assertRaises(ValueError):
            cm.parse_manifest({"workloads": [{"id": "a", "rom": "a.nup", "burst_count": 3}]})

    def test_parse_pass_dump_ignores_depth_only_and_small_trailing_pass(self):
        text = (
            "gpu_scan: PASS[50:0] slot=1 img=0x1 va=0x2 fmt=97 1920x1080x1 nan=0 inf=0\n"
            "gpu_scan:   DEPTH_ONLY PASS[51] zeta=0x9 3840x2160 draws=10\n"
            "gpu_scan: PASS[52:0] slot=2 img=0x3 va=0x4 fmt=100 1x1x1 nan=0 inf=0\n"
            "gpu_scan: PASS[53:0] slot=3 img=0x5 va=0x6 fmt=122 1280x720x1 nan=2 inf=1\n"
            "gpu_scan: === SUMMARY nan_producers=3 inf_producers=1 mip_feedback=0 ===\n"
        )
        pd = cm.parse_pass_dump(text)
        self.assertEqual((pd["main_rt_w"], pd["main_rt_h"]), (1920, 1080))
        self.assertEqual((pd["last_rt_w"], pd["last_rt_h"]), (1280, 720))
        self.assertEqual(pd["nan_producers"], 3)
        self.assertEqual(pd["inf_producers"], 1)
        self.assertEqual(pd["pass_count"], 3)

    def test_parse_pass_dump_header_fallback(self):
        text = "PASS[42] f100 rt0=0x81000000(1600x900,cnt=1) zeta=0x82000000 draws=10\n"
        pd = cm.parse_pass_dump(text)
        self.assertEqual((pd["main_rt_w"], pd["main_rt_h"]), (1600, 900))
        self.assertEqual(pd["nan_producers"], 0)

    def test_compute_burst_metrics_excludes_overlay_and_detects_flicker(self):
        # Uniform frame except blinking top-left overlay (0..170, 0..95) -> should pass cleanly.
        frames_clean = []
        for i in range(6):
            img = np.full((200, 320, 3), 120, dtype=np.uint8)
            img[0:95, 0:170, :] = 255 if (i % 2 == 0) else 0
            frames_clean.append(img)
        m_clean = cm.compute_burst_metrics(frames_clean, list(range(10, 16)), overlay_exclude=(0, 0, 170, 95))
        self.assertTrue(m_clean["consecutive"])
        self.assertAlmostEqual(m_clean["luma_range"], 0.0, places=4)
        self.assertAlmostEqual(m_clean["even_odd"], 0.0, places=4)
        self.assertAlmostEqual(m_clean["tmae"], 0.0, places=4)

        # Alternating full-frame flicker (+2 luma on odd frames) -> detected in all 3 metrics.
        frames_flicker = []
        for i in range(6):
            val = 120 if (i % 2 == 0) else 122
            frames_flicker.append(np.full((120, 200, 3), val, dtype=np.uint8))
        m_fl = cm.compute_burst_metrics(frames_flicker, list(range(10, 16)), overlay_exclude=(0, 0, 40, 20))
        self.assertAlmostEqual(m_fl["luma_range"], 2.0, places=3)
        self.assertAlmostEqual(m_fl["even_odd"], 2.0, places=3)
        self.assertAlmostEqual(m_fl["tmae"], 2.0, places=3)

        # Non-consecutive frame IDs flagged.
        m_gap = cm.compute_burst_metrics(frames_clean, [10, 11, 13, 14, 15, 16])
        self.assertFalse(m_gap["consecutive"])

    def test_parse_gameplay_steps(self):
        self.assertEqual(cm.parse_gameplay_step("pad A 140"), [("pad", "pad A 140", 140)])
        self.assertEqual(cm.parse_gameplay_step("wait 500"), [("sleep", 500)])
        self.assertEqual(
            cm.parse_gameplay_step({"btn": "X", "ms": 200, "ls": "0.1,0.5", "player": 2}),
            [("pad", "pad p2 X 200 0.1,0.5", 200)],
        )
        with tempfile.TemporaryDirectory() as tmp:
            sp = Path(tmp) / "route.inp"
            sp.write_text("NONE 300 0.0,0.5 0,0\nX 120\n", encoding="utf-8")
            actions = cm.parse_gameplay_step(f"script:{sp}")
            self.assertEqual(actions, [
                ("pad", "pad NONE 300 0.0,0.5 0,0", 300),
                ("pad", "pad X 120", 120),
            ])

    def test_run_single_workload_pass_cold_cache_and_cleanup(self):
        spec = cm.WorkloadSpec(
            id="workload_01",
            rom="workload_01.nup",
            tags=["triad"],
            boot_wait_s=0.0,
            measure_wait_s=0.0,
            gameplay_inputs=["pad A 140", "wait 100"],
            min_rt_w=1920,
            min_rt_h=1080,
            burst_count=4,
            capture_mframe_id="w1_scene",
        )
        tr = FakeTransport()
        with tempfile.TemporaryDirectory() as tmp:
            res = cm.run_single_workload(
                spec, tr, Path(tmp), cold_cache=True, capture_bank=True, sleep_fn=lambda _: None
            )
            self.assertTrue(res["passed"], res["failures"])
            self.assertEqual(res["cleanup_errors"], [])
            self.assertIn("cold_report", res)
            self.assertTrue(res["mframe_capture"]["ok"])
            self.assertTrue((Path(tmp) / "bursts" / "workload_01" / "frame_00000050.png").is_file())

            # Verify ordering: upload -> launch -> wait -> ps5_fat -> clear_caches -> soft_restart -> ... -> delete_launch_txt
            names = [c[0] for c in tr.calls]
            self.assertEqual(names[0], "upload_launch_txt")
            self.assertEqual(names[1], "launch_title")
            self.assertEqual(names[2], "wait_for_debug_server")
            self.assertEqual(names[3], "engage_ps5_fat")
            self.assertEqual(names[4], "clear_caches")
            self.assertEqual(names[5], "soft_restart")
            self.assertIn(("capture_mframe_bank", "w1_scene"), tr.calls)
            self.assertEqual(names[-1], "delete_launch_txt")

    def test_run_single_workload_cleanup_runs_on_failure(self):
        spec = cm.WorkloadSpec(id="w_fail", rom="w_fail.nup", boot_wait_s=0.0, measure_wait_s=0.0, burst_count=4)
        tr = FakeTransport(fail_on="pass_dump")
        with tempfile.TemporaryDirectory() as tmp:
            res = cm.run_single_workload(spec, tr, Path(tmp), sleep_fn=lambda _: None)
            self.assertFalse(res["passed"])
            self.assertTrue(any("pass_dump timeout" in f for f in res["failures"]))
            self.assertIn(("send_cmd", "quit"), tr.calls)
            self.assertIn(("kill_title",), tr.calls)
            self.assertEqual(tr.calls[-1], ("delete_launch_txt", cm.DEFAULT_LAUNCH_PATH))

    def test_run_single_workload_cleanup_runs_on_launch_failure(self):
        spec = cm.WorkloadSpec(id="w_launch", rom="w_launch.nup", boot_wait_s=0.0, measure_wait_s=0.0, burst_count=4)
        tr = FakeTransport(fail_on="launch")
        with tempfile.TemporaryDirectory() as tmp:
            res = cm.run_single_workload(spec, tr, Path(tmp), sleep_fn=lambda _: None)
            self.assertFalse(res["passed"])
            self.assertNotIn(("kill_title",), tr.calls)
            self.assertEqual(tr.calls[-1], ("delete_launch_txt", cm.DEFAULT_LAUNCH_PATH))

    def test_gate_failures_all_conditions(self):
        spec = cm.WorkloadSpec(
            id="w_gates",
            rom="w.nup",
            min_rt_w=1920,
            min_rt_h=1080,
            expect_fps=59.0,
            max_p99_ms=16.85,
            max_luma_range=0.40,
            max_even_odd=0.10,
            max_tmae=1.0,
            min_dm_free_mib=2000,
        )
        bad = {
            "frame_stats": {"frames": 100, "avg_fps": 55.2, "p99_ms": 18.4},
            "pass_dump": {"main_rt_w": 1280, "main_rt_h": 720, "nan_producers": 2},
            "burst": {"consecutive": False, "luma_range": 0.9, "even_odd": 0.3, "tmae": 1.5},
            "status": {"dm_free_mib": 1500},
            "mframe_capture": {"requested": True, "ok": False, "error": "boom"},
        }
        failures = cm.evaluate_workload_gates(spec, bad)
        joined = "\n".join(failures)
        for token in (
            "avg_fps", "p99_ms", "main_rt=1280x720", "nan_producers=2",
            "not consecutive", "luma_range", "even_odd", "tmae",
            "dm_free_mib=1500", "mframe_capture failed",
        ):
            self.assertIn(token, joined)

    def test_matrix_outputs_json_scorecard_and_report_subcommand(self):
        specs = [
            cm.WorkloadSpec(id="workload_01", rom="w1.nup", boot_wait_s=0.0, measure_wait_s=0.0, burst_count=4),
            cm.WorkloadSpec(id="workload_02", rom="w2.nup", boot_wait_s=0.0, measure_wait_s=0.0, burst_count=4),
        ]
        tr = FakeTransport()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            report = cm.run_matrix(
                specs, {"title_id": "PPSA99021"}, tr, out_dir,
                host="192.0.2.1", manifest_path=Path(tmp) / "m.json",
                cold_cache=True, sleep_fn=lambda _: None,
            )
            self.assertTrue(report["passed"])
            rjson = out_dir / "matrix_report.json"
            rmd = out_dir / "matrix_scorecard.md"
            self.assertTrue(rjson.is_file())
            self.assertTrue(rmd.is_file())
            md_text = rmd.read_text(encoding="utf-8")
            self.assertIn("PASS", md_text)
            self.assertIn("workload_01", md_text)
            self.assertIn("Cold-Cache Compile Telemetry", md_text)

            # Test `report` subcommand
            rerender = Path(tmp) / "rerender.md"
            buf = io.StringIO()
            with mock.patch.object(sys, "stdout", buf):
                rc = cm.main(["report", str(rjson), "--out", str(rerender)])
            self.assertEqual(rc, 0)
            self.assertEqual(rerender.read_text(encoding="utf-8"), md_text)

    def test_ftp_upload_and_delete_accepts_226_and_never_calls_nlst(self):
        fake_ftp = mock.MagicMock()
        fake_ftp.__enter__.return_value = fake_ftp
        fake_ftp.sendcmd.side_effect = ftplib.error_reply("226 File deleted")
        with mock.patch.object(ftplib, "FTP", return_value=fake_ftp):
            tr = cm.ConsoleTransport("192.0.2.1")
            tr.upload_launch_txt("workload_01.nup")
            tr.delete_launch_txt()
        fake_ftp.nlst.assert_not_called()
        fake_ftp.storbinary.assert_called_once()
        fake_ftp.sendcmd.assert_called_once_with("DELE /data/mariachii/launch.txt")

    def test_cli_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "m.json"
            cm.main(["init-manifest", "--manifest", str(mpath)])
            buf = io.StringIO()
            with mock.patch.object(sys, "stdout", buf):
                rc = cm.main(["run", "--manifest", str(mpath), "--tag", "smoke", "--dry-run"])
            self.assertEqual(rc, 0)
            plan = json.loads(buf.getvalue())
            self.assertTrue(plan["dry_run"])
            self.assertEqual([w["id"] for w in plan["workloads"]], ["workload_01"])


if __name__ == "__main__":
    unittest.main()
