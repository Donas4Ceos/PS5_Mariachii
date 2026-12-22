#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Timeline wire format, interval attribution and display-evidence tests."""

import json
import os
from pathlib import Path
import shlex
import struct
import subprocess
import sys
import tempfile
import unittest

import frame_metrics as fm


def present(seq, blanks=None, draws=9000):
    blanks = seq if blanks is None else blanks
    ns = seq * 16_683_333
    return dict(Seq=seq, Request=ns, CallbackNs=ns + 12_000_000, SubmitEnd=ns + 10_000_000,
                GuestHz=60, SwapInterval=1, Draws=draws, Passes=45, Macros=35000, Empty=0,
                SubmitOk=1, PresentOk=1, ReportedDrop=0, FlipMarker=20 + seq, FlipVblank=blanks,
                FlipShownNs=blanks * 16_683_333 + 22_000_000, FlipEpoch=1, FlipDivisor=1,
                RefreshMilliHz=59940)


def encode(rows):
    keys = list(rows[0])
    names = ("\0".join(keys) + "\0").encode()
    buf = fm.HEADER.pack(b"MRFRAME1", len(keys), len(names), len(rows)) + names
    for row in rows:
        buf += struct.pack(f"<{len(keys)}Q", *(row.get(key, fm.MISSING) for key in keys))
    return buf


class FrameMetrics(unittest.TestCase):
    def test_literal_budget_is_independent_of_refresh(self):
        a, b = present(1), present(2)
        a["GuestExit"] = 20_000_000
        self.assertEqual(fm.frame(a, b)["missed_deadline"], 0)
        self.assertEqual(fm.frame(a, b)["shown_over_1667"], 1)
        for ns, expected in ((16_670_000, 0), (16_670_001, 1)):
            b["FlipShownNs"] = a["FlipShownNs"] + ns
            b["GuestExit"] = a["GuestExit"] + ns
            self.assertEqual(fm.frame(a, b)["shown_over_1667"], expected)
            self.assertEqual(fm.frame(a, b)["producer_over_1667"], expected)
        b["FlipEpoch"] += 1
        self.assertIsNone(fm.frame(a, b)["shown_over_1667"])

    def test_resume_attempts_and_actual_bypasses(self):
        old = fm.frame({}, dict(ForcedResumes=4))
        self.assertIsNone(old["WatchdogResumes"])
        row = dict(ForcedResumes=4, ExternalResumes=2, WatchdogResumes=0, SealResumes=1)
        metrics = fm.frame({}, row)
        for key, value in row.items():
            self.assertEqual(metrics[key], value)

    def test_geometry_intersection(self):
        row = dict(GeometryBegin=1_000_000, GeometryEnd=4_000_000, ResolveBegin=2_000_000,
                   GeometryJoin=3_000_000, GeometryReady=4_100_000, GeometryPublished=5_000_000)
        m = fm.frame({}, row)
        self.assertEqual(m["geometry_plan_ms"], 3)
        self.assertEqual(m["geometry_overlap_ms"], 1)
        self.assertEqual(m["geometry_join_ms"], 1.1)
        self.assertEqual(m["geometry_publish_ms"], 0.9)
        row["GeometryEnd"] = 1_500_000
        self.assertEqual(fm.frame({}, row)["geometry_overlap_ms"], 0)
        del row["GeometryBegin"]
        self.assertIsNone(fm.frame({}, row)["geometry_overlap_ms"])

    def test_cpp_export_wrap_and_session(self):
        # The producer and decoder must agree without duplicating the column list.
        program = """
#include "kernel/frame_timeline.h"
#include <cstdio>
int main() {
    using namespace mariachii::timeline;
    Reset();
    Open(1);
    Set(1, Draws, 1);
    Reset();
    Open(kCapacity + 1);
    Set(kCapacity + 1, Draws, 0);
    Set(1, Draws, 42);
    Open(kCapacity + 2);
    Worker(kCapacity + 2, 3, 50, 99);
    const auto data = Export();
    std::fwrite(data.data(), 1, data.size(), stdout);
}
"""
        with tempfile.TemporaryDirectory() as temp:
            exe = Path(temp) / "timeline"
            root = Path(__file__).resolve().parents[1]
            compiler = shlex.split(os.environ.get("CXX", "c++"))
            subprocess.run([*compiler, "-std=c++20", "-I", root, "-x", "c++", "-", "-o", exe],
                           input=program, text=True, check=True)
            rows = fm.read_rows(subprocess.check_output([exe]))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["Draws"], 0)
        self.assertIsNone(rows[1]["Draws"])
        self.assertEqual(rows[1]["Worker3End"], 99)
        self.assertEqual(rows[1]["Worker3Begin"], 50)

    def test_invalid_format_or_range(self):
        data = encode([present(10), present(11)])
        for invalid in (data[:5], data[:-1], data + b"x", b"?" + data[1:],
                        encode([present(10), present(10)]), encode([present(11), present(10)])):
            with self.assertRaises(ValueError):
                fm.read_rows(invalid)
        with self.assertRaises(ValueError):
            fm.select([present(10), present(11)], 10, 11)
        with self.assertRaises(ValueError):
            fm.select([present(9), present(11)], 10, 11)

    def test_empirical_ranks(self):
        stats = fm.distribution((i, i) for i in range(1, 1001))
        self.assertEqual([stats[k] for k in ("median", "p95", "p99", "p999", "max")],
                         [500.5, 950, 990, 999, 1000])

    def test_gaps_and_empty_callbacks_never_count_as_delivery(self):
        first = present(1)
        for overrides in ({"FlipMarker": 24}, {"FlipEpoch": 2}, {"FlipShownNs": None},
                          {"FlipShownNs": 99_000_000}, {"PresentOk": 0}, {"Empty": 1}):
            second = present(2) | overrides
            m = fm.frame(first, second)
            self.assertIsNone(m["missed_deadline"])
            self.assertIsNone(m["shown_interval_ms"])
            self.assertIsNotNone(m["callback_interval_ms"])
            if "PresentOk" in overrides or "Empty" in overrides:
                self.assertIsNone(m["queue_interval_ms"])
        samples = fm.select([first, present(2), present(3) | {"FlipMarker": None}], 2, 3)
        summary = fm.summarize(samples)
        self.assertIsNone(summary["streams"]["shown"])
        self.assertEqual(summary["metrics"]["shown_interval_ms"]["n"], 1)
        self.assertEqual(sum(summary["display_intervals"].values()), 1)

    def test_vblank_cadence_and_guest_pacing(self):
        for scale in (1, 2):
            for swap in (1, 2):
                mode = dict(RefreshMilliHz=59940 * scale, FlipDivisor=scale, SwapInterval=swap)
                a = present(1) | mode | {"FlipVblank": scale}
                b = present(2, 1 + swap) | mode | {"FlipVblank": (1 + swap) * scale}
                self.assertEqual(fm.frame(a, b)["missed_deadline"], 0)
                b["FlipVblank"] += scale
                b["FlipShownNs"] += 16_683_333
                self.assertEqual(fm.frame(a, b)["missed_deadline"], 1)
                self.assertEqual(fm.frame(a, b)["extra_held_vblanks"], scale)
                b["SwapInterval"] += 1
                self.assertIsNone(fm.frame(a, b)["missed_deadline"])

    def test_guest_gates_partition_only_ordered_cycles(self):
        a = present(1) | dict(GuestExit=20_000_000)
        b = present(2) | dict(Request=28_000_000, VertexBegin=34_000_000, Snapshot=40_000_000,
                              GuestExit=41_000_000, ParseBegin=23_000_000, ParseEnd=33_000_000)
        data = fm.frame(a, b)
        parts = ("guest_wall_ms", "request_to_vertex_ms", "vertex_to_snapshot_ms", "snapshot_to_exit_ms")
        self.assertEqual([data[k] for k in parts], [8, 6, 6, 1])
        self.assertEqual(sum(data[k] for k in parts), data["producer_cycle_ms"])
        for stamp in (None, 22_000_000, 41_000_001):
            data = fm.frame(a, b | dict(Snapshot=stamp))
            self.assertEqual(data["producer_cycle_ms"], 21)
            self.assertTrue(all(data[k] is None for k in parts[1:]))

    def test_queue_arrival_uses_preceding_recording(self):
        a = present(1) | dict(ParseWindow=10_000_000, RecordEnd=13_000_000)
        b = present(2) | dict(FirstQueued=14_000_000, ParseBegin=15_000_000, ParseEnd=23_000_000,
                              Request=18_000_000, RecordEnd=30_000_000)
        m = fm.frame(a, b)
        self.assertEqual(m["first_ready_from_record_end_ms"], 1)
        self.assertEqual(m["parse_tail_ms"], 5)
        early = fm.frame(a, b | dict(FirstQueued=12_000_000, ParseEnd=17_000_000))
        self.assertEqual(early["first_ready_from_record_end_ms"], -1)
        self.assertEqual(early["parse_tail_ms"], 0)
        self.assertEqual(m["queued_during_record_ms"], 0)
        self.assertEqual(early["queued_during_record_ms"], 1)
        clipped = fm.frame(a, b | dict(FirstQueued=8_000_000, ParseBegin=11_000_000))
        self.assertEqual(clipped["queued_during_record_ms"], 1)
        self.assertIsNone(fm.frame(a, b | dict(ParseBegin=0))["queued_during_record_ms"])
        for end in (None, 9_000_000):
            self.assertIsNone(fm.frame(a | dict(RecordEnd=end), b)["first_ready_from_record_end_ms"])
        self.assertIsNone(fm.frame(a, b | dict(ParseEnd=None))["parse_tail_ms"])

    def test_peak_submission_and_core_samples(self):
        a = present(1) | dict(GuestExit=20_000_000)
        b = present(2) | dict(FirstGpfifo=21_000_000, PeakSubmit=24_000_000, PeakQueued=24_250_000,
                              PeakBegin=26_000_000, PeakEnd=29_000_000, PeakWords=789,
                              Core0WaitNs=0, Core5JitNs=8_000_000)
        m = fm.frame(a, b)
        self.assertEqual([m[k] for k in ("first_submit_ms", "peak_submit_ms", "peak_enqueue_ms",
                                        "peak_queue_wait_ms", "peak_parse_ms", "PeakWords")],
                         [1, 4, 0.25, 1.75, 3, 789])
        self.assertEqual(m["core0_wait_ms"], 0)
        self.assertEqual(m["core5_jit_ms"], 8)
        self.assertIsNone(m["core0_jit_ms"])
        self.assertIsNone(fm.frame(a, present(2))["peak_parse_ms"])

    def test_overlap_is_not_summed(self):
        a = present(1) | dict(GuestExit=19_000_000, SubmitEnd=24_000_000)
        b = present(2) | dict(FirstGpfifo=20_000_000, SubmitEnd=40_000_000,
                              ParseNs=9_000_000, GuestJitNs=45_000_000)
        for i in range(4):
            b[f"Worker{i}Begin"] = 33_000_000 + i * 100_000
            b[f"Worker{i}End"] = 36_000_000 + i * 100_000
        m = fm.frame(a, b)
        self.assertEqual(m["worker_span_ms"], 3.3)
        self.assertEqual(m["cpu_path_ms"], 21)
        self.assertEqual(m["cpu_exposed_ms"], 16)
        self.assertEqual(m["submit_cycle_ms"], 16)
        self.assertEqual(m["guest_jit_ms"], 45)
        b["PrimaryBegin"] = b.pop("Worker0Begin")
        b["PrimaryEnd"] = b.pop("Worker0End")
        self.assertEqual(fm.frame(a, b)["worker_span_ms"], 3.3)
        b.pop("Worker1Begin")
        self.assertIsNone(fm.frame(a, b)["worker_span_ms"])

    def test_discontinuous_draw_subset_uses_original_anchors(self):
        rows = [present(1), present(2), present(3, 8, 400), present(4, 9)]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sample"
            path.write_bytes(encode(rows))
            output = subprocess.check_output([sys.executable, "-B", fm.__file__, path, "2", "4",
                                              "--json", "--min-draws", "8500"])
        full, heavy = json.loads(output)["results"].values()
        self.assertEqual(full["metrics"]["extra_held_vblanks"]["total"], 5)
        self.assertEqual(heavy["frames"], 2)
        self.assertAlmostEqual(heavy["streams"]["shown"]["fps"], 59.94, places=3)
        self.assertEqual(heavy["metrics"]["missed_deadline"]["total"], 0)

    def test_motion_clock_selection_preserves_internal_gaps(self):
        rows = [present(i) for i in range(1, 600)]
        lines = [f"pad btn=0x0 ms=2200 ls=(0,90) rs=(-45,0) ns={1_000_000_000 + 2_000_000_000 * i} "
                 f"route=orbit leg={i + 1}" for i in range(4)]
        lines.append("pad btn=0x0 ms=0 ls=(0,0) rs=(0,0) ns=9000000000 route=orbit leg=0")
        log = "\n".join(lines)
        first, last, info = fm.motion_range(rows, log)
        self.assertEqual(info["seconds"], 8)
        self.assertGreaterEqual(rows[first - 2]["Request"], info["start_ns"])
        self.assertLessEqual(rows[last - 1]["FlipShownNs"], info["neutral_ns"])
        self.assertGreater(rows[last]["FlipShownNs"], info["neutral_ns"])
        for bad in (log.replace("leg=2", "leg=3"), log.replace("ns=3000000000", "ns=3500000000"),
                    "\n".join(lines[:-1]), log + "\n" + log):
            with self.assertRaises(ValueError):
                fm.motion_range(rows, bad)
        with self.assertRaises(ValueError):
            fm.motion_range(rows[100:], log)
        del rows[200]
        first, last, _ = fm.motion_range(rows, log)
        with self.assertRaises(ValueError):
            fm.select(rows, first, last)


if __name__ == "__main__":
    unittest.main()
