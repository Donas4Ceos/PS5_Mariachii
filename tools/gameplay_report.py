#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Render one or more private frame_metrics JSON results as portable Markdown."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re


def value(x, precision=2):
    if x is None:
        return "—"
    if isinstance(x, int):
        return str(x)
    return f"{x:.{precision}f}"


def render(documents):
    output = ["# PS5 Pro gameplay measurements", "",
              "Intervals use the preceding present as their anchor. A selected subset keeps each original interval. "
              "A dash indicates missing evidence. A partial set of displayed intervals has no whole-route display rate.",
              "", "A missed deadline means the display held a frame longer than the stable guest interval allowed. "
              "A change in guest mode is excluded from that count. Reported drops are the emulator’s separate counter. "
              "The held refresh count measures extra display time. It cannot identify different presents with identical pixels.",
              "", "Times use milliseconds unless marked otherwise. P95, P99 and P99.9 are nearest ranks from per-frame data. "
              "The CPU path is elapsed time from the earlier of guest exit and the first submission to host queue submission return. "
              "JIT, scheduler, compiler and memory totals can include concurrent threads. "
              "The GPU timestamps bracket the primary command buffer. Preceding uploads are outside that interval. "
              "Memory gauges are sampled. Diagnostics and burst captures follow the timed route.", ""]

    def table(headers, rows):
        output.append("| " + " | ".join(headers) + " |")
        output.append("|---|" + "---:|" * (len(headers) - 1))
        for row in rows:
            output.append("| " + " | ".join(row) + " |")
        output.append("")

    for doc in documents:
        meta = doc["metadata"]
        if not re.fullmatch("[0-9a-fA-F]{64}", meta.get("build_sha256") or ""):
            raise ValueError("an exact build hash is required")
        if not all(meta.get(k) for k in ("workload", "scene", "input")):
            raise ValueError("provide workload, scene and input in frame_metrics")
        output.extend([f"## Workload {meta['workload']} · {meta['scene']}", "",
                       f"Build `{meta['build_sha256']}`", "", f"Input `{meta['input']}`", ""])
        if meta.get("motion"):
            a = meta["motion"]
            output.extend([f"{a['legs']} acknowledged legs over {a['seconds']:.3f} s. "
                           f"Boundary margins were {a['head_ms']:.2f} ms before the anchor and "
                           f"{a['tail_ms']:.2f} ms after the last complete request. "
                           f"Input log SHA-256 `{meta['motion_sha256']}`.", ""])
        for label, section in doc["results"].items():
            if not section["frames"]:
                continue
            m, rates = section["metrics"], section["per_guest_second"]
            def stat(k, measure="total"):
                return (m.get(k) or {}).get(measure)

            def rate(k):
                return value((section["streams"].get(k) or {}).get("fps"), 3)

            intervals = Counter()
            for ticks, count in section.get("display_intervals", {}).items():
                ticks = int(ticks)
                intervals[str(ticks) if ticks <= 4 else "5+"] += count
            observations = ", ".join(f"{n} × {k}" for k, n in intervals.items()) or "unavailable"
            output.extend([f"### {label.capitalize()}", "",
                           f"Presents {section['first']}–{section['last']} cover {section['frames']} intervals. "
                           f"Guest requests per second averaged {rate('guest')}, queue returns {rate('queue')} "
                           f"and observed displays {rate('shown')}.", "",
                           "Guest modes " + ", ".join(f"{n} × {k}" for k, n in section["guest_modes"].items()) + ". "
                           f"Observed refresh intervals by length in vblanks were {observations}.", "",
                           f"Reported drops {value(stat('ReportedDrop'))}. Missed deadlines "
                           f"{value(stat('missed_deadline'))} across {value(stat('missed_deadline', 'n'))} comparable intervals. "
                           f"Extra held refreshes {value(stat('extra_held_vblanks'))}.", ""])
            if section.get("refresh_millihz"):
                modes = ", ".join(f"{n} × {int(hz) / 1000:g} Hz" for hz, n in section["refresh_millihz"].items())
                output.extend([f"Hardware refresh samples {modes}. "
                               f"Intervals over 16.67 ms included {value(stat('shown_over_1667'))} of "
                               f"{value(stat('shown_over_1667', 'n'))} observed displays and "
                               f"{value(stat('producer_over_1667'))} of {value(stat('producer_over_1667', 'n'))} "
                               "producer cycles.", ""])
            if section.get("renderer_masks"):
                output.extend(["Renderer CPU masks " + ", ".join(
                    f"{n} × {k}" for k, n in section["renderer_masks"].items()) + ".", ""])
            fields = [
                ("Display", "shown_interval_ms"), ("Guest requests", "guest_interval_ms"),
                ("Queue returns", "queue_interval_ms"), ("Request to display", "request_to_shown_ms"),
                ("Draws", "Draws"), ("Passes", "Passes"), ("Macros", "Macros"), ("Compute dispatches", "Computes"),
                ("Guest wall", "guest_wall_ms"), ("Request to vertex", "request_to_vertex_ms"),
                ("Vertex to snapshot", "vertex_to_snapshot_ms"), ("Snapshot to guest exit", "snapshot_to_exit_ms"),
                ("Producer cycle", "producer_cycle_ms"), ("Guest JIT sum", "guest_jit_ms"),
                ("Guest scheduler waits", "guest_sched_wait_ms"), ("Stage 1 active", "parse_active_ms"),
                ("Renderer queue", "renderer_queue_ms"), ("Vertex preflight", "vertex_ms"),
                ("Draws planned during parse", "PrefixDraws"), ("Reused pipelines", "PrefixPipelines"),
                ("Reused geometry plans", "PrefixGeometry"), ("Early planning", "prefix_ms"),
                ("Constant references planned", "PrefixConstants"),
                ("Sealed vertex check", "vertex_check_ms"),
                ("Unique index ranges", "IndexRanges"),
                ("Geometry ranges", "GeometryRoots"), ("Checks during resolve", "GeometryProbed"),
                ("Static geometry hits", "GeometryResident"), ("Background geometry check", "geometry_probe_ms"),
                ("Index validation", "index_check_ms"),
                ("Index bytes scanned", "IndexScannedBytes"),
                ("Index bytes reused", "IndexReusedBytes"),
                ("Geometry plan", "geometry_plan_ms"), ("Plan during resolve", "geometry_overlap_ms"),
                ("Geometry join", "geometry_join_ms"), ("Geometry publication", "geometry_publish_ms"),
                ("Resolve", "resolve_ms"),
                ("Vertex and resolve", "vertex_resolve_ms"), ("Record", "record_span_ms"),
                ("Worker span", "worker_span_ms"), ("Primary", "primary_ms"), ("GPU primary", "gpu_busy_ms"),
                ("Next parse overlap", "next_parse_overlap_ms"), ("CPU path", "cpu_path_ms"),
                ("CPU exposed", "cpu_exposed_ms"), ("First queued relative to window", "first_ready_from_window_ms"),
                ("First queued relative to prior recording end", "first_ready_from_record_end_ms"),
                ("Queued wait within prior recording window", "queued_during_record_ms"),
                ("Request to parse completion", "parse_tail_ms"),
                ("Guest exit to first submission", "first_submit_ms"),
                ("Guest exit to busiest submission", "peak_submit_ms"),
                ("Busiest submission enqueue", "peak_enqueue_ms"),
                ("Busiest submission queue wait", "peak_queue_wait_ms"),
                ("Busiest submission parse", "peak_parse_ms"),
                ("Busiest submission words", "PeakWords"),
                ("External fence bypasses", "ExternalResumes"), ("GPU watchdog bypasses", "WatchdogResumes"),
                ("GPU frame boundary bypasses", "SealResumes"),
                ("Draws without a pipeline", "MissingPipelineDraws"),
                ("Image allocation or binding failures", "ImageFailures"),
                ("Unsupported texture loads", "UnsupportedTextures"),
                ("Cold pipeline path", "cold_pipeline_ms"), ("Constant join", "constant_join_ms"),
                ("Compute resolve", "compute_resolve_ms"), ("Geometry and bindings", "geometry_bindings_ms"),
                ("Serial bindings", "serial_bindings_ms"), ("Storage relocations", "StorageRelocations"),
                ("Storage relocation", "storage_relocate_ms"), ("Snapshot commit", "snapshot_commit_ms"),
                ("Shader compilation", "shader_compile_ms"), ("Swap reads", "swap_read_ms"),
                ("Swap writes", "swap_write_ms"), ("Guest faults", "guest_fault_ms"),
                ("Lazy storage reads", "lazy_swap_ms"), ("Residency locks", "lock_ms"),
                ("IO pinning", "pin_ms"), ("Free DM in MiB", "dm_free_mib"),
                ("Largest free DM in MiB", "dm_largest_mib")]
            for i in range(6):
                fields.extend([(f"Core {i} JIT", f"core{i}_jit_ms"), (f"Core {i} wait", f"core{i}_wait_ms")])
            fields = [(label, k) for label, k in fields if k in m]
            columns = ("n", "min", "mean", "median", "p95", "p99", "p999", "max", "max_seq")
            table(["Measure", "N", "Min", "Mean", "Median", "P95", "P99", "P99.9", "Max", "Peak present"],
                  ([label] + [value(stat(k, col), 3) for col in columns] for label, k in fields))
            table(["Event", "Count", "Per guest second"],
                  ([k, value(stat(k)), value(rates.get(k), 3)] for k in rates))
            output.extend([f"Cumulative time in read calls {value(stat('swap_read_ms'))} ms, "
                           f"write calls {value(stat('swap_write_ms'))} ms, "
                           f"shader compilation {value(stat('shader_compile_ms'))} ms.", ""])
    return "\n".join(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        print(render(json.loads(path.read_text()) for path in args.reports))
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
