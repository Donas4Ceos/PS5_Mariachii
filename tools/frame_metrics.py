#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Analyze a binary timeline exported after a clean run via debug_client.py timeline.

Ranges are inclusive. The preceding present anchors the first interval. Durations
come from individual timestamps, even when selecting a discontinuous draw subset.
Use --csv for the underlying dependency timeline, including raw GPU clock ticks.
"""

import argparse
import csv
import hashlib
import json
import re
import statistics
import struct
from collections import Counter
from pathlib import Path


HEADER = struct.Struct("<8sQQQ")
MISSING = (1 << 64) - 1
REQUIRED = {"Seq", "Draws", "Passes", "Macros", "Request", "CallbackNs", "SwapInterval",
            "GuestHz", "SubmitOk", "PresentOk", "Empty"}


def read_rows(data):
    if len(data) < HEADER.size:
        raise ValueError("truncated frame timeline header")
    magic, fields, size, count = HEADER.unpack_from(data)
    if magic != b"MRFRAME1" or not 1 <= fields <= 512 or not 1 <= size <= 32768:
        raise ValueError("unsupported frame timeline header")
    start = HEADER.size + size
    if len(data) != start + 8 * count * fields:
        raise ValueError("truncated or oversized frame timeline")
    names = data[HEADER.size:start].decode("ascii").split("\0")
    if (names.pop() or len(names) != fields or len(set(names)) != fields or
            not REQUIRED.issubset(names) or any(not name.isidentifier() for name in names)):
        raise ValueError("invalid frame timeline columns")
    rows = []
    for values in struct.iter_unpack(f"<{fields}Q", memoryview(data)[start:]):
        row = {key: None if value == MISSING else value for key, value in zip(names, values)}
        if not row["Seq"] or (rows and row["Seq"] <= rows[-1]["Seq"]):
            raise ValueError("missing, duplicate or unordered sequence")
        rows.append(row)
    return rows


def elapsed(start, end):
    if start is None or end is None or start > end:
        return None
    return (end - start) / 1e6


def submitted(row):
    return row.get("SubmitOk") == 1 and row.get("Empty") == 0


def presented(row):
    return submitted(row) and row.get("PresentOk") == 1


def observed_interval(previous, row):
    # Hardware status tells us which marker is shown. Consecutive markers,
    # uninterrupted vblank observations and unchanged cadence are all required.
    if not (presented(row) and presented(previous)):
        return None
    for key in ("FlipMarker", "FlipVblank", "FlipShownNs", "FlipEpoch", "RefreshMilliHz", "FlipDivisor"):
        if row.get(key) is None or previous.get(key) is None:
            return None
    if (row["FlipMarker"] != previous["FlipMarker"] + 1 or
            any(row[k] != previous[k] for k in ("FlipEpoch", "RefreshMilliHz", "FlipDivisor"))):
        return None
    hz = row["RefreshMilliHz"] / 1000
    blanks = row["FlipVblank"] - previous["FlipVblank"]
    delta_ms = elapsed(previous["FlipShownNs"], row["FlipShownNs"])
    if not hz or not row["FlipDivisor"] or blanks <= 0 or not delta_ms:
        return None
    if abs(delta_ms * hz / 1000 - blanks) > 0.5:
        return None
    return delta_ms, blanks


def expected_vblanks(previous, row):
    # Only make deadline claims for an integral guest-to-display ratio,
    # allowing the common 59.94 / 60 difference. Skip mode transitions.
    if any(not row.get(k) or previous.get(k) != row[k] for k in ("GuestHz", "SwapInterval")):
        return None
    target = row["RefreshMilliHz"] * row["SwapInterval"] / (row["GuestHz"] * 1000)
    if abs(target - round(target)) > 0.01 * target or round(target) < row["FlipDivisor"]:
        return None
    return round(target)


DURATIONS = {
    "present_ipc_ms": ("Request", "GuestExit"), "present_wait_ms": ("Request", "Enqueue"),
    "present_queue_ms": ("Enqueue", "PresentStart"), "snapshot_ms": ("Enqueue", "Snapshot"),
    "wake_delay_ms": ("Snapshot", "GuestWake"), "pace_ms": ("GuestWake", "PaceEnd"),
    "ipc_reacquire_reply_ms": ("PaceEnd", "GuestExit"),
    "gpfifo_span_ms": ("FirstGpfifo", "LastGpfifo"), "first_copy_ms": ("FirstGpfifo", "FirstQueued"),
    "first_queue_ms": ("FirstQueued", "ParseBegin"), "parse_span_ms": ("ParseBegin", "ParseEnd"),
    "seal_ms": ("SealBegin", "SealEnd"), "vertex_ms": ("VertexBegin", "ResolveBegin"),
    "vertex_resolve_ms": ("VertexBegin", "ResolveEnd"),
    "renderer_queue_ms": ("SealEnd", "RenderDequeued"),
    "geometry_plan_ms": ("GeometryBegin", "GeometryEnd"),
    "geometry_join_ms": ("GeometryJoin", "GeometryReady"),
    "geometry_publish_ms": ("GeometryReady", "GeometryPublished"),
    "peak_enqueue_ms": ("PeakSubmit", "PeakQueued"),
    "peak_queue_wait_ms": ("PeakQueued", "PeakBegin"),
    "peak_parse_ms": ("PeakBegin", "PeakEnd"),
    "resolve_until_snapshot_ms": ("ResolveBegin", "Snapshot"),
    "resolve_after_snapshot_ms": ("Snapshot", "ResolveEnd"),
    "resolve_ms": ("ResolveBegin", "ResolveEnd"), "record_span_ms": ("RecordBegin", "RecordEnd"),
    "primary_ms": ("PrimaryBegin", "PrimaryEnd"), "submit_ms": ("SubmitBegin", "SubmitEnd"),
    "fence_retire_ms": ("SubmitBegin", "FenceNs"), "request_to_submit_ms": ("Request", "SubmitEnd"),
    "submit_to_flip_ms": ("SubmitEnd", "FlipSubmitNs"),
    "request_to_shown_ms": ("Request", "FlipShownNs"),
}
NS_FIELDS = {
    "guest_sched_wait_ms": "GuestSchedWaitNs",
    "constant_join_ms": "ConstantJoinNs", "compute_resolve_ms": "ComputeResolveNs",
    "geometry_bindings_ms": "GeometryAndBindingsNs", "serial_bindings_ms": "SerialBindingsNs",
    "storage_relocate_ms": "StorageRelocateNs", "snapshot_commit_ms": "SnapshotCommitNs",
    "cold_pipeline_ms": "ColdPipelineNs",
    "prefix_ms": "PrefixNs", "vertex_check_ms": "VertexCheckNs", "index_check_ms": "IndexCheckNs",
    "geometry_probe_ms": "GeometryProbeNs",
    **{f"core{i}_jit_ms": f"Core{i}JitNs" for i in range(6)},
    **{f"core{i}_wait_ms": f"Core{i}WaitNs" for i in range(6)},
    "guest_jit_ms": "GuestJitNs", "parse_active_ms": "ParseNs", "queue_wait_max_ms": "QueueWaitMaxNs",
    "next_parse_overlap_ms": "OverlapNs", "gpu_busy_ms": "GpuBusyNs", "shader_compile_ms": "ShaderCompileNs",
    "swap_read_ms": "SwapReadNs", "swap_write_ms": "SwapWriteNs", "lazy_swap_ms": "LazySwapNs",
    "guest_fault_ms": "FaultNs", "pin_ms": "PinNs", "lazy_ms": "LazyNs", "lock_ms": "UnitLockNs",
    "map_ms": "MapNs", "alloc_ms": "AllocNs", "decomp_ms": "DecompNs",
}
COUNTS = ("Draws", "Passes", "Macros", "Computes", "NumGpfifo", "ParkedSubmissions", "ForcedResumes",
          "ExternalResumes", "WatchdogResumes", "SealResumes",
          "PrefixDraws", "PrefixPipelines", "PrefixGeometry", "PrefixConstants", "IndexScannedBytes", "IndexReusedBytes", "IndexRanges",
          "GeometryRoots", "GeometryProbed", "GeometryResident",
          "ExtraChannelSubmissions", "Empty", "ReportedDrop", "Uploads", "Evictions", "Reuploads", "ImageFailures", "UnsupportedTextures",
          "PackedUnits", "PackedSwapUnits", "SwapReads", "LazySwapReads", "SwapWrites", "PeakWords", "StorageRelocations", "MissingPipelineDraws")


def frame(previous, row):
    m = {k: row.get(k) for k in COUNTS}
    m.update({k: elapsed(row.get(a), row.get(b)) for k, (a, b) in DURATIONS.items()})
    m.update({k: elapsed(0, row.get(field)) for k, field in NS_FIELDS.items()})
    for key, field in (("dm_free_mib", "DmFreeBytes"), ("dm_largest_mib", "DmLargestBytes")):
        m[key] = None if row.get(field) is None else row[field] / 2**20
    m["guest_interval_ms"] = elapsed(previous.get("Request"), row.get("Request")) or None
    m["callback_interval_ms"] = elapsed(previous.get("CallbackNs"), row.get("CallbackNs")) or None
    m["queue_interval_ms"] = m["callback_interval_ms"] if presented(row) and presented(previous) else None
    m["queue_present_ms"] = elapsed(0, row.get("QueuePresentNs")) if presented(row) else None
    m["shown_interval_ms"] = m["vblanks"] = m["missed_deadline"] = m["extra_held_vblanks"] = None
    m["geometry_overlap_ms"] = None
    plan = (row.get("GeometryBegin"), row.get("GeometryEnd"))
    resource = (row.get("ResolveBegin"), row.get("GeometryJoin"))
    if elapsed(*plan) is not None and elapsed(*resource) is not None:
        m["geometry_overlap_ms"] = max(0, min(plan[1], resource[1]) - max(plan[0], resource[0])) / 1e6
    observed = observed_interval(previous, row)
    if observed:
        m["shown_interval_ms"], m["vblanks"] = observed
        target = expected_vblanks(previous, row)
        if target:
            m["extra_held_vblanks"] = max(0, m["vblanks"] - target)
            m["missed_deadline"] = int(m["vblanks"] > target)

    # The guest (after prior snapshot/pacing) and parser (as submits arrive)
    # run concurrently. Both paths join before sealing. Measure wall latency
    # and the exposed tail after the previous submit, never summing branches.
    current = row.get("SubmitEnd") if submitted(row) else None
    prior = previous.get("SubmitEnd") if submitted(previous) else None
    m["submit_cycle_ms"] = elapsed(prior, current) or None
    start, first = previous.get("GuestExit"), row.get("FirstGpfifo")
    m["guest_wall_ms"] = elapsed(start, row.get("Request"))
    m["first_submit_ms"] = elapsed(start, row.get("FirstGpfifo"))
    m["peak_submit_ms"] = elapsed(start, row.get("PeakSubmit"))
    # One complete cycle of the producer. Parse overlaps guest work, and the
    # recording tail overlaps the next cycle. Partition by timestamps instead.
    m["producer_cycle_ms"] = elapsed(start, row.get("GuestExit"))
    m["request_to_vertex_ms"] = m["vertex_to_snapshot_ms"] = m["snapshot_to_exit_ms"] = None
    gates = (start, row.get("Request"), row.get("VertexBegin"), row.get("Snapshot"), row.get("GuestExit"))
    if all(t is not None for t in gates) and all(x <= y for x, y in zip(gates, gates[1:])):
        m["request_to_vertex_ms"] = elapsed(gates[1], gates[2])
        m["vertex_to_snapshot_ms"] = elapsed(gates[2], gates[3])
        m["snapshot_to_exit_ms"] = elapsed(gates[3], gates[4])
    m["cpu_path_ms"] = m["cpu_exposed_ms"] = None
    if m["guest_wall_ms"] is not None and first is not None:
        origin = min(start, first)
        m["cpu_path_ms"] = elapsed(origin, current)
        if m["submit_cycle_ms"]:
            m["cpu_exposed_ms"] = elapsed(max(prior, origin), current)
    window = previous.get("ParseWindow")
    m["first_ready_from_window_ms"] = m["first_ready_from_record_end_ms"] = None
    m["queued_during_record_ms"] = None
    if window is not None and row.get("FirstQueued") is not None:
        m["first_ready_from_window_ms"] = (row["FirstQueued"] - window) / 1e6
        # Signed. Positive means even an idle parser could not have
        # started this frame before the preceding recording completed.
        end = previous.get("RecordEnd")
        if end is not None and window <= end:
            m["first_ready_from_record_end_ms"] = (row["FirstQueued"] - end) / 1e6
            if elapsed(row["FirstQueued"], row.get("ParseBegin")) is not None:
                start_wait = max(window, row["FirstQueued"])
                m["queued_during_record_ms"] = max(0, min(end, row["ParseBegin"]) - start_wait) / 1e6
    m["parse_tail_ms"] = None
    if row.get("Request") is not None and elapsed(row.get("ParseBegin"), row.get("ParseEnd")) is not None:
        m["parse_tail_ms"] = max(0, row["ParseEnd"] - row["Request"]) / 1e6
    m["parse_window_ms"] = elapsed(row.get("ParseWindow"), row.get("RecordEnd"))
    begins, ends = [], []
    for worker in range(4):
        begin, end = row.get(f"Worker{worker}Begin"), row.get(f"Worker{worker}End")
        # The calling thread builds the primary while workers 1..3 record.
        if worker == 0 and begin is None and end is None:
            begin, end = row.get("PrimaryBegin"), row.get("PrimaryEnd")
        duration = elapsed(begin, end)
        m[f"worker{worker}_ms"] = duration
        if duration is not None:
            begins.append(begin)
            ends.append(end)
    m["worker_span_ms"] = elapsed(min(begins), max(ends)) if len(ends) == 4 else None
    # Retain both measurements. Even a single 59.94 Hz refresh is nominally
    # longer than the literal 16.67 ms threshold.
    for stream, key in (("shown", "shown_interval_ms"), ("producer", "producer_cycle_ms")):
        m[stream + "_over_1667"] = None if m[key] is None else int(m[key] > 16.67)
    return m


def distribution(samples):
    # Nearest-rank empirical percentiles, conventional midpoint median.
    present = sorted((value, seq) for seq, value in samples if value is not None)
    if not present:
        return None
    values = [v for v, _ in present]
    n = len(values)

    def quantile(per_mille):
        return values[(n * per_mille + 999) // 1000 - 1]

    return dict(n=n, min=values[0], mean=statistics.fmean(values), median=statistics.median(values),
                p95=quantile(950), p99=quantile(990), p999=quantile(999), max=values[-1],
                max_seq=present[-1][1], total=sum(values))


def select(rows, first, last):
    if first < 1 or first > last:
        raise ValueError("invalid inclusive present range")
    window = [r for r in rows if first - 1 <= r["Seq"] <= last]
    if len(window) != last - first + 2 or any(r["Seq"] != first - 1 + i for i, r in enumerate(window)):
        raise ValueError("missing present in range or missing preceding anchor (check ring retention)")
    return [(r, frame(p, r)) for p, r in zip(window, window[1:])]


def motion_range(rows, log):
    """Bind one complete acknowledged route to the console's monotonic clock."""
    ack = re.compile(r"pad btn=0x0 ms=(\d+) ls=\((-?\d+),(-?\d+)\) rs=\((-?\d+),(-?\d+)\) "
                     r"ns=(\d+) route=(\w+) leg=(\d+)")
    start = last = duration = legs = 0
    route = None
    released = False
    for line in log.splitlines():
        if "pad btn=" not in line:
            continue
        match = ack.search(line)
        if not match or released:
            raise ValueError("expected one sequence of timestamped motion acknowledgments")
        ms, lx, ly, rx, ry, ns = map(int, match.groups()[:6])
        if ns <= last or (last and ns > last + duration * 1_000_000):
            raise ValueError("nonmonotonic or expired motion hold, select a manual range")
        last, duration = ns, ms
        route = route or match[7]
        if route != match[7]:
            raise ValueError("motion route changed")
        if not ms and not any((lx, ly, rx, ry, int(match[8]))):
            released = True
            continue
        legs += 1
        if not ms or int(match[8]) != legs or not (lx or ly) or not (rx or ry):
            raise ValueError("missing or invalid movement leg")
        start = start or ns
    if not released or not legs or legs % 4:
        raise ValueError("complete motion cycles and final neutral acknowledgment required")

    requests = [r for r in rows if r["Request"] is not None]
    if (not requests or requests[0]["Request"] > start or requests[-1]["Request"] < last or
            any(a["Request"] >= b["Request"] for a, b in zip(requests, requests[1:]))):
        raise ValueError("timeline does not bracket the motion interval on the console clock")
    # The first in-range request anchors its successor. Trim only the trailing
    # boundary if its events crossed release. Keep all internal gaps visible.
    active = [r for r in requests if start <= r["Request"] <= last]
    ends = ("GuestExit", "CpuDone", "SubmitEnd", "CallbackNs", "FlipShownNs")
    while active and any((active[-1].get(k) or 0) > last for k in ends):
        active.pop()
    if len(active) < 2:
        raise ValueError("too few complete intervals during motion")
    info = dict(route=route, legs=legs, cycles=legs // 4, start_ns=start, neutral_ns=last,
                seconds=(last - start) / 1e9, head_ms=elapsed(start, active[0]["Request"]),
                tail_ms=elapsed(active[-1]["Request"], last))
    return active[0]["Seq"] + 1, active[-1]["Seq"], info


def summarize(samples):
    if not samples:
        return {"frames": 0}
    stats = {k: distribution((r["Seq"], m[k]) for r, m in samples) for k in samples[0][1]}
    n = len(samples)
    streams = {}
    for name in ("guest", "callback", "queue", "shown"):
        stat = stats[name + "_interval_ms"]
        # An incomplete interval set cannot establish the rate of the full range.
        streams[name] = (dict(seconds=stat["total"] / 1000, fps=1000 / stat["mean"])
                         if stat and stat["n"] == n else None)
    modes = Counter(f"{r.get('GuestHz')}Hz/{r.get('SwapInterval')}" for r, _ in samples)
    channels = {}
    for row, _ in samples:
        for i in range(4):
            prefix = f"Ch{i}"
            ch = row.get(prefix + "Id")
            if ch is None:
                continue
            agg = channels.setdefault(str(ch), dict(submissions=0, parked=0, parse_ms=0))
            agg["submissions"] += row[prefix + "Count"]
            agg["parked"] += row[prefix + "Parked"]
            agg["parse_ms"] += row[prefix + "ParseNs"] / 1e6
    rates = {}
    for k in ("Uploads", "Evictions", "Reuploads", "ImageFailures", "UnsupportedTextures", "SwapReads", "SwapWrites"):
        rates[k] = (stats[k]["total"] / streams["guest"]["seconds"]
                    if streams["guest"] and stats[k] and stats[k]["n"] == n else None)
    intervals = Counter(m["vblanks"] for _, m in samples if m["vblanks"] is not None)
    return dict(display_intervals=dict(sorted(intervals.items())), frames=n, first=samples[0][0]["Seq"], last=samples[-1][0]["Seq"],
                guest_modes=modes, streams=streams, channels=channels, per_guest_second=rates, metrics=stats,
                refresh_millihz=Counter(r["RefreshMilliHz"] for r, _ in samples if r.get("RefreshMilliHz")),
                renderer_masks=Counter(hex(r["RenderCpuMask"]) for r, _ in samples if r.get("RenderCpuMask")))


def print_stats(label, summary):
    print(f"\n{label} — {summary['frames']} frames")
    if not summary["frames"]:
        return
    print(f"Presents {summary['first']}..{summary['last']}, guest modes {dict(summary['guest_modes'])}")
    for name, stream in summary["streams"].items():
        result = f"{stream['seconds']:.6f} s, {stream['fps']:.4f} fps" if stream else "incomplete"
        print(f"{name:9} {result}")
    print("Per guest second", summary["per_guest_second"])
    print("Channels", summary["channels"])
    print("Display refreshes per observed interval", summary["display_intervals"])
    print(f"{'metric':28} {'n':>6} {'min':>10} {'mean':>10} {'median':>10} {'p95':>10} "
          f"{'p99':>10} {'p99.9':>10} {'max':>10} {'at':>7} {'sum':>11}")
    for key, s in summary["metrics"].items():
        if not s:
            print(f"{key:28} missing")
            continue
        values = " ".join(f"{s[k]:10.3f}" for k in ("min", "mean", "median", "p95", "p99", "p999", "max"))
        total = str(s["total"]) if key in COUNTS + ("missed_deadline", "extra_held_vblanks") else ""
        print(f"{key:28} {s['n']:6d} {values} {s['max_seq']:7d} {total:>11}")


NOTES = [
    "Guest, callback and Vulkan queue return intervals do not establish display delivery.",
    "Shown times are first vblank observations of confirmed VideoOut markers.",
    "GPU busy time measures the primary command buffer. Earlier uploads in the same batch are excluded.",
    "The memory gauges are sampled. Acquisition and eviction events are per-present deltas.",
    "Missed deadlines require continuous vblank observations at a comparable refresh and guest mode.",
    "Extra held vblanks count refreshes beyond guest pacing. Pixel duplication requires independent captures.",
    "Guest wall spans previous guest exit to request. CPU path spans earliest guest exit or GPFIFO to submit return.",
    "Guest JIT sums completed RunUntilHalt wall times over cores including compilation, faults and descheduling.",
    "Guest scheduler wait sums CoreSched condition waits including reacquisition. Neither is per-thread CPU time.",
    "CPU exposed excludes work before previous submit return. Submit cycle includes pacing and backpressure.",
    "Producer cycle spans consecutive guest exits. Ordered gates split work at request, vertex start and snapshot.",
    "Overlap belongs to the next parse during this recording window. Memory deltas cover all threads at CPU completion.",
    "Missing or partial evidence cannot certify delivery. Percentiles are empirical nearest ranks.",
]


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline", type=Path)
    parser.add_argument("first", type=int, nargs="?")
    parser.add_argument("last", type=int, nargs="?")
    parser.add_argument("--min-draws", type=int)
    builds = parser.add_mutually_exclusive_group()
    builds.add_argument("--build", type=Path, help="deployed executable to hash")
    builds.add_argument("--build-sha256")
    parser.add_argument("--workload")
    parser.add_argument("--scene", help="describe location and moving, stationary or loading condition")
    parser.add_argument("--input", help="input sequence or route")
    parser.add_argument("--motion", type=Path, help="hash input log, auto-select by console ns when range omitted")
    parser.add_argument("--csv", type=Path, help="write all selected raw and derived per-frame fields")
    parser.add_argument("--json", action="store_true", help="emit summary JSON")
    args = parser.parse_args()
    if args.build_sha256 and not re.fullmatch("[0-9a-fA-F]{64}", args.build_sha256):
        parser.error("expected a 64-digit SHA-256")
    try:
        rows = read_rows(args.timeline.read_bytes())
        if len(rows) < 2:
            raise ValueError("at least two presents required")
        first = args.first if args.first is not None else rows[0]["Seq"] + 1
        last = args.last if args.last is not None else rows[-1]["Seq"]
        metadata = dict(build_sha256=sha256(args.build) if args.build else args.build_sha256,
                        workload=args.workload, scene=args.scene, input=args.input,
                        motion_sha256=sha256(args.motion) if args.motion else None)
        if args.motion and args.first is None:
            first, last, metadata["motion"] = motion_range(rows, args.motion.read_text())
        samples = select(rows, first, last)
        if args.csv:
            with args.csv.open("x", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=list((samples[0][0] | samples[0][1]).keys()))
                writer.writeheader()
                for row, metrics in samples:
                    writer.writerow(row | metrics)
        results = {"entire range": summarize(samples)}
        if args.min_draws is not None:
            subset = [(r, m) for r, m in samples if r["Draws"] is not None and r["Draws"] >= args.min_draws]
            results[f"draws >= {args.min_draws} (possibly discontinuous)"] = summarize(subset)
        if args.json:
            print(json.dumps(dict(metadata=metadata, notes=NOTES, results=results), indent=2))
        else:
            print(metadata)
            print(*NOTES, sep="\n")
            for label, summary in results.items():
                print_stats(label, summary)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
