#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Read Direct Memory snapshots from a klog. Supply --elf from the same PS5 link to resolve physical owners."""

import argparse
from bisect import bisect_right
from collections import Counter
import json
import math
from pathlib import Path
import re
from statistics import median
import struct
import subprocess
import sys

MIB = 1 << 20
ALLOC = "__wrap_sceKernelAllocateDirectMemory"
FREE = "__wrap_sceKernelReleaseDirectMemory"


def category(name):
    for text, key in (
        ("GuestMemory::FlexPackAlloc", "packed_dm"),
        ("GuestMemory::AllocPhys64KBatch", "guest"),
        ("::PwAlloc(", "heap_pw"),
        ("PipelineCache::", "pipeline_cushions"),
        ("videoout_", "wsi"),
        ("radv_ps5_", "radv"),
        ("ps5p_allocate_direct", "sdk_direct"),
    ):
        if text in name:
            return key
    return name


class Symbols:
    """Check each x86-64 call destination as well as the linker anchor offsets."""

    def __init__(self, path):
        output = subprocess.check_output(["nm", "-nSC", "--defined-only", path], text=True)
        self.starts, self.symbols = [], {}
        wrappers = {}
        for line in output.splitlines():
            parts = line.split(maxsplit=3)
            if len(parts) != 4 or parts[2] not in ("t", "T"):
                continue
            addr, size = int(parts[0], 16), int(parts[1], 16)
            if parts[3] in (ALLOC, FREE):
                wrappers[parts[3]] = addr
            if size:
                self.starts.append(addr)
                self.symbols[addr] = (addr + size, parts[3])
        if ALLOC not in wrappers or FREE not in wrappers:
            raise ValueError("ELF lacks Direct Memory wrappers")
        self.anchor = wrappers[ALLOC]
        self.release_delta = wrappers[FREE] - self.anchor
        with open(path, "rb") as stream:
            header = stream.read(64)
            if header[:6] != b"\x7fELF\x02\x01" or struct.unpack_from("<H", header, 18)[0] != 62:
                raise ValueError("expected a little-endian x86-64 ELF")
            phoff = struct.unpack_from("<Q", header, 32)[0]
            size, count = struct.unpack_from("<HH", header, 54)
            for i in range(count):
                stream.seek(phoff + i * size)
                kind, flags, offset, va, _, length = struct.unpack("<IIQQQQ", stream.read(40))
                if kind == 1 and flags & 1 and va <= self.anchor < va + length:
                    stream.seek(offset)
                    self.code = stream.read(length)
                    self.base = va
                    break
            else:
                raise ValueError("allocation wrapper is outside executable text")

    def resolve(self, delta):
        if delta == 0:
            return "site_table_overflow"
        pc = self.anchor + delta
        end = pc - self.base
        if not 5 <= end <= len(self.code):
            raise ValueError(f"ELF mismatch at relative allocation site {delta}")
        index = bisect_right(self.starts, pc - 1) - 1
        if index < 0 or self.symbols[self.starts[index]][0] < pc:
            raise ValueError(f"missing symbol at relative allocation site {delta}")
        direct = self.code[end - 5] == 0xE8 and pc + struct.unpack_from("<i", self.code, end - 4)[0] == self.anchor
        if not direct:
            # PGO can hoist the wrapper address into a register before a loop
            # of 64 KiB piece allocations. Require a matching RIP-relative LEA
            # to that register in this same function near the indirect call.
            op = self.code[end - 1]
            if self.code[end - 2] != 0xFF or not 0xD0 <= op <= 0xD7:
                raise ValueError(f"ELF mismatch at relative allocation site {delta}")
            prefix = 0x4C if self.code[end - 3] == 0x41 else 0x48
            lea = bytes((prefix, 0x8D, 5 + (op - 0xD0) * 8))
            first = max(end - 256, self.starts[index] - self.base)
            pos = self.code.rfind(lea, first, end - 6)
            if pos < 0 or self.base + pos + 7 + struct.unpack_from("<i", self.code, pos + 3)[0] != self.anchor:
                raise ValueError(f"ELF mismatch at relative allocation site {delta}")
        return category(self.symbols[self.starts[index]][1])


def parse_logical(line):
    used, total = map(int, re.search(r"dm_used=(\d+)/(\d+)", line).groups())
    values = {k: int(v) for k, v in re.findall(r"\b([a-z_]+)=(\d+)", line)}
    reserved = {}
    reusable = 0
    for key, extra in re.findall(r"(guest|tex_slab|rt)=\d+\(\+(\d+) free\)", line):
        reserved[key] = values[key] + int(extra)
        reusable += int(extra)
    for key in ("tex_ded", "rings", "sparse", "heap_pw", "packed_dm"):
        if key in values:
            reserved[key] = values[key]
    if not {"guest", "tex_slab", "rt"} <= reserved.keys():
        raise ValueError("incomplete logical allocation summary")
    return dict(used=used, total=total, free=values["free"], largest=values["largest"],
                logical_occupied=sum(reserved.values()) - reusable,
                logical=reserved, reusable_subset=reusable, log_untracked=values["untracked"],
                rounding=used - sum(reserved.values()) - values["untracked"])


def parse_physical(line, symbols):
    header, marker, sites = line.partition(" sites")
    if not marker:
        raise ValueError("truncated physical allocation summary")
    v = {k: int(n) for k, n in re.findall(r"\b([a-z_]+)=(-?\d+)", header)}
    if symbols and v["release"] != symbols.release_delta:
        raise ValueError("ELF mismatch at release wrapper")
    scale = v["unit"] / MIB
    owners = Counter()
    seen = set()
    for token in sites.split():
        delta, pages = map(int, token.split("="))
        if delta in seen or pages < 0:
            raise ValueError("invalid or duplicate allocation site")
        seen.add(delta)
        key = symbols.resolve(delta) if symbols else f"site_{delta}"
        owners[key] += pages * scale
    used = (v["total"] - v["free"]) * scale
    result = dict(frame=v["frame"], physical_total=v["total"] * scale,
                  committed=used, ledger_peak=v["peak"] * scale,
                  physical_free=v["free"] * scale, physical_largest=v["largest"] * scale,
                  free_outside_largest=(v["free"] - v["largest"]) * scale,
                  free_ranges=v["ranges"], owners=dict(owners), owner_errors=v["errors"],
                  ledger_skew=v["live"] * scale - sum(owners.values()),
                  kernel_minus_owners=used - sum(owners.values()))
    for key in ("heap_va", "heap_live", "heap_mapped", "heap_peak", "jit_reserved", "jit_dm", "jit_flex",
                "sparse_reserved", "tex_retired", "stack_live", "stack_cached", "initial_delta"):
        if key in v:
            result[key] = v[key] * scale
    if "heap_mapped" in result and "sdk_direct" in owners:
        result["sdk_remainder"] = owners["sdk_direct"] - sum(result.get(key, 0)
            for key in ("heap_mapped", "jit_dm", "stack_live", "stack_cached"))
    if "heap_mapped" in result and "heap_live" in result:
        result["heap_unused"] = result["heap_mapped"] - result["heap_live"]
    return result


def explain_gap(logical, physical):
    """Reconcile the logged untracked value. Keep projection drift and rounding explicit."""
    owners = physical["owners"]
    pools = logical["logical"]
    gap = {k: v for k, v in owners.items() if k not in ("guest", "heap_pw", "packed_dm", "radv")}
    for key in ("guest", "heap_pw", "packed_dm"):
        gap[key + "_delta"] = owners.get(key, 0) - pools.get(key, 0)
    gap["radv_minus_gpu_pools"] = owners.get("radv", 0) - sum(
        pools.get(k, 0) for k in ("tex_slab", "tex_ded", "rt", "rings", "sparse"))
    gap["kernel_minus_owners"] = physical["kernel_minus_owners"]
    gap["estimate_minus_kernel"] = logical["used"] - physical["committed"]
    gap["rounding"] = -logical["rounding"]
    return gap


def host_reserve(row, include_radv):
    """MiB to precommit in a shared-DM host run. Never charge guest or emulated Vulkan pools twice."""
    if "untracked_breakdown" not in row:
        raise ValueError("reserve needs a paired physical sample with matching --elf")
    residual = row["kernel_minus_owners"]
    if row["owner_errors"] or row["ledger_skew"] or residual < 0 or row.get("initial_delta", residual) != residual:
        raise ValueError("inconsistent physical snapshot, select another sample with --frames")
    external = sum(row["owners"].get(k, 0) for k in ("sdk_direct", "wsi", "pipeline_cushions", "heap_pw"))
    if include_radv:
        # This can include untagged resources, rounding and sampling skew.
        extra = row["untracked_breakdown"]["radv_minus_gpu_pools"]
        if extra < 0:
            raise ValueError("negative RADV residual, select another sample with --frames")
        external += extra
    reserve = math.ceil(external + residual)
    if not 0 < reserve < row["physical_total"] <= 16384:
        raise ValueError("invalid external commitments or pool size")
    return reserve


def records(lines, symbols=None):
    pending = None
    for number, line in enumerate(lines, 1):
        if "mem_acct[" in line:
            if pending is not None:
                yield pending
            pending = dict(line=number, **parse_logical(line))
        elif "dm_sites:" in line:
            physical = parse_physical(line, symbols)
            if pending is None:
                pending = dict(line=number)
            elif symbols:
                physical["untracked_breakdown"] = explain_gap(pending, physical)
            pending.update(physical)
            yield pending
            pending = None
    if pending is not None:
        yield pending


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--elf", type=Path, help="matching unstripped build/ps5/bin/mariachii-ps5")
    parser.add_argument("--all", action="store_true", help="show every sample, default is the highest usage")
    parser.add_argument("--frames", type=int, nargs=2, metavar=("FIRST", "LAST"),
                        help="inclusive range of frame-tagged physical samples")
    parser.add_argument("--host-reserve", choices=("external", "with-radv"),
                        help="print --dm-reserve-mib for the highest-usage sample. External costs include "
                             "SDK, WSI, cushions, piecewise heap and kernel residual. with-radv also adds "
                             "the measured RADV minus logical GPU pool difference.")
    args = parser.parse_args()
    if args.host_reserve and (not args.elf or args.all):
        parser.error("--host-reserve requires --elf and a single result (omit --all)")
    try:
        symbols = Symbols(args.elf) if args.elf else None
        with args.log.open(errors="replace") as stream:
            rows = list(records(stream, symbols))
    except (ValueError, KeyError, AttributeError, OSError, struct.error, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    if args.frames:
        first, last = args.frames
        rows = [r for r in rows if "frame" in r and first <= r["frame"] <= last]
    if not rows:
        parser.error("no Direct Memory snapshots")
    summary = {}
    for key in ("committed", "physical_free", "physical_largest", "reusable_subset", "tex_retired"):
        values = [r[key] for r in rows if key in r]
        if values:
            summary[key] = dict(count=len(values), minimum=min(values), median=median(values), maximum=max(values))
    peak = max(rows, key=lambda row: (row.get("committed", row.get("used", 0)), row["line"]))
    if args.host_reserve:
        try:
            reserve = host_reserve(peak, args.host_reserve == "with-radv")
        except ValueError as exc:
            parser.error(str(exc))
        print(f"frame {peak['frame']}, {args.host_reserve} simulated aggregate, "
              f"no address or lifetime replay", file=sys.stderr)
        print(reserve)
        return
    print(json.dumps(dict(unit="MiB", count=len(rows), snapshot_statistics=summary,
                          note="Physical and logical views overlap. Differences include sampling skew.",
                          samples=rows if args.all else [peak]), indent=2))


if __name__ == "__main__":
    main()
