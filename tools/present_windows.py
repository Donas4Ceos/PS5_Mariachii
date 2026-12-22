#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Summarize a contiguous range of 30-present klog samples. No scene inference."""

import argparse
import re
import statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log")
    parser.add_argument("first", type=int)
    parser.add_argument("last", type=int)
    parser.add_argument("--min-draws", type=int, help="also summarize windows with at least this many draws at the sample boundary")
    args = parser.parse_args()
    if args.first < 60 or args.last < args.first or args.first % 30 or args.last % 30:
        parser.error("select inclusive multiples of 30 after the startup window")

    rows = []
    fields = "draws avg30 gpu dt parse vb tex rec wait gc gw pc max sw drop".split()
    with open(args.log, errors="replace") as log:
        for line in log:
            match = re.search(r"nx2:vi2: Present #(\d+) \|", line)
            if not match or not args.first <= int(match[1]) <= args.last:
                continue
            if int(match[1]) != args.first + len(rows) * 30:
                parser.error(f"gap or duplicate at present {match[1]}")
            row = {k: float(v) for k, v in re.findall(r"(\w+)=([0-9.]+)", line)}
            if not row.keys() >= set(fields) or row["dt"] <= 0:
                parser.error(f"incomplete sample at present {match[1]}")
            rows.append(row)
    if len(rows) != (args.last - args.first) // 30 + 1:
        parser.error("range extends beyond available samples")
    summarize(rows, fields)
    if args.min_draws is not None:
        selected = [row for row in rows if row["draws"] >= args.min_draws]
        print(f"Subset with sampled draws >= {args.min_draws} (may be discontinuous)")
        if selected:
            summarize(selected, fields)
        else:
            print("No matching samples")


def summarize(rows, fields):
    mean_dt = statistics.mean(r["dt"] for r in rows)
    print(f"{len(rows)} windows, estimated {mean_dt * len(rows) * .03:.2f} s, "
          f"{1000 / mean_dt:.2f} FPS, {sum(r['drop'] for r in rows):.0f} reported drops")
    print("swap intervals", sorted({int(r["sw"]) for r in rows}))
    print("windows with dt above 16.75 ms", sum(r["dt"] > 16.75 for r in rows))
    print("field      min   median      max")
    for key in fields[:-2]:
        values = [row[key] for row in rows]
        print(f"{key:6} {min(values):7.2f} {statistics.median(values):8.2f} {max(values):8.2f}")


if __name__ == "__main__":
    main()
