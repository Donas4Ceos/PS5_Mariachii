# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only

"""Verify work volume, all tiles and warm-pipeline capture fidelity."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile


def verify_schedule(path, frames):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from frame_metrics import read_rows

    rows = read_rows(path.read_bytes())
    if len(rows) != int(frames):
        raise ValueError("missing present in dense frame timeline")
    for row in rows:
        # The planner can finish either before or after the join is requested.
        # Both dependencies must complete before ring publication and guest wake.
        for chain in ("SealEnd RenderDequeued VertexBegin GeometryBegin GeometryEnd GeometryReady",
                      "VertexBegin ResolveBegin GeometryJoin GeometryReady GeometryPublished Snapshot GuestExit",
                      "Snapshot RecordBegin RecordEnd CpuDone"):
            values = [row[k] for k in chain.split()]
            if None in values or values != sorted(values):
                raise ValueError(f"present {row['Seq']} violates {chain}: {values}")


def main():
    runner, replay, rom, *modes = sys.argv[1:]
    verify = Path(__file__).resolve().parents[1] / "tests/ounce/texture_stream/verify.py"
    stress = "--stress" in modes
    cube = any(m.startswith("--cube") for m in modes)
    frames = "24" if stress else "9"
    with tempfile.TemporaryDirectory(prefix="mariachii-texture-") as tmp:
        root = Path(tmp)
        live, log = root / "live.png", root / "run.log"
        cmd = [runner, rom, "--arg", " ".join([Path(rom).name, "--ctest", *modes]),
               "--frames", frames, "--expect-exit", "--timeout-ms", "120000",
               "--expect-varies", "--expect-nonblack", "--out", live,
               "--expect-sdmc-file", "texture_stream.txt:PASS"]
        probes = [sys.executable, verify, live, "--log", log]
        if stress:
            cmd.extend(["--heap-mib", "1536", "--dm-mib", "4096"])
            probes.append("--stress")
        if "--wide-array" in modes:
            probes.append("--wide-array")
            cmd.extend(["--heap-mib", "1024", "--dm-mib", "2048"])
        if "--dense" in modes:
            probes.append("--dense")
            cmd.extend(["--timeline", root / "schedule.bin"])
        if "--grid" in modes:
            probes.extend(["--grid", modes[modes.index("--grid") + 1]])
        if "--cube-mip" in modes:
            probes.append("--cube-mip")
        if cube:
            probes.extend(["--grid", "3x2"])
        # Use a warm pipeline, after Stage 1 has specialized its constant buffer hints.
        capture = root / "warm.mframe"
        if cube or "--dynamic-layer" in modes or "--high-tic" in modes:
            cmd.extend(["--capture-first", capture, "--capture-frame", "2"])
        with log.open("wb") as output:
            proc = subprocess.run(cmd, stdout=output, stderr=subprocess.STDOUT)
        print(log.read_text(errors="replace"), flush=True)
        proc.check_returncode()
        if "--dense" in modes:
            verify_schedule(root / "schedule.bin", frames)
        if "--wide-array" in modes:
            text = log.read_text(errors="replace")
            initial, present, _ = text.partition("nx2:vi2: Present #")
            if not present or "176/176 bound" not in initial or "host=1152x1152x176 (skip=0" not in initial:
                sys.exit("Full native array was not resident")
        if os.getenv("MARIACHII_TEST_ASYNC"):
            records = [s for s in log.read_text(errors="replace").splitlines() if "cold pipelines" in s]
            if not records or any("unresolved=0 " not in s for s in records):
                sys.exit("Expected every queued pipeline to publish before recording")
        subprocess.run(probes, check=True)
        if "--capture-first" in cmd:
            subprocess.run([replay, capture, "--repeat", "3", "--expect-stable", "--expect-complete",
                            "--expect-nonblack", "--expect-reference", "--out", root / "replayed.png"], check=True)


if __name__ == "__main__":
    main()
