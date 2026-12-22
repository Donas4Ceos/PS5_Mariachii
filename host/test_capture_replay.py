# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only

"""Exercise capture, corruption detection, cold and restored rendering against one present."""
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    runner, replay, rom, *modes = sys.argv[1:]
    history = Path(rom).stem == "gpu_history"
    heavy = "--heavy" in modes
    frame_number = "2" if history else "1"
    with tempfile.TemporaryDirectory(prefix="mariachii-replay-") as tmp:
        path = Path(tmp)
        frame, live, result = path / "test.mframe", path / "live.png", path / "replay.png"
        reference, manifest = path / "reference.png", path / "manifest.tsv"
        probes = []
        if history:
            for rgb in ("480,270,48,96,216,5", "1440,270,208,88,40,5",
                        "480,810,136,56,192,5", "1440,810,24,184,136,5"):
                probes.extend(["--expect-rgb", rgb])
        subprocess.run([runner, rom, "--arg", " ".join([Path(rom).name, "--ctest", *modes]),
                        "--frames", "2" if history else "4", "--expect-exit", "--expect-nonblack",
                        "--expect-varies", "--capture-first", frame, "--capture-frame", frame_number,
                        "--out", live, *probes], check=True)
        data = frame.read_bytes()
        if data[:8] != b"MFRAME04":
            sys.exit("Missing version 4 envelope")
        subprocess.run([replay, frame, "--coverage", "--expect-complete", "--manifest", manifest,
                        "--reference-out", reference], check=True)
        rows = manifest.read_text().splitlines()
        if not rows[0].startswith("version\t4\tframe\t" + frame_number + "\ttruncated\t0"):
            sys.exit("Wrong present or incomplete capture")
        if not any(row.startswith("image\t") for row in rows):
            sys.exit("Missing image payload")
        sources = [row.split("\t") for row in rows if row.startswith(("draw\t", "compute\t"))]
        if any(len(fields) != 9 or not int(fields[8], 16) for fields in sources):
            sys.exit("Missing shader lookup fingerprint")
        if heavy and (sum(row.startswith("storage\t") for row in rows) != 6400 or
                      sum(row.startswith("draw\t") for row in rows) != 9600):
            sys.exit("Heavy workload lost GPU-written ranges or indirect draws")
        subprocess.run([replay, frame, "--repeat", "3", "--compare-targets", "--expect-stable", "--expect-complete",
                        "--expect-reference", "--expect-nonblack", "--out", result], check=True)
        if live.read_bytes() != reference.read_bytes() or reference.read_bytes() != result.read_bytes():
            sys.exit("Live, reference and replay PNGs differ")
        # Check a separate process with no inherited render targets or buffer state.
        subprocess.run([replay, frame, "--expect-reference", "--expect-complete",
                        "--out", path / "independent.png"], check=True)
        # Upgrade #1: Pre-Stage-1 raw pushbuffer replay produces bit-exact reference output.
        s1_out = path / "from_stage1.png"
        subprocess.run([replay, frame, "--from-stage1", "--expect-nonblack",
                        "--expect-reference", "--out", s1_out], check=True)
        if live.read_bytes() != s1_out.read_bytes():
            sys.exit("--from-stage1 PNG differs from live PNG")
        # Upgrade #3: Zero-recapture live repeat + synthetic RT/SSBO aliasing torture.
        subprocess.run([replay, frame, "--repeat-live", "3", "--torture-aliasing",
                        "--expect-nonblack", "--out", path / "torture.png"], check=True)
        # Upgrade #2: Multi-frame MSEQ01 capture & live replay without ResetReplayState().
        if not heavy:
            seq_file = path / "test.mseq"
            seq_frames = "2" if history else "3"
            subprocess.run([runner, rom, "--arg", " ".join([Path(rom).name, "--ctest", *modes]),
                            "--frames", "2" if history else "4", "--expect-exit", "--expect-nonblack",
                            "--expect-varies", "--capture-seq", seq_file, seq_frames,
                            "--capture-frame", "1"], check=True)
            sdata = seq_file.read_bytes()
            if sdata[:8] != b"MSEQ01\x00\x00":
                sys.exit("Missing MSEQ01 envelope")
            seq_out = path / "seq.png"
            seq_s1 = path / "seq_s1.png"
            nonblack_flag = [] if history else ["--expect-nonblack"]
            subprocess.run([replay, seq_file, "--seq", *nonblack_flag,
                            "--expect-reference", "--out", seq_out], check=True)
            subprocess.run([replay, seq_file, "--seq", "--from-stage1", *nonblack_flag,
                            "--expect-reference", "--out", seq_s1], check=True)
            if history and (seq_out.read_bytes() != live.read_bytes() or seq_s1.read_bytes() != live.read_bytes()):
                sys.exit(".mseq or .mseq --from-stage1 final frame PNG differs from live PNG")
            bad_seq = path / "bad.mseq"
            bad_seq.write_bytes(sdata[:-1] + bytes([sdata[-1] ^ 1]))
            if subprocess.run([replay, bad_seq, "--seq", "--out", path / "bad.png"]).returncode != 1:
                sys.exit("Corrupt .mseq accepted or reader crashed")
        broken = path / "broken.mframe"
        body = bytearray(data)
        body[len(body) // 2] ^= 0x40
        for bad in (data[:-1], data[:len(data) // 2], data + b"x", body):
            broken.write_bytes(bad)
            if subprocess.run([replay, broken, "--coverage", "--expect-complete"]).returncode != 1:
                sys.exit("Corrupt capture accepted or reader crashed")


if __name__ == "__main__":
    main()
