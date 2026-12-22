#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Pass-by-pass comparison of a live Mariachii frame against a Lichii EDEN_NX2_FRAME_DUMP.

  pull REMOTE_DIR REF_DIR [--kinds pass,buffer] [--keys raw,png]   fetch a Lichii dump from the console (FTP, no NLST)
  grab OUT_DIR                                                     every pass target + first-draw uniforms of a live frame
  diff OUT_DIR --ref REF_DIR                                       align passes by size and compare mean levels
  ubo  OUT_DIR --ref REF_DIR                                       diff first-draw uniform buffers (needs a _SAMPLED dump)
  host IMG_DIR --ref REF_DIR                                       same comparison for `mariachii-replay --pass-images IMG_DIR`

Keep OUT_DIR and REF_DIR outside the repository: they hold game data.
Lichii dumps a pass when the next clear or target change happens, so an entry identical to the
previous one shows the target before its own clear, not a missing draw.
"""
import argparse
import collections
import difflib
import glob
import json
import os
import re
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def client(*args, host=None):
    cmd = [sys.executable, os.path.join(HERE, "debug_client.py"), "--timeout", "60"]
    if host:
        cmd += ["--host", host]
    return subprocess.run(cmd + list(args), capture_output=True, text=True)


def f32(word):
    return struct.unpack("<f", struct.pack("<I", word))[0]


# ---------------------------------------------------------------- Lichii dump

def ref_entries(ref, kind="pass"):
    for line in open(os.path.join(ref, "manifest.jsonl")):
        entry = json.loads(line)
        if entry.get("kind") == kind:
            yield entry


def zstd_bytes(path):
    return subprocess.run(["zstd", "-dc", path], capture_output=True, check=True).stdout


def ref_image(ref, entry):
    """A dumped pass target as float32 (h, w, channels)."""
    import numpy as np
    raw = zstd_bytes(os.path.join(ref, entry["raw"]))
    w, h = entry["width"], entry["height"]
    n = w * h
    bpp = len(raw) // n
    if entry["format"] == "21" and bpp == 4:  # R11G11B10F
        v = np.frombuffer(raw, "<u4", n)

        def uf(bits, mant):
            e, m = bits >> mant, bits & ((1 << mant) - 1)
            return np.where(e == 0, np.ldexp(m / float(1 << mant), -14),
                            np.ldexp(1.0 + m / float(1 << mant), e.astype(np.int32) - 15))
        out = np.stack([uf(v & 0x7FF, 6), uf((v >> 11) & 0x7FF, 6), uf(v >> 22, 5)], -1)
    elif bpp == 16:
        out = np.frombuffer(raw, "<f4", n * 4).reshape(n, 4)
    elif bpp == 8:
        out = np.frombuffer(raw, "<f2", n * 4).reshape(n, 4)
    elif bpp == 4 and entry["format"] in ("0", "1", "2", "3", "51"):
        out = np.frombuffer(raw, "u1", n * 4).reshape(n, 4) / 255.0
    elif bpp == 4:
        out = np.frombuffer(raw, "<f4", n).reshape(n, 1)
    elif bpp == 2:
        out = np.frombuffer(raw, "<f2", n).reshape(n, 1)
    elif bpp == 1:
        out = np.frombuffer(raw, "u1", n).reshape(n, 1) / 255.0
    else:
        raise RuntimeError(f"format {entry['format']} with {bpp} bytes per pixel")
    return np.asarray(out, np.float32).reshape(h, w, -1)


def cmd_pull(args):
    from ftplib import FTP
    os.makedirs(args.ref, exist_ok=True)
    ftp = FTP()
    ftp.connect(args.host, 2121, timeout=60)
    ftp.login()

    def get(name):
        dst = os.path.join(args.ref, name)
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            return True
        try:
            with open(dst, "wb") as out:
                ftp.retrbinary(f"RETR {args.remote.rstrip('/')}/{name}", out.write)
            return True
        except Exception as error:  # a missing file must not stop the pull
            if os.path.exists(dst):
                os.remove(dst)
            print("miss", name, str(error)[:60])
            return False
    assert get("manifest.jsonl")
    kinds, keys, names = set(args.kinds.split(",")), args.keys.split(","), []
    for line in open(os.path.join(args.ref, "manifest.jsonl")):
        entry = json.loads(line)
        if entry.get("kind") in kinds:
            names += [entry[k] for k in keys if isinstance(entry.get(k), str)]
    names = list(dict.fromkeys(names))
    print(f"pulled {sum(get(n) for n in names)}/{len(names)} files")
    ftp.quit()


# ---------------------------------------------------------------- live frame

PASS_RE = re.compile(r"gpu_scan: PASS\[(\d+):(\d+)\] slot=\S+ img=\S+ va=0x(\S+) fmt=(\d+) (\d+)x(\d+)x(\d+)")


def cmd_grab(args):
    os.makedirs(os.path.join(args.out, "ubo"), exist_ok=True)
    text = client("pass_dump", host=args.host).stdout
    open(os.path.join(args.out, "pass_dump.txt"), "w").write(text)
    seen, index = {}, []
    for line in text.splitlines():
        m = PASS_RE.search(line)
        if m:
            nth = seen.get(m[3], 0)
            seen[m[3]] = nth + 1
            index.append(dict(p=int(m[1]), s=int(m[2]), va=m[3], fmt=int(m[4]), w=int(m[5]), h=int(m[6]), nth=nth))
    ok = 0
    for e in index:
        base = os.path.join(args.out, f"p{e['p']:03d}_{e['s']}")
        run = client("pass_image", e["va"], "--nth", str(e["nth"]), "--out", base, host=args.host)
        e["ok"] = run.returncode == 0 and os.path.exists(base + ".npy")
        ok += e["ok"]
        if e["ok"] and os.path.exists(base + ".png"):
            os.remove(base + ".png")
    json.dump(index, open(os.path.join(args.out, "index.json"), "w"))
    for p in sorted({e["p"] for e in index}):  # each from its own frame: fine for a static scene
        open(os.path.join(args.out, "ubo", f"p{p}.txt"), "w").write(client("pass_draws", str(p), host=args.host).stdout)
    print(f"{ok}/{len(index)} pass images in {args.out}")


def cmd_diff(args):
    import numpy as np
    mine = json.load(open(os.path.join(args.out, "index.json")))
    ref = list(ref_entries(args.ref))
    ka = [(e["width"], e["height"], e["slot"]) for e in ref]
    kb = [(e["w"], e["h"], e["s"]) for e in mine]

    def stats(a):
        px = a.reshape(-1, a.shape[2])[:, :3]
        px = px[np.isfinite(px).all(1)]
        return px.mean(0), float(np.percentile(px.max(1), 99.9))
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=ka, b=kb, autojunk=False).get_opcodes():
        if tag != "equal":
            for a in ref[i1:i2]:
                print(f"L p{a['pass']:02d}.{a['slot']} {a['width']}x{a['height']} d={a['draw_count']} (unmatched)")
            for b in mine[j1:j2]:
                print(f"{'':40s} M p{b['p']:02d}.{b['s']} {b['w']}x{b['h']} (unmatched)")
            continue
        for a, b in zip(ref[i1:i2], mine[j1:j2]):
            npy = os.path.join(args.out, f"p{b['p']:03d}_{b['s']}.npy")
            head = f"L p{a['pass']:02d}.{a['slot']} {a['width']:4d}x{a['height']:<4d} d={a['draw_count']:<3d}"
            if not os.path.exists(npy) or not os.path.exists(os.path.join(args.ref, a.get("raw", "?"))):
                print(f"{head} | M p{b['p']:02d} (no image)")
                continue
            (lm, lp), (mm, mp) = stats(ref_image(args.ref, a)), stats(np.load(npy))
            n = min(len(lm), len(mm))
            ratio = mm[:n] / np.maximum(lm[:n], 1e-6)
            same = np.all((ratio > 0.8) & (ratio < 1.25)) or (lm[:n].max() < 1e-4 and mm[:n].max() < 1e-4)
            print(f"{head} mean {np.round(lm[:n], 4)} p99.9 {lp:8.2f} | M p{b['p']:02d} mean {np.round(mm[:n], 4)} "
                  f"p99.9 {mp:8.2f} | ratio {np.round(ratio, 2)}{'' if same else '  <<<'}")


def cmd_host(args):
    """Targets are matched in pass order by size, and by address where both sides use the same one
    (cube faces and mips are dumped under different addresses)."""
    import numpy as np
    from debug_client import decode_pass_image
    mine = []
    for name in sorted(glob.glob(os.path.join(args.out, "*.bin"))):
        m = re.match(r"(\d+)_([pc])(\d+)_r(\d+)_([0-9a-f]+)\.bin", os.path.basename(name))
        if m and (m[2] == "c") == args.compute:
            _, w, h, _ = struct.unpack("<4sIII", open(name, "rb").read(16))
            mine.append(dict(file=name, p=int(m[3]), r=0 if args.compute else int(m[4]), va=int(m[5], 16), w=w, h=h))
    ref = list(ref_entries(args.ref, "dispatch" if args.compute else "pass"))
    for e in ref:  # dispatch entries: same fields, numbered by dispatch
        e.setdefault("pass", e.get("dispatch", 0))
        e.setdefault("draw_count", 0)
        e.setdefault("first_draw", e.get("after_draws", 0))
        if args.compute:
            e["slot"] = 0
    if args.compute:
        # The two sides dump dispatch images at different granularity, so compare each address's last state.
        last_l = {int(e["gpu_addr"], 16): e for e in ref if "mean" in e and e.get("level", 0) == 0 and e.get("layer", 0) == 0}
        last_m = {e["va"]: e for e in mine}
        for va in sorted(last_l, key=lambda v: last_l[v]["pass"]):
            a, b = last_l[va], last_m.get(va)
            head = f"L dispatch {a['pass']:3d} {a['gpu_addr']:>12s} {a['width']:4d}x{a['height']:<4d} fmt={a['format']:>2s}"
            if b is None:
                print(f"{head} mean {np.round(a['mean'][:3], 4)} | M (no image at this address)")
                continue
            try:
                img = np.nan_to_num(decode_pass_image(open(b["file"], "rb").read()), nan=0.0, posinf=0.0, neginf=0.0)
            except RuntimeError as error:
                print(f"{head} | M dispatch {b['p']} ({error})")
                continue
            mm, lm = img.reshape(-1, img.shape[2]).mean(0), np.array(a["mean"], np.float64)
            n = min(len(lm), len(mm), 3)
            ratio = mm[:n] / np.maximum(lm[:n], 1e-6)
            same = np.all((ratio > 0.8) & (ratio < 1.25)) or (lm[:n].max() < 1e-4 and mm[:n].max() < 1e-4)
            print(f"{head} mean {np.round(lm[:n], 4)} | M dispatch {b['p']:3d} {b['w']}x{b['h']} mean {np.round(mm[:n], 4)} | "
                  f"ratio {np.round(ratio, 2)}{'' if same else '  <<<'}")
        return
    shared = {int(e["gpu_addr"], 16) for e in ref} & {e["va"] for e in mine}  # same address on both sides: use it
    ka = [(e["width"], e["height"], e["slot"], int(e["gpu_addr"], 16) if int(e["gpu_addr"], 16) in shared else 0) for e in ref]
    kb = [(e["w"], e["h"], e["r"], e["va"] if e["va"] in shared else 0) for e in mine]
    first_bad = None
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=ka, b=kb, autojunk=False).get_opcodes():
        if tag != "equal":
            for a in ref[i1:i2]:
                print(f"L p{a['pass']:02d}.{a['slot']} {a['gpu_addr']} {a['width']}x{a['height']} d={a['draw_count']} (unmatched)")
            for b in mine[j1:j2]:
                print(f"{'':44s} M p{b['p']:02d}.{b['r']} {b['va']:#x} (unmatched)")
            continue
        for a, b in zip(ref[i1:i2], mine[j1:j2]):
            try:
                img = np.nan_to_num(decode_pass_image(open(b["file"], "rb").read()), nan=0.0, posinf=0.0, neginf=0.0)
            except RuntimeError as error:
                print(f"L p{a['pass']:02d}.{a['slot']} {a['gpu_addr']:>12s} | M p{b['p']:02d} ({error})")
                continue
            mm = img.reshape(-1, img.shape[2]).mean(0)
            if "mean" not in a:
                continue
            lm = np.array(a["mean"], np.float64)
            n = min(len(lm), len(mm), 3)
            ratio = mm[:n] / np.maximum(lm[:n], 1e-6)
            same = np.all((ratio > 0.8) & (ratio < 1.25)) or (lm[:n].max() < 1e-4 and mm[:n].max() < 1e-4)
            if not same and first_bad is None:
                first_bad = (a, b)
            print(f"L p{a['pass']:02d}.{a['slot']} {a['gpu_addr']:>12s} {a['width']:4d}x{a['height']:<4d} d={a['draw_count']:<3d} "
                  f"mean {np.round(lm[:n], 4)} | M p{b['p']:02d} mean {np.round(mm[:n], 4)} | ratio {np.round(ratio, 2)}"
                  f"{'' if same else '  <<<'}")
    if first_bad:
        print(f"first differing target: Lichii pass {first_bad[0]['pass']} = Mariachii pass {first_bad[1]['p']} "
              f"({first_bad[0]['gpu_addr']}, first draw {first_bad[0]['first_draw']})")


def cmd_ubo(args):
    first, dims, ref = {}, {}, collections.defaultdict(dict)
    buffers = [e for e in ref_entries(args.ref, "buffer") if e.get("type") == "uniform" and "pass" in e and "draw" in e]
    for e in buffers:
        first[e["pass"]] = min(first.get(e["pass"], 1 << 30), e["draw"])
    for e in ref_entries(args.ref):
        if e["slot"] == 0:
            dims[e["pass"]] = (e["width"], e["height"], e["draw_count"])
    for e in buffers:
        path = os.path.join(args.ref, e["raw"])
        if e["draw"] == first[e["pass"]] and os.path.exists(path):
            raw = zstd_bytes(path)
            ref[e["pass"]][(0 if e["stage"] == 0 else 1, e["index"])] = struct.unpack(f"<{len(raw) // 4}I", raw[:len(raw) // 4 * 4])
    mine = {}
    for name in glob.glob(os.path.join(args.out, "ubo", "p*.txt")):
        text = open(name).read()
        head = re.match(r"PASS\[(\d+)\] f\d+ rt0=0x[0-9a-f]+\((\d+)x(\d+),cnt=\d+\) zeta=\S+ draws=(\d+)", text)
        if head:
            cbs = {(int(m[1]), int(m[2])): [int(x, 16) for x in m[3].split()]
                   for m in re.finditer(r"cb\[(\d)\]\[(\d+)\] size=\d+:(.*)", text)}
            mine[int(head[1])] = dict(dim=(int(head[2]), int(head[3])), draws=int(head[4]), cbs=cbs)

    def differing(lc, mc):
        if any(k not in mc for k in lc):
            return None
        return [(k, i, lc[k][i], mc[k][i]) for k in lc for i in range(min(len(lc[k]), len(mc[k]))) if lc[k][i] != mc[k][i]]
    used = set()
    for lp in sorted(ref):
        w, h, draws = dims.get(lp, (0, 0, 0))
        best = None
        for mp, m in mine.items():
            d = differing(ref[lp], m["cbs"]) if mp not in used and m["dim"] == (w, h) else None
            if d is not None and (best is None or len(d) < len(best[1])):
                best = (mp, d)
        if best is None:
            print(f"L p{lp:02d} {w}x{h} d={draws}: no Mariachii match")
            continue
        used.add(best[0])
        big = [x for x in best[1] if 1e-6 < abs(f32(x[2])) < 1e6 and not 0.98 < f32(x[3]) / f32(x[2]) < 1.02]
        print(f"L p{lp:02d} {w}x{h} d={draws} <-> M p{best[0]} d={mine[best[0]]['draws']}: {len(best[1])} words differ, {len(big)} by more than 2%")
        for k, i, a, b in big[:args.limit]:
            print(f"      cb{k} w{i:3d} L {f32(a):12.6g}  M {f32(b):12.6g}  ratio {f32(b) / f32(a):.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default=os.environ.get("PS5_HOST", "192.168.50.115"))
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pull")
    p.add_argument("remote")
    p.add_argument("ref")
    p.add_argument("--kinds", default="pass")
    p.add_argument("--keys", default="raw")
    p.set_defaults(fn=cmd_pull)
    p = sub.add_parser("grab")
    p.add_argument("out")
    p.set_defaults(fn=cmd_grab)
    for name, fn in (("diff", cmd_diff), ("ubo", cmd_ubo), ("host", cmd_host)):
        p = sub.add_parser(name)
        p.add_argument("out")
        p.add_argument("--ref", required=True)
        p.add_argument("--limit", type=int, default=10)
        p.add_argument("--compute", action="store_true", help="host: compare compute-written images instead of pass targets")
        p.set_defaults(fn=fn)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
