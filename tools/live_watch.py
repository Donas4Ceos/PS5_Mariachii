#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Token-efficient local 1 Hz PS5 Pro console watcher, launcher, and autonomous pad driver.

Runs all 1 Hz screenshot/telemetry polling locally in Python (zero LLM token cost) and
emits compact JSON summaries plus stitched 2x2 contact sheets so the coordinator only
needs to visually inspect 1-2 images per title.
"""

from __future__ import annotations

import argparse
import ftplib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import debug_client  # noqa: E402
import hot_lab  # noqa: E402

PS5_CONSOLE_PY = REPO_ROOT.parent / "PS5_Vulkan" / "tools" / "ps5_console.py"
DEFAULT_HOST = hot_lab.DEFAULT_HOST
DEFAULT_PORT = 6546
DEFAULT_FTP_PORT = 2121
LAUNCH_TXT = "/data/mariachii/launch.txt"


def ftp_write_launch(host: str, rom_path: str) -> None:
    ftp = ftplib.FTP()
    ftp.connect(host, DEFAULT_FTP_PORT, timeout=15)
    ftp.login("anonymous", "codex")
    ftp.storbinary(f"STOR {LAUNCH_TXT}", io.BytesIO((rom_path.strip() + "\n").encode("utf-8")))
    ftp.quit()


def ftp_delete_launch(host: str) -> None:
    try:
        ftp = ftplib.FTP()
        ftp.connect(host, DEFAULT_FTP_PORT, timeout=10)
        ftp.login("anonymous", "codex")
        try:
            ftp.sendcmd(f"DELE {LAUNCH_TXT}")
        except ftplib.all_errors:
            pass
        ftp.quit()
    except Exception:
        pass


def ps5_console_cmd(host: str, action: str) -> tuple[int, str]:
    env = {**os.environ, "PS5_HOST": host}
    p = subprocess.run(
        [sys.executable, str(PS5_CONSOLE_PY), action, "PPSA99021"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=30,
        check=False,
    )
    return p.returncode, p.stdout.strip()


def try_status(host: str, port: int, timeout: float = 4.0) -> dict[str, Any] | None:
    try:
        kind, text = debug_client.send_cmd(host, port, "status", timeout=timeout)
        if kind == "text":
            return json.loads(text)
    except Exception:
        return None
    return None


def try_screenshot(host: str, port: int, scale: int = 3, timeout: float = 8.0) -> Image.Image | None:
    try:
        kind, data = debug_client.send_cmd(host, port, f"screenshot {scale}", timeout=timeout)
        if kind != "bin" or not isinstance(data, (bytes, bytearray)):
            return None
        return Image.open(io.BytesIO(bytes(data))).convert("RGB")
    except Exception:
        return None


def try_pad(host: str, port: int, buttons: str, ms: int = 140, ls: str = "", rs: str = "") -> bool:
    wire = f"pad {buttons} {ms}"
    if ls:
        wire += f" {ls}"
    if rs:
        wire += f" {rs}"
    try:
        debug_client.send_cmd(host, port, wire, timeout=5.0)
        return True
    except Exception:
        return False


def img_stats(im: Image.Image) -> dict[str, float]:
    arr = np.asarray(im, dtype=np.float32)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "p99": float(np.percentile(arr, 99)),
    }


def img_mae(a: Image.Image, b: Image.Image) -> float:
    if a.size != b.size:
        b = b.resize(a.size)
    return float(np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)).mean())


def save_contact_sheet(frames: list[tuple[str, Image.Image]], out_path: Path, cols: int = 2) -> None:
    if not frames:
        return
    tw, th = 640, 360
    rows = (len(frames) + cols - 1) // cols
    sheet = Image.new("RGB", (tw * cols, th * rows), (12, 12, 16))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, im) in enumerate(frames):
        r, c = divmod(idx, cols)
        tile = im.resize((tw, th), Image.Resampling.BILINEAR)
        sheet.paste(tile, (c * tw, r * th))
        draw.rectangle([c * tw + 4, r * th + 4, c * tw + 340, r * th + 26], fill=(0, 0, 0))
        draw.text((c * tw + 10, r * th + 8), label[:48], fill=(255, 240, 120))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def cmd_launch(args: argparse.Namespace) -> int:
    rom = args.rom
    if not rom.startswith("/"):
        if not rom.endswith(".nup"):
            rom += ".nup"
        rom = f"/data/mariachii/roms/{rom}"

    # Cleanly exit any currently running title so saves flush before switching.
    if try_status(args.host, args.port, timeout=2.0) is not None:
        try:
            debug_client.send_cmd(args.host, args.port, "quit", timeout=5.0)
        except Exception:
            pass
        time.sleep(2.5)
    ps5_console_cmd(args.host, "kill")
    time.sleep(1.0)

    ftp_write_launch(args.host, rom)
    rc, launch_out = ps5_console_cmd(args.host, "launch")

    # Wait for TCP debug server to come up (proves title boot began), then delete launch.txt immediately.
    t0 = time.monotonic()
    server_up = False
    while time.monotonic() - t0 < args.boot_timeout:
        st = try_status(args.host, args.port, timeout=2.0)
        if st is not None:
            server_up = True
            break
        time.sleep(1.0)
    ftp_delete_launch(args.host)

    result: dict[str, Any] = {
        "rom": rom,
        "launch_rc": rc,
        "launch_out": launch_out,
        "server_up": server_up,
        "boot_to_tcp_s": round(time.monotonic() - t0, 2),
        "ps5_fat": None,
        "events": [],
        "final_status": None,
        "anomaly": None,
    }
    if not server_up:
        result["anomaly"] = "tcp_never_came_up"
        print(json.dumps(result, indent=2))
        return 1

    # Immediately engage PS5 Fat/Slim hardware simulator (-2G 145%).
    # Stage early, then verify once Present >= 1 so HotConfig commits cleanly.
    fat_staged = False
    if not args.no_fat:
        try:
            debug_client.send_cmd(args.host, args.port, "hot_set sim_dm_ballast_mib=2048 sim_gpu_scale_pct=145", timeout=5.0)
            fat_staged = True
        except Exception as exc:
            result["ps5_fat"] = {"error": str(exc)}

    # Local 1 Hz watch loop (0 LLM tokens!) until non-black frame settles or timeout/hang.
    watch_t0 = time.monotonic()
    last_present = -1
    last_present_change = watch_t0
    last_img: Image.Image | None = None
    keyframes: list[tuple[str, Image.Image]] = []
    first_nonblack_s: float | None = None
    low_dm_seen = False

    while time.monotonic() - watch_t0 < args.watch_s:
        tick_t0 = time.monotonic()
        elapsed = tick_t0 - watch_t0
        st = try_status(args.host, args.port, timeout=3.0)
        if st is None:
            result["anomaly"] = f"connection_lost_at_{elapsed:.1f}s"
            break
        result["final_status"] = st
        pres = int(st.get("present", 0))
        if fat_staged and pres >= 1 and result["ps5_fat"] is None:
            try:
                result["ps5_fat"] = hot_lab.hot_ps5_fat("status", args.host, args.port)
            except Exception:
                pass
        dm_free = int(st.get("dm_free_mib", 9999))
        if dm_free < 2000 and not low_dm_seen:
            low_dm_seen = True
            result["events"].append(f"t={elapsed:.1f}s LOW_DM={dm_free}MiB")

        if pres != last_present:
            last_present = pres
            last_present_change = tick_t0
        elif pres > 0 and (tick_t0 - last_present_change) >= args.hang_s:
            result["anomaly"] = f"present_stalled_{args.hang_s}s_at_p{pres}"
            im = try_screenshot(args.host, args.port, scale=3)
            if im is not None:
                keyframes.append((f"STALL t={elapsed:.0f}s p={pres}", im))
            break

        im = try_screenshot(args.host, args.port, scale=3) if pres > 0 else None
        if im is not None:
            stats = img_stats(im)
            if first_nonblack_s is None and stats["mean"] > 4.0 and stats["std"] > 3.0:
                first_nonblack_s = elapsed
                result["events"].append(
                    f"t={elapsed:.1f}s FIRST_VISIBLE p={pres} dt={st.get('dt_ms')} dm={dm_free}"
                )
                keyframes.append((f"t={elapsed:.0f}s p={pres} {st.get('dt_ms', 0):.1f}ms", im))
                last_img = im
            elif last_img is not None:
                diff = img_mae(last_img, im)
                if diff > 12.0 and len(keyframes) < 6:
                    keyframes.append((f"t={elapsed:.0f}s p={pres} d={diff:.0f} {st.get('dt_ms', 0):.1f}ms", im))
                    last_img = im

        # Stop early once visible & settled for >= settle_s if requested.
        if first_nonblack_s is not None and (elapsed - first_nonblack_s) >= args.settle_s:
            if im is not None and (not keyframes or keyframes[-1][0] != f"END t={elapsed:.0f}s"):
                keyframes.append((f"END t={elapsed:.0f}s p={pres} {st.get('dt_ms', 0):.1f}ms", im))
            break

        sleep_rem = 1.0 - (time.monotonic() - tick_t0)
        if sleep_rem > 0:
            time.sleep(sleep_rem)

    result["first_nonblack_s"] = round(first_nonblack_s, 2) if first_nonblack_s is not None else None
    if args.out_sheet and keyframes:
        save_contact_sheet(keyframes[:6], Path(args.out_sheet), cols=2)
        result["contact_sheet"] = args.out_sheet
    if args.out_last and keyframes:
        Path(args.out_last).parent.mkdir(parents=True, exist_ok=True)
        keyframes[-1][1].save(args.out_last)
        result["last_frame"] = args.out_last

    print(json.dumps(result, indent=2))
    return 0 if result["anomaly"] is None else 2


def cmd_navigate(args: argparse.Namespace) -> int:
    """Send a sequence of pad actions while watching 1 Hz locally and saving one contact sheet."""
    actions = [a.strip() for a in args.steps.split(";") if a.strip()]
    keyframes: list[tuple[str, Image.Image]] = []
    log: list[dict[str, Any]] = []
    last_img: Image.Image | None = None
    anomaly: str | None = None
    t0 = time.monotonic()

    for idx, act in enumerate(actions):
        parts = act.split()
        if not parts:
            continue
        op = parts[0].lower()
        if op == "sleep":
            dur = float(parts[1]) if len(parts) > 1 else 1.0
            end_t = time.monotonic() + dur
            while time.monotonic() < end_t:
                time.sleep(min(1.0, max(0.05, end_t - time.monotonic())))
                st = try_status(args.host, args.port, timeout=3.0)
                if st is None:
                    anomaly = f"connection_lost_during_step_{idx}"
                    break
            if anomaly:
                break
        elif op == "snap":
            label = parts[1] if len(parts) > 1 else f"step{idx}"
            st = try_status(args.host, args.port, timeout=3.0)
            im = try_screenshot(args.host, args.port, scale=args.scale)
            if im is not None and st is not None:
                diff = img_mae(last_img, im) if last_img is not None else 0.0
                keyframes.append(
                    (f"{label} p={st.get('present')} {st.get('dt_ms', 0):.1f}ms d={diff:.1f}", im)
                )
                last_img = im
                log.append({"step": label, "t": round(time.monotonic() - t0, 1), "mae": round(diff, 2), **st})
        else:
            btn = parts[0]
            ms = int(parts[1]) if len(parts) > 1 else 160
            ls = parts[2] if len(parts) > 2 else ""
            rs = parts[3] if len(parts) > 3 else ""
            ok = try_pad(args.host, args.port, btn, ms, ls, rs)
            if not ok:
                anomaly = f"pad_failed_step_{idx}_{act}"
                break
            time.sleep(max(0.25, ms / 1000.0 + 0.15))

    st_end = try_status(args.host, args.port, timeout=3.0)
    im_end = try_screenshot(args.host, args.port, scale=args.scale) if st_end else None
    if im_end is not None and st_end is not None and not keyframes:
        keyframes.append((f"end p={st_end.get('present')} {st_end.get('dt_ms', 0):.1f}ms", im_end))

    if args.out_sheet and keyframes:
        save_contact_sheet(keyframes, Path(args.out_sheet), cols=2)

    out = {
        "anomaly": anomaly,
        "steps_run": len(actions),
        "frames_captured": len(keyframes),
        "contact_sheet": args.out_sheet if keyframes else None,
        "final_status": st_end,
        "samples": log,
    }
    print(json.dumps(out, indent=2))
    return 0 if anomaly is None else 2


def cmd_bundle(args: argparse.Namespace) -> int:
    """Grab complete forensic or golden bundle (status, 1080p PNG, pass_dump, mframe, 16-frame burst, klog)."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag
    st = try_status(args.host, args.port, timeout=5.0)
    res: dict[str, Any] = {"tag": tag, "status": st}

    def run_dc(dc_args: list[str], out_file: Path | None = None, timeout: float = 120.0) -> tuple[int, str]:
        p = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools" / "debug_client.py"),
             "--host", args.host, "--port", str(args.port), *dc_args],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
            check=False,
        )
        if out_file is not None:
            out_file.write_text(p.stdout)
        return p.returncode, p.stdout.strip()

    shot_path = out_dir / f"{tag}.png"
    run_dc(["screenshot", "--scale", "1", "--out", str(shot_path)], timeout=20.0)
    res["screenshot"] = str(shot_path) if shot_path.exists() else None

    pd_path = out_dir / f"{tag}_pass_dump.txt"
    run_dc(["pass_dump"], out_file=pd_path, timeout=20.0)
    res["pass_dump"] = str(pd_path) if pd_path.exists() else None

    if not args.no_mframe:
        mf_path = out_dir / f"{tag}.mframe"
        rc_mf, out_mf = run_dc(["capture_mframe", "--out", str(mf_path)], timeout=240.0)
        res["mframe"] = str(mf_path) if mf_path.exists() else None
        res["mframe_bytes"] = mf_path.stat().st_size if mf_path.exists() else 0
        if rc_mf != 0:
            res["mframe_err"] = out_mf[-300:]

    if not args.no_burst:
        burst_dir = out_dir / f"{tag}_burst"
        if burst_dir.exists():
            for f in burst_dir.iterdir():
                f.unlink(missing_ok=True)
        run_dc(["burst", "16", "--out", str(burst_dir)], timeout=45.0)
        cb = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools" / "compare_burst.py"), str(burst_dir)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=30.0,
            check=False,
        )
        res["burst"] = cb.stdout.strip()

    if args.with_threads:
        th_path = out_dir / f"{tag}_threads.txt"
        run_dc(["dump_threads"], out_file=th_path, timeout=15.0)
        res["threads"] = str(th_path)
        log_path = out_dir / f"{tag}_log.txt"
        run_dc(["log", "200"], out_file=log_path, timeout=15.0)
        res["log"] = str(log_path)

    print(json.dumps(res, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Local 1 Hz PS5 Pro console watcher & pad driver")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_l = sub.add_parser("launch", help="Launch a ROM cleanly, engage ps5-fat on, and watch boot locally at 1 Hz")
    sp_l.add_argument("rom", help="ROM filename or full /data/mariachii/roms/... path")
    sp_l.add_argument("--boot-timeout", type=float, default=60.0)
    sp_l.add_argument("--watch-s", type=float, default=45.0)
    sp_l.add_argument("--settle-s", type=float, default=12.0)
    sp_l.add_argument("--hang-s", type=float, default=15.0)
    sp_l.add_argument("--no-fat", action="store_true")
    sp_l.add_argument("--out-sheet", default="")
    sp_l.add_argument("--out-last", default="")

    sp_n = sub.add_parser("navigate", help="Run pad + sleep + snap sequence locally and save a contact sheet")
    sp_n.add_argument("--steps", required=True, help="Semicolon-separated steps, e.g. 'A 160; sleep 3; snap title'")
    sp_n.add_argument("--scale", type=int, default=2)
    sp_n.add_argument("--out-sheet", default="")

    sp_b = sub.add_parser("bundle", help="Capture 1080p shot, pass_dump, mframe, and 16-frame burst")
    sp_b.add_argument("--out-dir", required=True)
    sp_b.add_argument("--tag", required=True)
    sp_b.add_argument("--no-mframe", action="store_true")
    sp_b.add_argument("--no-burst", action="store_true")
    sp_b.add_argument("--with-threads", action="store_true")

    args = ap.parse_args()
    if args.cmd == "launch":
        return cmd_launch(args)
    if args.cmd == "navigate":
        return cmd_navigate(args)
    if args.cmd == "bundle":
        return cmd_bundle(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
