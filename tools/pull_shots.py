#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Pull 1-FPS shot_*.ppm captures from PS5 Pro, delete them remotely, build contact sheet + MP4."""
import ftplib
import math
import os
import re
import shutil
import subprocess
import sys
from PIL import Image, ImageDraw

HOST = os.environ.get("PS5_HOST", "192.168.50.115")
PORT = int(os.environ.get("PS5_FTP_PORT", "2121"))

def main():
    if len(sys.argv) < 3:
        print("usage: pull_shots.py <run_log> <out_dir>")
        sys.exit(1)
    log_path = sys.argv[1]
    out_dir = sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)

    shots = []
    with open(log_path, "r", errors="replace") as lf:
        for line in lf:
            m = re.search(r"saved (/data/mariachii/(shot_[^\s]+\.ppm))", line)
            if m:
                shots.append((m.group(1), m.group(2)))

    if not shots:
        print("No saved shots found in", log_path)
        return

    ftp = ftplib.FTP()
    ftp.connect(HOST, PORT, timeout=15)
    ftp.login()
    pngs = []
    for remote_path, fname in shots:
        local_ppm = os.path.join(out_dir, fname)
        local_png = local_ppm[:-4] + ".png"
        try:
            with open(local_ppm, "wb") as fp:
                ftp.retrbinary("RETR " + remote_path, fp.write)
            Image.open(local_ppm).save(local_png)
            os.remove(local_ppm)
            pngs.append((fname[:-4], local_png))
        except Exception as e:
            print("RETR fail", remote_path, e)
        try:
            ftp.delete(remote_path)
        except Exception:
            pass
    try:
        ftp.delete("/data/mariachii/capture.flag")
    except Exception:
        pass
    ftp.quit()

    print(f"Downloaded {len(pngs)} screenshots into {out_dir}")
    if not pngs:
        return

    # Build a crisp contact sheet (4 columns, 320x180 tiles) for rapid visual inspection
    cols = 4
    rows = math.ceil(len(pngs) / cols)
    tw, th = 320, 180
    sheet = Image.new("RGB", (cols * tw, rows * th), (16, 16, 16))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, path) in enumerate(pngs):
        im = Image.open(path).resize((tw, th), Image.Resampling.BILINEAR)
        x = (idx % cols) * tw
        y = (idx // cols) * th
        sheet.paste(im, (x, y))
        draw.rectangle([x, y, x + 150, y + 16], fill=(0, 0, 0))
        draw.text((x + 4, y + 2), label, fill=(255, 255, 0))
    sheet_path = os.path.join(out_dir, "contact_sheet.png")
    sheet.save(sheet_path)
    print("Saved contact sheet:", sheet_path)

    # Stitch continuous MP4 video if ffmpeg is installed
    if shutil.which("ffmpeg"):
        list_path = os.path.join(out_dir, "frames.txt")
        with open(list_path, "w") as fl:
            for _, p in pngs:
                fl.write(f"file '{p}'\nduration 1.0\n")
            fl.write(f"file '{pngs[-1][1]}'\n")
        mp4_path = os.path.join(out_dir, "run.mp4")
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_path,
             "-vsync", "vfr", "-pix_fmt", "yuv420p", mp4_path],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False
        )
        if os.path.exists(mp4_path):
            print("Saved video:", mp4_path)

if __name__ == "__main__":
    main()
