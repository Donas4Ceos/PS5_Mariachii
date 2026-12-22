#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Host CLI for PS5_Mariachii live TCP debug server (default 192.168.50.115:6546)."""
import argparse
import io
import os
import re
import signal
import socket
import struct
import sys
import tempfile
import time
from pathlib import Path


def recv_exact(sock: socket.socket, n: int) -> bytes:
    chunks = []
    rem = n
    while rem > 0:
        b = sock.recv(min(rem, 65536))
        if not b:
            raise RuntimeError(f"EOF with {rem} bytes remaining")
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def recv_line(sock: socket.socket) -> str:
    buf = bytearray()
    while True:
        b = sock.recv(1)
        if not b:
            raise RuntimeError("EOF waiting for header")
        if b == b"\n":
            return buf.decode("utf-8", errors="replace")
        if len(buf) >= 512:
            raise RuntimeError("oversized response header")
        buf.extend(b)


def send_cmd(host: str, port: int, cmd: str, timeout: float = 20.0):
    if cmd.partition(" ")[0] in ("capture_mframe", "capture_mseq", "timeline", "cpu_trace", "guest_trace", "sync_trace"):
        raise ValueError("use download() with a private output path")
    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.settimeout(timeout)
        sock.sendall((cmd.strip() + "\n").encode("utf-8"))
        hdr = recv_line(sock)
        if hdr.startswith("OK "):
            n = int(hdr[3:].strip())
            return ("text", recv_exact(sock, n).decode("utf-8", errors="replace"))
        if hdr.startswith("BIN "):
            n = int(hdr[4:].strip())
            return ("bin", recv_exact(sock, n))
        if hdr.startswith("ERR "):
            raise RuntimeError(hdr[4:].strip())
        raise RuntimeError(f"unexpected header: {hdr!r}")


def send_upload(host: str, port: int, header_cmd: str, payload: bytes, timeout: float = 30.0):
    """Send a command header line followed immediately by exact binary payload bytes on one TCP stream."""
    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.settimeout(timeout)
        sock.sendall((header_cmd.strip() + "\n").encode("utf-8"))
        if payload:
            sock.sendall(payload)
        hdr = recv_line(sock)
        if hdr.startswith("OK "):
            n = int(hdr[3:].strip())
            return ("text", recv_exact(sock, n).decode("utf-8", errors="replace"))
        if hdr.startswith("BIN "):
            n = int(hdr[4:].strip())
            return ("bin", recv_exact(sock, n))
        if hdr.startswith("ERR "):
            raise RuntimeError(hdr[4:].strip())
        raise RuntimeError(f"unexpected header: {hdr!r}")


MAX_CAPTURE_BYTES = 20 << 30
MAX_CHUNK_BYTES = 1 << 20


def receive_file(sock, out, command):
    """Copy STREAM records or one legacy BIN, keeping only one socket read in RAM."""
    is_capture = command in ("capture_mframe", "capture_mseq")
    limit = MAX_CAPTURE_BYTES if is_capture else 32 << 20
    header = recv_line(sock)
    stream = header == "STREAM" and is_capture
    total = 0
    while True:
        if stream:
            header = recv_line(sock)
            if header == "END" and total:
                return total
        if header.startswith("ERR "):
            raise RuntimeError(f"{command} failed after {total} bytes: {header[4:]}")
        match = re.fullmatch(r"(BIN|CHUNK) ([1-9][0-9]{0,10})", header)
        if not match or (not stream and match[1] != "BIN"):
            raise RuntimeError(f"invalid {command} header after {total} bytes: {header!r}")
        remaining = int(match[2])
        if (stream and remaining > MAX_CHUNK_BYTES) or remaining > limit - total:
            raise RuntimeError(f"{command} length exceeds limit after {total} bytes")
        while remaining:
            block = sock.recv(min(65536, remaining))
            if not block:
                raise RuntimeError(f"EOF after {total} bytes of {command}, {remaining} still expected")
            if out.write(block) != len(block):
                raise OSError("short file write")
            remaining -= len(block)
            total += len(block)
        if not stream:
            return total


def fetch_binary(host: str, port: int, command: str, timeout: float = 20.0) -> bytes:
    """Download a BIN or STREAM payload directly into memory (e.g. timeline, sync_trace)."""
    buf = io.BytesIO()
    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.settimeout(timeout)
        sock.sendall((command.strip() + "\n").encode("ascii"))
        receive_file(sock, buf, command.partition(" ")[0])
    return buf.getvalue()


def download(host, port, command, destination, timeout):
    dest = Path(destination)
    # Same filesystem for atomic publication. Never truncate the previous
    # capture, even on a signal, timeout, full disk or incomplete final chunk.
    tmp = tempfile.NamedTemporaryFile(dir=dest.parent, prefix=".mariachii-", suffix=".part", delete=False)
    try:
        with tmp:
            os.fchmod(tmp.fileno(), 0o600)
            with socket.create_connection((host, port), timeout=timeout) as sock:
                sock.sendall((command + "\n").encode("ascii"))
                total = receive_file(sock, tmp, command.partition(" ")[0])
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, dest)
        return total
    finally:
        Path(tmp.name).unlink(missing_ok=True)


# Opposite legs cancel the requested stick vectors over each cycle. Position
# and view still need verification in-game because of collisions and camera rules.
ROUTES = {
    # Retrace two short arcs in narrow passages. Avoid long lateral holds
    # that put the viewpoint inside a wall.
    "arcs": ((.05, .43, .31), (-.05, -.43, -.31), (-.07, .44, -.35), (.07, -.44, .35)),
    "cross": ((0, .74, .52), (0, -.74, -.52), (.74, 0, -.52), (-.74, 0, .52)),
    "orbit": ((.58, .44, .43), (-.44, .58, .64), (-.58, -.44, -.43), (.44, -.58, -.64)),
    "sweep": ((.34, .72, .70), (-.34, -.72, -.70), (-.68, .27, .39), (.68, -.27, -.39)),
}
# Replace the input every two seconds. Allow a late reply without a
# neutral frame, while keeping a bounded expiry on disconnect.
MOTION_HOLD_MS = 2500
PAD_ACK = re.compile(r"pad btn=0x0 ms=(\d+) ls=\((-?\d+),(-?\d+)\) rs=\((-?\d+),(-?\d+)\)(?: ns=(\d+))?")


def run_motion(host, port, cycles, route, timeout):
    steps = ROUTES[route]
    start = time.monotonic()
    previous_ns = None

    def send_leg(i, axes):
        nonlocal previous_ns
        hold = MOTION_HOLD_MS if axes else 0
        command = f"pad NONE {hold}"
        if axes:
            x, y, yaw = axes
            command += f" {x},{y} {yaw},0"
        kind, ack = send_cmd(host, port, command, timeout if axes else min(2.0, timeout))
        match = PAD_ACK.fullmatch(ack.strip()) if kind == "text" else None
        expected = (*axes, 0) if axes else (0, 0, 0, 0)
        if (not match or int(match[1]) != hold or
                any(abs(int(match[j + 2]) - round(value * 32767)) > 1 for j, value in enumerate(expected))):
            raise RuntimeError(f"unexpected pad response {ack!r}")
        current_ns = int(match[6]) if match[6] else None
        gap = ""
        if previous_ns is not None and current_ns is not None:
            if current_ns <= previous_ns:
                raise RuntimeError("console clock did not advance between motion acknowledgments")
            gap_ms = (current_ns - previous_ns) / 1e6 - MOTION_HOLD_MS
            if gap_ms > 0:
                gap = f" expired_ms={gap_ms:.3f}"
        previous_ns = current_ns
        print(f"{time.monotonic() - start:.3f}s {ack.strip()} route={route} leg={i}{gap}", flush=True)

    try:
        for i in range(cycles * len(steps)):
            send_leg(i + 1, steps[i % len(steps)])
            # A late acknowledgment must never compress several subsequent
            # legs into one guest frame. The next command supersedes the hold.
            time.sleep(2.0)
    finally:
        interrupted = sys.exc_info()[0] is not None
        try:
            send_leg(0, None)
        except (OSError, RuntimeError) as exc:
            if not interrupted:
                raise
            print(f"Neutral acknowledgment unavailable ({exc}), last hold expires automatically", file=sys.stderr)


def decode_pass_image(data: bytes):
    """'MRT1', w, h, VkFormat + raw texels -> float32 array (h, w, channels)."""
    import numpy as np
    magic, w, h, fmt = struct.unpack_from("<4sIII", data, 0)
    assert magic == b"MRT1", magic
    raw = data[16:]
    if fmt == 122:  # B10G11R11_UFLOAT_PACK32
        v = np.frombuffer(raw, "<u4", w * h)

        def uf(bits, mant):
            e, m = bits >> mant, bits & ((1 << mant) - 1)
            den = np.ldexp(m / float(1 << mant), -14)
            nrm = np.ldexp(1.0 + m / float(1 << mant), e.astype(np.int32) - 15)
            return np.where(e == 0, den, np.where(e == 31, np.inf, nrm))
        out = np.stack([uf(v & 0x7FF, 6), uf((v >> 11) & 0x7FF, 6), uf(v >> 22, 5)], -1)
    elif fmt in (97, 83, 76):  # RGBA16F, RG16F, R16F
        out = np.frombuffer(raw, "<f2", w * h * {97: 4, 83: 2, 76: 1}[fmt]).reshape(w * h, -1)
    elif fmt in (109, 103, 100):  # RGBA32F, RG32F, R32F
        out = np.frombuffer(raw, "<f4", w * h * {109: 4, 103: 2, 100: 1}[fmt]).reshape(w * h, -1)
    elif fmt in (37, 43, 44, 50):  # RGBA8 / BGRA8 (UNORM, SRGB)
        out = np.frombuffer(raw, "u1", w * h * 4).reshape(w * h, 4) / 255.0
        if fmt in (44, 50):
            out = out[:, [2, 1, 0, 3]]
    elif fmt in (9, 13):  # R8_UNORM, R8_UINT (raw values)
        out = np.frombuffer(raw, "u1", w * h).reshape(w * h, 1) / (255.0 if fmt == 9 else 1.0)
    elif fmt == 81:  # RG16_UINT (raw values)
        out = np.frombuffer(raw, "<u2", w * h * 2).reshape(w * h, 2).astype(np.float32)
    else:
        raise RuntimeError(f"pass_image: unsupported VkFormat {fmt}")
    return np.asarray(out, np.float32).reshape(h, w, -1)


def main():
    p = argparse.ArgumentParser(description="PS5_Mariachii live TCP debug client")
    p.add_argument("--host", default=os.environ.get("PS5_HOST", "192.168.50.115"))
    p.add_argument("--port", type=int, default=6546)
    p.add_argument("--timeout", type=float, help="socket inactivity timeout in seconds (20, or 370 for captures)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("ping")
    sub.add_parser("status")
    sp_fs = sub.add_parser("frame_stats", help="reset or dump per-map frame timing & top-5 spike JSON")
    sp_fs.add_argument("action", nargs="?", default="dump", choices=["reset", "dump"])
    sub.add_parser("pads")
    sub.add_parser("pass_dump")
    sub.add_parser("profile")
    sub.add_parser("clear_rejected")
    sub.add_parser("list_rejected")

    sp_shot = sub.add_parser("screenshot")
    sp_shot.add_argument("--scale", type=int, default=2, choices=[1, 2, 3])
    sp_shot.add_argument("--out", required=True)

    sp_pd = sub.add_parser("pass_draws")
    sp_pd.add_argument("pass_index", type=int)

    sp_rej = sub.add_parser("reject")
    sp_rej.add_argument("va")

    sp_unrej = sub.add_parser("unreject")
    sp_unrej.add_argument("va")

    sp_flag = sub.add_parser("flag")
    sp_flag.add_argument("name")
    sp_flag.add_argument("value")

    sp_log = sub.add_parser("log")
    sp_log.add_argument("lines", nargs="?", type=int, default=120)
    sp_log.add_argument("filter", nargs="?", default="")

    sp_mf = sub.add_parser("capture_mframe")
    sp_mf.add_argument("--out")
    sp_mf.add_argument("--target", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"),
                       help="wait up to 8 seconds for a draw to this target size (zero matches any axis)")
    sp_ms = sub.add_parser("capture_mseq", help="capture consecutive multi-frame .mseq sequence over TCP")
    sp_ms.add_argument("--frames", type=int, choices=range(2, 9), default=4,
                       help="number of consecutive frames to capture (2..8, default 4)")
    sp_ms.add_argument("--trigger-pass-delta", action="store_true",
                       help="wait up to 12 seconds for a pass-count change before starting the sequence")
    sp_ms.add_argument("--out")
    timeline = sub.add_parser("timeline", help="export recent per-present measurements after a clean interval")
    timeline.add_argument("--out", help="binary input to tools/frame_metrics.py")
    trace = sub.add_parser("cpu_trace", help="short CPU scheduling profile on a development build")
    trace.add_argument("--ms", type=int, default=500)
    trace.add_argument("--out", required=True)
    guest = sub.add_parser("guest_trace", help="sample guest JIT resume PCs at existing safepoints")
    guest.add_argument("--ms", type=int, default=500)
    guest.add_argument("--out", required=True)
    strace = sub.add_parser("sync_trace", help="short GPU sync & SSBO audit trace on a development build")
    strace.add_argument("ms", nargs="?", type=int, default=400)
    strace.add_argument("--out", required=True)

    sub.add_parser("hot_status", help="dump live HotConfig parameters and loaded hot modules JSON")
    sp_hset = sub.add_parser("hot_set", help="transactionally stage & commit one or more HotConfig k=v pairs")
    sp_hset.add_argument("pairs", nargs="+", metavar="KEY=VAL")
    sub.add_parser("hot_reset", help="reset HotConfig to defaults at next frame boundary")
    sp_hrb = sub.add_parser("hot_rollback", help="roll back HotConfig and/or a hot module slot")
    sp_hrb.add_argument("target", nargs="?", default="config")
    sp_hunl = sub.add_parser("hot_unload", help="unload a hot module slot back to built-in default")
    sp_hunl.add_argument("slot")
    sub.add_parser("hot_restore_baseline", help="atomically restore HotConfig defaults and unload all hot modules")
    sub.add_parser("hot_soft_restart", help="request a live soft restart of the active session")
    sp_hjit = sub.add_parser("hot_jit_invalidate", help="invalidate live JIT code cache (tier2 or all)")
    sp_hjit.add_argument("scope", nargs="?", default="all", choices=["tier2", "all"])
    sp_hsh = sub.add_parser("hot_shader_invalidate", help="invalidate a compiled shader by guest GPU VA (hex)")
    sp_hsh.add_argument("va")
    sp_hload = sub.add_parser("hot_load", help="upload and atomically swap a relocatable hot module ELF (.o)")
    sp_hload.add_argument("slot")
    sp_hload.add_argument("file")
    sp_burst = sub.add_parser("burst", help="capture consecutive numbered frames over TCP")
    sp_burst.add_argument("count", nargs="?", type=int, choices=range(1, 17), default=16)
    sp_burst.add_argument("--native", action="store_true", help="full-resolution WSI images before diagnostic overlays, without per-frame waits")
    sp_burst.add_argument("--out", help="new host directory")

    sub.add_parser("quit", help="end the title now so tools/run.sh returns without waiting for its timeout")
    sub.add_parser("return_to_menu", help="trigger the in-game quit-to-main-menu path cleanly")
    sub.add_parser("dump_threads", help="dump live guest thread/core/SVC stall state immediately")
    motion = sub.add_parser("motion", help="repeat a timed walking and camera sweep using only stick input")
    motion.add_argument("--cycles", type=int, default=1, help="cycles of four acknowledged two-second holds")
    motion.add_argument("--route", choices=tuple(ROUTES), default="cross", help="stick-only movement and camera directions")
    sp_pad = sub.add_parser("pad", help="inject Switch Npad buttons/sticks live (e.g. pad A 140, pad --player 2 A 140)")
    sp_pad.add_argument("--player", "-p", type=int, default=1, choices=range(1, 9), help="player slot 1..8 (default 1)")
    sp_pad.add_argument("buttons", help="button name(s) joined by '+' (A,B,X,Y,PLUS,MINUS,L,R,ZL,ZR,UP,DOWN,LEFT,RIGHT,NONE) or 0xHEX")
    sp_pad.add_argument("ms", nargs="?", type=int, default=140, help="hold duration in ms (default 140)")
    sp_pad.add_argument("ls", nargs="?", default="", help="optional left stick x,y in [-1,1]")
    sp_pad.add_argument("rs", nargs="?", default="", help="optional right stick x,y in [-1,1]")
    sp_ex = sub.add_parser("exp", help="set experiment switch 0..7 (DebugControlState::exp)")
    sp_ex.add_argument("index")
    sp_ex.add_argument("value")
    sp_po = sub.add_parser("poke", help="write 32-bit hex words into resident guest heap memory")
    sp_po.add_argument("va")
    sp_po.add_argument("words", nargs="+")
    sp_cs = sub.add_parser("cs_info", help="bindings and uniforms of a compute shader's first dispatch")
    sp_cs.add_argument("va")
    sp_pk = sub.add_parser("peek", help="hex dump of resident guest heap memory")
    sp_pk.add_argument("va")
    sp_pk.add_argument("length", nargs="?", default="64")
    sp_sc = sub.add_parser("scan_f32", help="guest heap addresses holding a float in [lo, hi] (first 256)")
    sp_sc.add_argument("lo")
    sp_sc.add_argument("hi")
    sp_sc.add_argument("ratios", nargs="*", help="optional r1 r2: next two floats must be value*r1, value*r2")

    sp_pi = sub.add_parser("pass_image", help="full render target of a pass, as float .npy + preview .png")
    sp_pi.add_argument("va", help="render target GPU address (hex)")
    sp_pi.add_argument("--nth", type=int, default=-1, help="nth pass this frame on that address (-1 = last)")
    sp_pi.add_argument("--center", action="store_true", help="read only the central 1024x512 color region")
    sp_pi.add_argument("--compute", action="store_true", help="read storage image after compute instead of raster")
    sp_pi.add_argument("--out", required=True, help="output base path (writes <out>.npy and <out>.png)")

    args = p.parse_args()
    if args.cmd == "capture_mframe" and args.target is not None:
        if not any(args.target) or any(x < 0 or x > 16384 for x in args.target):
            p.error("--target needs two dimensions from 0 to 16384, at least one nonzero")
    if args.timeout is None:
        if args.cmd == "capture_mseq":
            args.timeout = 490.0
        elif args.cmd == "capture_mframe":
            args.timeout = 370.0
        else:
            args.timeout = 20.0
    if args.timeout <= 0:
        p.error("timeout must be positive")

    if args.cmd == "motion":
        if not 1 <= args.cycles <= 150:
            p.error("cycles must be in 1..150")
        run_motion(args.host, args.port, args.cycles, args.route, args.timeout)
        return

    if args.cmd == "screenshot":
        kind, data = send_cmd(args.host, args.port, f"screenshot {args.scale}", args.timeout)
        assert kind == "bin"
        if args.out.endswith(".png"):
            from PIL import Image
            im = Image.open(io.BytesIO(data))
            im.save(args.out)
            import numpy as np
            arr = np.array(im)
            c = arr[arr.shape[0] // 2, arr.shape[1] // 2]
            print(f"Saved {args.out} ({im.size[0]}x{im.size[1]}) center=({c[0]},{c[1]},{c[2]}) mean={arr.mean():.1f}")
        else:
            with open(args.out, "wb") as f:
                f.write(data)
            print(f"Saved {args.out} ({len(data)} bytes)")
        return

    if args.cmd == "pass_image":
        flags = int(args.center) | (int(args.compute) << 1)
        kind, data = send_cmd(args.host, args.port, f"pass_image {args.va} {args.nth} {flags}", max(args.timeout, 30.0))
        assert kind == "bin"
        arr = decode_pass_image(data)
        import numpy as np
        from PIL import Image
        np.save(args.out + ".npy", arr)
        rgb = arr[..., :3] if arr.shape[2] >= 3 else np.repeat(arr[..., :1], 3, axis=2)
        Image.fromarray((np.clip(rgb, 0.0, 1.0) ** (1 / 2.2) * 255).astype(np.uint8)).save(args.out + ".png")
        flat = arr.reshape(-1, arr.shape[2])
        print(f"Saved {args.out}.npy/.png {arr.shape[1]}x{arr.shape[0]}x{arr.shape[2]} "
              f"min={flat.min(0).round(4).tolist()} max={flat.max(0).round(4).tolist()} mean={flat.mean(0).round(5).tolist()}")
        return

    if args.cmd in ("capture_mframe", "capture_mseq", "timeline", "burst") and not args.out:
        root = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "mariachii"
        root /= "runs" if args.cmd == "timeline" else "captures"
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        suffix = {"capture_mframe": ".mframe", "capture_mseq": ".mseq", "timeline": ".bin", "burst": ""}[args.cmd]
        args.out = str(root / f"{args.cmd}-{time.time_ns()}{suffix}")

    if args.cmd == "burst":
        from PIL import Image
        command = "native_burst" if args.native else "burst"
        kind, data = send_cmd(args.host, args.port, f"{command} {args.count}", max(args.timeout, 30.0))
        if kind != "bin":
            raise RuntimeError("expected a binary burst")
        if args.native:
            header = struct.Struct("<20Q")
            if len(data) < header.size:
                raise RuntimeError("truncated native burst")
            width, height, bgra, count, *ids = header.unpack_from(data)
            stride = width * height * 4
            if ((width, height) != (1920, 1080) or bgra > 1 or count != args.count or
                    len(data) != header.size + count * stride):
                raise RuntimeError("invalid native burst dimensions or payload length")
            ids = ids[:count]
        else:
            stride, rem = divmod(len(data), args.count)
            if rem or stride <= 8:
                raise RuntimeError("incomplete burst")
            ids = [struct.unpack_from("<Q", data, i * stride)[0] for i in range(args.count)]
        if ids != list(range(ids[0], ids[0] + args.count)):
            raise RuntimeError(f"nonconsecutive burst: {ids}")
        dest = Path(args.out)
        dest.mkdir(mode=0o700, parents=True)
        for i, frame in enumerate(ids):
            path = dest / f"frame_{frame:08}.png"
            if args.native:
                start = header.size + i * stride
                image = Image.frombytes("RGB", (width, height), data[start:start + stride],
                                        "raw", "BGRX" if bgra else "RGBX")
                image.save(path, compress_level=1)
            else:
                with Image.open(io.BytesIO(data[i * stride + 8:(i + 1) * stride])) as im:
                    im.save(path)
        print(f"Saved frames {ids[0]}..{ids[-1]} in {dest}")
        return

    if args.cmd == "hot_load":
        data = Path(args.file).read_bytes()
        if not data or len(data) > (4 << 20):
            raise RuntimeError(f"hot_load expects 1..{4 << 20} bytes, got {len(data)}")
        kind, text = send_upload(args.host, args.port, f"hot_load {args.slot} {len(data)}", data, max(args.timeout, 30.0))
        assert kind == "text"
        sys.stdout.write(text)
        return

    if args.cmd in ("capture_mframe", "capture_mseq", "timeline", "cpu_trace", "guest_trace", "sync_trace"):
        command = args.cmd
        if command in ("cpu_trace", "guest_trace", "sync_trace"):
            command += f" {args.ms}"
        if command == "capture_mframe" and args.target:
            command += f" {args.target[0]} {args.target[1]}"
        if command == "capture_mseq":
            command += f" {args.frames} {1 if args.trigger_pass_delta else 0}"
        total = download(args.host, args.port, command, args.out, args.timeout)
        print(f"Saved {args.out} ({total} bytes)")
        return

    cmd_map = {
        "ping": "ping",
        "status": "status",
        "frame_stats": lambda: f"frame_stats {args.action}",
        "pads": "pads",
        "pass_dump": "pass_dump",
        "profile": "profile",
        "clear_rejected": "clear_rejected",
        "list_rejected": "list_rejected",
        "pass_draws": lambda: f"pass_draws {args.pass_index}",
        "quit": "quit",
        "return_to_menu": "return_to_menu",
        "dump_threads": "dump_threads",
        "pad": lambda: f"pad" + (f" p{args.player}" if args.player != 1 else "") + f" {args.buttons} {args.ms}" + (f" {args.ls}" if args.ls else "") + (f" {args.rs}" if args.rs else ""),
        "exp": lambda: f"exp {args.index} {args.value}",
        "poke": lambda: f"poke {args.va} " + " ".join(args.words),
        "cs_info": lambda: f"cs_info {args.va}",
        "peek": lambda: f"peek {args.va} {args.length}",
        "scan_f32": lambda: f"scan_f32 {args.lo} {args.hi} " + " ".join(args.ratios),
        "reject": lambda: f"reject_shader {args.va}",
        "unreject": lambda: f"unreject_shader {args.va}",
        "flag": lambda: f"set_flag {args.name} {args.value}",
        "log": lambda: f"log_tail {args.lines}" + (f" {args.filter}" if args.filter else ""),
        "hot_status": "hot_status",
        "hot_set": lambda: "hot_set " + " ".join(args.pairs),
        "hot_reset": "hot_reset",
        "hot_rollback": lambda: f"hot_rollback {args.target}",
        "hot_unload": lambda: f"hot_unload {args.slot}",
        "hot_restore_baseline": "hot_restore_baseline",
        "hot_soft_restart": "hot_soft_restart",
        "hot_jit_invalidate": lambda: f"hot_jit_invalidate {args.scope}",
        "hot_shader_invalidate": lambda: f"hot_shader_invalidate {args.va}",
    }
    wire = cmd_map[args.cmd]() if callable(cmd_map[args.cmd]) else cmd_map[args.cmd]
    try:
        kind, text = send_cmd(args.host, args.port, wire, args.timeout)
    except (ConnectionError, socket.timeout):
        if args.cmd != "quit":
            raise
        kind, text = "text", "quit sent\n"  # the title exits before it can answer
    assert kind == "text"
    sys.stdout.write(text)


if __name__ == "__main__":
    def terminate(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    main()
