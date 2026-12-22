#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Offline debug transport, private publication and stick-only route checks."""

import contextlib
import io
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import call, patch

import debug_client as client


class Reply:
    def __init__(self, data, error=None):
        self.input = io.BytesIO(data)
        self.error = error
        self.sent = None
        self.max_read = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.input.close()

    def sendall(self, data):
        self.sent = data

    def recv(self, n):
        self.max_read = max(self.max_read, n)
        data = self.input.read(min(n, 32767))
        if not data and self.error:
            raise self.error
        return data


class Downloads(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "existing"
        self.path.write_bytes(b"previous")

    def fetch(self, wire, error=None, cmd="capture_mframe"):
        reply = Reply(wire, error)
        with patch.object(client.socket, "create_connection", return_value=reply):
            try:
                return client.download("offline", 1, cmd, self.path, 25)
            finally:
                self.assertTrue(reply.input.closed)
                self.assertEqual(reply.sent, (cmd + "\n").encode())
                self.assertLessEqual(reply.max_read, 65536)
                self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_streamed_chunks_private_and_atomic(self):
        payload = b"x" * (1 << 20)
        wire = b"STREAM\nBIN 1048576\n" + payload + b"CHUNK 4\nEND\nEND\n"
        self.assertEqual(self.fetch(wire), len(payload) + 4)
        self.assertEqual(self.path.read_bytes(), payload + b"END\n")
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)

    def test_legacy_large_binary(self):
        payload = b"a" * ((1 << 20) + 1)
        self.assertEqual(self.fetch(b"BIN 1048577\n" + payload), len(payload))
        self.assertEqual(self.path.read_bytes(), payload)

    def test_timeline_cli(self):
        reply = Reply(b"BIN 8\nMRFRAME1")
        with patch.object(client.socket, "create_connection", return_value=reply), \
                patch.object(client.sys, "argv", ["client", "timeline", "--out", str(self.path)]), \
                contextlib.redirect_stdout(io.StringIO()):
            client.main()
        self.assertEqual(reply.sent, b"timeline\n")
        self.assertEqual(self.path.read_bytes(), b"MRFRAME1")
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)

    def test_native_burst(self):
        from PIL import Image
        for bgra in (0, 1):
            dest = self.path.parent / f"frames-{bgra}"
            header = client.struct.pack("<20Q", 1920, 1080, bgra, 2, 350, 351, *([0] * 14))
            pixels = bytes([2, 4, 8, 255]) * (1920 * 1080)
            argv = ["client", "burst", "2", "--native", "--out", str(dest)]
            with patch.object(client, "send_cmd", return_value=("bin", header + pixels * 2)) as send, \
                    patch.object(client.sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                client.main()
                self.assertEqual(send.call_args.args[2], "native_burst 2")
            for i in (350, 351):
                with Image.open(dest / f"frame_{i:08}.png") as frame:
                    self.assertEqual(frame.size, (1920, 1080))
                    self.assertEqual(frame.getpixel((1919, 1079)), (8, 4, 2) if bgra else (2, 4, 8))
        dest = self.path.parent / "invalid"
        argv = ["client", "burst", "2", "--native", "--out", str(dest)]
        for data in (header[:50], header + pixels, header[:40] + bytes(8) + header[48:] + pixels * 2):
            with patch.object(client, "send_cmd", return_value=("bin", data)), \
                    patch.object(client.sys, "argv", argv), self.assertRaises(RuntimeError):
                client.main()
            self.assertFalse(dest.exists())

    def test_targeted_capture(self):
        reply = Reply(b"STREAM\nBIN 5\nframeEND\n")
        argv = ["client", "capture_mframe", "--target", "0", "41", "--out", str(self.path)]
        with patch.object(client.socket, "create_connection", return_value=reply), \
                patch.object(client.sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            client.main()
        self.assertEqual(reply.sent, b"capture_mframe 0 41\n")
        self.assertEqual(self.path.read_bytes(), b"frame")
        with self.assertRaisesRegex(RuntimeError, "no matching"):
            self.fetch(b"STREAM\nERR no matching render target\n", cmd="capture_mframe 0 41")
        self.assertEqual(self.path.read_bytes(), b"frame")

    def test_mseq_capture_cli(self):
        reply = Reply(b"STREAM\nBIN 8\nMSEQ01\x00\x00BIN 4\nbodyEND\n")
        argv = ["client", "capture_mseq", "--frames", "6", "--trigger-pass-delta", "--out", str(self.path)]
        with patch.object(client.socket, "create_connection", return_value=reply), \
                patch.object(client.sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            client.main()
        self.assertEqual(reply.sent, b"capture_mseq 6 1\n")
        self.assertEqual(self.path.read_bytes(), b"MSEQ01\x00\x00body")
        with self.assertRaisesRegex(ValueError, "download"):
            client.send_cmd("offline", 1, "capture_mseq 4 0")
        with self.assertRaisesRegex(RuntimeError, "no pass count transition"):
            self.fetch(b"STREAM\nERR no pass count transition within 12 seconds\n", cmd="capture_mseq 4 1")
        self.assertEqual(self.path.read_bytes(), b"MSEQ01\x00\x00body")

    def test_partial_error_and_bad_chunk_keep_previous(self):
        for wire in (b"", b"BIN 20\nshort", b"BIN 21474836481\n", b"STREAM\nEND\n",
                     b"STREAM\nBIN 3\nabc", b"STREAM\nBIN 4\nabc", b"STREAM\nBIN 0\nEND\n",
                     b"STREAM\nCHUNK -1\n", b"STREAM\nBIN 1048577\n", b"STREAM\n" + b"x" * 513,
                     b"STREAM\nBIN 3\nabcERR incomplete\n"):
            with self.subTest(wire=wire[:35]), self.assertRaises(RuntimeError):
                self.fetch(wire)
            self.assertEqual(self.path.read_bytes(), b"previous")

    def test_total_limit(self):
        self.assertEqual(client.MAX_CAPTURE_BYTES, 20 << 30)
        with patch.object(client, "MAX_CAPTURE_BYTES", 5):
            with self.assertRaisesRegex(RuntimeError, "limit"):
                self.fetch(b"STREAM\nBIN 3\nabcBIN 3\ndefEND\n")
            self.assertEqual(self.path.read_bytes(), b"previous")
            self.assertEqual(self.fetch(b"STREAM\nBIN 3\nabcBIN 2\ndeEND\n"), 5)

    def test_cancel_timeout_and_disk_error(self):
        for error in (KeyboardInterrupt(), SystemExit(143), TimeoutError(), ConnectionResetError()):
            with self.subTest(error=error), self.assertRaises(type(error)):
                self.fetch(b"STREAM\nBIN 4\nabc", error)
            self.assertEqual(self.path.read_bytes(), b"previous")
        with patch.object(client.os, "fsync", side_effect=OSError("disk full")), self.assertRaises(OSError):
            self.fetch(b"STREAM\nBIN 3\nabcEND\n")
        self.assertEqual(self.path.read_bytes(), b"previous")


def pad_ack(command, ns):
    fields = command.split()
    axes = [int(float(v) * 32767) for stick in fields[3:] for v in stick.split(",")] or [0] * 4
    lx, ly, rx, ry = axes
    stamp = f" ns={ns}" if ns else ""
    return "text", f"pad btn=0x0 ms={fields[2]} ls=({lx},{ly}) rs=({rx},{ry}){stamp}\n"


class Motion(unittest.TestCase):
    def test_routes_cancel_and_acknowledge_every_leg(self):
        for route, legs in client.ROUTES.items():
            self.assertEqual(len(legs), 4)
            self.assertTrue(all((x or y) and yaw and x * x + y * y <= 1 and abs(yaw) <= 1
                                for x, y, yaw in legs))
            for axis in zip(*legs):
                self.assertAlmostEqual(sum(axis), 0)
            sent = []

            def ack(_host, _port, cmd, _timeout):
                sent.append(cmd)
                return pad_ack(cmd, len(sent) * 3_000_000_000)

            with self.subTest(route=route), patch.object(client, "send_cmd", side_effect=ack), \
                    patch.object(client.time, "sleep") as sleep, contextlib.redirect_stdout(io.StringIO()) as out:
                client.run_motion("offline", 1, 2, route, 20)
                self.assertEqual(sleep.call_args_list, [call(2.0)] * 8)
                self.assertTrue(all(cmd.startswith("pad NONE ") for cmd in sent))
                self.assertEqual(sent[-1], "pad NONE 0")
                self.assertEqual(out.getvalue().count("pad btn=0x0"), 9)
                self.assertIn("ns=3000000000", out.getvalue())
                self.assertIn("expired_ms=", out.getvalue())

    def test_cancel_still_neutralizes_legacy_pad(self):
        def ack(_host, _port, cmd, _timeout):
            return pad_ack(cmd, None)

        with patch.object(client, "send_cmd", side_effect=ack) as send, \
                patch.object(client.time, "sleep", side_effect=KeyboardInterrupt()), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(KeyboardInterrupt):
            client.run_motion("offline", 1, 1, "cross", 20)
        self.assertEqual(send.call_args.args[2], "pad NONE 0")

    def test_bad_ack_stops_and_neutralizes(self):
        responses = [pad_ack(f"pad NONE {client.MOTION_HOLD_MS}", None), pad_ack("pad NONE 0", None)]
        with patch.object(client, "send_cmd", side_effect=responses) as send, \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "pad response"):
            client.run_motion("offline", 1, 1, "sweep", 20)
        self.assertEqual(send.call_args.args[2], "pad NONE 0")


if __name__ == "__main__":
    unittest.main()
