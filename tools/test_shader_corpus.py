#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for tools/shader_corpus.py using a mock sweep binary and loopback FTP server."""
import contextlib
import io
import json
import os
import socket
import stat
import sys
import tempfile
import threading
import unittest

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import shader_corpus  # noqa: E402


MOCK_SWEEP_SCRIPT = r"""#!/usr/bin/env python3
import json
import os
import sys

log_path = os.environ["MOCK_SWEEP_LOG"]
rc = int(os.environ.get("MOCK_SWEEP_RC", "0"))
entry = {
    "argv": sys.argv[1:],
    "vk_env": {
        "VK_LOADER_LAYERS_DISABLE": os.environ.get("VK_LOADER_LAYERS_DISABLE"),
        "MESA_VK_DEVICE_SELECT": os.environ.get("MESA_VK_DEVICE_SELECT"),
        "VK_INSTANCE_LAYERS": os.environ.get("VK_INSTANCE_LAYERS"),
    },
}
with open(log_path, "a", encoding="utf-8") as fp:
    fp.write(json.dumps(entry) + "\n")

args = sys.argv[1:]
if "--json-out" in args:
    out_p = args[args.index("--json-out") + 1]
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    report = {
        "total": 2,
        "compiled_ok": 2,
        "compile_fail": 0,
        "spirv_val_pass": 2,
        "spirv_val_fail": 0,
        "vk_pass": 2 if "--vk-compile" in args else 0,
        "vk_fail": 0,
        "results": {
            "aaa": {"stage": "cs", "ok": True},
            "bbb": {"stage": "fs", "ok": True},
        },
    }
    with open(out_p, "w", encoding="utf-8") as fp:
        json.dump(report, fp)

sys.exit(rc)
"""


class FakeRetrOnlyFtpServer:
    """Minimal passive-mode FTP server that serves exact RETR paths and rejects NLST."""

    def __init__(self, files):
        self.files = files
        self.commands = []
        self.saw_nlst = False
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(1)
        self.port = self._sock.getsockname()[1]
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def start(self):
        self._thread.start()

    def join(self):
        self._thread.join(timeout=5)
        self._sock.close()

    def _serve(self):
        conn, _ = self._sock.accept()
        with conn:
            conn.sendall(b"220 ready\r\n")
            data_srv = None
            buf = b""
            while True:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                buf += chunk
                while b"\r\n" in buf:
                    line, buf = buf.split(b"\r\n", 1)
                    cmd_line = line.decode("ascii", errors="replace")
                    self.commands.append(cmd_line)
                    parts = cmd_line.split(" ", 1)
                    op = parts[0].upper()
                    arg = parts[1] if len(parts) > 1 else ""
                    if op == "USER":
                        conn.sendall(b"230 ok\r\n")
                    elif op == "TYPE":
                        conn.sendall(b"200 type set\r\n")
                    elif op == "PASV":
                        data_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                        data_srv.bind(("127.0.0.1", 0))
                        data_srv.listen(1)
                        p = data_srv.getsockname()[1]
                        conn.sendall(f"227 Entering Passive Mode (127,0,0,1,{p >> 8},{p & 255})\r\n".encode())
                    elif op == "NLST":
                        self.saw_nlst = True
                        conn.sendall(b"502 Command not recognized\r\n")
                    elif op == "RETR":
                        if arg not in self.files or data_srv is None:
                            conn.sendall(b"550 not found\r\n")
                        else:
                            conn.sendall(b"150 opening data connection\r\n")
                            dconn, _ = data_srv.accept()
                            with dconn:
                                dconn.sendall(self.files[arg])
                            data_srv.close()
                            data_srv = None
                            conn.sendall(b"226 transfer complete\r\n")
                    elif op == "QUIT":
                        conn.sendall(b"221 bye\r\n")
                        if data_srv is not None:
                            data_srv.close()
                        return
                    else:
                        conn.sendall(b"502 unsupported\r\n")


class ShaderCorpusTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self.corpus = os.path.join(self.root, "shader_corpus")
        self.log_path = os.path.join(self.root, "calls.jsonl")
        self.mock_bin = os.path.join(self.root, "mariachii-shader-sweep")
        with open(self.mock_bin, "w", encoding="utf-8") as fp:
            fp.write(MOCK_SWEEP_SCRIPT)
        st = os.stat(self.mock_bin)
        os.chmod(self.mock_bin, st.st_mode | stat.S_IEXEC)
        self._orig_env = dict(os.environ)
        os.environ["MOCK_SWEEP_LOG"] = self.log_path
        os.environ.pop("VK_LOADER_LAYERS_DISABLE", None)
        os.environ.pop("MESA_VK_DEVICE_SELECT", None)
        os.environ.pop("VK_INSTANCE_LAYERS", None)
        os.environ.pop("MOCK_SWEEP_RC", None)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._orig_env)
        self._tmp.cleanup()

    def _read_calls(self):
        if not os.path.exists(self.log_path):
            return []
        with open(self.log_path, "r", encoding="utf-8") as fp:
            return [json.loads(line) for line in fp if line.strip()]

    def test_init_and_status(self):
        rc = shader_corpus.main(["--corpus", self.corpus, "init"])
        self.assertEqual(rc, 0)
        for sub in ("blobs", "ps5_cache", "reports"):
            self.assertTrue(os.path.isdir(os.path.join(self.corpus, sub)))
        self.assertTrue(os.path.isfile(os.path.join(self.corpus, "index.json")))

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = shader_corpus.main(["--corpus", self.corpus, "status"])
        self.assertEqual(rc, 0)
        self.assertIn("shaders: 0", buf.getvalue())
        self.assertIn("baseline: none", buf.getvalue())

    def test_harvest_mframe_and_from_bank(self):
        bank = os.path.join(self.root, "bank")
        os.makedirs(os.path.join(bank, "nested"))
        mf1 = os.path.join(bank, "a.mframe")
        mf2 = os.path.join(bank, "nested", "b.mframe")
        with open(mf1, "wb") as fp:
            fp.write(b"dummy1")
        with open(mf2, "wb") as fp:
            fp.write(b"dummy2")

        rc = shader_corpus.main([
            "--corpus", self.corpus, "--bin", self.mock_bin,
            "harvest-mframe", mf1, "--origin", "manual",
        ])
        self.assertEqual(rc, 0)
        rc = shader_corpus.main([
            "--corpus", self.corpus, "--bin", self.mock_bin,
            "harvest", "--from-bank", "--bank", bank, "--origin", "bank",
        ])
        self.assertEqual(rc, 0)

        calls = self._read_calls()
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0]["argv"], ["--harvest-mframe", mf1, "--corpus", self.corpus, "--origin", "manual"])
        self.assertEqual(calls[1]["argv"], ["--harvest-mframe", mf1, "--corpus", self.corpus, "--origin", "bank:a.mframe"])
        self.assertEqual(
            calls[2]["argv"],
            ["--harvest-mframe", mf2, "--corpus", self.corpus, "--origin", "bank:" + os.path.join("nested", "b.mframe")],
        )

    def test_harvest_ps5_cache_uses_retr_never_nlst(self):
        files = {
            "/data/mariachii/spirv_cache/sw2_spirv_v6.bin": b"BINPAYLOAD",
            "/data/mariachii/spirv_cache/sw2_spirv_v6.idx": b"IDXPAYLOAD",
        }
        srv = FakeRetrOnlyFtpServer(files)
        srv.start()
        try:
            rc = shader_corpus.main([
                "--corpus", self.corpus, "--bin", self.mock_bin,
                "harvest-ps5-cache", "--host", "127.0.0.1", "--port", str(srv.port), "--jobs", "4",
            ])
        finally:
            srv.join()

        self.assertEqual(rc, 0)
        self.assertFalse(srv.saw_nlst)
        retr_cmds = [c for c in srv.commands if c.startswith("RETR ")]
        self.assertEqual(
            retr_cmds,
            [
                "RETR /data/mariachii/spirv_cache/sw2_spirv_v6.bin",
                "RETR /data/mariachii/spirv_cache/sw2_spirv_v6.idx",
            ],
        )
        local_bin = os.path.join(self.corpus, "ps5_cache", "sw2_spirv_v6.bin")
        local_idx = os.path.join(self.corpus, "ps5_cache", "sw2_spirv_v6.idx")
        with open(local_bin, "rb") as fp:
            self.assertEqual(fp.read(), b"BINPAYLOAD")
        with open(local_idx, "rb") as fp:
            self.assertEqual(fp.read(), b"IDXPAYLOAD")

        calls = self._read_calls()
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["argv"][:3], ["--validate-spirv-cache", local_bin, local_idx])
        self.assertIn("--jobs", calls[0]["argv"])

    def test_sweep_vk_env_baseline_and_strict(self):
        rc = shader_corpus.main([
            "--corpus", self.corpus, "--bin", self.mock_bin,
            "sweep", "--vk-compile", "--jobs", "8", "--stage", "mesh",
            "--strict", "--update-baseline",
        ])
        self.assertEqual(rc, 0)
        baseline = os.path.join(self.corpus, "baseline.json")
        self.assertTrue(os.path.isfile(baseline))

        calls = self._read_calls()
        self.assertEqual(len(calls), 1)
        self.assertIn("--vk-compile", calls[0]["argv"])
        self.assertIn("--strict", calls[0]["argv"])
        self.assertEqual(calls[0]["vk_env"], shader_corpus.DEFAULT_VK_ENV)

        # Second sweep auto-wires baseline.json; failing run must not overwrite baseline.json.
        os.environ["MOCK_SWEEP_RC"] = "1"
        rc2 = shader_corpus.main([
            "--corpus", self.corpus, "--bin", self.mock_bin,
            "sweep", "--update-baseline",
        ])
        self.assertEqual(rc2, 1)
        calls = self._read_calls()
        self.assertIn("--baseline", calls[1]["argv"])
        self.assertEqual(calls[1]["argv"][calls[1]["argv"].index("--baseline") + 1], baseline)

    def test_default_paths_match_contract(self):
        self.assertTrue(shader_corpus.DEFAULT_CORPUS_DIR.endswith("/shader_corpus"))
        self.assertEqual(
            shader_corpus.DEFAULT_VK_ENV["VK_LOADER_LAYERS_DISABLE"],
            "VK_LAYER_DUAL3080_offload",
        )
        self.assertEqual(shader_corpus.DEFAULT_VK_ENV["MESA_VK_DEVICE_SELECT"], "pci:0000:2e:00.0")
        self.assertEqual(shader_corpus.DEFAULT_VK_ENV["VK_INSTANCE_LAYERS"], "VK_LAYER_KHRONOS_validation")


if __name__ == "__main__":
    unittest.main()
