#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Hot-Swap Lab CLI & Python library for PS5_Mariachii live parameter & ELF module experiments.

Talks to the console's :6546 debug server (via tools/debug_client.py) so developers and agents
can iterate on HotConfig parameters and relocatable ELF hot modules in < 1 second without
closing or restarting the running session, using hardware flip-observer MRFRAME1 telemetry,
activation/execution verification, guaranteed atomic rollback, A/B/A validation, sweeps,
and real speedup benchmarking.
"""
import argparse
import fnmatch
import ftplib
import io
import json
import math
import os
import re
import shutil
import signal
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import debug_client  # noqa: E402


DEFAULT_HOST = os.environ.get("PS5_HOST", "192.168.50.115")
DEFAULT_PORT = 6546
MAX_HOT_ELF_BYTES = 4 << 20
PS5_FAT_DM_BALLAST_MIB = 2048
PS5_FAT_GPU_SCALE_PCT = 145

MRFRAME_HEADER = struct.Struct("<8sQQQ")
MRFRAME_MISSING = (1 << 64) - 1
MRFRAME_REQUIRED = {"Seq", "Draws", "Passes", "Request", "SubmitOk", "PresentOk", "Empty"}

HOT_SLOT_NAMES = (
    "sync_policy",
    "stage1_prep",
    "stage2_sched",
    "residency_policy",
    "hle_service_hook",
    "jit_tier2_emit",
)

# Symmetric mirrored movement + dual-direction camera + X-jump loop (strictly never presses A).
# Every stick axis integrates to 0 over one complete loop (~9.36 s, ~560 frames at 60 Hz).
DEFAULT_BENCHMARK_LEGS = (
    ("NONE", 1500, "0.05,0.55", "0.35,0"),
    ("X", 180, "0.05,0.55", "0.35,0"),
    ("NONE", 1320, "0.05,0.55", "0.35,0"),
    ("NONE", 1500, "-0.05,-0.55", "-0.35,0"),
    ("X", 180, "-0.05,-0.55", "-0.35,0"),
    ("NONE", 1320, "-0.05,-0.55", "-0.35,0"),
    ("NONE", 1500, "-0.07,0.50", "-0.40,0"),
    ("X", 180, "-0.07,0.50", "-0.40,0"),
    ("NONE", 1500, "0.07,-0.50", "0.40,0"),
    ("X", 180, "0.07,-0.50", "0.40,0"),
)


class _ExperimentInterrupted(BaseException):
    """Raised on SIGINT/SIGTERM inside guarded experiments to ensure guaranteed atomic rollback."""


def _canonical_slot_name(slot: str) -> str:
    s = str(slot).strip()
    if s.isdigit():
        idx = int(s)
        if 0 <= idx < len(HOT_SLOT_NAMES):
            return HOT_SLOT_NAMES[idx]
    low = s.lower()
    for name in HOT_SLOT_NAMES:
        if low == name or low == name.replace("_", ""):
            return name
    return low


def _find_slot_entry(status_obj: dict, slot: str) -> dict:
    want = _canonical_slot_name(slot)
    for mod in status_obj.get("modules", []):
        if _canonical_slot_name(mod.get("slot", "")) == want:
            return mod
    raise KeyError(f"slot '{slot}' not found in hot_status modules")


def _parse_json_or_wrap(text: str) -> dict:
    s = text.strip()
    if s.startswith("{") or s.startswith("["):
        return json.loads(s)
    return {"ok": True, "raw": s}


def find_ps5_compiler() -> str:
    """Locate prospero-clang++ from PS5_PAYLOAD_SDK or sibling repo."""
    candidates = []
    sdk = os.environ.get("PS5_PAYLOAD_SDK")
    if sdk:
        candidates.append(Path(sdk) / "bin" / "prospero-clang++")
    candidates.extend([
        REPO_ROOT.parent / "PS5_Lichii" / ".deps" / "native" / "ps5-payload-sdk" / "bin" / "prospero-clang++",
        Path("/opt/ps5-payload-sdk/bin/prospero-clang++"),
    ])
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return str(c)
    found = shutil.which("prospero-clang++")
    if found:
        return found
    raise FileNotFoundError("prospero-clang++ not found; set PS5_PAYLOAD_SDK or install ps5-payload-sdk")


def find_host_compiler() -> str:
    for cc in ("clang++", "g++"):
        found = shutil.which(cc)
        if found:
            return found
    raise FileNotFoundError("neither clang++ nor g++ found on PATH")


def build_mod_timed(src_path: str, target: str = "ps5", out_path: str = "",
                    extra_flags=None, quiet: bool = False):
    """Compile a single relocatable hot-module .cpp -> .o and return (Path, compile_ms)."""
    src = Path(src_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"source file not found: {src}")
    if out_path:
        out = Path(out_path).resolve()
    else:
        out_dir = Path(os.environ.get("TMPDIR", "/tmp")) / "mariachii_hot_mods"
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"{src.stem}.{target}.o"
    out.parent.mkdir(parents=True, exist_ok=True)

    if target == "ps5":
        cc = find_ps5_compiler()
        cmd = [
            cc, "-std=c++20", "-O3", "-march=znver2", "-fPIC",
            "-fno-exceptions", "-fno-rtti", "-fno-stack-protector", "-Wall", "-Wextra",
            f"-I{REPO_ROOT}", "-c", str(src), "-o", str(out),
        ]
    elif target == "host":
        cc = find_host_compiler()
        cmd = [
            cc, "-std=c++20", "-O2", "-fPIC",
            "-fno-exceptions", "-fno-rtti", "-fno-stack-protector", "-Wall", "-Wextra",
            "-DMARIACHII_HOST_BUILD=1",
            f"-I{REPO_ROOT}", "-c", str(src), "-o", str(out),
        ]
    else:
        raise ValueError(f"unsupported target: {target}")

    if extra_flags:
        cmd.extend(extra_flags)

    t0 = time.monotonic()
    res = subprocess.run(cmd, capture_output=True, text=True)
    dt_ms = (time.monotonic() - t0) * 1000.0
    if res.returncode != 0:
        raise RuntimeError(f"build-mod failed ({res.returncode}) in {dt_ms:.0f} ms:\n{res.stderr}{res.stdout}")
    if res.stderr.strip():
        sys.stderr.write(res.stderr)
    size = out.stat().st_size
    if size == 0 or size > MAX_HOT_ELF_BYTES:
        raise RuntimeError(f"unexpected hot object size: {size} bytes")
    if not quiet:
        print(f"Built {out} ({size} bytes) for {target} in {dt_ms:.1f} ms", flush=True)
    return out, dt_ms


def build_mod(src_path: str, target: str = "ps5", out_path: str = "", extra_flags=None) -> Path:
    """Compile a single relocatable hot-module .cpp -> .o (PIC, no-exceptions, no-rtti)."""
    out, _ = build_mod_timed(src_path, target=target, out_path=out_path, extra_flags=extra_flags, quiet=False)
    return out


# ---------------------------------------------------------------------------
# Live Control Plane & Activation / Execution / Rollback Verification
# ---------------------------------------------------------------------------

def hot_status(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, timeout: float = 15.0) -> dict:
    _, text = debug_client.send_cmd(host, port, "hot_status", timeout)
    return json.loads(text)


def wait_for_config_commit(expected_min_gen=None, host: str = DEFAULT_HOST,
                           port: int = DEFAULT_PORT, timeout: float = 3.0) -> dict:
    """Poll hot_status until config.pending == 0 (and config.gen >= expected_min_gen if given)."""
    t0 = time.monotonic()
    deadline = t0 + timeout
    last_cfg = None
    while True:
        st = hot_status(host, port, timeout=min(timeout, 10.0))
        cfg = st.get("config", {})
        last_cfg = cfg
        pending = int(cfg.get("pending", 0))
        gen = int(cfg.get("gen", 0))
        if pending == 0 and (expected_min_gen is None or gen >= expected_min_gen):
            return {
                "gen": gen,
                "applied_frame": int(cfg.get("applied_frame", 0)),
                "pending": pending,
                "activate_ms": round((time.monotonic() - t0) * 1000.0, 3),
                "status": st,
            }
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"timed out after {timeout:.2f}s waiting for HotConfig commit "
                f"(expected_min_gen={expected_min_gen}, last={last_cfg})"
            )
        time.sleep(0.005)


def wait_for_activation(slot: str, expected_gen: int, host: str = DEFAULT_HOST,
                        port: int = DEFAULT_PORT, timeout: float = 3.0) -> dict:
    """Poll hot_status until slot has committed expected_gen with has_pending == False."""
    t0 = time.monotonic()
    deadline = t0 + timeout
    last_mod = None
    while True:
        st = hot_status(host, port, timeout=min(timeout, 10.0))
        mod = _find_slot_entry(st, slot)
        last_mod = mod
        if mod.get("faulted", False):
            raise RuntimeError(f"hot module slot '{slot}' faulted during activation: {mod}")
        has_pending = bool(mod.get("has_pending", False))
        gen = int(mod.get("gen", -1))
        applied_frame = int(mod.get("applied_frame", 0))
        frame_ok = (expected_gen == 0) or (applied_frame > 0)
        if not has_pending and gen == int(expected_gen) and frame_ok:
            return {
                "slot": mod.get("slot", _canonical_slot_name(slot)),
                "gen": gen,
                "applied_frame": applied_frame,
                "first_exec_frame": int(mod.get("first_exec_frame", 0)),
                "invocations": int(mod.get("invocations", 0)),
                "faulted": False,
                "activate_ms": round((time.monotonic() - t0) * 1000.0, 3),
            }
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"timed out after {timeout:.2f}s waiting for slot '{slot}' activation "
                f"to gen={expected_gen} (last={last_mod})"
            )
        time.sleep(0.005)


def wait_for_execution(slot: str, expected_gen: int, min_calls: int = 1,
                       host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
                       timeout: float = 4.0) -> dict:
    """Poll hot_status until slot gen is executing live (invocations >= min_calls, first_exec_frame >= applied_frame)."""
    t0 = time.monotonic()
    deadline = t0 + timeout
    last_mod = None
    while True:
        st = hot_status(host, port, timeout=min(timeout, 10.0))
        mod = _find_slot_entry(st, slot)
        last_mod = mod
        if mod.get("faulted", False):
            raise RuntimeError(f"hot module slot '{slot}' faulted during execution: {mod}")
        has_pending = bool(mod.get("has_pending", False))
        gen = int(mod.get("gen", -1))
        applied_frame = int(mod.get("applied_frame", 0))
        first_exec_frame = int(mod.get("first_exec_frame", 0))
        invocations = int(mod.get("invocations", 0))
        if (not has_pending and gen == int(expected_gen) and applied_frame > 0 and
                invocations >= min_calls and first_exec_frame >= applied_frame):
            return {
                "slot": mod.get("slot", _canonical_slot_name(slot)),
                "gen": gen,
                "applied_frame": applied_frame,
                "first_exec_frame": first_exec_frame,
                "invocations": invocations,
                "exec_wait_ms": round((time.monotonic() - t0) * 1000.0, 3),
            }
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"timed out after {timeout:.2f}s waiting for slot '{slot}' execution "
                f"(expected_gen={expected_gen}, min_calls={min_calls}, last={last_mod})"
            )
        time.sleep(0.005)


def verify_rollback(slot: str, target_gen: int, host: str = DEFAULT_HOST,
                    port: int = DEFAULT_PORT, timeout: float = 3.0) -> dict:
    """Verify a slot rollback/unload committed cleanly to target_gen with zero fault/pending."""
    t0 = time.monotonic()
    deadline = t0 + timeout
    last_mod = None
    while True:
        st = hot_status(host, port, timeout=min(timeout, 10.0))
        mod = _find_slot_entry(st, slot)
        last_mod = mod
        if mod.get("faulted", False):
            raise RuntimeError(f"hot module slot '{slot}' faulted after rollback: {mod}")
        if (not bool(mod.get("has_pending", False)) and
                int(mod.get("gen", -1)) == int(target_gen)):
            return {
                "slot": mod.get("slot", _canonical_slot_name(slot)),
                "gen": int(target_gen),
                "applied_frame": int(mod.get("applied_frame", 0)),
                "has_pending": False,
                "faulted": False,
                "rollback_ms": round((time.monotonic() - t0) * 1000.0, 3),
            }
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"timed out after {timeout:.2f}s verifying rollback of '{slot}' to gen={target_gen} "
                f"(last={last_mod})"
            )
        time.sleep(0.005)


def hot_set(pairs, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
            timeout: float = 15.0, verify: bool = True) -> dict:
    t0 = time.monotonic()
    _, text = debug_client.send_cmd(host, port, "hot_set " + " ".join(pairs), timeout)
    cmd_ms = (time.monotonic() - t0) * 1000.0
    resp = json.loads(text)
    resp["cmd_ms"] = round(cmd_ms, 3)
    if verify:
        want_gen = int(resp.get("gen", 0)) if resp.get("committed") else None
        act = wait_for_config_commit(want_gen, host=host, port=port, timeout=min(timeout, 3.0))
        resp["gen"] = act["gen"]
        resp["applied_frame"] = act["applied_frame"]
        resp["activate_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
        resp["verified"] = True
    return resp


def hot_reset(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
              timeout: float = 15.0, verify: bool = True) -> dict:
    t0 = time.monotonic()
    _, text = debug_client.send_cmd(host, port, "hot_reset", timeout)
    resp = json.loads(text)
    resp["cmd_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
    if verify:
        act = wait_for_config_commit(None, host=host, port=port, timeout=min(timeout, 3.0))
        resp["gen"] = act["gen"]
        resp["applied_frame"] = act["applied_frame"]
        resp["activate_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
        resp["verified"] = True
    return resp


def hot_unload(slot: str, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
               timeout: float = 15.0, verify: bool = True) -> dict:
    t0 = time.monotonic()
    _, text = debug_client.send_cmd(host, port, f"hot_unload {slot}", timeout)
    cmd_ms = (time.monotonic() - t0) * 1000.0
    resp = _parse_json_or_wrap(text)
    resp["cmd_ms"] = round(cmd_ms, 3)
    if verify:
        act = wait_for_activation(slot, expected_gen=0, host=host, port=port, timeout=min(timeout, 3.0))
        resp["gen"] = act["gen"]
        resp["applied_frame"] = act["applied_frame"]
        resp["activate_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
        resp["verified"] = True
    return resp


def hot_rollback(target: str = "config", host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
                 timeout: float = 15.0, verify: bool = True) -> dict:
    t0 = time.monotonic()
    _, text = debug_client.send_cmd(host, port, f"hot_rollback {target}", timeout)
    cmd_ms = (time.monotonic() - t0) * 1000.0
    resp = json.loads(text)
    resp["cmd_ms"] = round(cmd_ms, 3)
    if verify:
        if target in ("config", "all"):
            act = wait_for_config_commit(None, host=host, port=port, timeout=min(timeout, 3.0))
            resp["gen"] = act["gen"]
            resp["applied_frame"] = act["applied_frame"]
        if target != "config":
            mod_info = resp.get("module")
            if isinstance(mod_info, dict) and "target_gen" in mod_info:
                rb = verify_rollback(target, int(mod_info["target_gen"]), host=host, port=port,
                                     timeout=min(timeout, 3.0))
                resp["verified_module"] = rb
            elif target != "all":
                # Wait until pending clears if target_gen wasn't reported.
                deadline = time.monotonic() + min(timeout, 3.0)
                while True:
                    st = hot_status(host, port, timeout=min(timeout, 10.0))
                    m = _find_slot_entry(st, target)
                    if m.get("faulted", False):
                        raise RuntimeError(f"slot '{target}' faulted during rollback")
                    if not m.get("has_pending", False):
                        resp["verified_module"] = m
                        break
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"timed out waiting for rollback of '{target}'")
                    time.sleep(0.005)
        resp["activate_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
        resp["verified"] = True
    return resp


def hot_restore_baseline(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
                         timeout: float = 15.0, verify: bool = True) -> dict:
    """Atomically restore HotConfig defaults and unload all hot module slots, verifying clean baseline."""
    t0 = time.monotonic()
    try:
        _, text = debug_client.send_cmd(host, port, "hot_restore_baseline", timeout)
        resp = _parse_json_or_wrap(text)
    except RuntimeError as exc:
        if "unknown" not in str(exc).lower():
            raise
        # Fallback for older server binaries without hot_restore_baseline command.
        hot_reset(host=host, port=port, timeout=timeout, verify=False)
        st = hot_status(host, port, timeout=timeout)
        for mod in st.get("modules", []):
            if int(mod.get("gen", 0)) != 0 or mod.get("has_pending", False):
                debug_client.send_cmd(host, port, f"hot_unload {mod['slot']}", timeout)
        resp = {"ok": True, "fallback": True}

    resp["cmd_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
    if verify:
        deadline = time.monotonic() + min(timeout, 4.0)
        last_st = None
        while True:
            st = hot_status(host, port, timeout=min(timeout, 10.0))
            last_st = st
            cfg_ok = int(st.get("config", {}).get("pending", 0)) == 0
            mods = st.get("modules", [])
            mods_ok = all(
                int(m.get("gen", 0)) == 0 and
                not bool(m.get("has_pending", False)) and
                not bool(m.get("faulted", False))
                for m in mods
            )
            if cfg_ok and mods_ok:
                resp["activate_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
                resp["verified"] = True
                resp["config_gen"] = int(st.get("config", {}).get("gen", 0))
                resp["applied_frame"] = int(st.get("config", {}).get("applied_frame", 0))
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f"timed out verifying hot_restore_baseline (last={last_st})")
            time.sleep(0.005)
    return resp


def hot_soft_restart(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, timeout: float = 15.0) -> str:
    _, text = debug_client.send_cmd(host, port, "hot_soft_restart", timeout)
    return text.strip()


def wait_for_soft_restart(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
                          timeout: float = 45.0, min_advances: int = 3) -> dict:
    """Trigger hot_soft_restart and wait until :6546 responds and presents advance cleanly."""
    pre_present = 0
    try:
        _, st_txt = debug_client.send_cmd(host, port, "status", 5.0)
        pre_present = int(json.loads(st_txt).get("present", 0))
    except Exception:
        pass

    t0 = time.monotonic()
    hot_soft_restart(host, port, timeout=10.0)
    time.sleep(0.35)

    deadline = t0 + timeout
    seen_reset = False
    last_present = None
    advances = 0
    while time.monotonic() < deadline:
        try:
            _, st_txt = debug_client.send_cmd(host, port, "status", 3.0)
            st = json.loads(st_txt)
            cur = int(st.get("present", 0))
            if pre_present > 20 and cur < pre_present:
                seen_reset = True
            if cur > 0 and (seen_reset or pre_present == 0 or (time.monotonic() - t0) > 1.5):
                if last_present is not None and cur > last_present:
                    advances += 1
                    if advances >= min_advances:
                        return {
                            "soft_restart_ms": round((time.monotonic() - t0) * 1000.0, 3),
                            "present": cur,
                            "pre_present": pre_present,
                            "seen_reset": seen_reset,
                        }
                last_present = cur
        except Exception:
            seen_reset = True
            last_present = None
            advances = 0
        time.sleep(0.1)
    raise TimeoutError(f"timed out after {timeout:.1f}s waiting for soft-restart recovery")


def hot_jit_invalidate(scope: str = "all", host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
                       timeout: float = 15.0) -> str:
    _, text = debug_client.send_cmd(host, port, f"hot_jit_invalidate {scope}", timeout)
    return text.strip()


def hot_shader_invalidate(va: str, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
                          timeout: float = 15.0) -> str:
    _, text = debug_client.send_cmd(host, port, f"hot_shader_invalidate {va}", timeout)
    return text.strip()


def hot_load(slot: str, src_or_obj: str, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
             target: str = "ps5", timeout: float = 30.0, verify: bool = True,
             verify_exec: bool = True, min_calls: int = 1, quiet: bool = False) -> dict:
    p = Path(src_or_obj)
    compile_ms = 0.0
    if p.suffix in (".cpp", ".cc", ".cxx", ".c"):
        obj, compile_ms = build_mod_timed(str(p), target=target, quiet=quiet)
    else:
        obj = p
    data = obj.read_bytes()
    if not data or len(data) > MAX_HOT_ELF_BYTES:
        raise RuntimeError(f"hot_load payload out of bounds: {len(data)} bytes")

    t_up = time.monotonic()
    _, text = debug_client.send_upload(host, port, f"hot_load {slot} {len(data)}", data, timeout)
    upload_ms = (time.monotonic() - t_up) * 1000.0
    resp = json.loads(text)
    resp["compile_ms"] = round(compile_ms, 3)
    resp["upload_ms"] = round(upload_ms, 3)

    if verify:
        expected_gen = int(resp.get("gen", 0))
        if expected_gen <= 0:
            raise RuntimeError(f"hot_load response missing positive gen: {resp}")
        act = wait_for_activation(slot, expected_gen, host=host, port=port, timeout=min(timeout, 3.0))
        resp["activate_ms"] = round((time.monotonic() - t_up) * 1000.0, 3)
        resp["applied_frame"] = act["applied_frame"]
        resp["verified_activation"] = True
        if verify_exec and min_calls > 0:
            ex = wait_for_execution(slot, expected_gen, min_calls=min_calls,
                                    host=host, port=port, timeout=min(timeout, 4.0))
            resp["first_exec_ms"] = round((time.monotonic() - t_up) * 1000.0, 3)
            resp["first_exec_frame"] = ex["first_exec_frame"]
            resp["invocations"] = ex["invocations"]
            resp["verified_execution"] = True
    return resp


# ---------------------------------------------------------------------------
# Flip-Observer MRFRAME1 Binary Timeline Parser & Metrics
# ---------------------------------------------------------------------------

def parse_mrframe1_timeline(data: bytes) -> list:
    """Parse binary MRFRAME1 export into a list of per-present dicts (MISSING -> None)."""
    if len(data) < MRFRAME_HEADER.size:
        raise ValueError("truncated MRFRAME1 timeline header")
    magic, fields, names_size, count = MRFRAME_HEADER.unpack_from(data)
    if magic != b"MRFRAME1" or not 1 <= fields <= 512 or not 1 <= names_size <= 32768:
        raise ValueError(f"unsupported MRFRAME1 header: magic={magic!r} fields={fields} names_size={names_size}")
    start = MRFRAME_HEADER.size + names_size
    expected_len = start + 8 * count * fields
    if len(data) != expected_len:
        raise ValueError(f"MRFRAME1 size mismatch: got {len(data)}, expected {expected_len}")
    names = data[MRFRAME_HEADER.size:start].decode("ascii").split("\0")
    if (names.pop() or len(names) != fields or len(set(names)) != fields or
            not MRFRAME_REQUIRED.issubset(names) or any(not n.isidentifier() for n in names)):
        raise ValueError("invalid MRFRAME1 column table")
    rows = []
    view = memoryview(data)[start:]
    for values in struct.iter_unpack(f"<{fields}Q", view):
        row = {k: (None if v == MRFRAME_MISSING else v) for k, v in zip(names, values)}
        if not row["Seq"] or (rows and row["Seq"] <= rows[-1]["Seq"]):
            raise ValueError("missing, duplicate, or unordered Seq in MRFRAME1 timeline")
        rows.append(row)
    return rows


def _nearest_rank_percentile(sorted_vals: list, per_mille: int) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    idx = (n * per_mille + 999) // 1000 - 1
    idx = max(0, min(n - 1, idx))
    return float(sorted_vals[idx])


def _elapsed_ms(start, end):
    if start is None or end is None or start > end:
        return None
    return (end - start) / 1e6


def _is_presented(row: dict) -> bool:
    return row.get("SubmitOk") == 1 and row.get("Empty") == 0 and row.get("PresentOk") == 1


def _expected_vblanks(prev: dict, row: dict) -> int:
    divisor = row.get("FlipDivisor") or 1
    hz_m = row.get("RefreshMilliHz")
    ghz = row.get("GuestHz")
    swap_iv = row.get("SwapInterval")
    if (hz_m and ghz and swap_iv and
            prev.get("GuestHz") == ghz and prev.get("SwapInterval") == swap_iv):
        target = hz_m * swap_iv / (ghz * 1000.0)
        rounded = round(target)
        if abs(target - rounded) <= 0.01 * target and rounded >= divisor:
            return int(rounded)
    return int(divisor)


def _observed_flip_interval(prev: dict, row: dict):
    """Return (delta_ms, blanks, expected_vblanks, hz) or None if flip evidence is incomplete."""
    if not (_is_presented(prev) and _is_presented(row)):
        return None
    for k in ("FlipVblank", "FlipShownNs", "FlipEpoch", "RefreshMilliHz"):
        if row.get(k) is None or prev.get(k) is None:
            return None
    if row["FlipEpoch"] != prev["FlipEpoch"] or row["RefreshMilliHz"] != prev["RefreshMilliHz"]:
        return None
    if row.get("FlipMarker") is not None and prev.get("FlipMarker") is not None:
        if row["FlipMarker"] != prev["FlipMarker"] + 1:
            return None
    if row.get("FlipDivisor") is not None and prev.get("FlipDivisor") is not None:
        if row["FlipDivisor"] != prev["FlipDivisor"] or row["FlipDivisor"] == 0:
            return None
    hz = row["RefreshMilliHz"] / 1000.0
    blanks = row["FlipVblank"] - prev["FlipVblank"]
    delta_ms = _elapsed_ms(prev["FlipShownNs"], row["FlipShownNs"])
    if hz <= 0.0 or blanks <= 0 or delta_ms is None or delta_ms <= 0.0:
        return None
    if abs(delta_ms * hz / 1000.0 - blanks) > 0.5:
        return None
    exp_vb = _expected_vblanks(prev, row)
    return delta_ms, blanks, exp_vb, hz


def compute_timeline_metrics(rows: list, start_seq=None, end_seq=None) -> dict:
    """Compute flip-observer and render-pipeline metrics for rows within [start_seq, end_seq]."""
    if start_seq is not None:
        lo = start_seq - 1
        hi = end_seq if end_seq is not None else (1 << 62)
        window = [r for r in rows if lo <= r["Seq"] <= hi]
    elif end_seq is not None:
        window = [r for r in rows if r["Seq"] <= end_seq]
    else:
        window = list(rows)

    pairs = []
    for prev, cur in zip(window, window[1:]):
        if cur["Seq"] != prev["Seq"] + 1:
            continue
        if start_seq is not None and cur["Seq"] < start_seq:
            continue
        if end_seq is not None and cur["Seq"] > end_seq:
            continue
        pairs.append((prev, cur))

    selected_rows = [cur for _, cur in pairs]
    total_frames = len(selected_rows)
    displayed_frames = sum(1 for r in selected_rows if _is_presented(r))

    flip_ms = []
    missed_deadlines = 0
    cur_miss_streak = 0
    max_consecutive_misses = 0

    prod_ms = []
    req_minus_prev_fence_ms = []
    gpu_busy_vals = []
    render_cpu_vals = []
    worker_counts = []
    prefix_draws_vals = []
    draws_vals = []
    passes_vals = []
    dm_free_mibs = []

    tex_uploads_total = 0
    tex_reuploads_total = 0
    tex_evictions_total = 0
    cold_pso_frames = 0
    refresh_hz = 0.0

    for prev, row in pairs:
        if row.get("RefreshMilliHz"):
            refresh_hz = row["RefreshMilliHz"] / 1000.0

        obs = _observed_flip_interval(prev, row)
        if obs is not None:
            delta_ms, blanks, exp_vb, hz = obs
            flip_ms.append(delta_ms)
            target_ms = 1000.0 * exp_vb / hz
            miss_thresh = 16.85 if target_ms <= 16.75 else (target_ms + 0.20)
            is_miss = (blanks > exp_vb) or (delta_ms > miss_thresh)
            if is_miss:
                missed_deadlines += 1
                cur_miss_streak += 1
                if cur_miss_streak > max_consecutive_misses:
                    max_consecutive_misses = cur_miss_streak
            else:
                cur_miss_streak = 0
        else:
            cur_miss_streak = 0

        pm = _elapsed_ms(row.get("Request"), row.get("CpuDone"))
        if pm is not None:
            prod_ms.append(pm)

        if row.get("Request") is not None and prev.get("FenceNs") is not None:
            req_minus_prev_fence_ms.append((row["Request"] - prev["FenceNs"]) / 1e6)

        if row.get("GpuBusyNs") is not None:
            gpu_busy_vals.append(row["GpuBusyNs"] / 1e6)

        parse_ms = (row["ParseNs"] / 1e6) if row.get("ParseNs") is not None else None
        resolve_ms = _elapsed_ms(row.get("ResolveBegin"), row.get("ResolveEnd"))
        record_ms = _elapsed_ms(row.get("RecordBegin"), row.get("RecordEnd"))
        parts = [v for v in (parse_ms, resolve_ms, record_ms) if v is not None]
        if parts:
            render_cpu_vals.append(sum(parts))

        w_active = 0
        w_seen = False
        for wi in range(4):
            wb = row.get(f"Worker{wi}Begin")
            we = row.get(f"Worker{wi}End")
            if wi == 0 and wb is None and we is None:
                wb, we = row.get("PrimaryBegin"), row.get("PrimaryEnd")
            if wb is not None and we is not None:
                w_seen = True
                if we > wb:
                    w_active += 1
        if w_seen:
            worker_counts.append(w_active)

        if row.get("Uploads") is not None:
            tex_uploads_total += int(row["Uploads"])
        if row.get("Reuploads") is not None:
            tex_reuploads_total += int(row["Reuploads"])
        if row.get("Evictions") is not None:
            tex_evictions_total += int(row["Evictions"])
        if row.get("PrefixDraws") is not None:
            prefix_draws_vals.append(int(row["PrefixDraws"]))
        if row.get("Draws") is not None:
            draws_vals.append(int(row["Draws"]))
        if row.get("Passes") is not None:
            passes_vals.append(int(row["Passes"]))
        if row.get("DmFreeBytes") is not None:
            dm_free_mibs.append(row["DmFreeBytes"] / float(1 << 20))
        if ((row.get("ShaderCompileNs") or 0) > 0 or
                (row.get("MissingPipelineDraws") or 0) > 0):
            cold_pso_frames += 1

    flip_samples = len(flip_ms)
    flip_coverage_pct = (100.0 * flip_samples / total_frames) if total_frames > 0 else 0.0

    if flip_samples > 0:
        flip_asc = sorted(flip_ms)
        flip_desc = list(reversed(flip_asc))
        mean_flip = statistics.fmean(flip_asc)
        displayed_fps = 1000.0 / mean_flip if mean_flip > 0.0 else 0.0
        k1 = max(1, math.ceil(flip_samples * 0.01))
        k01 = max(1, math.ceil(flip_samples * 0.001))
        low_1pct_fps = 1000.0 / statistics.fmean(flip_desc[:k1])
        low_0_1pct_fps = 1000.0 / statistics.fmean(flip_desc[:k01])
        flip_p50_ms = float(statistics.median(flip_asc))
        flip_p95_ms = _nearest_rank_percentile(flip_asc, 950)
        flip_p99_ms = _nearest_rank_percentile(flip_asc, 990)
        flip_p999_ms = _nearest_rank_percentile(flip_asc, 999)
        flip_max_ms = float(flip_asc[-1])
    else:
        displayed_fps = low_1pct_fps = low_0_1pct_fps = 0.0
        flip_p50_ms = flip_p95_ms = flip_p99_ms = flip_p999_ms = flip_max_ms = 0.0

    prod_asc = sorted(prod_ms)
    prod_p50_ms = float(statistics.median(prod_asc)) if prod_asc else 0.0
    prod_p95_ms = _nearest_rank_percentile(prod_asc, 950) if prod_asc else 0.0
    prod_p99_ms = _nearest_rank_percentile(prod_asc, 990) if prod_asc else 0.0

    req_minus_prev_fence_p50_ms = (
        float(statistics.median(req_minus_prev_fence_ms)) if req_minus_prev_fence_ms else 0.0
    )
    gpu_busy_ms = float(statistics.fmean(gpu_busy_vals)) if gpu_busy_vals else 0.0
    gpu_util_pct = (gpu_busy_ms / 16.667) * 100.0
    render_cpu_ms_avg = float(statistics.fmean(render_cpu_vals)) if render_cpu_vals else 0.0
    render_cpu_util_pct = (render_cpu_ms_avg / 16.667) * 100.0
    worker_active_count_avg = float(statistics.fmean(worker_counts)) if worker_counts else 0.0

    return {
        "total_frames": total_frames,
        "first_seq": selected_rows[0]["Seq"] if selected_rows else 0,
        "last_seq": selected_rows[-1]["Seq"] if selected_rows else 0,
        "refresh_hz": round(refresh_hz, 3),
        "displayed_frames": displayed_frames,
        "flip_samples": flip_samples,
        "flip_coverage_pct": round(flip_coverage_pct, 2),
        "displayed_fps": round(displayed_fps, 3),
        "low_1pct_fps": round(low_1pct_fps, 3),
        "low_0_1pct_fps": round(low_0_1pct_fps, 3),
        "flip_p50_ms": round(flip_p50_ms, 3),
        "flip_p95_ms": round(flip_p95_ms, 3),
        "flip_p99_ms": round(flip_p99_ms, 3),
        "flip_p999_ms": round(flip_p999_ms, 3),
        "flip_max_ms": round(flip_max_ms, 3),
        "missed_deadlines": missed_deadlines,
        "max_consecutive_misses": max_consecutive_misses,
        "prod_p50_ms": round(prod_p50_ms, 3),
        "prod_p95_ms": round(prod_p95_ms, 3),
        "prod_p99_ms": round(prod_p99_ms, 3),
        "req_minus_prev_fence_p50_ms": round(req_minus_prev_fence_p50_ms, 3),
        "gpu_busy_ms": round(gpu_busy_ms, 3),
        "gpu_util_pct": round(gpu_util_pct, 2),
        "render_cpu_util_pct": round(render_cpu_util_pct, 2),
        "worker_active_count_avg": round(worker_active_count_avg, 3),
        "tex_uploads_total": tex_uploads_total,
        "tex_reuploads_total": tex_reuploads_total,
        "tex_evictions_total": tex_evictions_total,
        "prefix_draws_avg": round(float(statistics.fmean(prefix_draws_vals)), 2) if prefix_draws_vals else 0.0,
        "draws_avg": round(float(statistics.fmean(draws_vals)), 2) if draws_vals else 0.0,
        "passes_avg": round(float(statistics.fmean(passes_vals)), 2) if passes_vals else 0.0,
        "cold_pso_frames": cold_pso_frames,
        "dm_free_mib_min": round(min(dm_free_mibs), 2) if dm_free_mibs else 0.0,
    }


def fetch_timeline_metrics(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
                           start_seq=None, end_seq=None, timeout: float = 20.0,
                           save_path=None) -> dict:
    """Pull binary MRFRAME1 timeline over :6546 and compute metrics for [start_seq, end_seq]."""
    raw = debug_client.fetch_binary(host, port, "timeline", timeout=timeout)
    if save_path is not None:
        Path(save_path).write_bytes(raw)
    rows = parse_mrframe1_timeline(raw)
    return compute_timeline_metrics(rows, start_seq=start_seq, end_seq=end_seq)


# ---------------------------------------------------------------------------
# Input Scripts, Burst Capture, Phase Collection & Atomic Guard
# ---------------------------------------------------------------------------

def load_input_script(path: str) -> list:
    """Load deterministic input legs from JSON or line-based `BTN HOLD_MS [LX,LY] [RX,RY]`."""
    p = Path(path)
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"empty input script: {path}")
    legs = []
    if text[0] in "[{":
        obj = json.loads(text)
        entries = obj["legs"] if isinstance(obj, dict) else obj
        for item in entries:
            if isinstance(item, dict):
                btn = str(item.get("btn", "NONE"))
                hold_ms = int(item["hold_ms"])
                ls = str(item.get("ls", ""))
                rs = str(item.get("rs", ""))
            else:
                btn = str(item[0])
                hold_ms = int(item[1])
                ls = str(item[2]) if len(item) > 2 and item[2] is not None else ""
                rs = str(item[3]) if len(item) > 3 and item[3] is not None else ""
            if hold_ms < 0:
                raise ValueError(f"negative hold_ms in {path}: {hold_ms}")
            legs.append((btn, hold_ms, ls, rs))
    else:
        for lineno, raw_line in enumerate(text.splitlines(), 1):
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2 or len(parts) > 4:
                raise ValueError(f"{path}:{lineno}: expected `BTN HOLD_MS [LX,LY] [RX,RY]`, got {raw_line!r}")
            btn = parts[0]
            hold_ms = int(parts[1])
            if hold_ms < 0:
                raise ValueError(f"{path}:{lineno}: negative hold_ms {hold_ms}")
            ls = parts[2] if len(parts) >= 3 else ""
            rs = parts[3] if len(parts) >= 4 else ""
            legs.append((btn, hold_ms, ls, rs))
    if not legs:
        raise ValueError(f"no input legs found in {path}")
    return legs


def _capture_burst_frames(host: str, port: int, count: int, out_dir: Path, timeout: float = 30.0):
    """Capture `count` consecutive frames over :6546 and return list of float32 RGB arrays."""
    import numpy as np
    from PIL import Image

    kind, data = debug_client.send_cmd(host, port, f"burst {count}", timeout)
    stride, rem = divmod(len(data), count)
    if kind != "bin" or rem or stride <= 8:
        raise RuntimeError(f"incomplete burst ({len(data)} bytes for {count} frames)")
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for i in range(count):
        fid = struct.unpack_from("<Q", data, i * stride)[0]
        with Image.open(io.BytesIO(data[i * stride + 8:(i + 1) * stride])) as im:
            rgb = im.convert("RGB")
            rgb.save(out_dir / f"frame_{fid:08d}.png")
            frames.append(np.asarray(rgb, dtype=np.float32))
    return frames


def _drive_benchmark_loop(host: str, port: int, loops: int, legs=None, timeout: float = 15.0):
    """Replay deterministic input legs (default: symmetric movement+camera+X-jump, never A)."""
    seq = legs if legs is not None else DEFAULT_BENCHMARK_LEGS
    try:
        for _ in range(loops):
            for btn, hold_ms, ls, rs in seq:
                cmd = f"pad {btn} {hold_ms}"
                if ls:
                    cmd += f" {ls}"
                    if rs:
                        cmd += f" {rs}"
                elif rs:
                    cmd += f" 0,0 {rs}"
                debug_client.send_cmd(host, port, cmd, timeout)
                if hold_ms > 0:
                    time.sleep(hold_ms / 1000.0)
    finally:
        try:
            debug_client.send_cmd(host, port, "pad NONE 0", min(3.0, timeout))
        except Exception:
            pass


def _parse_pass_dump_anomalies(pass_dump_text: str) -> dict:
    nans = 0
    infs = 0
    for m in re.finditer(r"nan=(\d+)", pass_dump_text):
        nans += int(m.group(1))
    for m in re.finditer(r"inf=(\d+)", pass_dump_text):
        infs += int(m.group(1))
    m_sum = re.search(r"nan_producers=(\d+)", pass_dump_text)
    if m_sum:
        nans = max(nans, int(m_sum.group(1)))
    return {"nan_producers": nans, "inf_producers": infs}


def _collect_phase(host: str, port: int, loops: int, burst_dir: Path, legs=None,
                   timeline_path=None, timeout: float = 30.0) -> dict:
    """Measure one clean phase bounded by exact [start_present_seq, end_present_seq]."""
    import numpy as np

    _, st0_text = debug_client.send_cmd(host, port, "status", timeout)
    st0 = json.loads(st0_text)
    start_seq = int(st0.get("present", 0)) + 1
    shaders_start = int(st0.get("shaders", 0))

    debug_client.send_cmd(host, port, "frame_stats reset", timeout)
    _drive_benchmark_loop(host, port, loops, legs=legs, timeout=min(timeout, 15.0))

    _, st1_text = debug_client.send_cmd(host, port, "status", timeout)
    st1 = json.loads(st1_text)
    end_seq = int(st1.get("present", 0))
    shaders_end = int(st1.get("shaders", 0))

    # Brief settle (~50 ms) so asynchronous FlipShownNs/FenceNs land on the last frames of the window.
    time.sleep(0.06)

    tl = {}
    tl_error = ""
    try:
        tl = fetch_timeline_metrics(host, port, start_seq=start_seq, end_seq=end_seq,
                                    timeout=max(timeout, 20.0), save_path=timeline_path)
    except Exception as exc:
        tl_error = str(exc)

    _, fs_text = debug_client.send_cmd(host, port, "frame_stats dump", timeout)
    _, pd_text = debug_client.send_cmd(host, port, "pass_dump", max(timeout, 20.0))
    frames = _capture_burst_frames(host, port, 16, burst_dir, max(timeout, 30.0))

    means = [float(f.mean()) for f in frames]
    frame_diffs = [float(np.abs(frames[i + 1] - frames[i]).mean()) for i in range(len(frames) - 1)]
    fs_parsed = json.loads(fs_text)
    cold_pso_delta = max(
        max(0, shaders_end - shaders_start),
        int(fs_parsed.get("pso_compiles", 0)),
        int(tl.get("cold_pso_frames", 0)),
    )

    return {
        "start_seq": start_seq,
        "end_seq": end_seq,
        "timeline": tl,
        "timeline_error": tl_error,
        "frame_stats": fs_parsed,
        "status": st1,
        "status_start": st0,
        "cold_pso_delta": cold_pso_delta,
        "anomalies": _parse_pass_dump_anomalies(pd_text),
        "burst_mean_luma": sum(means) / max(len(means), 1),
        "burst_min_luma": min(means) if means else 0.0,
        "burst_max_luma": max(means) if means else 0.0,
        "burst_temporal_mae": sum(frame_diffs) / max(len(frame_diffs), 1),
        "frames": frames,
    }


class _AtomicExperimentGuard:
    """Records exact pre-experiment hot_status and guarantees verified rollback on failure/SIGINT/SIGTERM."""

    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self.pre_status = None
        self.pre_cfg_params = {}
        self.pre_slot_gens = {}
        self.touched_cfg = False
        self.touched_slots = []
        self.restored = False
        self._old_sigint = None
        self._old_sigterm = None

    def _on_signal(self, signum, _frame):
        raise _ExperimentInterrupted(f"interrupted by signal {signum}")

    def __enter__(self):
        self.pre_status = hot_status(self.host, self.port)
        self.pre_cfg_params = dict(self.pre_status.get("config", {}).get("params", {}))
        self.pre_slot_gens = {
            _canonical_slot_name(m["slot"]): int(m.get("gen", 0))
            for m in self.pre_status.get("modules", [])
        }
        self._old_sigint = signal.getsignal(signal.SIGINT)
        self._old_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, self._on_signal)
        signal.signal(signal.SIGTERM, self._on_signal)
        return self

    def mark_config_touched(self):
        self.touched_cfg = True

    def mark_slot_touched(self, slot: str):
        cs = _canonical_slot_name(slot)
        if cs not in self.touched_slots:
            self.touched_slots.append(cs)

    def restore(self, force_baseline: bool = False) -> dict:
        """Release pad, roll back all touched state, and verify clean restoration."""
        report = {"pad_released": False, "slots": {}, "config": None, "escalated_baseline": False}
        try:
            debug_client.send_cmd(self.host, self.port, "pad NONE 0", 3.0)
            report["pad_released"] = True
        except Exception:
            pass

        if force_baseline:
            res = hot_restore_baseline(self.host, self.port, verify=True)
            report["escalated_baseline"] = True
            report["baseline"] = res
            self.restored = True
            return report

        needs_baseline = False
        for slot in reversed(self.touched_slots):
            want_gen = self.pre_slot_gens.get(slot, 0)
            try:
                cur_st = hot_status(self.host, self.port, timeout=5.0)
                cur_mod = _find_slot_entry(cur_st, slot)
                cur_gen = int(cur_mod.get("gen", 0))
                if cur_gen == want_gen and not cur_mod.get("has_pending", False) and not cur_mod.get("faulted", False):
                    report["slots"][slot] = {"already_clean": True, "gen": want_gen}
                    continue
                if want_gen == 0:
                    try:
                        rb = hot_rollback(slot, self.host, self.port, verify=True)
                        cur_after = int(rb.get("verified_module", {}).get("gen", -1))
                        if cur_after != 0:
                            rb = hot_unload(slot, self.host, self.port, verify=True)
                    except Exception:
                        rb = hot_unload(slot, self.host, self.port, verify=True)
                    verify_rollback(slot, 0, self.host, self.port, timeout=3.0)
                    report["slots"][slot] = rb
                else:
                    rb = hot_rollback(slot, self.host, self.port, verify=True)
                    verify_rollback(slot, want_gen, self.host, self.port, timeout=3.0)
                    report["slots"][slot] = rb
            except Exception as exc:
                report["slots"][slot] = {"error": str(exc)}
                needs_baseline = True

        if self.touched_cfg:
            try:
                # Re-apply exact pre-experiment values for any keys that differ from active config.
                cur_st = hot_status(self.host, self.port, timeout=5.0)
                cur_params = cur_st.get("config", {}).get("params", {})
                restore_pairs = [
                    f"{k}={v}" for k, v in self.pre_cfg_params.items()
                    if str(cur_params.get(k)) != str(v)
                ]
                if restore_pairs:
                    report["config"] = hot_set(restore_pairs, self.host, self.port, verify=True)
                else:
                    report["config"] = {"already_clean": True}
            except Exception as exc:
                report["config"] = {"error": str(exc)}
                needs_baseline = True

        if needs_baseline:
            report["escalated_baseline"] = True
            report["baseline"] = hot_restore_baseline(self.host, self.port, verify=True)

        self.restored = True
        return report

    def __exit__(self, exc_type, _exc_val, _exc_tb):
        try:
            if exc_type is not None and not self.restored:
                sys.stderr.write(f"[hot_lab] Restoring state after {exc_type.__name__}...\n")
                try:
                    self.restore()
                except Exception as r_exc:
                    sys.stderr.write(f"[hot_lab] Partial restore failed ({r_exc}), escalating to hot_restore_baseline\n")
                    self.restore(force_baseline=True)
        finally:
            if self._old_sigint is not None:
                signal.signal(signal.SIGINT, self._old_sigint)
            if self._old_sigterm is not None:
                signal.signal(signal.SIGTERM, self._old_sigterm)
        return False


# ---------------------------------------------------------------------------
# Scientific Validity Gate & Verdict Evaluator (Pure & Unit-Testable)
# ---------------------------------------------------------------------------

def _phase_summary_block(phase: dict) -> dict:
    tl = phase.get("timeline") or {}
    fs = phase.get("frame_stats") or {}
    st = phase.get("status") or {}
    an = phase.get("anomalies") or {}
    return {
        "frames": int(tl.get("total_frames", fs.get("frames", 0))),
        "displayed_frames": int(tl.get("displayed_frames", 0)),
        "flip_samples": int(tl.get("flip_samples", 0)),
        "flip_coverage_pct": float(tl.get("flip_coverage_pct", 0.0)),
        "displayed_fps": float(tl.get("displayed_fps", 0.0)),
        "low_1pct_fps": float(tl.get("low_1pct_fps", 0.0)),
        "low_0_1pct_fps": float(tl.get("low_0_1pct_fps", 0.0)),
        "flip_p50_ms": float(tl.get("flip_p50_ms", 0.0)),
        "flip_p95_ms": float(tl.get("flip_p95_ms", 0.0)),
        "flip_p99_ms": float(tl.get("flip_p99_ms", 0.0)),
        "flip_p999_ms": float(tl.get("flip_p999_ms", 0.0)),
        "flip_max_ms": float(tl.get("flip_max_ms", 0.0)),
        "missed_deadlines": int(tl.get("missed_deadlines", 0)),
        "max_consecutive_misses": int(tl.get("max_consecutive_misses", 0)),
        "prod_p50_ms": float(tl.get("prod_p50_ms", 0.0)),
        "prod_p95_ms": float(tl.get("prod_p95_ms", 0.0)),
        "prod_p99_ms": float(tl.get("prod_p99_ms", 0.0)),
        "req_minus_prev_fence_p50_ms": float(tl.get("req_minus_prev_fence_p50_ms", 0.0)),
        "gpu_busy_ms": float(tl.get("gpu_busy_ms", fs.get("gpu_ms", 0.0))),
        "fat_est_gpu_ms": round(float(tl.get("gpu_busy_ms", fs.get("gpu_ms", 0.0))) * 1.45, 3),
        "gpu_util_pct": float(tl.get("gpu_util_pct", 0.0)),
        "render_cpu_util_pct": float(tl.get("render_cpu_util_pct", 0.0)),
        "worker_active_count_avg": float(tl.get("worker_active_count_avg", 0.0)),
        "tex_uploads_total": int(tl.get("tex_uploads_total", 0)),
        "tex_reuploads_total": int(tl.get("tex_reuploads_total", 0)),
        "tex_evictions_total": int(tl.get("tex_evictions_total", 0)),
        "prefix_draws_avg": float(tl.get("prefix_draws_avg", 0.0)),
        "draws_avg": float(tl.get("draws_avg", st.get("draws", 0))),
        "passes_avg": float(tl.get("passes_avg", st.get("passes", 0))),
        "cold_pso_delta": int(phase.get("cold_pso_delta", 0)),
        "avg_fps": float(fs.get("avg_fps", 0.0)),
        "p99_fps": float(fs.get("p99_fps", 0.0)),
        "p99_ms": float(fs.get("p99_ms", 0.0)),
        "gpu_ms": float(fs.get("gpu_ms", 0.0)),
        "parse_ms": float(fs.get("parse_ms", 0.0)),
        "tex_ms": float(fs.get("tex_ms", 0.0)),
        "rec_ms": float(fs.get("rec_ms", 0.0)),
        "dm_free_mib": int(st.get("dm_free_mib", 0)),
        "present": int(st.get("present", 0)),
        "nan_producers": int(an.get("nan_producers", 0)),
        "burst_mean_luma": round(float(phase.get("burst_mean_luma", 0.0)), 2),
        "burst_min_luma": round(float(phase.get("burst_min_luma", 0.0)), 2),
        "burst_max_luma": round(float(phase.get("burst_max_luma", 0.0)), 2),
        "burst_temporal_mae": round(float(phase.get("burst_temporal_mae", 0.0)), 3),
    }


def evaluate_ab_verdict(
    block_a: dict,
    block_b: dict,
    block_a2=None,
    mod_checks=None,
    *,
    min_frames: int = 180,
    max_scene_drift_pct: float = 20.0,
    max_cold_pso: int = 20,
    max_missed_delta: int = 2,
    max_consec_misses: int = 2,
    min_dm_mib: int = 1200,
    max_mae: float = 2.0,
    max_p99_regress_ms: float = 1.5,
    max_aba_drift_ms: float = 1.0,
    max_aba_fps_drift: float = 1.0,
    allow_no_flip: bool = False,
) -> dict:
    """Evaluate scientific validity (INVALID) and safety/perf gates (ROLLBACK vs PASS)."""
    invalid_reasons = []
    gate_failures = []

    phases = [("A", block_a), ("B", block_b)]
    if block_a2 is not None:
        phases.append(("A2", block_a2))

    for label, blk in phases:
        if blk["frames"] < min_frames:
            invalid_reasons.append(f"{label}: frames={blk['frames']} < min_frames={min_frames}")
        if blk["present"] <= 0 or (blk["draws_avg"] <= 0 and blk["passes_avg"] <= 0):
            invalid_reasons.append(f"{label}: missing/zeroed status (present={blk['present']}, draws_avg={blk['draws_avg']})")
        if blk["dm_free_mib"] <= 0:
            invalid_reasons.append(f"{label}: zeroed dm_free_mib={blk['dm_free_mib']}")
        if not allow_no_flip and blk["flip_coverage_pct"] < 80.0:
            invalid_reasons.append(f"{label}: flip_coverage_pct={blk['flip_coverage_pct']:.1f}% < 80.0%")
        if blk["cold_pso_delta"] > max_cold_pso:
            invalid_reasons.append(f"{label}: cold_pso_delta={blk['cold_pso_delta']} > {max_cold_pso}")

    def _check_scene_drift(ref_label, ref_blk, cmp_label, cmp_blk):
        for field in ("draws_avg", "passes_avg"):
            va, vb = ref_blk[field], cmp_blk[field]
            if va > 0:
                drift = abs(vb - va) / va * 100.0
                if drift > max_scene_drift_pct:
                    invalid_reasons.append(
                        f"scene drift {cmp_label} vs {ref_label} on {field}: {drift:.1f}% > {max_scene_drift_pct:.1f}%"
                    )

    _check_scene_drift("A", block_a, "B", block_b)
    if block_a2 is not None:
        _check_scene_drift("A", block_a, "A2", block_a2)

    for mc in (mod_checks or []):
        slot = mc.get("slot", "?")
        if mc.get("faulted", False):
            invalid_reasons.append(f"module '{slot}' faulted")
        if not mc.get("activated", False):
            invalid_reasons.append(f"module '{slot}' did not activate")
        if int(mc.get("invocations", 0)) <= 0:
            invalid_reasons.append(f"module '{slot}' recorded 0 live invocations")

    use_flip = (block_a["flip_samples"] > 0 and block_b["flip_samples"] > 0)
    p99_a = block_a["flip_p99_ms"] if use_flip else block_a["p99_ms"]
    p99_b = block_b["flip_p99_ms"] if use_flip else block_b["p99_ms"]
    fps_a = block_a["displayed_fps"] if use_flip else block_a["avg_fps"]
    fps_b = block_b["displayed_fps"] if use_flip else block_b["avg_fps"]

    aba_drift = None
    if block_a2 is not None:
        use_flip_a2 = use_flip and block_a2["flip_samples"] > 0
        p99_a2 = block_a2["flip_p99_ms"] if use_flip_a2 else block_a2["p99_ms"]
        fps_a2 = block_a2["displayed_fps"] if use_flip_a2 else block_a2["avg_fps"]
        p99_drift = abs(p99_a2 - p99_a)
        fps_drift = abs(fps_a2 - fps_a)
        aba_drift = {
            "p99_a1_ms": round(p99_a, 3),
            "p99_a2_ms": round(p99_a2, 3),
            "abs_p99_drift_ms": round(p99_drift, 3),
            "fps_a1": round(fps_a, 3),
            "fps_a2": round(fps_a2, 3),
            "abs_fps_drift": round(fps_drift, 3),
        }
        if p99_drift > max_aba_drift_ms:
            invalid_reasons.append(f"A/B/A p99 drift {p99_drift:.3f} ms > {max_aba_drift_ms:.3f} ms")
        if fps_drift > max_aba_fps_drift:
            invalid_reasons.append(f"A/B/A fps drift {fps_drift:.3f} > {max_aba_fps_drift:.3f}")

    # Safety & performance gates
    if block_b["nan_producers"] > 0:
        gate_failures.append(f"nan_producers={block_b['nan_producers']} > 0")
    if block_b["dm_free_mib"] < min_dm_mib:
        gate_failures.append(f"dm_free_mib={block_b['dm_free_mib']} < {min_dm_mib}")
    if block_b["burst_min_luma"] < 2.0 or block_b["burst_max_luma"] > 252.0:
        gate_failures.append(
            f"visual blowout/black frame (min={block_b['burst_min_luma']:.1f}, max={block_b['burst_max_luma']:.1f})"
        )
    temporal_diff = abs(block_b["burst_temporal_mae"] - block_a["burst_temporal_mae"])
    if temporal_diff > max_mae:
        gate_failures.append(f"burst temporal flicker delta={temporal_diff:.2f} > {max_mae}")
    p99_delta = p99_b - p99_a
    if p99_delta > max_p99_regress_ms:
        gate_failures.append(f"p99 regressed +{p99_delta:.3f} ms > {max_p99_regress_ms:.3f} ms")
    if use_flip:
        missed_delta = block_b["missed_deadlines"] - block_a["missed_deadlines"]
        if missed_delta > max_missed_delta:
            gate_failures.append(f"missed_deadlines delta=+{missed_delta} > {max_missed_delta}")
        if block_b["max_consecutive_misses"] > max_consec_misses:
            gate_failures.append(
                f"max_consecutive_misses={block_b['max_consecutive_misses']} > {max_consec_misses}"
            )

    if invalid_reasons:
        verdict = "INVALID"
    elif gate_failures:
        verdict = "ROLLBACK"
    else:
        verdict = "PASS"

    return {
        "verdict": verdict,
        "invalid_reasons": invalid_reasons,
        "gate_failures": gate_failures,
        "use_flip_observer": use_flip,
        "primary_fps_delta": round(fps_b - fps_a, 3),
        "primary_p99_delta_ms": round(p99_delta, 3),
        "temporal_mae_diff": round(temporal_diff, 3),
        "aba_drift": aba_drift,
    }


def _run_preflight(replay_mframe: str = ""):
    print("[preflight] Running host CTest suite...", flush=True)
    res = subprocess.run(
        ["ctest", "--test-dir", str(REPO_ROOT / "build-host"), "-j3", "--output-on-failure"],
        cwd=str(REPO_ROOT),
    )
    if res.returncode != 0:
        raise RuntimeError(f"host CTest preflight failed with exit code {res.returncode}")
    if replay_mframe:
        print(f"[preflight] Running host Vulkan replay on {replay_mframe}...", flush=True)
        env = dict(os.environ)
        env["MARIACHII_SSBO_POOL_MIB"] = "768"
        out_png = Path(os.environ.get("TMPDIR", "/tmp")) / f"hot_lab_preflight_{int(time.time())}.png"
        res2 = subprocess.run(
            [str(REPO_ROOT / "build-host" / "mariachii-replay"), replay_mframe,
             "--repeat", "2", "--expect-nonblack", "--out", str(out_png)],
            cwd=str(REPO_ROOT), env=env,
        )
        if res2.returncode != 0:
            raise RuntimeError(f"host replay preflight failed with exit code {res2.returncode}")


# ---------------------------------------------------------------------------
# A/B and A/B/A Runner
# ---------------------------------------------------------------------------

def _checkpoint_settle(host: str, port: int):
    info = wait_for_soft_restart(host, port)
    print(f"  checkpoint soft-restart recovered in {info['soft_restart_ms']:.1f} ms (present={info['present']})", flush=True)
    time.sleep(2.0)


def _parse_ftp_list_line(line: str):
    """Parse Unix-style `LIST` output into (is_dir, size_bytes, name)."""
    parts = line.split(None, 8)
    if len(parts) < 9:
        return None
    perms, _, _, _, sz_str, _, _, _, name = parts
    if name in (".", ".."):
        return None
    try:
        size = int(sz_str)
    except ValueError:
        size = 0
    return (perms.startswith("d"), size, name)


def hot_clear_caches(host: str = DEFAULT_HOST, ftp_port: int = 2121,
                     dry_run: bool = False, timeout: float = 15.0) -> dict:
    """Wipe persistent Mariachii shader/PSO/JIT/RomFS caches via FTP (LIST, never NLST).

    Strictly preserves /data/mariachii/save and /data/mariachii/config.ini.
    """
    rules = [
        ("/data/mariachii/spirv_cache", [
            "sw2_spirv_v6.bin",
            "sw2_spirv_v6.idx",
            "reads_*_v6.idx",
            "radv_pso*_v4.bin",
            "radv_pso*_v4.tmp",
        ]),
        ("/data/mariachii", [
            "jit_plan_*.idx",
            "romfs_cache_*.idx",
        ]),
    ]
    deleted = []
    deleted_bytes = 0
    preserved = {"config.ini": False, "save": False}
    errors = []
    with ftplib.FTP() as ftp:
        ftp.connect(host, ftp_port, timeout=timeout)
        ftp.login()
        for directory, patterns in rules:
            lines = []
            try:
                ftp.retrlines(f"LIST {directory}", lines.append)
            except ftplib.all_errors as exc:
                errors.append(f"LIST {directory}: {exc}")
                continue
            for line in lines:
                parsed = _parse_ftp_list_line(line)
                if parsed is None:
                    continue
                is_dir, size, name = parsed
                if directory == "/data/mariachii":
                    if name == "config.ini" and not is_dir:
                        preserved["config.ini"] = True
                    elif name == "save" and is_dir:
                        preserved["save"] = True
                if is_dir:
                    continue
                if name in ("config.ini", "save"):
                    continue
                if any(fnmatch.fnmatch(name, pat) for pat in patterns):
                    full_path = f"{directory}/{name}"
                    if not dry_run:
                        try:
                            resp = ftp.sendcmd(f"DELE {full_path}")
                            if not (resp.startswith("250") or resp.startswith("226")):
                                errors.append(f"DELE {full_path}: {resp}")
                                continue
                        except ftplib.all_errors as exc:
                            # PS5 FTP server replies '226 File deleted' on DELE (standard is 250).
                            if not str(exc).startswith("226"):
                                errors.append(f"DELE {full_path}: {exc}")
                                continue
                    deleted.append({"path": full_path, "bytes": size})
                    deleted_bytes += size
    return {
        "ok": len(errors) == 0,
        "dry_run": dry_run,
        "deleted_count": len(deleted),
        "deleted_mib": round(deleted_bytes / (1024.0 * 1024.0), 2),
        "deleted": deleted,
        "preserved": preserved,
        "errors": errors,
    }


def hot_cold_report(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, timeout: float = 10.0) -> dict:
    """Fetch standardized Cold-Cache Fat/Slim Acceptance Gate compile + pacing telemetry."""
    _, fs_raw = debug_client.send_cmd(host, port, "frame_stats", timeout=timeout)
    fs = _parse_json_or_wrap(fs_raw.decode("utf-8", "replace") if isinstance(fs_raw, (bytes, bytearray)) else str(fs_raw))
    _, st_raw = debug_client.send_cmd(host, port, "status", timeout=timeout)
    st = _parse_json_or_wrap(st_raw.decode("utf-8", "replace") if isinstance(st_raw, (bytes, bytearray)) else str(st_raw))
    fat = hot_ps5_fat("status", host, port, timeout=timeout)
    return {
        "sim_fat_active": bool(fat.get("active")),
        "sim_dm_ballast_actual_mib": int(fat.get("sim_dm_ballast_actual_mib", 0)),
        "sim_gpu_scale_pct": int(fat.get("sim_gpu_scale_pct", 100)),
        "frames": int(fs.get("frames", 0)),
        "avg_fps": float(fs.get("avg_fps", 0.0)),
        "avg_dt_ms": float(fs.get("avg_dt_ms", 0.0)),
        "p95_ms": float(fs.get("p95_ms", 0.0)),
        "p99_ms": float(fs.get("p99_ms", 0.0)),
        "drops": int(fs.get("drops", 0)),
        "hitch_gt33": int(fs.get("hitch_gt33", 0)),
        "hitch_gt50": int(fs.get("hitch_gt50", 0)),
        "dm_free_mib": int(st.get("dm_free_mib", 0)),
        "vram_mib": int(st.get("vram_mib", 0)),
        "compile_stall_ms": float(fs.get("compile_stall_ms", 0.0)),
        "sass_gfx_n": int(fs.get("sass_gfx_n", 0)),
        "sass_gfx_ms": float(fs.get("sass_gfx_ms", 0.0)),
        "sass_cs_n": int(fs.get("sass_cs_n", 0)),
        "sass_cs_ms": float(fs.get("sass_cs_ms", 0.0)),
        "gpl_vs_n": int(fs.get("gpl_vs_n", 0)),
        "gpl_vs_ms": float(fs.get("gpl_vs_ms", 0.0)),
        "gpl_fs_n": int(fs.get("gpl_fs_n", 0)),
        "gpl_fs_ms": float(fs.get("gpl_fs_ms", 0.0)),
        "gpl_link_n": int(fs.get("gpl_link_n", 0)),
        "gpl_link_ms": float(fs.get("gpl_link_ms", 0.0)),
        "aco_cs_n": int(fs.get("aco_cs_n", 0)),
        "aco_cs_ms": float(fs.get("aco_cs_ms", 0.0)),
        "aco_mesh_n": int(fs.get("aco_mesh_n", 0)),
        "aco_mesh_ms": float(fs.get("aco_mesh_ms", 0.0)),
        "async_deferred_draws": int(fs.get("async_deferred_draws", 0)),
        "pso_compiles": int(fs.get("pso_compiles", 0)),
        "jit_compiles": int(fs.get("jit_compiles", 0)),
        "gpu_ms": float(fs.get("gpu_ms", st.get("gpu_ms", 0.0))),
        "overlap_pct": float(fs.get("overlap_pct", 0.0)),
    }


def hot_ps5_fat(mode: str, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
                dm_mib: int = PS5_FAT_DM_BALLAST_MIB, gpu_scale_pct: int = PS5_FAT_GPU_SCALE_PCT,
                timeout: float = 10.0) -> dict:
    """Toggle or inspect the dev-only PS5 Fat/Slim hardware simulator live (real DM ballast + GDDR6 GPU ballast)."""
    if mode == "status":
        st = hot_status(host, port, timeout=timeout)
        cfg = st.get("config", {}).get("params", {})
        tel = st.get("config", {}).get("telemetry", {})
        _live_raw = debug_client.send_cmd(host, port, "status", timeout=timeout)[1]
        live = _parse_json_or_wrap(_live_raw.decode("utf-8", "replace") if isinstance(_live_raw, (bytes, bytearray)) else str(_live_raw))
        return {
            "active": int(cfg.get("sim_dm_ballast_mib", 0)) > 0 or int(cfg.get("sim_gpu_scale_pct", 100)) > 100,
            "sim_dm_ballast_mib": int(cfg.get("sim_dm_ballast_mib", 0)),
            "sim_dm_ballast_actual_mib": int(tel.get("sim_dm_ballast_actual_mib", 0)),
            "sim_gpu_scale_pct": int(cfg.get("sim_gpu_scale_pct", 100)),
            "sim_gpu_ballast_copies": int(tel.get("sim_gpu_ballast_copies", 0)),
            "sim_gpu_ballast_actual_us": int(tel.get("sim_gpu_ballast_actual_us", 0)),
            "sim_gpu_ballast_target_us": int(tel.get("sim_gpu_ballast_target_us", 0)),
            "dm_free_mib": int(live.get("dm_free_mib", 0)),
            "gpu_ms": float(live.get("gpu_ms", 0.0)),
        }
    target_dm = int(dm_mib) if mode == "on" else 0
    target_gpu = int(gpu_scale_pct) if mode == "on" else 100
    res = hot_set(
        [f"sim_dm_ballast_mib={target_dm}", f"sim_gpu_scale_pct={target_gpu}"],
        host, port, verify=True,
    )
    deadline = time.monotonic() + timeout
    actual_dm = -1
    tel = {}
    while time.monotonic() < deadline:
        st = hot_status(host, port, timeout=timeout)
        tel = st.get("config", {}).get("telemetry", {})
        actual_dm = int(tel.get("sim_dm_ballast_actual_mib", 0))
        if target_dm == 0 and actual_dm == 0:
            break
        if target_dm > 0 and actual_dm >= max(0, target_dm - 64):
            break
        time.sleep(0.05)
    _live_raw = debug_client.send_cmd(host, port, "status", timeout=timeout)[1]
    live = _parse_json_or_wrap(_live_raw.decode("utf-8", "replace") if isinstance(_live_raw, (bytes, bytearray)) else str(_live_raw))
    return {
        "ok": bool(res.get("ok")),
        "mode": mode,
        "sim_dm_ballast_mib": target_dm,
        "sim_dm_ballast_actual_mib": actual_dm,
        "sim_gpu_scale_pct": target_gpu,
        "sim_gpu_ballast_copies": int(tel.get("sim_gpu_ballast_copies", 0)),
        "sim_gpu_ballast_actual_us": int(tel.get("sim_gpu_ballast_actual_us", 0)),
        "sim_gpu_ballast_target_us": int(tel.get("sim_gpu_ballast_target_us", 0)),
        "dm_free_mib": int(live.get("dm_free_mib", 0)),
        "gpu_ms": float(live.get("gpu_ms", 0.0)),
        "set_result": res,
    }


def _apply_fat_sim_if_requested(args, guard) -> dict:
    want_fat = bool(getattr(args, "ps5_fat", False))
    dm_mib = getattr(args, "sim_dm_mib", None)
    gpu_scale = getattr(args, "sim_gpu_scale", None)
    if not want_fat and dm_mib is None and gpu_scale is None:
        return {"enabled": False}
    eff_dm = PS5_FAT_DM_BALLAST_MIB if dm_mib is None else int(dm_mib)
    eff_gpu = PS5_FAT_GPU_SCALE_PCT if gpu_scale is None else int(gpu_scale)
    guard.mark_config_touched()
    sim = hot_ps5_fat("on", args.host, args.port, dm_mib=eff_dm, gpu_scale_pct=eff_gpu)
    print(f"[ps5-fat-sim] Active: DM ballast={sim['sim_dm_ballast_actual_mib']}/{eff_dm} MiB, "
          f"GPU scale={eff_gpu}%, dm_free={sim['dm_free_mib']} MiB, gpu_ms={sim['gpu_ms']:.2f}",
          flush=True)
    # Keep Fat/Slim simulation parameters preserved in guard's restore target for A2,
    # while guard.__exit__ restores the original pre-experiment baseline cleanly.
    return {"enabled": True, "dm_mib": eff_dm, "gpu_scale_pct": eff_gpu, "initial": sim}


def run_ab(args) -> int:
    import numpy as np

    if not args.set_pairs and not args.mods:
        raise ValueError("ab requires at least one --set k=v or --mod slot:file")

    if args.preflight_replay or args.preflight:
        _run_preflight(args.replay_mframe if args.preflight_replay else "")

    legs = load_input_script(args.input_script) if args.input_script else DEFAULT_BENCHMARK_LEGS
    run_dir = Path(args.out_dir) / f"{args.name}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    with _AtomicExperimentGuard(args.host, args.port) as guard:
        fat_sim = _apply_fat_sim_if_requested(args, guard)
        if args.warmup_loops > 0:
            print(f"[A/B {args.name}] Warmup ({args.warmup_loops} loop(s))...", flush=True)
            _drive_benchmark_loop(args.host, args.port, args.warmup_loops, legs=legs)

        if args.checkpoint_restart:
            _checkpoint_settle(args.host, args.port)

        print(f"[A/B {args.name}] Collecting Baseline A ({args.loops} loops)...", flush=True)
        phase_a = _collect_phase(args.host, args.port, args.loops, run_dir / "burst_A",
                                 legs=legs, timeline_path=run_dir / "timeline_A.bin")

        mod_checks = []
        print(f"[A/B {args.name}] Applying B live (no restart)...", flush=True)
        if args.set_pairs:
            guard.mark_config_touched()
            resp = hot_set(args.set_pairs, args.host, args.port, verify=True)
            print(f"  hot_set -> {json.dumps(resp)}", flush=True)
        for spec in (args.mods or []):
            if ":" not in spec:
                raise ValueError(f"--mod expects slot:file, got {spec!r}")
            slot, fpath = spec.split(":", 1)
            guard.mark_slot_touched(slot)
            try:
                resp = hot_load(slot, fpath, args.host, args.port, target=args.target,
                                verify=True, verify_exec=True, min_calls=1)
                print(f"  hot_load {slot} -> {json.dumps(resp)}", flush=True)
                mod_checks.append({
                    "slot": slot,
                    "gen": resp.get("gen", 0),
                    "activated": bool(resp.get("verified_activation")),
                    "invocations": int(resp.get("invocations", 0)),
                    "first_exec_frame": int(resp.get("first_exec_frame", 0)),
                    "applied_frame": int(resp.get("applied_frame", 0)),
                    "faulted": False,
                })
            except Exception as exc:
                print(f"  hot_load {slot} verification failed: {exc}", flush=True)
                mod_checks.append({
                    "slot": slot,
                    "activated": False,
                    "invocations": 0,
                    "faulted": "faulted" in str(exc).lower(),
                    "error": str(exc),
                })

        if args.checkpoint_restart:
            _checkpoint_settle(args.host, args.port)
        else:
            time.sleep(1.2)

        print(f"[A/B {args.name}] Collecting Candidate B ({args.loops} loops)...", flush=True)
        phase_b = _collect_phase(args.host, args.port, args.loops, run_dir / "burst_B",
                                 legs=legs, timeline_path=run_dir / "timeline_B.bin")

        # Refresh post-phase module execution/fault status.
        if mod_checks:
            st_post_b = hot_status(args.host, args.port)
            for mc in mod_checks:
                try:
                    m = _find_slot_entry(st_post_b, mc["slot"])
                    mc["invocations"] = max(mc.get("invocations", 0), int(m.get("invocations", 0)))
                    mc["faulted"] = mc.get("faulted", False) or bool(m.get("faulted", False))
                except KeyError:
                    pass

        phase_a2 = None
        if args.aba:
            print(f"[A/B/A {args.name}] Rolling back B to collect return Baseline A2...", flush=True)
            guard.restore()
            if fat_sim.get("enabled"):
                # Re-engage Fat/Slim simulator for return Baseline A2 so A1/B/A2 share identical hardware constraints.
                hot_ps5_fat("on", args.host, args.port,
                            dm_mib=fat_sim["dm_mib"], gpu_scale_pct=fat_sim["gpu_scale_pct"])
                guard.restored = False
            if args.checkpoint_restart:
                _checkpoint_settle(args.host, args.port)
            else:
                time.sleep(1.2)
            phase_a2 = _collect_phase(args.host, args.port, args.loops, run_dir / "burst_A2",
                                      legs=legs, timeline_path=run_dir / "timeline_A2.bin")
            if fat_sim.get("enabled"):
                guard.restore()

        block_a = _phase_summary_block(phase_a)
        block_b = _phase_summary_block(phase_b)
        block_a2 = _phase_summary_block(phase_a2) if phase_a2 is not None else None

        ev = evaluate_ab_verdict(
            block_a, block_b, block_a2, mod_checks=mod_checks,
            min_frames=args.min_frames,
            max_scene_drift_pct=args.max_scene_drift_pct,
            max_cold_pso=args.max_cold_pso,
            max_missed_delta=args.max_missed_delta,
            max_consec_misses=args.max_consec_misses,
            min_dm_mib=args.min_dm_mib,
            max_mae=args.max_mae,
            max_p99_regress_ms=args.max_p99_regress_ms,
            max_aba_drift_ms=args.max_aba_drift_ms,
            allow_no_flip=args.allow_no_flip,
        )

        rolled_back = guard.restored
        rollback_report = None
        if ev["verdict"] in ("INVALID", "ROLLBACK") and not guard.restored:
            reasons = ev["invalid_reasons"] + ev["gate_failures"]
            print(f"[A/B {args.name}] {ev['verdict']} ({'; '.join(reasons)}) -> GUARANTEED ROLLBACK!", flush=True)
            rollback_report = guard.restore()
            rolled_back = True
        elif ev["verdict"] == "PASS" and args.aba and args.keep_on_pass:
            # Re-apply winning B after clean A/B/A verification if requested.
            if args.set_pairs:
                hot_set(args.set_pairs, args.host, args.port, verify=True)
            for spec in (args.mods or []):
                slot, fpath = spec.split(":", 1)
                hot_load(slot, fpath, args.host, args.port, target=args.target, verify=True, verify_exec=True)
        elif fat_sim.get("enabled") and not guard.restored:
            # Always release Fat/Slim hardware ballast after a non-ABA passing A/B run.
            hot_ps5_fat("off", args.host, args.port)
            rolled_back = False

        luma_diff = abs(block_b["burst_mean_luma"] - block_a["burst_mean_luma"])
        cross_mae = (
            float(np.abs(phase_b["frames"][0] - phase_a["frames"][0]).mean())
            if phase_a["frames"] and phase_b["frames"] else 0.0
        )

        summary = {
            "name": args.name,
            "mode": "ABA" if args.aba else "AB",
            "verdict": ev["verdict"],
            "invalid_reasons": ev["invalid_reasons"],
            "gate_failures": ev["gate_failures"],
            "rolled_back": rolled_back,
            "rollback_report": rollback_report,
            "module_checks": mod_checks,
            "aba_drift": ev["aba_drift"],
            "burst_dir": str(run_dir),
            "A": block_a,
            "B": block_b,
            "delta": {
                "displayed_fps": round(block_b["displayed_fps"] - block_a["displayed_fps"], 3),
                "low_1pct_fps": round(block_b["low_1pct_fps"] - block_a["low_1pct_fps"], 3),
                "flip_p99_ms": round(block_b["flip_p99_ms"] - block_a["flip_p99_ms"], 3),
                "missed_deadlines": block_b["missed_deadlines"] - block_a["missed_deadlines"],
                "avg_fps": round(block_b["avg_fps"] - block_a["avg_fps"], 3),
                "p99_ms": round(block_b["p99_ms"] - block_a["p99_ms"], 3),
                "luma_diff": round(luma_diff, 3),
                "temporal_mae_diff": ev["temporal_mae_diff"],
                "cross_mae_f0": round(cross_mae, 3),
            },
        }
        if block_a2 is not None:
            summary["A2"] = block_a2

        (run_dir / "ab_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

        cols = (
            "displayed_fps", "low_1pct_fps", "low_0_1pct_fps",
            "flip_p50_ms", "flip_p95_ms", "flip_p99_ms", "flip_p999_ms", "flip_max_ms",
            "missed_deadlines", "max_consecutive_misses",
            "prod_p99_ms", "req_minus_prev_fence_p50_ms",
            "gpu_busy_ms", "gpu_util_pct", "render_cpu_util_pct",
            "dm_free_mib", "nan_producers", "burst_temporal_mae",
        )
        if block_a2 is not None:
            print("\n| Metric | Baseline A1 | Candidate B | Return A2 | Delta (B-A1) |")
            print("|---|---:|---:|---:|---:|")
            for k in cols:
                va, vb, va2 = block_a[k], block_b[k], block_a2[k]
                dv = vb - va
                if isinstance(va, float):
                    print(f"| `{k}` | {va:.3f} | {vb:.3f} | {va2:.3f} | {dv:+.3f} |")
                else:
                    print(f"| `{k}` | {va} | {vb} | {va2} | {dv:+d} |")
        else:
            print("\n| Metric | Baseline A | Candidate B | Delta |")
            print("|---|---:|---:|---:|")
            for k in cols:
                va, vb = block_a[k], block_b[k]
                dv = vb - va
                if isinstance(va, float):
                    print(f"| `{k}` | {va:.3f} | {vb:.3f} | {dv:+.3f} |")
                else:
                    print(f"| `{k}` | {va} | {vb} | {dv:+d} |")

        print(f"\nVERDICT: {summary['verdict']} (artifacts: {run_dir})")
        print(json.dumps(summary, indent=2))
        return 0 if summary["verdict"] == "PASS" else 1


# ---------------------------------------------------------------------------
# Automated Parameter Sweep
# ---------------------------------------------------------------------------

def run_sweep(args) -> int:
    values = [v.strip() for v in args.values.split(",") if v.strip()]
    if not values:
        raise ValueError("sweep --values must contain at least one value")

    legs = load_input_script(args.input_script) if args.input_script else DEFAULT_BENCHMARK_LEGS
    run_dir = Path(args.out_dir) / f"sweep_{args.name}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    with _AtomicExperimentGuard(args.host, args.port) as guard:
        fat_sim = _apply_fat_sim_if_requested(args, guard)
        if args.warmup_loops > 0:
            print(f"[sweep {args.name}] Warmup ({args.warmup_loops} loop(s))...", flush=True)
            _drive_benchmark_loop(args.host, args.port, args.warmup_loops, legs=legs)

        print(f"[sweep {args.name}] Collecting baseline...", flush=True)
        base_phase = _collect_phase(args.host, args.port, args.loops, run_dir / "burst_baseline",
                                    legs=legs, timeline_path=run_dir / "timeline_baseline.bin")
        base_blk = _phase_summary_block(base_phase)

        results = []
        guard.mark_config_touched()
        for idx, val in enumerate(values):
            print(f"[sweep {args.name}] Testing {args.param}={val} ({idx + 1}/{len(values)})...", flush=True)
            set_resp = hot_set([f"{args.param}={val}"], args.host, args.port, verify=True)
            time.sleep(1.2)
            safe_val = re.sub(r"[^A-Za-z0-9._-]+", "_", val)
            ph = _collect_phase(args.host, args.port, args.loops, run_dir / f"burst_{idx}_{safe_val}",
                                legs=legs, timeline_path=run_dir / f"timeline_{idx}_{safe_val}.bin")
            blk = _phase_summary_block(ph)
            ev = evaluate_ab_verdict(
                base_blk, blk,
                min_frames=args.min_frames,
                max_scene_drift_pct=args.max_scene_drift_pct,
                max_cold_pso=args.max_cold_pso,
                max_missed_delta=args.max_missed_delta,
                max_consec_misses=args.max_consec_misses,
                min_dm_mib=args.min_dm_mib,
                max_mae=args.max_mae,
                max_p99_regress_ms=args.max_p99_regress_ms,
                allow_no_flip=args.allow_no_flip,
            )
            results.append({
                "value": val,
                "verdict": ev["verdict"],
                "invalid_reasons": ev["invalid_reasons"],
                "gate_failures": ev["gate_failures"],
                "activate_ms": set_resp.get("activate_ms", 0.0),
                "metrics": blk,
            })

        # Select best passing value: highest displayed_fps (or avg_fps), then lowest p99, then lowest misses.
        passing = [r for r in results if r["verdict"] == "PASS"]
        best = None
        if passing:
            def _score(r):
                m = r["metrics"]
                fps = m["displayed_fps"] if m["flip_samples"] > 0 else m["avg_fps"]
                p99 = m["flip_p99_ms"] if m["flip_samples"] > 0 else m["p99_ms"]
                return (fps, -p99, -m["missed_deadlines"], -m["max_consecutive_misses"])
            best = max(passing, key=_score)

        if args.keep_best and best is not None:
            print(f"[sweep {args.name}] Applying best passing value {args.param}={best['value']}...", flush=True)
            if fat_sim.get("enabled"):
                hot_ps5_fat("off", args.host, args.port)
            hot_set([f"{args.param}={best['value']}"], args.host, args.port, verify=True)
            guard.restored = True
            applied_final = best["value"]
        else:
            print(f"[sweep {args.name}] Restoring baseline...", flush=True)
            guard.restore()
            applied_final = "baseline"

        md_lines = [
            f"# Sweep `{args.name}` (`{args.param}`)",
            "",
            "| Value | Verdict | FPS | 1% Low | 0.1% Low | p99 ms | Max ms | Missed | Consec | GPU ms | DM MiB |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| `baseline` | BASE | {base_blk['displayed_fps']:.2f} | {base_blk['low_1pct_fps']:.2f} | "
            f"{base_blk['low_0_1pct_fps']:.2f} | {base_blk['flip_p99_ms']:.2f} | {base_blk['flip_max_ms']:.2f} | "
            f"{base_blk['missed_deadlines']} | {base_blk['max_consecutive_misses']} | "
            f"{base_blk['gpu_busy_ms']:.2f} | {base_blk['dm_free_mib']} |",
        ]
        for r in results:
            m = r["metrics"]
            md_lines.append(
                f"| `{r['value']}` | {r['verdict']} | {m['displayed_fps']:.2f} | {m['low_1pct_fps']:.2f} | "
                f"{m['low_0_1pct_fps']:.2f} | {m['flip_p99_ms']:.2f} | {m['flip_max_ms']:.2f} | "
                f"{m['missed_deadlines']} | {m['max_consecutive_misses']} | "
                f"{m['gpu_busy_ms']:.2f} | {m['dm_free_mib']} |"
            )
        md_text = "\n".join(md_lines) + "\n"
        summary = {
            "name": args.name,
            "param": args.param,
            "values": values,
            "applied_final": applied_final,
            "best": best["value"] if best else None,
            "baseline": base_blk,
            "results": results,
            "out_dir": str(run_dir),
        }
        (run_dir / "sweep_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        (run_dir / "sweep_table.md").write_text(md_text)
        print("\n" + md_text)
        print(json.dumps({"best": summary["best"], "applied_final": applied_final, "out_dir": str(run_dir)}, indent=2))
        return 0


# ---------------------------------------------------------------------------
# Real Speedup / Iteration Latency Benchmark Harness
# ---------------------------------------------------------------------------

def _summarize_timings(samples: list) -> dict:
    if not samples:
        return {"n": 0, "median_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0, "trials_ms": []}
    s = sorted(float(x) for x in samples)
    return {
        "n": len(s),
        "median_ms": round(float(statistics.median(s)), 3),
        "p95_ms": round(_nearest_rank_percentile(s, 950), 3),
        "min_ms": round(s[0], 3),
        "max_ms": round(s[-1], 3),
        "trials_ms": [round(float(x), 3) for x in samples],
    }


def run_bench_latency(args) -> int:
    if args.trials < 1:
        raise ValueError("--trials must be >= 1")

    run_dir = Path(args.out_dir) / f"bench_latency_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Parse --set toggle pair (default safe knob hle_log_level=1 vs 0).
    set_key = "hle_log_level"
    set_val_a, set_val_b = "1", "0"
    if args.set_pair:
        if "=" not in args.set_pair:
            raise ValueError(f"--set expects KEY=VAL, got {args.set_pair!r}")
        set_key, set_val_a = args.set_pair.split("=", 1)
        set_val_b = "0" if set_val_a != "0" else "1"

    mod_slot = None
    mod_src = None
    if args.mod:
        if ":" not in args.mod:
            raise ValueError(f"--mod expects SLOT:FILE, got {args.mod!r}")
        mod_slot, fpath = args.mod.split(":", 1)
        mod_src = Path(fpath).resolve()
        if not mod_src.is_file():
            raise FileNotFoundError(f"module source not found: {mod_src}")

    hot_set_cmd = []
    hot_set_act = []

    mod_edit = []
    mod_compile = []
    mod_upload = []
    mod_activate = []
    mod_first_exec = []
    mod_total_iter = []

    rb_prev_cmd = []
    rb_prev_total = []
    rb_builtin_cmd = []
    rb_builtin_total = []

    restore_cmd = []
    restore_total = []
    soft_restart_trials = []

    with _AtomicExperimentGuard(args.host, args.port) as guard:
        # Ensure clean baseline before trials.
        hot_restore_baseline(args.host, args.port, verify=True)

        # Resolve toggle partner from live baseline config so bounded params (e.g. stage2_chunk_draws=64)
        # toggle cleanly against their real baseline value instead of an out-of-range 0.
        if args.set_pair:
            base_cfg = hot_status(args.host, args.port).get("config", {}).get("params", {})
            if set_key in base_cfg:
                base_v = str(base_cfg[set_key])
                if base_v != set_val_a:
                    set_val_b = base_v
                else:
                    try:
                        set_val_b = str(int(base_v, 0) + 1)
                    except ValueError:
                        set_val_b = "0" if set_val_a != "0" else "1"

        # 1. hot_set latency + verified frame-boundary activation
        guard.mark_config_touched()
        print(f"[bench-latency] Running {args.trials} hot_set trials ({set_key})...", flush=True)
        for i in range(args.trials):
            val = set_val_a if (i % 2 == 0) else set_val_b
            res = hot_set([f"{set_key}={val}"], args.host, args.port, verify=True)
            hot_set_cmd.append(res["cmd_ms"])
            hot_set_act.append(res["activate_ms"])

        # 2. Full C++ edit -> compile -> hot_load -> activation -> first live exec + rollbacks
        if mod_slot and mod_src:
            guard.mark_slot_touched(mod_slot)
            base_source = mod_src.read_text(encoding="utf-8")
            tmp_root = Path(tempfile.mkdtemp(prefix="mariachii_bench_", dir=os.environ.get("TMPDIR", "/tmp")))
            try:
                print(f"[bench-latency] Running {args.trials} full C++ edit->compile->load->exec trials on '{mod_slot}'...",
                      flush=True)
                for i in range(args.trials):
                    hot_restore_baseline(args.host, args.port, verify=True)
                    gen_loaded = []
                    # Load 2 consecutive generations per trial so we can benchmark gen2->gen1 and gen1->gen0 rollbacks.
                    for sub_idx in range(2):
                        t_iter0 = time.monotonic()
                        t_ed0 = time.monotonic()
                        trial_src = tmp_root / f"{mod_src.stem}_t{i}_g{sub_idx}{mod_src.suffix}"
                        tag = f"hot_lab_bench_t{i}_g{sub_idx}_{time.time_ns()}"
                        edited = (
                            base_source
                            + f"\nnamespace {{ static const char __attribute__((used)) kHotLabBenchTag_{i}_{sub_idx}[] = \"{tag}\"; }}\n"
                        )
                        trial_src.write_text(edited, encoding="utf-8")
                        ed_ms = (time.monotonic() - t_ed0) * 1000.0

                        obj_path = tmp_root / f"{trial_src.stem}.{args.target}.o"
                        obj, cmp_ms = build_mod_timed(str(trial_src), target=args.target,
                                                      out_path=str(obj_path), quiet=True)
                        res = hot_load(mod_slot, str(obj), args.host, args.port, target=args.target,
                                       verify=True, verify_exec=True, min_calls=1, quiet=True)
                        tot_ms = (time.monotonic() - t_iter0) * 1000.0
                        gen_loaded.append(int(res["gen"]))

                        if sub_idx == 0:
                            mod_edit.append(ed_ms)
                            mod_compile.append(cmp_ms)
                            mod_upload.append(res["upload_ms"])
                            mod_activate.append(res["activate_ms"])
                            mod_first_exec.append(res["first_exec_ms"])
                            mod_total_iter.append(tot_ms)

                    # 3a. Verified rollback: gen 2 -> gen 1
                    t_rb1 = time.monotonic()
                    rb1 = hot_rollback(mod_slot, args.host, args.port, verify=False)
                    rb1_cmd = rb1["cmd_ms"]
                    verify_rollback(mod_slot, gen_loaded[0], args.host, args.port, timeout=3.0)
                    rb_prev_cmd.append(rb1_cmd)
                    rb_prev_total.append((time.monotonic() - t_rb1) * 1000.0)

                    # 3b. Verified rollback/unload: gen 1 -> built-in gen 0
                    t_rb0 = time.monotonic()
                    try:
                        rb0 = hot_rollback(mod_slot, args.host, args.port, verify=False)
                        rb0_cmd = rb0["cmd_ms"]
                    except RuntimeError:
                        rb0 = hot_unload(mod_slot, args.host, args.port, verify=False)
                        rb0_cmd = rb0["cmd_ms"]
                    verify_rollback(mod_slot, 0, args.host, args.port, timeout=3.0)
                    rb_builtin_cmd.append(rb0_cmd)
                    rb_builtin_total.append((time.monotonic() - t_rb0) * 1000.0)
            finally:
                shutil.rmtree(tmp_root, ignore_errors=True)

        # 4. hot_restore_baseline trials
        print(f"[bench-latency] Running {args.trials} hot_restore_baseline trials...", flush=True)
        for i in range(args.trials):
            hot_set([f"{set_key}={set_val_a}"], args.host, args.port, verify=True)
            rb_res = hot_restore_baseline(args.host, args.port, verify=True)
            restore_cmd.append(rb_res["cmd_ms"])
            restore_total.append(rb_res["activate_ms"])

        # 5. Optional soft-restart trials
        if args.include_soft_restart:
            sr_trials = max(1, min(args.trials, 3))
            print(f"[bench-latency] Running {sr_trials} hot_soft_restart trials...", flush=True)
            for _ in range(sr_trials):
                sr = wait_for_soft_restart(args.host, args.port)
                soft_restart_trials.append(sr["soft_restart_ms"])
                time.sleep(1.0)

        # Guaranteed clean baseline at end.
        hot_restore_baseline(args.host, args.port, verify=True)
        guard.restored = True

    summary = {
        "trials": args.trials,
        "host": args.host,
        "target": args.target,
        "mod": args.mod or "",
        "hot_set": {
            "cmd_latency": _summarize_timings(hot_set_cmd),
            "verified_activation": _summarize_timings(hot_set_act),
        },
        "hot_module_iteration": {
            "edit": _summarize_timings(mod_edit),
            "compile": _summarize_timings(mod_compile),
            "upload_cmd": _summarize_timings(mod_upload),
            "load_to_activation": _summarize_timings(mod_activate),
            "load_to_first_exec": _summarize_timings(mod_first_exec),
            "total_edit_to_first_exec": _summarize_timings(mod_total_iter),
        },
        "rollback_prev_gen": {
            "cmd_latency": _summarize_timings(rb_prev_cmd),
            "verified_total": _summarize_timings(rb_prev_total),
        },
        "rollback_to_builtin": {
            "cmd_latency": _summarize_timings(rb_builtin_cmd),
            "verified_total": _summarize_timings(rb_builtin_total),
        },
        "hot_restore_baseline": {
            "cmd_latency": _summarize_timings(restore_cmd),
            "verified_total": _summarize_timings(restore_total),
        },
        "hot_soft_restart": _summarize_timings(soft_restart_trials),
        "out_dir": str(run_dir),
    }

    (run_dir / "bench_latency.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("\n| Operation | Trials | Median (ms) | p95 (ms) | Min (ms) | Max (ms) |")
    print("|---|---:|---:|---:|---:|---:|")
    rows = [
        ("hot_set (cmd RTT)", summary["hot_set"]["cmd_latency"]),
        ("hot_set (verified activation)", summary["hot_set"]["verified_activation"]),
        ("module compile (.cpp -> .o)", summary["hot_module_iteration"]["compile"]),
        ("hot_load (upload+reloc RTT)", summary["hot_module_iteration"]["upload_cmd"]),
        ("hot_load -> activation", summary["hot_module_iteration"]["load_to_activation"]),
        ("hot_load -> first live exec", summary["hot_module_iteration"]["load_to_first_exec"]),
        ("FULL edit->compile->load->exec", summary["hot_module_iteration"]["total_edit_to_first_exec"]),
        ("rollback gen2 -> gen1 (verified)", summary["rollback_prev_gen"]["verified_total"]),
        ("rollback gen1 -> gen0 (verified)", summary["rollback_to_builtin"]["verified_total"]),
        ("hot_restore_baseline (verified)", summary["hot_restore_baseline"]["verified_total"]),
        ("hot_soft_restart (recovered)", summary["hot_soft_restart"]),
    ]
    for label, st in rows:
        if st["n"] > 0:
            print(f"| `{label}` | {st['n']} | {st['median_ms']:.2f} | {st['p95_ms']:.2f} | {st['min_ms']:.2f} | {st['max_ms']:.2f} |")

    print(f"\nSaved raw timings to {run_dir / 'bench_latency.json'}")
    print(json.dumps(summary, indent=2))
    return 0


# ---------------------------------------------------------------------------
# CLI Argument Parser
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PS5_Mariachii Hot-Swap Lab (live config + ELF modules + flip-observer A/B/A)")
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="print live HotConfig + hot module status JSON")

    sp_set = sub.add_parser("set", help="transactionally apply HotConfig k=v pairs")
    sp_set.add_argument("pairs", nargs="+", metavar="KEY=VAL")
    sp_set.add_argument("--no-verify", action="store_true", help="skip frame-boundary commit verification")

    sp_rst = sub.add_parser("reset", help="reset HotConfig to defaults")
    sp_rst.add_argument("--no-verify", action="store_true")

    sp_rb = sub.add_parser("rollback", help="roll back config, all, or a named module slot")
    sp_rb.add_argument("target", nargs="?", default="config")
    sp_rb.add_argument("--no-verify", action="store_true")

    sp_unl = sub.add_parser("unload", help="unload a hot module slot back to built-in default")
    sp_unl.add_argument("slot")
    sp_unl.add_argument("--no-verify", action="store_true")

    sp_base = sub.add_parser("restore-baseline", help="atomically restore HotConfig defaults and unload all hot modules")
    sp_base.add_argument("--no-verify", action="store_true")

    sp_sr = sub.add_parser("soft-restart", help="request a live soft restart (optionally wiping caches / engaging PS5 Fat/Slim)")
    sp_sr.add_argument("--cold-cache", action="store_true", help="wipe /data/mariachii shader/PSO/JIT/RomFS caches via FTP before restart")
    sp_sr.add_argument("--ps5-fat", action="store_true", help="engage PS5 Fat/Slim simulator (-2048 MiB DM + 145%% GPU) before restart")
    sp_sr.add_argument("--ftp-port", type=int, default=2121)

    sp_cc = sub.add_parser("clear-caches", help="wipe /data/mariachii shader/PSO/JIT/RomFS caches via FTP (preserves save/ & config.ini)")
    sp_cc.add_argument("--dry-run", action="store_true", help="list cache files that would be deleted without deleting")
    sp_cc.add_argument("--ftp-port", type=int, default=2121)

    sub.add_parser("cold-report", help="print Cold-Cache Fat/Slim Acceptance Gate compile & pacing telemetry JSON")

    sp_jit = sub.add_parser("jit-invalidate", help="invalidate live JIT cache (tier2 or all)")
    sp_jit.add_argument("scope", nargs="?", default="all", choices=["tier2", "all"])

    sp_sh = sub.add_parser("shader-invalidate", help="invalidate compiled shader by guest VA (hex)")
    sp_sh.add_argument("va")

    sp_bld = sub.add_parser("build-mod", help="compile a single hot-module .cpp into relocatable .o")
    sp_bld.add_argument("src")
    sp_bld.add_argument("--target", choices=["ps5", "host"], default="ps5")
    sp_bld.add_argument("--out", default="")

    sp_ld = sub.add_parser("load", help="compile (if .cpp) and live-load hot module into <slot>")
    sp_ld.add_argument("slot")
    sp_ld.add_argument("src_or_obj")
    sp_ld.add_argument("--target", choices=["ps5", "host"], default="ps5")
    sp_ld.add_argument("--no-verify", action="store_true", help="skip activation & live execution verification")
    sp_ld.add_argument("--no-exec-verify", action="store_true", help="verify activation only, not first live invocation")

    sp_fat = sub.add_parser("ps5-fat", help="toggle or inspect dev-only PS5 Fat/Slim hardware simulator (-2 GiB DM + 145%% GPU/BW load)")
    sp_fat.add_argument("mode", choices=["on", "off", "status"])
    sp_fat.add_argument("--dm-mib", type=int, default=PS5_FAT_DM_BALLAST_MIB)
    sp_fat.add_argument("--gpu-scale-pct", type=int, default=PS5_FAT_GPU_SCALE_PCT)

    sp_ab = sub.add_parser("ab", help="scientifically reliable flip-observer A/B or A/B/A benchmark with rollback")
    sp_ab.add_argument("--host", dest="ab_host", default=None)
    sp_ab.add_argument("--name", required=True)
    sp_ab.add_argument("--set", dest="set_pairs", action="append", default=[], metavar="KEY=VAL")
    sp_ab.add_argument("--mod", dest="mods", action="append", default=[], metavar="SLOT:FILE")
    sp_ab.add_argument("--target", choices=["ps5", "host"], default="ps5")
    sp_ab.add_argument("--ps5-fat", action="store_true", help="simulate Fat/Slim PS5 (-2048 MiB real DM + 145%% GDDR6/GPU load)")
    sp_ab.add_argument("--sim-dm-mib", type=int, default=None, help="override simulated DM ballast in MiB (0..4096)")
    sp_ab.add_argument("--sim-gpu-scale", type=int, default=None, help="override simulated GPU/BW scale pct (100..250)")
    sp_ab.add_argument("--loops", type=int, default=2)
    sp_ab.add_argument("--warmup-loops", type=int, default=1)
    sp_ab.add_argument("--input-script", default="", help="JSON or line-based BTN HOLD_MS LX,LY RX,RY script")
    sp_ab.add_argument("--checkpoint-restart", action="store_true", help="soft-restart + settle between phases")
    sp_ab.add_argument("--aba", action="store_true", help="run A1 -> B -> rollback -> A2 drift validation")
    sp_ab.add_argument("--keep-on-pass", action="store_true", help="re-apply B after passing --aba")
    sp_ab.add_argument("--max-aba-drift-ms", type=float, default=1.0)
    sp_ab.add_argument("--min-frames", type=int, default=180)
    sp_ab.add_argument("--max-scene-drift-pct", type=float, default=20.0)
    sp_ab.add_argument("--max-cold-pso", type=int, default=20)
    sp_ab.add_argument("--max-missed-delta", type=int, default=2)
    sp_ab.add_argument("--max-consec-misses", type=int, default=2)
    sp_ab.add_argument("--min-dm-mib", type=int, default=1200)
    sp_ab.add_argument("--max-mae", type=float, default=2.0)
    sp_ab.add_argument("--max-p99-regress-ms", type=float, default=1.5)
    sp_ab.add_argument("--allow-no-flip", action="store_true", help="allow synthetic runs without hardware flip data")
    sp_ab.add_argument("--preflight", action="store_true", help="run host CTest before live A/B")
    sp_ab.add_argument("--preflight-replay", action="store_true", help="run host CTest + Vulkan replay before live A/B")
    sp_ab.add_argument("--replay-mframe", default="", help="optional .mframe path for --preflight-replay")
    sp_ab.add_argument("--out-dir", default="/tmp/mariachii_hot_lab")

    sp_sw = sub.add_parser("sweep", help="automated live parameter sweep with flip-observer telemetry")
    sp_sw.add_argument("--host", dest="sw_host", default=None)
    sp_sw.add_argument("--name", required=True)
    sp_sw.add_argument("--param", required=True)
    sp_sw.add_argument("--values", required=True, help="comma-separated candidate values (e.g. 64,96,128)")
    sp_sw.add_argument("--ps5-fat", action="store_true", help="simulate Fat/Slim PS5 (-2048 MiB real DM + 145%% GDDR6/GPU load)")
    sp_sw.add_argument("--sim-dm-mib", type=int, default=None, help="override simulated DM ballast in MiB (0..4096)")
    sp_sw.add_argument("--sim-gpu-scale", type=int, default=None, help="override simulated GPU/BW scale pct (100..250)")
    sp_sw.add_argument("--loops", type=int, default=2)
    sp_sw.add_argument("--warmup-loops", type=int, default=1)
    sp_sw.add_argument("--input-script", default="")
    sp_sw.add_argument("--keep-best", action="store_true", help="keep the best passing value active after sweep")
    sp_sw.add_argument("--min-frames", type=int, default=180)
    sp_sw.add_argument("--max-scene-drift-pct", type=float, default=20.0)
    sp_sw.add_argument("--max-cold-pso", type=int, default=20)
    sp_sw.add_argument("--max-missed-delta", type=int, default=2)
    sp_sw.add_argument("--max-consec-misses", type=int, default=2)
    sp_sw.add_argument("--min-dm-mib", type=int, default=1200)
    sp_sw.add_argument("--max-mae", type=float, default=2.0)
    sp_sw.add_argument("--max-p99-regress-ms", type=float, default=1.5)
    sp_sw.add_argument("--allow-no-flip", action="store_true")
    sp_sw.add_argument("--out-dir", default="/tmp/mariachii_hot_lab")

    sp_bl = sub.add_parser("bench-latency", help="measure median/p95 command & full edit-to-exec hot-swap latencies")
    sp_bl.add_argument("--host", dest="bl_host", default=None)
    sp_bl.add_argument("--trials", type=int, default=5)
    sp_bl.add_argument("--mod", default="", metavar="SLOT:FILE", help="hot module slot:file.cpp for full edit->exec benchmark")
    sp_bl.add_argument("--set", dest="set_pair", default="", metavar="KEY=VAL", help="optional HotConfig pair for hot_set trials")
    sp_bl.add_argument("--target", choices=["ps5", "host"], default="ps5")
    sp_bl.add_argument("--include-soft-restart", action="store_true")
    sp_bl.add_argument("--out-dir", default="/tmp/mariachii_hot_lab")

    return p


def main(argv=None):
    p = build_arg_parser()
    args = p.parse_args(argv)
    if args.cmd == "ab" and args.ab_host:
        args.host = args.ab_host
    elif args.cmd == "sweep" and args.sw_host:
        args.host = args.sw_host
    elif args.cmd == "bench-latency" and args.bl_host:
        args.host = args.bl_host

    if args.cmd == "status":
        print(json.dumps(hot_status(args.host, args.port), indent=2))
    elif args.cmd == "set":
        print(json.dumps(hot_set(args.pairs, args.host, args.port, verify=not args.no_verify), indent=2))
    elif args.cmd == "reset":
        print(json.dumps(hot_reset(args.host, args.port, verify=not args.no_verify), indent=2))
    elif args.cmd == "rollback":
        print(json.dumps(hot_rollback(args.target, args.host, args.port, verify=not args.no_verify), indent=2))
    elif args.cmd == "unload":
        print(json.dumps(hot_unload(args.slot, args.host, args.port, verify=not args.no_verify), indent=2))
    elif args.cmd == "restore-baseline":
        print(json.dumps(hot_restore_baseline(args.host, args.port, verify=not args.no_verify), indent=2))
    elif args.cmd == "soft-restart":
        out = {}
        if args.cold_cache:
            out["clear_caches"] = hot_clear_caches(args.host, ftp_port=args.ftp_port)
        if args.ps5_fat:
            out["ps5_fat"] = hot_ps5_fat("on", args.host, args.port)
        res = hot_soft_restart(args.host, args.port)
        if out:
            out["soft_restart"] = res
            print(json.dumps(out, indent=2))
        else:
            print(res)
    elif args.cmd == "clear-caches":
        print(json.dumps(hot_clear_caches(args.host, ftp_port=args.ftp_port, dry_run=args.dry_run), indent=2))
    elif args.cmd == "cold-report":
        print(json.dumps(hot_cold_report(args.host, args.port), indent=2))
    elif args.cmd == "jit-invalidate":
        print(hot_jit_invalidate(args.scope, args.host, args.port))
    elif args.cmd == "shader-invalidate":
        print(hot_shader_invalidate(args.va, args.host, args.port))
    elif args.cmd == "build-mod":
        build_mod(args.src, target=args.target, out_path=args.out)
    elif args.cmd == "load":
        res = hot_load(
            args.slot, args.src_or_obj, args.host, args.port, target=args.target,
            verify=not args.no_verify, verify_exec=not (args.no_verify or args.no_exec_verify),
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "ps5-fat":
        print(json.dumps(hot_ps5_fat(args.mode, args.host, args.port,
                                     dm_mib=args.dm_mib, gpu_scale_pct=args.gpu_scale_pct), indent=2))
    elif args.cmd == "ab":
        sys.exit(run_ab(args))
    elif args.cmd == "sweep":
        sys.exit(run_sweep(args))
    elif args.cmd == "bench-latency":
        sys.exit(run_bench_latency(args))


if __name__ == "__main__":
    main()
