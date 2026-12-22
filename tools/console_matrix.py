#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Layer 4 unattended PS5 Fat/Slim hardware matrix runner for PS5_Mariachii.

Reads a private manifest JSON (default: $MARIACHII_QA_DIR/matrix_manifest.json,
falling back to ~/.local/share/mariachii-qa/matrix_manifest.json), runs each
selected generic workload under simulated PS5 Fat/Slim constraints (-2G 145%),
checks hard FPS/p99/RT-resolution/NaN/burst/DM gates, optionally triggers
Layer 3 .mframe bank capture, cleans up /data/mariachii/launch.txt in a
finally block, and writes matrix_report.json + matrix_scorecard.md.

Uses FTP STOR/DELE exclusively (never NLST, which returns 502 on PS5 FTP).
"""

import argparse
import datetime
import fnmatch
import ftplib
import io
import json
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import debug_client  # noqa: E402
import hot_lab  # noqa: E402

DEFAULT_HOST = hot_lab.DEFAULT_HOST
DEFAULT_DEBUG_PORT = 6546
DEFAULT_FTP_PORT = int(os.environ.get("FTP_PORT", "2121"))
DEFAULT_CTL_PORT = int(os.environ.get("PS5VKCTL_PORT", "9111"))
DEFAULT_TITLE_ID = "PPSA99021"
DEFAULT_LAUNCH_PATH = "/data/mariachii/launch.txt"
DEFAULT_OVERLAY_EXCLUDE = (0, 0, 170, 95)

DEFAULTS = {
    "boot_wait_s": 15.0,
    "connect_timeout_s": 120.0,
    "measure_wait_s": 5.0,
    "min_rt_w": 1280,
    "min_rt_h": 720,
    "expect_fps": 59.0,
    "max_p99_ms": 16.85,
    "max_luma_range": 0.40,
    "max_even_odd": 0.10,
    "max_tmae": 1.0,
    "min_dm_free_mib": 2000,
    "burst_count": 16,
}

# Match PASS lines produced by parallel_recorder_frame.cpp:
#   gpu_scan: PASS[125:0] slot=0 img=0x... va=0x... fmt=44 1920x1080x1 sh=(...) nan=0 inf=0 ...
_RE_GPU_SCAN_PASS = re.compile(
    r"PASS\[(\d+):(\d+)\][^\n]*?\s([1-9]\d*)x([1-9]\d*)(?:x(\d+))?(?=\s|$)"
)
# Fallback format from live pass_dump header lines:
#   PASS[125] f123 rt0=0x...(1920x1080,cnt=1) ...
_RE_PASS_HEADER_RT = re.compile(
    r"PASS\[(\d+)\][^\n]*?rt0=0x[0-9a-fA-F]+\((\d+)x(\d+)"
)
_RE_NAN = re.compile(r"\bnan=(\d+)")
_RE_INF = re.compile(r"\binf=(\d+)")
_RE_SUMMARY_NAN = re.compile(r"\bnan_producers=(\d+)")
_RE_SUMMARY_INF = re.compile(r"\binf_producers=(\d+)")


class _MatrixInterrupted(BaseException):
    """Raised on SIGINT/SIGTERM so per-workload finally cleanup runs."""


def default_qa_dir() -> Path:
    env = os.environ.get("MARIACHII_QA_DIR", "").strip()
    if env:
        return Path(env)
    return Path.home() / ".local" / "share" / "mariachii-qa"


def default_manifest_path() -> Path:
    return default_qa_dir() / "matrix_manifest.json"


def default_out_dir() -> Path:
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return default_qa_dir() / "matrix_runs" / f"matrix_{stamp}"


def example_manifest() -> Dict[str, Any]:
    """Generic template manifest with zero commercial names or Program IDs."""
    return {
        "schema_version": 1,
        "title_id": DEFAULT_TITLE_ID,
        "overlay_exclude": list(DEFAULT_OVERLAY_EXCLUDE),
        "workloads": [
            {
                "id": "workload_01",
                "rom": "workload_01.nup",
                "tags": ["triad", "smoke"],
                "boot_wait_s": 15.0,
                "measure_wait_s": 5.0,
                "gameplay_inputs": [
                    "pad A 140",
                    "wait 1000",
                    "pad NONE 500 0.0,0.0 0.0,0.0",
                ],
                "min_rt_w": 1920,
                "min_rt_h": 1080,
                "expect_fps": 59.0,
                "max_p99_ms": 16.85,
                "max_luma_range": 0.40,
                "max_even_odd": 0.10,
                "max_tmae": 1.0,
                "min_dm_free_mib": 2000,
                "capture_mframe_id": "workload_01_scene",
            },
            {
                "id": "workload_02",
                "rom": "workload_02.nup",
                "tags": ["triad"],
                "boot_wait_s": 15.0,
                "measure_wait_s": 5.0,
                "gameplay_inputs": [
                    "pad A 140",
                    "wait 1000",
                ],
                "min_rt_w": 1920,
                "min_rt_h": 1080,
                "expect_fps": 59.0,
                "max_p99_ms": 16.85,
                "max_luma_range": 0.40,
                "max_even_odd": 0.10,
                "max_tmae": 1.0,
                "min_dm_free_mib": 2000,
                "capture_mframe_id": "workload_02_scene",
            },
            {
                "id": "workload_03",
                "rom": "workload_03.nup",
                "tags": ["triad", "stress"],
                "boot_wait_s": 20.0,
                "measure_wait_s": 5.0,
                "gameplay_inputs": [],
                "min_rt_w": 1280,
                "min_rt_h": 720,
                "expect_fps": 59.0,
                "max_p99_ms": 16.85,
                "max_luma_range": 0.40,
                "max_even_odd": 0.10,
                "max_tmae": 1.0,
                "min_dm_free_mib": 2000,
            },
        ],
    }


@dataclass
class WorkloadSpec:
    id: str
    rom: str
    tags: List[str] = field(default_factory=list)
    boot_wait_s: float = DEFAULTS["boot_wait_s"]
    connect_timeout_s: float = DEFAULTS["connect_timeout_s"]
    measure_wait_s: float = DEFAULTS["measure_wait_s"]
    gameplay_inputs: List[Any] = field(default_factory=list)
    min_rt_w: int = DEFAULTS["min_rt_w"]
    min_rt_h: int = DEFAULTS["min_rt_h"]
    expect_fps: float = DEFAULTS["expect_fps"]
    max_p99_ms: float = DEFAULTS["max_p99_ms"]
    max_luma_range: float = DEFAULTS["max_luma_range"]
    max_even_odd: float = DEFAULTS["max_even_odd"]
    max_tmae: float = DEFAULTS["max_tmae"]
    min_dm_free_mib: int = DEFAULTS["min_dm_free_mib"]
    burst_count: int = DEFAULTS["burst_count"]
    capture_mframe_id: Optional[str] = None


def parse_manifest(raw: Dict[str, Any]) -> Tuple[List[WorkloadSpec], Dict[str, Any]]:
    """Validate manifest JSON and return normalized WorkloadSpec list + metadata."""
    if not isinstance(raw, dict):
        raise ValueError("manifest root must be a JSON object")
    items = raw.get("workloads")
    if not isinstance(items, list) or not items:
        raise ValueError("manifest must contain a non-empty 'workloads' list")

    seen_ids = set()
    specs: List[WorkloadSpec] = []
    for idx, entry in enumerate(items):
        if not isinstance(entry, dict):
            raise ValueError(f"workloads[{idx}] must be an object")
        wid = str(entry.get("id", "")).strip()
        rom = str(entry.get("rom", "")).strip()
        if not wid:
            raise ValueError(f"workloads[{idx}] missing non-empty 'id'")
        if not rom:
            raise ValueError(f"workloads[{idx}] ({wid}) missing non-empty 'rom'")
        if wid in seen_ids:
            raise ValueError(f"duplicate workload id: {wid}")
        seen_ids.add(wid)

        tags = [str(t).strip() for t in entry.get("tags", []) if str(t).strip()]
        gi = entry.get("gameplay_inputs", [])
        if not isinstance(gi, list):
            raise ValueError(f"workloads[{idx}] ({wid}) 'gameplay_inputs' must be a list")

        cap_id = entry.get("capture_mframe_id")
        if cap_id is not None:
            cap_id = str(cap_id).strip() or None

        burst_count = int(entry.get("burst_count", DEFAULTS["burst_count"]))
        if not 2 <= burst_count <= 16 or burst_count % 2 != 0:
            raise ValueError(f"workloads[{idx}] ({wid}) burst_count must be even in 2..16, got {burst_count}")

        spec = WorkloadSpec(
            id=wid,
            rom=rom,
            tags=tags,
            boot_wait_s=float(entry.get("boot_wait_s", DEFAULTS["boot_wait_s"])),
            connect_timeout_s=float(entry.get("connect_timeout_s", DEFAULTS["connect_timeout_s"])),
            measure_wait_s=float(entry.get("measure_wait_s", DEFAULTS["measure_wait_s"])),
            gameplay_inputs=gi,
            min_rt_w=int(entry.get("min_rt_w", DEFAULTS["min_rt_w"])),
            min_rt_h=int(entry.get("min_rt_h", DEFAULTS["min_rt_h"])),
            expect_fps=float(entry.get("expect_fps", DEFAULTS["expect_fps"])),
            max_p99_ms=float(entry.get("max_p99_ms", DEFAULTS["max_p99_ms"])),
            max_luma_range=float(entry.get("max_luma_range", DEFAULTS["max_luma_range"])),
            max_even_odd=float(entry.get("max_even_odd", DEFAULTS["max_even_odd"])),
            max_tmae=float(entry.get("max_tmae", DEFAULTS["max_tmae"])),
            min_dm_free_mib=int(entry.get("min_dm_free_mib", DEFAULTS["min_dm_free_mib"])),
            burst_count=burst_count,
            capture_mframe_id=cap_id,
        )
        if spec.min_rt_w < 0 or spec.min_rt_h < 0:
            raise ValueError(f"workloads[{idx}] ({wid}) min_rt dimensions must be >= 0")
        specs.append(spec)

    excl = raw.get("overlay_exclude", list(DEFAULT_OVERLAY_EXCLUDE))
    if not (isinstance(excl, (list, tuple)) and len(excl) == 4):
        raise ValueError("manifest 'overlay_exclude' must be [x, y, w, h]")
    meta = {
        "schema_version": int(raw.get("schema_version", 1)),
        "title_id": str(raw.get("title_id", DEFAULT_TITLE_ID)).strip() or DEFAULT_TITLE_ID,
        "overlay_exclude": tuple(int(v) for v in excl),
    }
    return specs, meta


def load_manifest(path: Path) -> Tuple[List[WorkloadSpec], Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return parse_manifest(data)


def filter_workloads(
    specs: Sequence[WorkloadSpec],
    glob_pattern: Optional[str] = None,
    tag: Optional[str] = None,
) -> List[WorkloadSpec]:
    out = []
    for s in specs:
        if glob_pattern and not fnmatch.fnmatch(s.id, glob_pattern):
            continue
        if tag and tag not in s.tags:
            continue
        out.append(s)
    return out


# ---------------------------------------------------------------------------
# Pure Parsers & Visual Burst Metrics
# ---------------------------------------------------------------------------

def parse_pass_dump(text: str) -> Dict[str, Any]:
    """Parse pass_dump output into RT dimensions and NaN/Inf producer counts."""
    color_rts: List[Tuple[int, int, int, int]] = []  # (pass_idx, sub_idx, w, h)
    nan_sum = 0
    inf_sum = 0
    pass_indices = set()

    for line in text.splitlines():
        if "DEPTH_ONLY" in line:
            continue
        m_scan = _RE_GPU_SCAN_PASS.search(line)
        if m_scan:
            pidx, sub, w, h = (int(m_scan.group(i)) for i in range(1, 5))
            d = int(m_scan.group(5)) if m_scan.group(5) is not None else 1
            pass_indices.add(pidx)
            if d == 1 and w > 0 and h > 0:
                color_rts.append((pidx, sub, w, h))
        else:
            m_hdr = _RE_PASS_HEADER_RT.search(line)
            if m_hdr:
                pidx, w, h = int(m_hdr.group(1)), int(m_hdr.group(2)), int(m_hdr.group(3))
                pass_indices.add(pidx)
                if w > 0 and h > 0:
                    color_rts.append((pidx, 0, w, h))

    for m in _RE_NAN.finditer(text):
        nan_sum += int(m.group(1))
    for m in _RE_INF.finditer(text):
        inf_sum += int(m.group(1))

    m_snan = _RE_SUMMARY_NAN.search(text)
    m_sinf = _RE_SUMMARY_INF.search(text)
    nan_producers = max(nan_sum, int(m_snan.group(1))) if m_snan else nan_sum
    inf_producers = max(inf_sum, int(m_sinf.group(1))) if m_sinf else inf_sum

    if color_rts:
        # Use largest-area 2D color RT (latest pass index breaks ties) as main RT
        # so trailing 1x1 exposure/histogram passes do not cause false drops while
        # true dynamic-resolution drops (e.g. 1920x1080 -> 1280x720) are caught.
        main_pidx, _, main_rt_w, main_rt_h = max(
            color_rts, key=lambda t: (t[2] * t[3], t[0], -t[1])
        )
        # Also record final sub=0 (or final) color RT for diagnostic visibility.
        sub0 = [t for t in color_rts if t[1] == 0] or color_rts
        last_pidx, _, last_rt_w, last_rt_h = max(sub0, key=lambda t: (t[0], -t[1]))
    else:
        main_pidx = -1
        main_rt_w = main_rt_h = 0
        last_pidx = -1
        last_rt_w = last_rt_h = 0

    return {
        "main_rt_w": main_rt_w,
        "main_rt_h": main_rt_h,
        "main_rt_pass": main_pidx,
        "last_rt_w": last_rt_w,
        "last_rt_h": last_rt_h,
        "last_rt_pass": last_pidx,
        "pass_count": len(pass_indices),
        "nan_producers": nan_producers,
        "inf_producers": inf_producers,
    }


def extract_frame_stats_metrics(fs: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize DebugServer frame_stats JSON into matrix metrics."""
    avg_fps = float(fs.get("avg_fps", 0.0))
    p99_ms = float(fs.get("p99_ms", 0.0))
    if "low_1pct_fps" in fs:
        low_1pct_fps = float(fs["low_1pct_fps"])
    elif "p99_fps" in fs:
        low_1pct_fps = float(fs["p99_fps"])
    elif p99_ms > 0.0:
        low_1pct_fps = 1000.0 / p99_ms
    else:
        low_1pct_fps = 0.0
    return {
        "frames": int(fs.get("frames", 0)),
        "avg_fps": round(avg_fps, 3),
        "p95_ms": round(float(fs.get("p95_ms", 0.0)), 3),
        "p99_ms": round(p99_ms, 3),
        "max_ms": round(float(fs.get("max_ms", 0.0)), 3),
        "low_1pct_fps": round(low_1pct_fps, 3),
        "drops": int(fs.get("drops", 0)),
        "hitch_gt33": int(fs.get("hitch_gt33", 0)),
        "hitch_gt50": int(fs.get("hitch_gt50", 0)),
    }


def compute_burst_metrics(
    frames: Sequence[Any],
    frame_ids: Optional[Sequence[int]] = None,
    overlay_exclude: Optional[Tuple[int, int, int, int]] = DEFAULT_OVERLAY_EXCLUDE,
) -> Dict[str, Any]:
    """Compute luma_range, even_odd, and tMAE over consecutive RGB frames.

    Excludes the top-left diagnostic overlay box by default (clamped to bounds).
    """
    import numpy as np

    if len(frames) < 2:
        raise ValueError(f"need at least 2 burst frames, got {len(frames)}")

    arr = np.stack([np.asarray(f, dtype=np.float32) for f in frames], axis=0)
    if arr.ndim != 4 or arr.shape[3] < 3:
        raise ValueError(f"expected (N, H, W, 3+) RGB frames, got shape {arr.shape}")
    arr = arr[..., :3]
    count, height, width, _ = arr.shape

    mask = np.ones((height, width), dtype=bool)
    if overlay_exclude is not None:
        ox, oy, ow, oh = overlay_exclude
        if ow > 0 and oh > 0:
            x0 = max(0, min(width, int(ox)))
            y0 = max(0, min(height, int(oy)))
            x1 = max(0, min(width, int(ox) + int(ow)))
            y1 = max(0, min(height, int(oy) + int(oh)))
            if x1 > x0 and y1 > y0:
                mask[y0:y1, x0:x1] = False
    if not mask.any():
        raise ValueError("overlay exclusion covers entire frame")

    region = arr[:, mask, :]  # (N, P, 3)
    frame_means = region.mean(axis=(1, 2))
    luma_range = float(frame_means.max() - frame_means.min())
    min_luma = float(frame_means.min())
    max_luma = float(frame_means.max())

    even_means = frame_means[0::2]
    odd_means = frame_means[1::2]
    even_odd = float(abs(even_means.mean() - odd_means.mean())) if len(odd_means) > 0 else 0.0
    even_odd_pixel_mae = (
        float(np.abs(region[0::2].mean(axis=0) - region[1::2].mean(axis=0)).mean())
        if len(odd_means) > 0
        else 0.0
    )
    tmae = float(np.abs(np.diff(region, axis=0)).mean())

    consecutive = True
    ids_out: List[int] = []
    if frame_ids is not None:
        ids_out = [int(i) for i in frame_ids]
        consecutive = (
            len(ids_out) == count
            and ids_out == list(range(ids_out[0], ids_out[0] + count))
        )

    return {
        "frame_count": int(count),
        "width": int(width),
        "height": int(height),
        "masked_pixels": int(mask.sum()),
        "frame_ids": ids_out,
        "consecutive": bool(consecutive),
        "min_luma": round(min_luma, 4),
        "max_luma": round(max_luma, 4),
        "luma_range": round(luma_range, 4),
        "even_odd": round(even_odd, 4),
        "even_odd_pixel_mae": round(even_odd_pixel_mae, 4),
        "tmae": round(tmae, 4),
    }


def decode_burst_payload(data: bytes, count: int) -> Tuple[List[int], List[Any]]:
    """Decode raw TCP `burst <count>` binary payload into (frame_ids, RGB arrays)."""
    import numpy as np
    from PIL import Image

    stride, rem = divmod(len(data), count)
    if rem != 0 or stride <= 8:
        raise RuntimeError(f"incomplete burst payload ({len(data)} bytes for {count} frames)")
    ids: List[int] = []
    frames: List[Any] = []
    for i in range(count):
        fid = struct.unpack_from("<Q", data, i * stride)[0]
        ids.append(int(fid))
        with Image.open(io.BytesIO(data[i * stride + 8:(i + 1) * stride])) as im:
            frames.append(np.asarray(im.convert("RGB"), dtype=np.float32))
    return ids, frames


def save_burst_frames(frames: Sequence[Any], frame_ids: Sequence[int], out_dir: Path) -> None:
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    for fid, arr in zip(frame_ids, frames):
        Image.fromarray(arr.clip(0, 255).astype("uint8"), mode="RGB").save(
            out_dir / f"frame_{int(fid):08d}.png"
        )


def parse_gameplay_step(step: Any) -> List[Tuple[str, Any]]:
    """Normalize a single gameplay_inputs entry into concrete actions.

    Actions are tuples:
      ("pad", wire_cmd_str, sleep_ms)
      ("sleep", sleep_ms)
    """
    if isinstance(step, str):
        s = step.strip()
        if not s:
            return []
        if s.startswith("script:"):
            return _load_script_actions(s[len("script:"):].strip())
        low = s.lower()
        if low.startswith("wait ") or low.startswith("sleep "):
            return [("sleep", int(s.split()[1]))]
        # Allow either "pad A 140 ..." or shorthand "A 140 ..."
        if low.startswith("pad "):
            parts = s.split()
            wire = s
            hold_ms = _extract_pad_hold_ms(parts)
            return [("pad", wire, hold_ms)]
        if Path(s).is_file():
            return _load_script_actions(s)
        parts = s.split()
        if len(parts) >= 2:
            hold_ms = int(parts[1])
            return [("pad", "pad " + s, hold_ms)]
        raise ValueError(f"unrecognized gameplay_inputs string: {step!r}")

    if isinstance(step, dict):
        if "script" in step:
            return _load_script_actions(str(step["script"]))
        if "wait_ms" in step:
            return [("sleep", int(step["wait_ms"]))]
        if "pad" in step:
            wire = str(step["pad"]).strip()
            if not wire.lower().startswith("pad "):
                wire = "pad " + wire
            hold_ms = _extract_pad_hold_ms(wire.split())
            return [("pad", wire, hold_ms)]
        btn = str(step.get("btn", "NONE")).strip()
        hold_ms = int(step.get("ms", step.get("hold_ms", 140)))
        ls = str(step.get("ls", "")).strip()
        rs = str(step.get("rs", "")).strip()
        player = int(step.get("player", 1))
        cmd = "pad" + (f" p{player}" if player != 1 else "") + f" {btn} {hold_ms}"
        if ls:
            cmd += f" {ls}"
            if rs:
                cmd += f" {rs}"
        elif rs:
            cmd += f" 0,0 {rs}"
        return [("pad", cmd, hold_ms)]

    raise ValueError(f"unsupported gameplay_inputs item: {step!r}")


def _extract_pad_hold_ms(parts: Sequence[str]) -> int:
    # Format: pad [pN] BTN HOLD_MS [LS] [RS]
    idx = 2
    if len(parts) > 1 and re.fullmatch(r"p[1-8]", parts[1]):
        idx = 3
    if len(parts) > idx:
        return max(0, int(parts[idx]))
    return 0


def _load_script_actions(script_path: str) -> List[Tuple[str, Any]]:
    legs = hot_lab.load_input_script(script_path)
    actions: List[Tuple[str, Any]] = []
    for btn, hold_ms, ls, rs in legs:
        cmd = f"pad {btn} {hold_ms}"
        if ls:
            cmd += f" {ls}"
            if rs:
                cmd += f" {rs}"
        elif rs:
            cmd += f" 0,0 {rs}"
        actions.append(("pad", cmd, hold_ms))
    return actions


# ---------------------------------------------------------------------------
# Gate Evaluation & Scorecard Rendering (Pure)
# ---------------------------------------------------------------------------

def evaluate_workload_gates(spec: WorkloadSpec, result: Dict[str, Any]) -> List[str]:
    """Return list of hard gate failure reasons (empty list => PASS)."""
    failures: List[str] = []
    if result.get("error"):
        failures.append(f"error: {result['error']}")
        return failures

    fs = result.get("frame_stats") or {}
    pd = result.get("pass_dump") or {}
    burst = result.get("burst") or {}
    status = result.get("status") or {}

    if int(fs.get("frames", 0)) <= 0:
        failures.append("frames=0 (no frame_stats collected)")
    avg_fps = float(fs.get("avg_fps", 0.0))
    if avg_fps < spec.expect_fps:
        failures.append(f"avg_fps={avg_fps:.2f} < expect_fps={spec.expect_fps:.2f}")
    p99_ms = float(fs.get("p99_ms", 0.0))
    if p99_ms > spec.max_p99_ms:
        failures.append(f"p99_ms={p99_ms:.2f} > max_p99_ms={spec.max_p99_ms:.2f}")

    rt_w = int(pd.get("main_rt_w", 0))
    rt_h = int(pd.get("main_rt_h", 0))
    if rt_w < spec.min_rt_w or rt_h < spec.min_rt_h:
        failures.append(f"main_rt={rt_w}x{rt_h} < min_rt={spec.min_rt_w}x{spec.min_rt_h}")

    nan_producers = int(pd.get("nan_producers", 0))
    if nan_producers > 0:
        failures.append(f"nan_producers={nan_producers} > 0")

    if not burst:
        failures.append("burst metrics missing")
    else:
        if not burst.get("consecutive", True):
            failures.append("burst frames not consecutive")
        luma_range = float(burst.get("luma_range", 0.0))
        if luma_range > spec.max_luma_range:
            failures.append(f"luma_range={luma_range:.3f} > max_luma_range={spec.max_luma_range:.3f}")
        even_odd = float(burst.get("even_odd", 0.0))
        if even_odd > spec.max_even_odd:
            failures.append(f"even_odd={even_odd:.3f} > max_even_odd={spec.max_even_odd:.3f}")
        tmae = float(burst.get("tmae", 0.0))
        if tmae > spec.max_tmae:
            failures.append(f"tmae={tmae:.3f} > max_tmae={spec.max_tmae:.3f}")

    dm_free_mib = int(status.get("dm_free_mib", 0))
    if dm_free_mib < spec.min_dm_free_mib:
        failures.append(f"dm_free_mib={dm_free_mib} < min_dm_free_mib={spec.min_dm_free_mib}")

    cap = result.get("mframe_capture")
    if isinstance(cap, dict) and cap.get("requested") and not cap.get("ok"):
        failures.append(f"mframe_capture failed: {cap.get('error', 'unknown')}")

    return failures


def render_scorecard_md(report: Dict[str, Any]) -> str:
    """Render matrix_scorecard.md from a matrix_report dict."""
    meta = report.get("meta", {})
    results = report.get("workloads", [])
    passed = sum(1 for r in results if r.get("passed"))
    total = len(results)
    mode = "COLD-CACHE" if report.get("cold_cache") else "WARM"
    overall = "PASS" if report.get("passed") else "FAIL"

    lines = [
        f"# PS5 Fat/Slim Hardware Matrix Scorecard — {overall}",
        "",
        f"- **Timestamp:** `{report.get('timestamp', '')}`",
        f"- **Host:** `{report.get('host', '')}`",
        f"- **Mode:** `{mode}` (`PS5 FAT/SLIM -2G 145%`)",
        f"- **Manifest:** `{meta.get('manifest_path', '')}`",
        f"- **Passed:** `{passed}/{total}`",
        "",
        "| Workload | Status | FPS | 1% Low | p99 ms | Drops | Main RT | NaN | Luma Rng | Even/Odd | tMAE | DM Free MiB |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]

    for r in results:
        fs = r.get("frame_stats") or {}
        pd = r.get("pass_dump") or {}
        burst = r.get("burst") or {}
        st = r.get("status") or {}
        badge = "PASS" if r.get("passed") else "FAIL"
        rt_str = f"{pd.get('main_rt_w', 0)}x{pd.get('main_rt_h', 0)}"
        lines.append(
            f"| `{r.get('id', '?')}` | {badge} | "
            f"{float(fs.get('avg_fps', 0.0)):.2f} | "
            f"{float(fs.get('low_1pct_fps', 0.0)):.2f} | "
            f"{float(fs.get('p99_ms', 0.0)):.2f} | "
            f"{int(fs.get('drops', 0))} | "
            f"`{rt_str}` | "
            f"{int(pd.get('nan_producers', 0))} | "
            f"{float(burst.get('luma_range', 0.0)):.3f} | "
            f"{float(burst.get('even_odd', 0.0)):.3f} | "
            f"{float(burst.get('tmae', 0.0)):.3f} | "
            f"{int(st.get('dm_free_mib', 0))} |"
        )

    if any(r.get("cold_report") for r in results):
        lines.extend([
            "",
            "## Cold-Cache Compile Telemetry",
            "",
            "| Workload | Stall ms | SASS gfx ms | GPL VS ms | GPL FS ms | ACO CS ms | ACO mesh ms | Deferred Draws |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in results:
            cr = r.get("cold_report")
            if not cr:
                continue
            lines.append(
                f"| `{r.get('id', '?')}` | "
                f"{float(cr.get('compile_stall_ms', 0.0)):.1f} | "
                f"{float(cr.get('sass_gfx_ms', 0.0)):.1f} | "
                f"{float(cr.get('gpl_vs_ms', 0.0)):.1f} | "
                f"{float(cr.get('gpl_fs_ms', 0.0)):.1f} | "
                f"{float(cr.get('aco_cs_ms', 0.0)):.1f} | "
                f"{float(cr.get('aco_mesh_ms', 0.0)):.1f} | "
                f"{int(cr.get('async_deferred_draws', 0))} |"
            )

    failed_rows = [r for r in results if not r.get("passed")]
    if failed_rows:
        lines.extend(["", "## Failures", ""])
        for r in failed_rows:
            reasons = "; ".join(r.get("failures") or ["unknown failure"])
            lines.append(f"- **`{r.get('id', '?')}`:** {reasons}")

    cleanup_issues = [r for r in results if r.get("cleanup_errors")]
    if cleanup_issues:
        lines.extend(["", "## Cleanup Warnings", ""])
        for r in cleanup_issues:
            lines.append(f"- **`{r.get('id', '?')}`:** {'; '.join(r['cleanup_errors'])}")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Console Transport Layer (Injectable for Unit Tests)
# ---------------------------------------------------------------------------

class ConsoleTransport:
    """Real PS5 FTP + ps5vkctl + TCP :6546 transport (never calls FTP NLST)."""

    def __init__(
        self,
        host: str,
        debug_port: int = DEFAULT_DEBUG_PORT,
        ftp_port: int = DEFAULT_FTP_PORT,
        ctl_port: int = DEFAULT_CTL_PORT,
        title_id: str = DEFAULT_TITLE_ID,
        launch_cmd_template: str = "",
    ):
        self.host = host
        self.debug_port = debug_port
        self.ftp_port = ftp_port
        self.ctl_port = ctl_port
        self.title_id = title_id
        self.launch_cmd_template = launch_cmd_template

    def upload_launch_txt(self, rom: str, remote_path: str = DEFAULT_LAUNCH_PATH) -> None:
        payload = (rom.strip() + "\n").encode("utf-8")
        with ftplib.FTP() as ftp:
            ftp.connect(self.host, self.ftp_port, timeout=15.0)
            ftp.login()
            ftp.storbinary(f"STOR {remote_path}", io.BytesIO(payload))

    def delete_launch_txt(self, remote_path: str = DEFAULT_LAUNCH_PATH) -> None:
        with ftplib.FTP() as ftp:
            ftp.connect(self.host, self.ftp_port, timeout=15.0)
            ftp.login()
            try:
                resp = ftp.sendcmd(f"DELE {remote_path}")
                if not (resp.startswith("250") or resp.startswith("226")):
                    raise RuntimeError(f"DELE {remote_path}: {resp}")
            except ftplib.error_reply as exc:
                # PS5 FTP server replies '226 File deleted' on DELE.
                if not str(exc).startswith("226"):
                    raise
            except ftplib.error_perm as exc:
                if not str(exc).startswith("550"):
                    raise

    def ps5vkctl(self, command: str, timeout: float = 60.0) -> str:
        with socket.create_connection((self.host, self.ctl_port), timeout=timeout) as sock:
            sock.settimeout(timeout)
            sock.sendall(command.encode("ascii") + b"\n")
            pending = b""
            while b"\n" not in pending:
                chunk = sock.recv(256)
                if not chunk:
                    break
                pending += chunk
        return pending.decode("ascii", "replace").strip()

    def launch_title(self, spec: WorkloadSpec) -> str:
        if self.launch_cmd_template:
            cmd = self.launch_cmd_template.format(
                host=self.host, title_id=self.title_id, rom=spec.rom, id=spec.id
            )
            res = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
            if res.returncode != 0:
                raise RuntimeError(f"custom launch command failed ({res.returncode}): {res.stderr.strip()}")
            return res.stdout.strip()
        # Close any stale instance first.
        procs = self.ps5vkctl("procs", timeout=20.0)
        if self.title_id in procs or (" count=0 " not in f" {procs} " and "count=" in procs):
            try:
                self.ps5vkctl(f"kill {self.title_id}", timeout=30.0)
                time.sleep(1.5)
            except OSError:
                pass
        return self.ps5vkctl(f"launch {self.title_id}", timeout=120.0)

    def kill_title(self) -> None:
        try:
            self.ps5vkctl(f"kill {self.title_id}", timeout=30.0)
        except OSError:
            pass

    def send_cmd(self, cmd: str, timeout: float = 20.0) -> Tuple[str, Any]:
        return debug_client.send_cmd(self.host, self.debug_port, cmd, timeout=timeout)

    def wait_for_debug_server(self, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                kind, reply = self.send_cmd("ping", timeout=3.0)
                if kind == "text" and "pong" in reply.lower():
                    return True
            except (OSError, RuntimeError):
                pass
            time.sleep(1.0)
        return False

    def engage_ps5_fat(self) -> Dict[str, Any]:
        return hot_lab.hot_ps5_fat("on", self.host, self.debug_port)

    def clear_caches(self) -> Dict[str, Any]:
        return hot_lab.hot_clear_caches(self.host, self.ftp_port)

    def soft_restart(self) -> Dict[str, Any]:
        return hot_lab.wait_for_soft_restart(self.host, self.debug_port)

    def cold_report(self) -> Dict[str, Any]:
        return hot_lab.hot_cold_report(self.host, self.debug_port)

    def capture_mframe_bank(self, capture_id: str) -> Dict[str, Any]:
        bank_script = TOOLS_DIR / "mframe_bank.py"
        if not bank_script.is_file():
            return {"requested": True, "id": capture_id, "ok": False, "error": "tools/mframe_bank.py not found"}
        cmd = [
            sys.executable,
            str(bank_script),
            "capture",
            "--host", self.host,
            "--port", str(self.debug_port),
            "--id", capture_id,
        ]
        res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=390)
        return {
            "requested": True,
            "id": capture_id,
            "ok": res.returncode == 0,
            "returncode": res.returncode,
            "stdout": res.stdout.strip(),
            "error": res.stderr.strip() if res.returncode != 0 else "",
        }


# ---------------------------------------------------------------------------
# Matrix Execution Orchestrator
# ---------------------------------------------------------------------------

def run_single_workload(
    spec: WorkloadSpec,
    transport: Any,
    out_dir: Path,
    *,
    cold_cache: bool = False,
    capture_bank: bool = False,
    overlay_exclude: Tuple[int, int, int, int] = DEFAULT_OVERLAY_EXCLUDE,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Dict[str, Any]:
    """Execute one workload end-to-end with guaranteed cleanup in finally."""
    started = time.monotonic()
    result: Dict[str, Any] = {
        "id": spec.id,
        "rom": spec.rom,
        "tags": list(spec.tags),
        "cold_cache": cold_cache,
        "passed": False,
        "failures": [],
        "cleanup_errors": [],
        "thresholds": {
            "min_rt_w": spec.min_rt_w,
            "min_rt_h": spec.min_rt_h,
            "expect_fps": spec.expect_fps,
            "max_p99_ms": spec.max_p99_ms,
            "max_luma_range": spec.max_luma_range,
            "max_even_odd": spec.max_even_odd,
            "max_tmae": spec.max_tmae,
            "min_dm_free_mib": spec.min_dm_free_mib,
        },
    }
    launched = False
    try:
        # 1. Upload /data/mariachii/launch.txt via FTP STOR (never NLST).
        transport.upload_launch_txt(spec.rom, DEFAULT_LAUNCH_PATH)
        # 2. Launch PPSA99021 via ps5vkctl (or custom launch command).
        transport.launch_title(spec)
        launched = True
        # 3. Wait for live TCP :6546 debug server.
        if not transport.wait_for_debug_server(spec.connect_timeout_s):
            raise RuntimeError(f"debug server :6546 did not respond within {spec.connect_timeout_s:.0f}s")
        # 4. Immediately engage PS5 Fat/Slim Hardware Simulator (-2G 145%).
        result["ps5_fat"] = transport.engage_ps5_fat()
        # 5. Optionally wipe caches + soft-restart for true cold-cache acceptance.
        if cold_cache:
            result["clear_caches"] = transport.clear_caches()
            result["soft_restart"] = transport.soft_restart()
            # Re-verify simulator remained active after restart.
            result["ps5_fat"] = transport.engage_ps5_fat()

        if spec.boot_wait_s > 0:
            sleep_fn(spec.boot_wait_s)

        # 6. Reset frame_stats and drive scripted gameplay inputs.
        transport.send_cmd("frame_stats reset", timeout=15.0)
        for step in spec.gameplay_inputs:
            for action in parse_gameplay_step(step):
                if action[0] == "sleep":
                    if action[1] > 0:
                        sleep_fn(action[1] / 1000.0)
                else:
                    _, wire, hold_ms = action
                    transport.send_cmd(wire, timeout=15.0)
                    if hold_ms > 0:
                        sleep_fn(hold_ms / 1000.0)
        if spec.measure_wait_s > 0:
            sleep_fn(spec.measure_wait_s)

        # 7. Collect telemetry, pass_dump, 16-frame burst, and optional cold-report.
        _, st_text = transport.send_cmd("status", timeout=15.0)
        result["status"] = json.loads(st_text)

        _, fs_text = transport.send_cmd("frame_stats dump", timeout=15.0)
        result["frame_stats"] = extract_frame_stats_metrics(json.loads(fs_text))

        _, pd_text = transport.send_cmd("pass_dump", timeout=30.0)
        result["pass_dump"] = parse_pass_dump(pd_text)

        kind, burst_data = transport.send_cmd(f"burst {spec.burst_count}", timeout=30.0)
        if kind != "bin":
            raise RuntimeError("expected binary payload for burst capture")
        frame_ids, frames = decode_burst_payload(burst_data, spec.burst_count)
        burst_dir = out_dir / "bursts" / spec.id
        save_burst_frames(frames, frame_ids, burst_dir)
        result["burst"] = compute_burst_metrics(frames, frame_ids, overlay_exclude=overlay_exclude)
        result["burst_dir"] = str(burst_dir)

        if cold_cache:
            result["cold_report"] = transport.cold_report()

        # 8. Optional Layer 3 golden .mframe capture.
        if capture_bank and spec.capture_mframe_id:
            result["mframe_capture"] = transport.capture_mframe_bank(spec.capture_mframe_id)
    except Exception as exc:
        result["error"] = str(exc)
    finally:
        # Release any held button, quit cleanly, kill fallback, and ALWAYS delete launch.txt.
        if launched:
            try:
                transport.send_cmd("pad NONE 0", timeout=3.0)
            except Exception:
                pass
            try:
                transport.send_cmd("quit", timeout=5.0)
                sleep_fn(1.0)
            except Exception:
                pass
            try:
                transport.kill_title()
            except Exception as exc:
                result["cleanup_errors"].append(f"kill_title: {exc}")
        try:
            transport.delete_launch_txt(DEFAULT_LAUNCH_PATH)
        except Exception as exc:
            result["cleanup_errors"].append(f"delete_launch_txt: {exc}")

    result["duration_s"] = round(time.monotonic() - started, 2)
    result["failures"] = evaluate_workload_gates(spec, result)
    result["passed"] = len(result["failures"]) == 0
    return result


def run_matrix(
    specs: Sequence[WorkloadSpec],
    meta: Dict[str, Any],
    transport: Any,
    out_dir: Path,
    *,
    host: str,
    manifest_path: Path,
    cold_cache: bool = False,
    capture_bank: bool = False,
    overlay_exclude: Tuple[int, int, int, int] = DEFAULT_OVERLAY_EXCLUDE,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    old_sigint = signal.getsignal(signal.SIGINT)
    old_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_signal(signum, _frame):
        raise _MatrixInterrupted(f"matrix interrupted by signal {signum}")

    results: List[Dict[str, Any]] = []
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    try:
        for spec in specs:
            print(f"[matrix] Running {spec.id} ({spec.rom})...", flush=True)
            res = run_single_workload(
                spec,
                transport,
                out_dir,
                cold_cache=cold_cache,
                capture_bank=capture_bank,
                overlay_exclude=overlay_exclude,
                sleep_fn=sleep_fn,
            )
            results.append(res)
            verdict = "PASS" if res["passed"] else f"FAIL ({'; '.join(res['failures'])})"
            print(f"[matrix] {spec.id}: {verdict} [{res['duration_s']:.1f}s]", flush=True)
    except _MatrixInterrupted as exc:
        print(f"[matrix] Interrupted: {exc}", file=sys.stderr, flush=True)
    finally:
        signal.signal(signal.SIGINT, old_sigint)
        signal.signal(signal.SIGTERM, old_sigterm)

    all_passed = len(results) == len(specs) and all(r["passed"] for r in results)
    report: Dict[str, Any] = {
        "schema_version": 1,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host": host,
        "cold_cache": cold_cache,
        "capture_bank": capture_bank,
        "overlay_exclude": list(overlay_exclude),
        "passed": all_passed,
        "meta": {
            "manifest_path": str(manifest_path),
            "title_id": meta.get("title_id", DEFAULT_TITLE_ID),
            "expected_count": len(specs),
            "completed_count": len(results),
        },
        "workloads": results,
    }

    report_path = out_dir / "matrix_report.json"
    scorecard_path = out_dir / "matrix_scorecard.md"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    scorecard_md = render_scorecard_md(report)
    scorecard_path.write_text(scorecard_md, encoding="utf-8")
    print("\n" + scorecard_md, flush=True)
    print(f"[matrix] Wrote {report_path} and {scorecard_path}", flush=True)
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Layer 4 unattended PS5 Fat/Slim hardware matrix runner for PS5_Mariachii"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_init = sub.add_parser("init-manifest", help="write a generic example matrix manifest JSON")
    sp_init.add_argument("--manifest", type=Path, default=None)
    sp_init.add_argument("--force", action="store_true", help="overwrite existing manifest")

    sp_run = sub.add_parser("run", help="run selected workloads under PS5 Fat/Slim simulation")
    sp_run.add_argument("--manifest", type=Path, default=None)
    sp_run.add_argument("--host", default=DEFAULT_HOST)
    sp_run.add_argument("--port", type=int, default=DEFAULT_DEBUG_PORT)
    sp_run.add_argument("--ftp-port", type=int, default=DEFAULT_FTP_PORT)
    sp_run.add_argument("--ctl-port", type=int, default=DEFAULT_CTL_PORT)
    sp_run.add_argument("--title-id", default=None)
    sp_run.add_argument("--filter", dest="glob_filter", default=None, help="glob match on workload id")
    sp_run.add_argument("--tag", default=None, help="require tag in workload tags")
    sp_run.add_argument("--cold-cache", action="store_true", help="clear caches + soft-restart and capture cold-report")
    sp_run.add_argument("--capture-bank", action="store_true", help="invoke tools/mframe_bank.py capture when configured")
    sp_run.add_argument("--out-dir", type=Path, default=None)
    sp_run.add_argument(
        "--overlay-exclude", type=int, nargs=4, metavar=("X", "Y", "W", "H"), default=None,
        help="rectangle excluded from burst metrics (default: manifest value or 0 0 170 95)",
    )
    sp_run.add_argument(
        "--launch-cmd", default="",
        help="optional shell launch template with {host}, {title_id}, {rom}, {id}",
    )
    sp_run.add_argument("--dry-run", action="store_true", help="validate manifest and print execution plan only")

    sp_rep = sub.add_parser("report", help="render Markdown scorecard from a saved matrix_report.json")
    sp_rep.add_argument("report_json", type=Path)
    sp_rep.add_argument("--out", type=Path, default=None)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.cmd == "init-manifest":
        path = args.manifest or default_manifest_path()
        if path.exists() and not args.force:
            print(f"error: {path} already exists (pass --force to overwrite)", file=sys.stderr)
            return 2
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        path.write_text(json.dumps(example_manifest(), indent=2) + "\n", encoding="utf-8")
        print(f"Wrote generic example manifest to {path}")
        return 0

    if args.cmd == "report":
        report = json.loads(args.report_json.read_text(encoding="utf-8"))
        md = render_scorecard_md(report)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(md, encoding="utf-8")
        sys.stdout.write(md)
        return 0

    # args.cmd == "run"
    manifest_path = args.manifest or default_manifest_path()
    if not manifest_path.is_file():
        print(
            f"error: manifest not found at {manifest_path} (run `init-manifest` first)",
            file=sys.stderr,
        )
        return 2
    specs, meta = load_manifest(manifest_path)
    selected = filter_workloads(specs, glob_pattern=args.glob_filter, tag=args.tag)
    if not selected:
        print(
            f"error: no workloads matched filter={args.glob_filter!r} tag={args.tag!r}",
            file=sys.stderr,
        )
        return 2

    out_dir = args.out_dir or default_out_dir()
    overlay_exclude = (
        tuple(args.overlay_exclude) if args.overlay_exclude is not None else meta["overlay_exclude"]
    )
    title_id = args.title_id or meta["title_id"]

    if args.dry_run:
        plan = {
            "dry_run": True,
            "host": args.host,
            "title_id": title_id,
            "manifest": str(manifest_path),
            "out_dir": str(out_dir),
            "cold_cache": bool(args.cold_cache),
            "capture_bank": bool(args.capture_bank),
            "overlay_exclude": list(overlay_exclude),
            "workloads": [
                {
                    "id": s.id,
                    "rom": s.rom,
                    "tags": s.tags,
                    "min_rt": f"{s.min_rt_w}x{s.min_rt_h}",
                    "expect_fps": s.expect_fps,
                    "max_p99_ms": s.max_p99_ms,
                    "max_luma_range": s.max_luma_range,
                    "max_even_odd": s.max_even_odd,
                    "max_tmae": s.max_tmae,
                    "min_dm_free_mib": s.min_dm_free_mib,
                    "capture_mframe_id": s.capture_mframe_id,
                }
                for s in selected
            ],
        }
        print(json.dumps(plan, indent=2))
        return 0

    transport = ConsoleTransport(
        host=args.host,
        debug_port=args.port,
        ftp_port=args.ftp_port,
        ctl_port=args.ctl_port,
        title_id=title_id,
        launch_cmd_template=args.launch_cmd,
    )
    report = run_matrix(
        selected,
        meta,
        transport,
        out_dir,
        host=args.host,
        manifest_path=manifest_path,
        cold_cache=bool(args.cold_cache),
        capture_bank=bool(args.capture_bank),
        overlay_exclude=overlay_exclude,
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
