#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Layer 1B wrapper for the private SM86/SM53 shader corpus sweep tool."""
import argparse
import datetime
import ftplib
import json
import os
import shutil
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_QA_DIR = os.environ.get("MARIACHII_QA_DIR", os.path.expanduser("~/.local/share/mariachii-qa"))
DEFAULT_CORPUS_DIR = os.path.join(DEFAULT_QA_DIR, "shader_corpus")
DEFAULT_BANK_DIR = os.path.join(DEFAULT_QA_DIR, "mframe_bank")
DEFAULT_BIN = os.environ.get(
    "MARIACHII_SHADER_SWEEP_BIN",
    os.path.join(REPO_ROOT, "build-host", "mariachii-shader-sweep"),
)

DEFAULT_VK_ENV = {
    "VK_LOADER_LAYERS_DISABLE": "VK_LAYER_DUAL3080_offload",
    "MESA_VK_DEVICE_SELECT": "pci:0000:2e:00.0",
    "VK_INSTANCE_LAYERS": "VK_LAYER_KHRONOS_validation",
}

REMOTE_CACHE_DIR = "/data/mariachii/spirv_cache"
REMOTE_CACHE_FILES = ("sw2_spirv_v6.bin", "sw2_spirv_v6.idx")


def ensure_corpus_layout(corpus_dir):
    for sub in ("blobs", "ps5_cache", "reports"):
        os.makedirs(os.path.join(corpus_dir, sub), exist_ok=True)
    idx_path = os.path.join(corpus_dir, "index.json")
    if not os.path.exists(idx_path):
        data = {
            "version": 1,
            "updated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "shader_count": 0,
            "stage_counts": {},
            "origins": [],
            "entries": [],
        }
        with open(idx_path, "w", encoding="utf-8") as fp:
            json.dump(data, fp, indent=2)
            fp.write("\n")


def build_vk_env(base_env=None):
    env = dict(os.environ if base_env is None else base_env)
    for k, v in DEFAULT_VK_ENV.items():
        env.setdefault(k, v)
    return env


def run_sweep_bin(args, use_vk_env=False):
    env = build_vk_env() if use_vk_env else None
    proc = subprocess.run(args, env=env, check=False)
    return proc.returncode


def check_binary(bin_path):
    if not (os.path.isfile(bin_path) and os.access(bin_path, os.X_OK)):
        print(f"error: shader sweep binary not found or not executable: {bin_path}", file=sys.stderr)
        return False
    return True


def cmd_init(args):
    ensure_corpus_layout(args.corpus)
    print(f"Initialized shader corpus at {args.corpus}")
    return 0


def cmd_harvest_mframe(args):
    if not check_binary(args.bin):
        return 2
    if not os.path.isfile(args.mframe):
        print(f"error: .mframe file not found: {args.mframe}", file=sys.stderr)
        return 2
    ensure_corpus_layout(args.corpus)
    cmd = [args.bin, "--harvest-mframe", args.mframe, "--corpus", args.corpus]
    if args.origin:
        cmd.extend(["--origin", args.origin])
    return run_sweep_bin(cmd)


def discover_mframes(bank_dir):
    found = []
    for root, _dirs, files in os.walk(bank_dir):
        for name in files:
            if name.endswith(".mframe"):
                found.append(os.path.join(root, name))
    found.sort()
    return found


def cmd_harvest(args):
    if not args.from_bank:
        print("error: specify --from-bank (or use harvest-mframe <path.mframe>)", file=sys.stderr)
        return 2
    if not check_binary(args.bin):
        return 2
    if not os.path.isdir(args.bank):
        print(f"error: frame bank directory not found: {args.bank}", file=sys.stderr)
        return 2
    ensure_corpus_layout(args.corpus)
    mframes = discover_mframes(args.bank)
    if not mframes:
        print(f"No .mframe files found under {args.bank}")
        return 0
    failures = 0
    for mf in mframes:
        rel = os.path.relpath(mf, args.bank)
        origin = f"{args.origin}:{rel}" if args.origin else rel
        cmd = [args.bin, "--harvest-mframe", mf, "--corpus", args.corpus, "--origin", origin]
        rc = run_sweep_bin(cmd)
        if rc != 0:
            failures += 1
            print(f"warning: harvest failed (rc={rc}) for {mf}", file=sys.stderr)
    print(f"Harvested {len(mframes) - failures}/{len(mframes)} .mframe captures from {args.bank}")
    return 0 if failures == 0 else 1


def pull_ps5_cache_files(host, port, dest_dir, timeout=30):
    os.makedirs(dest_dir, exist_ok=True)
    ftp = ftplib.FTP()
    try:
        ftp.connect(host, port, timeout=timeout)
        ftp.login()
        pulled = []
        # Always use exact-path RETR; PS5 FTP rejects NLST with 502.
        for fname in REMOTE_CACHE_FILES:
            remote_path = f"{REMOTE_CACHE_DIR}/{fname}"
            local_path = os.path.join(dest_dir, fname)
            tmp_path = local_path + ".tmp"
            with open(tmp_path, "wb") as fp:
                ftp.retrbinary(f"RETR {remote_path}", fp.write)
            os.replace(tmp_path, local_path)
            pulled.append(local_path)
        return pulled
    finally:
        try:
            ftp.quit()
        except Exception:
            try:
                ftp.close()
            except Exception:
                pass


def cmd_harvest_ps5_cache(args):
    if not check_binary(args.bin):
        return 2
    ensure_corpus_layout(args.corpus)
    cache_dir = os.path.join(args.corpus, "ps5_cache")
    if not args.host:
        if __package__:
            from .hot_lab import DEFAULT_HOST
        else:
            from hot_lab import DEFAULT_HOST
        args.host = DEFAULT_HOST
    pulled = pull_ps5_cache_files(args.host, args.port, cache_dir)
    bin_path, idx_path = pulled[0], pulled[1]
    report_path = args.json_out or os.path.join(args.corpus, "reports", "ps5_cache_validate.json")
    cmd = [args.bin, "--validate-spirv-cache", bin_path, idx_path, "--json-out", report_path]
    if args.jobs:
        cmd.extend(["--jobs", str(args.jobs)])
    return run_sweep_bin(cmd)


def cmd_sweep(args):
    if not check_binary(args.bin):
        return 2
    ensure_corpus_layout(args.corpus)
    report_path = args.json_out or os.path.join(args.corpus, "reports", "latest.json")
    default_baseline = os.path.join(args.corpus, "baseline.json")
    baseline_path = args.baseline
    if not baseline_path and not args.no_baseline and os.path.isfile(default_baseline):
        baseline_path = default_baseline

    cmd = [
        args.bin,
        "--corpus", args.corpus,
        "--stage", args.stage,
        "--json-out", report_path,
    ]
    if args.jobs:
        cmd.extend(["--jobs", str(args.jobs)])
    if args.vk_compile:
        cmd.append("--vk-compile")
    if baseline_path:
        cmd.extend(["--baseline", baseline_path])
    if args.strict:
        cmd.append("--strict")

    rc = run_sweep_bin(cmd, use_vk_env=args.vk_compile)
    if args.update_baseline:
        if rc == 0 and os.path.isfile(report_path):
            shutil.copyfile(report_path, default_baseline)
            print(f"Updated baseline: {default_baseline}")
        else:
            print(f"warning: refusing to update baseline after non-zero exit ({rc})", file=sys.stderr)
    return rc


def cmd_status(args):
    print(f"Corpus: {args.corpus}")
    idx_path = os.path.join(args.corpus, "index.json")
    if not os.path.isfile(idx_path):
        print("  status: not initialized")
        return 0
    with open(idx_path, "r", encoding="utf-8") as fp:
        idx = json.load(fp)
    print(f"  shaders: {idx.get('shader_count', 0)}")
    print(f"  updated: {idx.get('updated_utc', 'unknown')}")
    stage_counts = idx.get("stage_counts", {})
    if stage_counts:
        summary = ", ".join(f"{k}={v}" for k, v in sorted(stage_counts.items()))
        print(f"  stages: {summary}")
    origins = idx.get("origins", [])
    print(f"  origins: {len(origins)}")
    baseline_path = os.path.join(args.corpus, "baseline.json")
    if os.path.isfile(baseline_path):
        with open(baseline_path, "r", encoding="utf-8") as fp:
            base = json.load(fp)
        print(
            f"  baseline: total={base.get('total', 0)} "
            f"compile_fail={base.get('compile_fail', 0)} "
            f"spirv_val_fail={base.get('spirv_val_fail', 0)} "
            f"vk_fail={base.get('vk_fail', 0)}"
        )
    else:
        print("  baseline: none")
    cache_dir = os.path.join(args.corpus, "ps5_cache")
    if os.path.isdir(cache_dir):
        sizes = []
        for fname in REMOTE_CACHE_FILES:
            p = os.path.join(cache_dir, fname)
            if os.path.isfile(p):
                sizes.append(f"{fname}={os.path.getsize(p)}B")
        if sizes:
            print(f"  ps5_cache: {', '.join(sizes)}")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description="Private SM86/SM53 shader corpus sweep tool")
    parser.add_argument("--corpus", default=DEFAULT_CORPUS_DIR, help="Path to shader corpus directory")
    parser.add_argument("--bin", default=DEFAULT_BIN, help="Path to mariachii-shader-sweep binary")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Create corpus directory layout")
    p_init.set_defaults(func=cmd_init)

    p_harv = sub.add_parser("harvest", help="Harvest .mframe captures into the corpus")
    p_harv.add_argument("--from-bank", action="store_true", help="Scan frame bank directory for .mframe files")
    p_harv.add_argument("--bank", default=DEFAULT_BANK_DIR, help="Frame bank directory path")
    p_harv.add_argument("--origin", default="", help="Optional origin tag prefix")
    p_harv.set_defaults(func=cmd_harvest)

    p_mf = sub.add_parser("harvest-mframe", help="Harvest one .mframe capture into the corpus")
    p_mf.add_argument("mframe", help="Path to .mframe file")
    p_mf.add_argument("--origin", default="", help="Optional origin tag")
    p_mf.set_defaults(func=cmd_harvest_mframe)

    p_ps5 = sub.add_parser("harvest-ps5-cache", help="Pull sw2_spirv_v6.{bin,idx} via FTP RETR and validate")
    p_ps5.add_argument("--host", help="Override the hot lab's PS5_HOST setting")
    p_ps5.add_argument("--port", type=int, default=int(os.environ.get("PS5_FTP_PORT", "2121")))
    p_ps5.add_argument("--jobs", type=int, default=0)
    p_ps5.add_argument("--json-out", default="")
    p_ps5.set_defaults(func=cmd_harvest_ps5_cache)

    p_sw = sub.add_parser("sweep", help="Compile and validate all shaders in the corpus")
    p_sw.add_argument("--vk-compile", action="store_true", help="Run headless Vulkan module/pipeline checks")
    p_sw.add_argument("--jobs", type=int, default=0, help="Worker thread count")
    p_sw.add_argument("--stage", default="all", choices=("all", "vs", "gs", "fs", "cs", "task", "mesh"))
    p_sw.add_argument("--baseline", default="", help="Override baseline JSON path")
    p_sw.add_argument("--no-baseline", action="store_true", help="Ignore existing baseline.json")
    p_sw.add_argument("--update-baseline", action="store_true", help="Save passing report as baseline.json")
    p_sw.add_argument("--strict", action="store_true", help="Exit non-zero on spirv-val or Vulkan failures")
    p_sw.add_argument("--json-out", default="", help="Output JSON report path")
    p_sw.set_defaults(func=cmd_sweep)

    p_st = sub.add_parser("status", help="Show shader corpus summary")
    p_st.set_defaults(func=cmd_status)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
