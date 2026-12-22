#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
# Deploy the staged title and run it on the PS5 console via PS5_Vulkan's control payload.
#   PS5_HOST=192.168.50.115 tools/run.sh NAME [TIMEOUT_SECONDS]
set -uo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
name=${1:-phase0}
seconds=${2:-60}
vulkan="$root/../PS5_Vulkan"
cd "$root"
runs=${MARIACHII_RUN_DIR:-build/runs}
mkdir -p "$runs" || exit 1

title_id=$(python3 -B tools/package_homebrew.py --title-id) || exit 1
cmp platform/ps5/sce_sys/param.json "dist/$title_id/sce_sys/param.json" || exit 1
python3 "$vulkan/tools/deploy-title-folder.py" --always eboot.bin --always sce_sys/param.json "dist/$title_id" | tail -3 || exit 1

elf="build/ps5/bin/link/llvm-pie.elf"
if [[ -f "build/ps5-pgo-use/bin/link/llvm-pie.elf" && ( ! -f "$elf" || "build/ps5-pgo-use/bin/link/llvm-pie.elf" -nt "$elf" ) ]]; then
    elf="build/ps5-pgo-use/bin/link/llvm-pie.elf"
fi
python3 - "$vulkan/tools" "$title_id" "$seconds" "$runs/$name.log" "$elf" \
    > "$runs/$name.out" 2>&1 <<'PY'
import importlib.util, sys
tools, title, seconds, output, elf = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], sys.argv[5]
sys.path.insert(0, tools)
spec = importlib.util.spec_from_file_location("run_title", f"{tools}/run-title.py")
run_title = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_title)

run_title.run_title(
    title,
    r"\[Mariachii\] (exit status|PHASE[0-9]+ COMPLETE)|CRASH|Unhandled",
    seconds,
    output,
    (),
    r"\[Mariachii\]|CRITICAL|PASS|FAIL|crash|fault",
    elf,
    exit_grace=15.0,
)
PY
result=$?
cat "$runs/$name.out"
exit "$result"
