#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Reproducible Switch 2 (.nro) homebrew builder using the open-source
# ounce-devkit toolchain (devkitA64 + libounce + OunceVK + glslangValidator).
#
# Usage:
#   ./tools/build_ounce_roms.sh [target_name ...]
#   ./tools/build_ounce_roms.sh --dump-headers /tmp/ounce_headers
#
# Outputs compiled .nro binaries into ${OUT_DIR:-build-host/ounce_roms}.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUNCE_DEVKIT_DIR="${OUNCE_DEVKIT_DIR:-${HOME}/Desktop/Switch2_Tools/ounce-devkit-main}"
OUNCE_IMAGE="${OUNCE_IMAGE:-ounce-devkit}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/build-host/ounce_roms}"
WORK_DIR="${OUT_DIR}/.work"

ensure_toolchain() {
    if [[ -d "${DEVKITPRO:-/opt/devkitpro}/libounce" ]]; then
        return 0
    fi
    if ! command -v docker >/dev/null 2>&1; then
        echo "build_ounce_roms.sh: neither /opt/devkitpro/libounce nor docker is available" >&2
        exit 1
    fi
    if ! docker image inspect "${OUNCE_IMAGE}" >/dev/null 2>&1; then
        if [[ ! -f "${OUNCE_DEVKIT_DIR}/Dockerfile" ]]; then
            echo "build_ounce_roms.sh: missing Dockerfile at ${OUNCE_DEVKIT_DIR}" >&2
            exit 1
        fi
        echo "==> Building Docker image '${OUNCE_IMAGE}' from ${OUNCE_DEVKIT_DIR}..."
        docker build -t "${OUNCE_IMAGE}" "${OUNCE_DEVKIT_DIR}"
    fi
}

run_in_toolchain() {
    local mount_dir="$1"
    shift
    if [[ -d "${DEVKITPRO:-/opt/devkitpro}/libounce" ]]; then
        (
            export DEVKITPRO="${DEVKITPRO:-/opt/devkitpro}"
            cd "${mount_dir}"
            "$@"
        )
    else
        docker run --rm \
            -u "$(id -u):$(id -g)" \
            -e DEVKITPRO=/opt/devkitpro \
            -v "${mount_dir}:/work" \
            -w /work \
            "${OUNCE_IMAGE}" \
            "$@"
    fi
}

if [[ "${1:-}" == "--dump-headers" ]]; then
    DEST="${2:-/tmp/ounce_headers}"
    ensure_toolchain
    mkdir -p "${DEST}"
    if [[ -d "${DEVKITPRO:-/opt/devkitpro}/libounce" ]]; then
        cp -a "${DEVKITPRO:-/opt/devkitpro}/libounce/include" "${DEST}/libounce_include"
        cp -a "${DEVKITPRO:-/opt/devkitpro}/portlibs/switch2/include" "${DEST}/ouncevk_include"
    else
        docker run --rm -u "$(id -u):$(id -g)" -v "${DEST}:/out" "${OUNCE_IMAGE}" sh -c '
            cp -a /opt/devkitpro/libounce/include /out/libounce_include
            cp -a /opt/devkitpro/portlibs/switch2/include /out/ouncevk_include
        '
    fi
    echo "==> Exported open-source libounce & OunceVK headers to ${DEST}"
    exit 0
fi

ensure_toolchain
mkdir -p "${OUT_DIR}" "${WORK_DIR}"

FILTER=("$@")
want_target() {
    local name="$1"
    if [[ ${#FILTER[@]} -eq 0 ]]; then
        return 0
    fi
    for f in "${FILTER[@]}"; do
        if [[ "${f}" == "${name}" ]]; then
            return 0
        fi
    done
    return 1
}

TARGETS=()

# 1. Upstream MIT ounce-devkit example programs (vulkan-clear, gles-triangle)
for ex in vulkan-clear gles-triangle; do
    if want_target "${ex}" && [[ -d "${OUNCE_DEVKIT_DIR}/examples/${ex}" ]]; then
        mkdir -p "${WORK_DIR}/${ex}"
        cp -a "${OUNCE_DEVKIT_DIR}/examples/${ex}/." "${WORK_DIR}/${ex}/"
        TARGETS+=("${ex}")
    fi
done

# 2. First-party Mariachii open-source Switch 2 test & benchmark ROMs (tests/ounce/*)
if [[ -d "${REPO_ROOT}/tests/ounce" ]]; then
    for proj in "${REPO_ROOT}/tests/ounce"/*; do
        [[ -d "${proj}" && -f "${proj}/Makefile" ]] || continue
        name="$(basename "${proj}")"
        if want_target "${name}"; then
            mkdir -p "${WORK_DIR}/${name}"
            cp -a "${proj}/." "${WORK_DIR}/${name}/"
            TARGETS+=("${name}")
        fi
    done
fi

if [[ ${#TARGETS[@]} -eq 0 ]]; then
    echo "build_ounce_roms.sh: no matching targets found" >&2
    exit 1
fi

BUILD_SCRIPT="set -eu; JOBS=\$(nproc);"
for t in "${TARGETS[@]}"; do
    BUILD_SCRIPT+=" echo '==> [ounce-devkit] Building ${t}.nro...'; make -C '${t}' -j\"\${JOBS}\";"
done

run_in_toolchain "${WORK_DIR}" sh -c "${BUILD_SCRIPT}"

for t in "${TARGETS[@]}"; do
    nro_src="$(find "${WORK_DIR}/${t}" -maxdepth 1 -name '*.nro' | head -n 1)"
    if [[ -z "${nro_src}" ]]; then
        echo "build_ounce_roms.sh: ERROR: ${t} did not produce a .nro binary" >&2
        exit 1
    fi
    cp -f "${nro_src}" "${OUT_DIR}/$(basename "${nro_src}")"
    elf_src="$(find "${WORK_DIR}/${t}" -maxdepth 1 -name '*.elf' | head -n 1 || true)"
    if [[ -n "${elf_src}" ]]; then
        cp -f "${elf_src}" "${OUT_DIR}/$(basename "${elf_src}")"
    fi
done

echo "==> Built Switch 2 NRO binaries in ${OUT_DIR}:"
ls -lh "${OUT_DIR}"/*.nro
