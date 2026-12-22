#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
title_id=$(python3 -B "$root/tools/package_homebrew.py" --title-id)
app="$root/dist/$title_id"

libs="$root/.."
public_build=${MARIACHII_PUBLIC_BUILD:-0}
if [[ -f "$root/sources/PS5_Mesa/meson.build" ]]; then
    libs="$root/sources"
    public_build=${MARIACHII_PUBLIC_BUILD:-1}
fi
export PS5_PAYLOAD_SDK="${PS5_PAYLOAD_SDK:-$libs/PS5_Lichii/.deps/native/ps5-payload-sdk}"
RADV_DIR="${MARIACHII_RADV_DIR:-$libs/PS5_Lichii/.deps/radv-release}"
PGO_RT_DIR="$libs/PS5_Lichii/.deps/ps5-profile-rt"
PGO_PROFILE="${MARIACHII_PGO_PROFILE:-$root/.deps/ps5-pgo/mariachii.profdata}"

if [[ ! -x "$PS5_PAYLOAD_SDK/bin/prospero-clang++" ]]; then
    echo "build.sh: PS5_PAYLOAD_SDK not found at $PS5_PAYLOAD_SDK" >&2
    exit 1
fi
if [[ ! -f "$RADV_DIR/lib/libvulkan_radeon.ps5.a" ]]; then
    echo "build.sh: RADV archive not found at $RADV_DIR/lib/libvulkan_radeon.ps5.a" >&2
    exit 1
fi

BUILD_DIR="$root/build/ps5"
PGO_CMAKE_ARGS=(-DMARIACHII_PGO_MODE=off -DMARIACHII_RADV_ARCHIVE="$RADV_DIR/lib/libvulkan_radeon.ps5.a")
media_prefix=${MARIACHII_FFMPEG_PREFIX:-$libs/PS5_Lichii/.deps/ps5-prefix}
if [[ "$public_build" == 1 ]]; then
    BUILD_DIR="$root/build/ps5-public"
    media_prefix=${MARIACHII_FFMPEG_PREFIX:-$root/build/media/install}
    if [[ ! -f "$media_prefix/lib/libavcodec.a" ]]; then
        echo "Prepare the editable media libraries with tools/build-media.sh --prepare and --build." >&2
        exit 2
    fi
    python3 -B "$root/tools/build_gpu_shaders.py" --check
elif [[ "$public_build" != 0 ]]; then
    echo "MARIACHII_PUBLIC_BUILD must be 0 or 1." >&2
    exit 2
elif [[ "${PS5_PGO:-}" == "gen" ]]; then
    BUILD_DIR="$root/build/ps5-pgo-gen"
    export PS5_PGO_RUNTIME="$PGO_RT_DIR/libclang_rt.profile_nosubmission.a"
    if [[ ! -f "$PS5_PGO_RUNTIME" ]]; then
        echo "build.sh: missing profile runtime $PS5_PGO_RUNTIME" >&2
        exit 2
    fi
    if [[ -f "$root/.deps/radv-pgo-use/lib/libvulkan_radeon.ps5.a" ]]; then
        PGO_CMAKE_ARGS=(-DMARIACHII_PGO_MODE=gen -DMARIACHII_RADV_ARCHIVE="$root/.deps/radv-pgo-use/lib/libvulkan_radeon.ps5.a")
    else
        PGO_CMAKE_ARGS=(-DMARIACHII_PGO_MODE=gen -DMARIACHII_RADV_ARCHIVE="$RADV_DIR/lib/libvulkan_radeon.ps5.a")
    fi
elif [[ -f "$PGO_PROFILE" && "${PS5_PGO:-}" != "off" ]]; then
    BUILD_DIR="$root/build/ps5-pgo-use"
    PGO_CMAKE_ARGS=(-DMARIACHII_PGO_MODE=use -DMARIACHII_PGO_PROFILE="$PGO_PROFILE")
    if [[ -f "$root/.deps/radv-pgo-use/lib/libvulkan_radeon.ps5.a" ]]; then
        PGO_CMAKE_ARGS+=(-DMARIACHII_RADV_ARCHIVE="$root/.deps/radv-pgo-use/lib/libvulkan_radeon.ps5.a")
    elif [[ -f "$libs/PS5_Lichii/.deps/radv-pgo-use/lib/libvulkan_radeon.ps5.a" ]]; then
        PGO_CMAKE_ARGS+=(-DMARIACHII_RADV_ARCHIVE="$libs/PS5_Lichii/.deps/radv-pgo-use/lib/libvulkan_radeon.ps5.a")
    else
        PGO_CMAKE_ARGS+=(-DMARIACHII_RADV_ARCHIVE="$RADV_DIR/lib/libvulkan_radeon.ps5.a")
    fi
    if [[ -f "$BUILD_DIR/bin/mariachii-ps5" && "$PGO_PROFILE" -nt "$BUILD_DIR/bin/mariachii-ps5" ]]; then
        echo "build.sh: profile updated — rebuilding $BUILD_DIR with fresh PGO data"
        ninja -C "$BUILD_DIR" -t clean >/dev/null 2>&1 || true
    fi
fi

if [[ -n "${MARIACHII_RADV_ARCHIVE:-}" ]]; then
    if [[ "$public_build" == 1 ]]; then
        echo "build.sh: public builds must use the RADV archive built with the corresponding source." >&2
        exit 2
    fi
    if [[ ! -f "$MARIACHII_RADV_ARCHIVE" ]]; then
        echo "build.sh: RADV archive not found at $MARIACHII_RADV_ARCHIVE" >&2
        exit 2
    fi
    PGO_CMAKE_ARGS+=("-DMARIACHII_RADV_ARCHIVE=$MARIACHII_RADV_ARCHIVE")
fi

ports="$libs/PS5_Lichii/.deps/pacbrew/opt/ps5-payload-sdk/target/user/homebrew"
if [[ $libs == "$root/sources" ]]; then
    ports="$root/build/ports/install"
    PGO_CMAKE_ARGS+=(-DPS5_PAYLOAD_SDK="$PS5_PAYLOAD_SDK" -DPS5_VULKAN_DIR="$libs/PS5_Vulkan"
        -DMARIACHII_LICHII_DIR="$libs/PS5_Lichii" -DMARIACHII_PORTS_PREFIX="$ports")
fi

"$root/tools/build-artwork-http.sh"
curl_dir="$root/build/artwork-http/install"
ca_bundle="${MARIACHII_CA_BUNDLE:-$curl_dir/ca-bundle.crt}"
if [[ ! -s "$ca_bundle" ]]; then
    echo "build.sh: missing CA bundle at $ca_bundle" >&2
    exit 1
fi

cmake -S "$root" -B "$BUILD_DIR" -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="$root/platform/ps5/cmake/ps5-toolchain.cmake" \
    -DMARIACHII_CURL_DIR="$curl_dir" \
    -DMARIACHII_RADV_DIR="$RADV_DIR" \
    -DMARIACHII_PUBLIC_BUILD="$public_build" \
    -DMARIACHII_FFMPEG_PREFIX="$media_prefix" \
    -DMARIACHII_RUNTIME_PREFIX="${MARIACHII_RUNTIME_PREFIX:-}" \
    -DCMAKE_BUILD_TYPE=Release \
    "${PGO_CMAKE_ARGS[@]}"

if [[ "$public_build" == 0 && -f "$libs/PS5_Lichii/build/ps5/build.ninja" ]]; then
    # Keep prebuilt PS5_Lichii shader_recompiler and sirit archives strictly ABI-matched with headers.
    ninja -C "$libs/PS5_Lichii/build/ps5" "$@" shader_recompiler sirit
fi

before_bin=$(sha256sum "$app/eboot.bin" 2>/dev/null | awk '{print $1}' || true)
ninja -C "$BUILD_DIR" "$@"
after_bin=$(sha256sum "$app/eboot.bin" 2>/dev/null | awk '{print $1}' || true)
if [[ "$before_bin" == "$after_bin" && -f "$BUILD_DIR/bin/mariachii-ps5" ]]; then
    want_sha=$(sha256sum "$BUILD_DIR/bin/mariachii-ps5" | awk '{print $1}')
    cur_sha=$(cat "$app/.mariachii_sha" 2>/dev/null || true)
    if [[ "$want_sha" != "$cur_sha" ]]; then
        rm -f "$BUILD_DIR/bin/mariachii-ps5"
        ninja -C "$BUILD_DIR" "$@"
    fi
fi
if [[ -f "$BUILD_DIR/bin/mariachii-ps5" ]]; then
    sha256sum "$BUILD_DIR/bin/mariachii-ps5" | awk '{print $1}' > "$app/.mariachii_sha"
fi

# Keep menu assets outside the executable. They are loaded only by the launcher.
app_ui="$app/ui"
mkdir -p "$app_ui"
# The packager adds only reviewed resources and the immutable CC0 snapshot.
cmp -s "$ca_bundle" "$app_ui/ca-bundle.crt" || cp "$ca_bundle" "$app_ui/ca-bundle.crt"
pack_inc="$ports/include"
{
    cat "$curl_dir/share/licenses/curl/COPYING" "$curl_dir/share/licenses/mbedtls/LICENSE"
    if [[ $libs == "$root/sources" ]]; then
        cat "$ports/share/licenses/"{expat,png}.txt
    else
        sed -n '1,/^\*\//p' "$pack_inc/expat.h"
    fi
    sed -n '1,/^\*\//p' "$pack_inc/minizip/unzip.h"
} > "$BUILD_DIR/artwork-notices.txt"
cmp -s "$BUILD_DIR/artwork-notices.txt" "$app_ui/LICENSE-artwork-tools.txt" ||
    cp "$BUILD_DIR/artwork-notices.txt" "$app_ui/LICENSE-artwork-tools.txt"
python3 -B "$root/tools/package_homebrew.py"
