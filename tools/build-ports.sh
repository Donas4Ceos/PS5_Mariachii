#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
# Build the ports for the standalone source kit. Keep edits to unpacked files.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
src="$root/sources"
work="$root/build/ports"
prefix="$work/install"
sdk="${PS5_PAYLOAD_SDK:-$src/PS5_Lichii/.deps/native/ps5-payload-sdk}"
export PS5_PAYLOAD_SDK="$sdk"
jobs=${JOBS:-4}
zlib="$src/PS5_Vulkan/.deps/native/zlib/root/usr"
mkdir -p "$prefix"/{include/minizip,lib,share/licenses} "$work/src"

unpack() {
    local name=$1 archive="$src/$2" digest=$3
    [[ -d "$work/src/$name" ]] && return
    printf '%s  %s\n' "$digest" "$archive" | sha256sum --check --strict
    local tmp
    tmp=$(mktemp -d "$work/src/unpack.XXXXXX")
    tar -xf "$archive" --no-same-owner --strip-components=1 -C "$tmp"
    mv -T "$tmp" "$work/src/$name"
}

unpack bzip2 bzip2-1.0.8.tar.gz ab5a03176ee106d3f0fa90e381da478ddae405918153cca248e682cd0c4a2269
unpack expat expat-2.11.0.tar.xz 61e7614b602201c28a189dafee78f5bceaee192bbde46a930752ff09cf5542fa
unpack png libpng-1.6.59.tar.xz d80dd2a38a37f803cb9b6ac7b14bd6e74ddc3b654780a8380bdf93523fdb4389
unpack freetype freetype-2.14.3.tar.xz 36bc4f1cc413335368ee656c42afca65c5a3987e8768cc28cf11ba775e785a5f
unpack fribidi fribidi-1.0.18.tar.xz 1de5e8073d035388b71d0b2d452b1da1f8caeea8a7702997b401fe1b6250727f
unpack zlib zlib-1.3.2.tar.gz bb329a0a2cd0274d05519d61c667c062e06990d72e125ee2dfa8de64f0119d16

static_archive() {
    local name=$1 dir=$2
    shift 2
    mkdir -p "$work/$name"
    local objects=()
    for file in "$@"; do
        "$sdk/bin/prospero-clang" -O2 -march=znver2 -ffunction-sections -fdata-sections \
            -fPIC -ffile-prefix-map="$root"=. -I"$zlib/include" -I"$dir" "${extra[@]}" \
            -c "$dir/$file.c" -o "$work/$name/$file.o"
        objects+=("$work/$name/$file.o")
    done
    "$sdk/bin/prospero-ar" rcs "$prefix/lib/lib$name.a" "${objects[@]}"
}

extra=()
static_archive bz2 "$work/src/bzip2" blocksort huffman crctable randtable compress decompress bzlib
cp "$work/src/bzip2/bzlib.h" "$prefix/include/"
mini="$work/src/zlib/contrib/minizip"
extra=(-DUSE_FILE32API -DNOUNCRYPT -DNOCRYPT)
static_archive minizip "$mini" ioapi mztools unzip zip
cp "$mini"/{ioapi,ints,unzip,zip}.h "$prefix/include/minizip/"
cp "$zlib"/include/{zconf,zlib}.h "$prefix/include/"
cp "$src/PS5_Lichii/.cache/cpm/zstd/33618c8/lib/"{zstd,zstd_errors}.h "$prefix/include/"

port() {
    local name=$1
    shift
    cmake -S "$work/src/$name" -B "$work/$name" -G Ninja \
        -DCMAKE_TOOLCHAIN_FILE="$root/platform/ps5/cmake/ps5-toolchain.cmake" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
        -DCMAKE_C_FLAGS_RELEASE="-O2 -DNDEBUG -ffile-prefix-map=$root=." \
        -DBUILD_SHARED_LIBS=OFF "$@"
    cmake --build "$work/$name" -j "$jobs" --target install
}
port expat -DEXPAT_SHARED_LIBS=OFF -DEXPAT_BUILD_TESTS=OFF -DEXPAT_BUILD_TOOLS=OFF \
    -DEXPAT_BUILD_EXAMPLES=OFF -DEXPAT_BUILD_DOCS=OFF
zargs=(-DZLIB_LIBRARY="$zlib/lib/libz.a" -DZLIB_INCLUDE_DIR="$zlib/include")
port png -DPNG_SHARED=OFF -DPNG_TESTS=OFF -DPNG_TOOLS=OFF "${zargs[@]}"
port freetype -DFT_DISABLE_HARFBUZZ=ON -DFT_DISABLE_BROTLI=ON \
    -DFT_REQUIRE_PNG=ON -DFT_REQUIRE_ZLIB=ON -DFT_REQUIRE_BZIP2=ON "${zargs[@]}" \
    -DPNG_LIBRARY="$prefix/lib/libpng16.a" -DPNG_PNG_INCLUDE_DIR="$prefix/include" \
    -DBZIP2_LIBRARY_RELEASE="$prefix/lib/libbz2.a" -DBZIP2_INCLUDE_DIR="$prefix/include"
cp "$work/src/expat/COPYING" "$prefix/share/licenses/expat.txt"
cp "$work/src/png/LICENSE" "$prefix/share/licenses/png.txt"

# FriBidi builds its Unicode table generators for the host and the library for PS5.
cat > "$work/fribidi-cross.ini" <<EOF
[binaries]
c = '$sdk/bin/prospero-clang'
ar = '$sdk/bin/prospero-ar'
strip = '$sdk/bin/prospero-strip'
[host_machine]
system = 'freebsd'
cpu_family = 'x86_64'
cpu = 'x86_64'
endian = 'little'
[properties]
needs_exe_wrapper = true
[built-in options]
c_args = ['-march=znver2', '-ffile-prefix-map=$root=.']
EOF
meson setup "$work/fribidi" "$work/src/fribidi" --cross-file "$work/fribidi-cross.ini" \
    --prefix="$prefix" --libdir=lib --buildtype=release --default-library=static \
    -Ddocs=false -Dbin=false -Dtests=false --wrap-mode=nodownload
ninja -j "$jobs" -C "$work/fribidi" install
cp "$work/src/fribidi/COPYING" "$prefix/share/licenses/fribidi.txt"
