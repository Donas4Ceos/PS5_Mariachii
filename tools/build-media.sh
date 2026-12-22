#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-or-later
# Adapted from PS5_Lichii/ps5/tools/build-ffmpeg.sh (2026-12-19).
# Keep editable sources, build products and installs in Mariachii's own directory.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
libs="$root/.."
if [[ -f "$root/sources/PS5_Mesa/meson.build" ]]; then libs="$root/sources"; fi
sdk="${PS5_PAYLOAD_SDK:-$libs/PS5_Lichii/.deps/native/ps5-payload-sdk}"
export PS5_PAYLOAD_SDK="$sdk"
work="$root/build/media"
prefix="$work/install"
jobs=${JOBS:-4}
archives=${MEDIA_ARCHIVES:-$root/sources}
if [[ ! -d $archives && -z ${MEDIA_ARCHIVES:-} ]]; then
    archives="$root/../PS5_Lichii/.deps/downloads"
fi

prepare() {
    local name=$1 file="$archives/$2" digest=$3
    if [[ -d $work/$name ]]; then
        echo "Keeping existing $name sources in $work/$name"
        return
    fi
    printf '%s  %s\n' "$digest" "$file" | sha256sum --check --strict
    local tmp
    tmp=$(mktemp -d "$work/unpack.XXXXXX")
    tar --no-same-owner -xf "$file" --strip-components=1 -C "$tmp"
    mv -T "$tmp" "$work/$name"
}

mkdir -p "$work"
case "${1:-}" in
    --prepare)
        prepare dav1d dav1d-1.5.4.tar.gz a1d5b63d2d38ec9bd03acf643caa51fa22edd1e89c5a109c4807717216bbec07
        prepare ffmpeg ffmpeg-9.0.2.tar.xz 8c3850283eb25fa026482078a04051e0be17347b09ef81a0849bec15a96e002e
        exit 0 ;;
    --build) [[ -f $work/dav1d/meson.build && -f $work/ffmpeg/configure ]] ||
        { echo 'Run tools/build-media.sh --prepare first.' >&2; exit 2; } ;;
    *) echo 'Usage: tools/build-media.sh --prepare | --build' >&2; exit 2 ;;
esac

mkdir -p "$prefix/lib/pkgconfig" "$work/empty-libs" "$work/ffmpeg-build"
nasm=$(command -v nasm)
host_cc=$(command -v clang)
cat > "$work/cross.ini" <<EOF
[binaries]
c = '$sdk/bin/prospero-clang'
cpp = '$sdk/bin/prospero-clang++'
ar = '$sdk/bin/prospero-ar'
strip = '$sdk/bin/prospero-strip'
nasm = '$nasm'

[host_machine]
system = 'freebsd'
cpu_family = 'x86_64'
cpu = 'x86_64'
endian = 'little'

[built-in options]
default_library = 'static'
c_args = ['-march=znver2', '-fno-omit-frame-pointer']

[properties]
needs_exe_wrapper = true
EOF
meson setup "$work/dav1d-build" "$work/dav1d" --cross-file "$work/cross.ini" --prefix="$prefix" --libdir=lib \
    --buildtype=release -Denable_tools=false -Denable_tests=false -Denable_examples=false
ninja -j "$jobs" -C "$work/dav1d-build" install
"$sdk/bin/prospero-ar" rc "$work/empty-libs/libm.a"
cat > "$prefix/lib/pkgconfig/dav1d.pc" <<EOF
prefix=$prefix
Name: dav1d
Description: dav1d
Version: 1.5.4
Libs: -L$prefix/lib -ldav1d
Cflags: -I$prefix/include
EOF

cd "$work/ffmpeg-build"
PKG_CONFIG_LIBDIR="$prefix/lib/pkgconfig" "$work/ffmpeg/configure" --prefix="$prefix" \
    --enable-cross-compile --target-os=freebsd --arch=x86_64 --cpu=znver2 \
    --cc="$sdk/bin/prospero-clang" --cxx="$sdk/bin/prospero-clang++" --ar="$sdk/bin/prospero-ar" \
    --ranlib="$sdk/bin/prospero-ranlib" --nm="$sdk/bin/prospero-nm" --x86asmexe="$nasm" --host-cc="$host_cc" \
    --pkg-config=pkg-config --pkg-config-flags=--static \
    --enable-static --disable-shared --enable-pic --disable-programs --disable-doc --disable-debug \
    --disable-autodetect --disable-avdevice --disable-avformat --disable-swresample --disable-network \
    --disable-everything --enable-libdav1d \
    --enable-decoder=h264,vp8,vp9,libdav1d --enable-parser=h264,vp8,vp9,av1 \
    --enable-filter=yadif,scale,format,null \
    --extra-cflags="-fno-omit-frame-pointer" --extra-ldflags="-L$work/empty-libs"
make -j"$jobs"
make install
for option in GPL VERSION3 NONFREE; do
    grep -Fqx "#define CONFIG_$option 0" config.h || { echo "Review FFmpeg option $option" >&2; exit 1; }
done
printf 'To relink, run from the project root\nMARIACHII_FFMPEG_PREFIX=%q ./tools/build.sh\n' "$prefix"
