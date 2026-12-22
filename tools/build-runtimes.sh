#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-or-later
# Based on PS5 Payload SDK v0.45 libcxx.sh, Copyright (C) 2024 John Törnblom.
# Mariachii (2026-12-20) builds offline into a separate prefix and adds the
# compiler-rt objects used by the PS5 link. Leaves the SDK installation intact.
#
# This file is free software; you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program; see the file COPYING. If not see
# <http://www.gnu.org/licenses/>.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
src="$root/sources"
work="$root/build/runtimes"
export PS5_PAYLOAD_SDK="$src/PS5_Lichii/.deps/native/ps5-payload-sdk"
jobs=${JOBS:-4}
if [[ ! -x $PS5_PAYLOAD_SDK/bin/prospero-cmake ]]; then
    echo "Run tools/prepare-source.sh in the extracted source archive first." >&2
    exit 2
fi

(
    source "$PS5_PAYLOAD_SDK/toolchain/prospero.sh"
    unset DESTDIR
    "$CMAKE" -G Ninja -S "$src/llvm-project-18.1.8.src/runtimes" -B "$work/cxx" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$work/install" \
        -DCMAKE_CXX_FLAGS="-nostdlib++" -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
        -DLLVM_ENABLE_RUNTIMES="libunwind;libcxxabi;libcxx" -DLLVM_INCLUDE_TESTS=OFF \
        -DLLVM_INCLUDE_DOCS=OFF -DLIBUNWIND_INCLUDE_DOCS=OFF -DLIBCXX_INCLUDE_DOCS=OFF \
        -DLIBCXX_ENABLE_STATIC=YES -DLIBCXX_ENABLE_RTTI=YES -DLIBCXX_ENABLE_EXCEPTIONS=YES \
        -DLIBCXX_ENABLE_THREADS=YES -DLIBCXX_ENABLE_SHARED=NO -DLIBCXX_ENABLE_ABI_LINKER_SCRIPT=NO \
        -DLIBCXX_CXX_ABI=libcxxabi -DLIBCXX_INCLUDE_TESTS=OFF -DLIBCXX_INCLUDE_BENCHMARKS=OFF \
        -DLIBCXXABI_ENABLE_STATIC=YES -DLIBCXXABI_ENABLE_EXCEPTIONS=YES \
        -DLIBCXXABI_ENABLE_THREADS=YES -DLIBCXXABI_USE_LLVM_UNWINDER=YES \
        -DLIBCXXABI_ENABLE_SHARED=NO -DLIBCXXABI_USE_COMPILER_RT=NO -DLIBCXXABI_INCLUDE_TESTS=OFF \
        -DLIBUNWIND_ENABLE_STATIC=YES -DLIBUNWIND_ENABLE_THREADS=YES \
        -DLIBUNWIND_IS_BAREMETAL=YES -DLIBUNWIND_ENABLE_SHARED=NO -DLIBUNWIND_USE_COMPILER_RT=NO \
        -DLIBUNWIND_INCLUDE_TESTS=OFF
    ninja -C "$work/cxx" -j "$jobs" install
)

# The SDK link recipe uses the Linux host's x86-64 builtins archive.
builtins="$src/llvm-project-23.1.5.src/compiler-rt/lib/builtins"
mkdir -p "$work/builtins" "$work/install/lib"
objects=()
for unit in emutls.c udivmodti4.c udivti3.c cpu_model/x86.c; do
    object="$work/builtins/${unit##*/}.o"
    clang -O2 -fPIC -ffreestanding -fno-builtin -fvisibility=hidden -I"$builtins" \
        -c "$builtins/$unit" -o "$object"
    objects+=("$object")
done
llvm-ar rcsD "$work/builtins/libclang_rt.builtins-x86_64.a" "${objects[@]}"
cp "$work/builtins/libclang_rt.builtins-x86_64.a" "$work/install/lib/"
for lib in c++ c++abi unwind clang_rt.builtins-x86_64; do
    test -s "$work/install/lib/lib$lib.a"
done
