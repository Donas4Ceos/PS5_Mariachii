#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-or-later
# Build the development copy of RADV from the local PS5_Mesa checkout.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
output="$root/.deps/radv-pgo-use/lib"
jobs=${JOBS:-6}
vulkan="$root/../PS5_Vulkan"
mesa="$root/../PS5_Mesa"
deps="$root/../PS5_Lichii/.deps"
sdk="${PS5_PAYLOAD_SDK:-$deps/native/ps5-payload-sdk}"
profile="${RADV_PGO_PROFILE:-$deps/ps5-pgo/lichii.profdata}"
work="$root/.deps/radv-pgo-use"
source_tree="$root/.deps/radv-pgo-src"
build="$work/build"
export PATH="$vulkan/.deps/work/radv-clc-bin:$PATH"
for input in "$sdk/bin/prospero-clang" "$profile" "$vulkan/.deps/work/radv-clc-bin/mesa_clc" "$vulkan/.deps/work/radv-clc-bin/vtn_bindgen2"; do
    if [[ ! -s $input ]]; then echo "Missing RADV build input $input" >&2; exit 1; fi
done
mkdir -p "$output" "$source_tree/subprojects/packagecache"
# Preserve the profile's relative source layout. Refuse stale snapshots
# when the tracked file list changes, including branch switches.
git -C "$mesa" ls-files -z > "$work/tracked.now"
if [[ -e "$work/tracked" ]] && ! cmp -s "$work/tracked.now" "$work/tracked"; then
    echo "Tracked Mesa files changed. Move .deps/radv-pgo-src and .deps/radv-pgo-use aside and retry." >&2
    exit 1
fi
mv "$work/tracked.now" "$work/tracked"
rsync -a --checksum --from0 --files-from="$work/tracked" "$mesa/" "$source_tree/"
cp -u "$mesa/subprojects/packagecache"/zlib{-,_}1.3.1* "$source_tree/subprojects/packagecache/"
rev=$( (git -C "$mesa" rev-parse HEAD; git -C "$mesa" diff --binary HEAD -- src include meson.build meson.options) | sha256sum | cut -c1-40)
p="$work/use-$(sha256sum "$profile" | cut -c1-12).profdata"
if [[ ! -e $p ]]; then cp "$profile" "$p"; fi
flags="-fprofile-use=$p -Wno-profile-instr-unprofiled -Wno-profile-instr-out-of-date -Wno-backend-plugin"
printf "[constants]\nsdk = '%s'\n" "$sdk" > "$work/sdk.ini"
opts=()
if [[ -f $build/build.ninja ]]; then opts+=(--reconfigure); fi
# The SDK math.h classifiers include qualified _Generic associations
# which Clang discards during lvalue conversion. Scope this to the SDK C build.
cflags="$flags -Wno-unreachable-code-generic-assoc"
meson setup "${opts[@]}" "$build" "$source_tree" --wrap-mode=nodownload \
    --cross-file "$work/sdk.ini" --cross-file "$vulkan/tooling/radv/ps5-cross.ini" \
    -Dvulkan-drivers=amd -Dgallium-drivers= -Dplatforms= -Dradv-winsys=ps5 -Dllvm=disabled -Damd-use-llvm=false \
    -Dvideo-codecs= -Dbuildtype=debugoptimized -Db_ndebug=true -Dglx=disabled -Degl=disabled -Dgbm=disabled \
    -Dopengl=false -Dgles1=disabled -Dgles2=disabled -Dvalgrind=disabled -Dlibunwind=disabled -Dzstd=disabled \
    -Dzlib=enabled --force-fallback-for=zlib -Dexpat=disabled -Dxmlconfig=disabled -Dshader-cache=enabled \
    -Dbuild-tests=false -Dvulkan-layers= -Dtools= -Dmesa-clc=system -Dradv-build-id="$rev" \
    -Dc_args="$cflags" -Dcpp_args="$flags" -Dc_link_args="-L$deps/ps5-profile-rt" \
    -Dcpp_link_args="-L$deps/ps5-profile-rt"
ninja -C "$build" -j "$jobs" src/amd/vulkan/libvulkan_radeon.a
archive="$build/src/amd/vulkan/libvulkan_radeon.a"
if ! cmp -s "$archive" "$output/libvulkan_radeon.ps5.a"; then
    cp "$archive" "$output/libvulkan_radeon.ps5.a.new"
    mv "$output/libvulkan_radeon.ps5.a.new" "$output/libvulkan_radeon.ps5.a"
fi
echo "Built $output/libvulkan_radeon.ps5.a ($rev)"
