#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
# Rasterize the audited flag-icons 4:3 SVGs as a single lossless launcher texture.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
archive=${1:?Pass the flag-icons 7.9.0 npm tarball}
echo "90b9fda577b800e9b1cf78e7fe18e7dd6e4fe6dff6e22ea37a4535e0d48a3acb  $archive" | sha256sum --check --quiet
# Both language menus share the interface order. Each flag occupies 192 x 144 pixels.
mapfile -t regions < <(sed -nE '/kInterfaceLanguages\[\]\{/,/^\};/s/^ +\{"[^"]+", "([a-z]{2})",.*/\1/p' "$root/ui/interface_language.h")
[[ ${#regions[@]} -eq 32 ]]
images=()
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
for code in "${regions[@]}"; do
    tar -xOf "$archive" "package/flags/4x3/$code.svg" |
        rsvg-convert --width=192 --height=144 --format=png >"$tmp/$code.png"
    images+=("$tmp/$code.png")
done
magick montage "${images[@]}" -tile 8x4 -geometry 192x144+0+0 -background none \
    -strip -depth 8 "PNG32:$root/ui/assets/flags.png"
tar -xOf "$archive" package/LICENSE > "$root/ui/assets/LICENSE-flag-icons.txt"
