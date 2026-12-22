#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
# Static HTTPS support for the Home worker, using the open Payload SDK.
# Source versions and CA bundle match the companion RetroArch project.
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")/.." && pwd)
sdk="$PS5_PAYLOAD_SDK"
build="$root/build/artwork-http"
cache="$build/downloads"
prefix="$build/install"
entropy="$root/platform/ps5/artwork_entropy.c"
stamp=$(sha256sum "$0" "$entropy" "$sdk/bin/prospero-clang" | awk '{print $1}')
if [[ -f "$prefix/stamp" && "$(<"$prefix/stamp")" == "$stamp" && -s "$prefix/lib/libcurl.a" &&
      -s "$prefix/ca-bundle.crt" ]]; then
    exit 0
fi

mkdir -p "$cache"
artifact() {
    local file=$1 digest=$2 url=$3
    local out="$cache/$file"
    if [[ ! -s "$out" ]]; then
        for dir in "$root/.deps/downloads" "$root/../PS5_RetroArch/.deps/downloads"; do
            if [[ -s "$dir/$file" ]]; then cp "$dir/$file" "$out.part"; break; fi
        done
        if [[ ! -f "$out.part" ]]; then
            curl --proto '=https' --proto-redir '=https' -fsSL --retry 2 --output "$out.part" "$url"
        fi
        printf '%s  %s\n' "$digest" "$out.part" | sha256sum --check --status ||
            { echo "build.sh: bad checksum for $file" >&2; exit 1; }
        mv "$out.part" "$out"
    fi
    printf '%s  %s\n' "$digest" "$out" | sha256sum --check --status ||
        { echo "build.sh: bad checksum for $file" >&2; exit 1; }
}

artifact mbedtls-3.6.7.tar.bz2 a7e8bcbec0e6f761b4af24f25677626b35f762f68eef79c08677a363212d11f6 \
    https://github.com/Mbed-TLS/mbedtls/releases/download/mbedtls-3.6.7/mbedtls-3.6.7.tar.bz2
artifact curl-8.22.0.tar.bz2 5d956a6a22b3c279f50c421ee5d3c9e9d660cb6f115dcf881b579e952130549c \
    https://github.com/curl/curl/releases/download/curl-8_22_0/curl-8.22.0.tar.bz2
artifact curl-ca-bundle-50e4b600ae53.crt f66dff1bdf8f96060b8177976f8b7d9254bc89bc4db933d769f7384d28480bc9 \
    https://gitlab.com/es-de/emulationstation-de/-/raw/50e4b600ae533d772bae3ff880d11a09b05dbe84/resources/certificates/curl-ca-bundle.crt

work=$(mktemp -d "$build/compile.XXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir -p "$work/mbedtls" "$work/curl" "$prefix"/{include,lib,share/licenses/{mbedtls,curl}}
tar -xjf "$cache/mbedtls-3.6.7.tar.bz2" --strip-components=1 -C "$work/mbedtls"
tar -xjf "$cache/curl-8.22.0.tar.bz2" --strip-components=1 -C "$work/curl"
cp "$cache/curl-ca-bundle-50e4b600ae53.crt" "$prefix/ca-bundle.crt"
export CC="$sdk/bin/prospero-clang" AR="$sdk/bin/prospero-ar" RANLIB="$sdk/bin/prospero-ranlib"
export CFLAGS="-O2 -march=znver2 -fPIC -ffunction-sections -fdata-sections"
jobs=${JOBS:-12}

echo "==> Building the Home HTTPS client"
trap 'tail -30 "$build/mbedtls.log" >&2' ERR
(
    cd "$work/mbedtls"
    for option in MBEDTLS_THREADING_C MBEDTLS_THREADING_PTHREAD MBEDTLS_NO_PLATFORM_ENTROPY MBEDTLS_ENTROPY_HARDWARE_ALT; do
        python3 scripts/config.py set "$option"
    done
    make -C library -j"$jobs" CC="$CC" AR="$AR" CFLAGS="$CFLAGS" libmbedtls.a libmbedx509.a libmbedcrypto.a
    "$CC" -O2 -march=znver2 -fPIC -Iinclude -Wall -Wextra -Werror -c "$entropy" -o "$work/home_entropy.o"
    "$AR" rcs library/libmbedcrypto.a "$work/home_entropy.o"
    cp library/libmbed{tls,x509,crypto}.a "$prefix/lib/"
    cp -R include/mbedtls include/psa "$prefix/include/"
    cp LICENSE "$prefix/share/licenses/mbedtls/"
) > "$build/mbedtls.log" 2>&1
trap - ERR

# No cross-thread wakeup socket. The owner polls with a short bounded wait.
# A title cannot create the wakeup pipe required by curl's default multi handle.
trap 'tail -30 "$build/curl.log" >&2; if [[ -s "$work/curl/config.log" ]]; then cp "$work/curl/config.log" "$build/config.log"; fi' ERR
(
    cd "$work/curl"
    CPPFLAGS="-I$prefix/include" LDFLAGS="-L$prefix/lib" \
    ./configure --host=x86_64-unknown-freebsd14 --prefix="$prefix" --enable-static --disable-shared \
        --with-mbedtls="$prefix" --without-ssl-defaults --without-ca-bundle --without-ca-path \
        --without-ca-fallback --without-zlib --without-brotli --without-zstd --without-libpsl \
        --without-libidn2 --without-nghttp2 --without-nghttp3 --without-ngtcp2 --without-libssh2 \
        --without-librtmp --disable-ldap --disable-ldaps --disable-rtsp --disable-dict --disable-telnet \
        --disable-tftp --disable-pop3 --disable-imap --disable-smtp --disable-gopher --disable-mqtt \
        --disable-file --disable-ftp --disable-smb --disable-ipfs --disable-manual --disable-docs \
        --disable-ntlm --disable-unix-sockets --disable-threaded-resolver --disable-dependency-tracking \
        --disable-socketpair --disable-ipv6 --disable-proxy --disable-doh ac_cv_func_pipe2=no
    make -j"$jobs" -C lib
    cp lib/.libs/libcurl.a "$prefix/lib/"
    cp -R include/curl "$prefix/include/"
    cp COPYING "$prefix/share/licenses/curl/"
) > "$build/curl.log" 2>&1
trap - ERR
printf '%s\n' "$stamp" > "$prefix/stamp"
