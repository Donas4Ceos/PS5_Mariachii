#!/usr/bin/env bash
# PS5 Mariachii - link ELF and package dist/<titleId>/ (eboot.bin, sce_sys, sce_module/libc.prx)
# using PS5_Vulkan's open RADV link recipe and native tool.
set -euo pipefail
[[ -n ${LINK_TRACE:-} ]] && set -x

vulkan=$1 sdk=$2 archive=$3
shift 3
runtime_dir=
if [[ ${1:-} == --runtime-dir ]]; then
    runtime_dir=$2
    shift 2
fi
[[ ${1:-} == -- ]] && shift
shift # compiler driver

inputs=() output=
while (( $# )); do
    case $1 in
        -o) output=$2; shift ;;
        */libz.a) ;;
        *.o | *.obj | *.a) inputs+=("$1") ;;
        *) ;;
    esac
    shift
done
[[ -n $output ]] || { echo "link-title.sh: no -o in link line" >&2; exit 2; }
pgo_link_flags=()
if [[ -n ${PS5_PGO_RUNTIME:-} && -f ${PS5_PGO_RUNTIME:-} ]]; then
    inputs+=("$PS5_PGO_RUNTIME")
    pgo_link_flags+=(-L"$(dirname "$PS5_PGO_RUNTIME")")
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
work="$(dirname "$output")/link"
tool="$vulkan/build/host/ps5-native-tool"
native="$vulkan/tooling/native"
param="$root/platform/ps5/sce_sys/param.json"

for file in "$archive" "$tool" "$param" "$sdk/bin/prospero-lld" "$vulkan/tools/radv-link.sh" "$vulkan/runtime/libc.prx"; do
    [[ -e $file ]] || { echo "link-title.sh: missing $file" >&2; exit 2; }
done

mkdir -p "$work/obj" "$work/stubs"
cc() { PS5_PAYLOAD_SDK="$sdk" sh "$vulkan/tooling/prospero-clang18" "$@"; }

cc -std=c++20 -O2 -fno-exceptions -fno-rtti -c "$native/app_crt.cpp" -o "$work/obj/app_crt.o"

stub() {
    local library=$1 source=$2
    cc -std=c11 -O2 -fPIC -c "$vulkan/$source" -o "$work/obj/${library}_stub.o"
    "$sdk/bin/prospero-lld" --shared -soname "${library}.prx" -o "$work/stubs/${library}.so" "$work/obj/${library}_stub.o"
}
stub libSceAgc vendor/ps5/sdk/stubs/agc_canary_link_stub.c
stub libSceAgcDriver vendor/ps5/sdk/stubs/agc_driver_canary_link_stub.c
# The SDK has no import library for libSceCommonDialog; link only, never packaged.
echo 'int sceCommonDialogInitialize(void) { return -1; }' > "$work/obj/common_dialog_stub.c"
cc -std=c11 -O2 -fPIC -c "$work/obj/common_dialog_stub.c" -o "$work/obj/libSceCommonDialog_stub.o"
"$sdk/bin/prospero-lld" --shared -soname libSceCommonDialog.sprx -o "$work/stubs/libSceCommonDialog.so" \
    "$work/obj/libSceCommonDialog_stub.o"

source "$vulkan/tools/radv-link.sh"
# Keep the recipe's generated linker map in the current build tree.
ln -sfn "$vulkan/tooling" "$work/tooling"
radv_link_recipe "$work" "$sdk" "$archive" || exit 2

# Wrap clock_gettime for calibrated rdtsc CLOCK_MONOTONIC & CLOCK_REALTIME, cap RADV's linear
# allocator initial slab size to 2 MiB, and fall back to piecewise DM for fragmented large mallocs.
radv_link_flags+=(
    --wrap=clock_gettime
    --wrap=sceKernelAllocateDirectMemory
    --wrap=sceKernelReleaseDirectMemory
    --wrap=ps5_memory_query
    --wrap=sceVideoOutSubmitFlip
    --wrap=linear_context_with_opts
    --wrap=ps5_heap_malloc
    --wrap=ps5_heap_calloc
    --wrap=ps5_heap_memalign
    --wrap=ps5_heap_realloc
    --wrap=ps5_heap_free
    --wrap=ps5_heap_usable_size
    --wrap=ps5_heap_owns
    "${pgo_link_flags[@]}"
)

if grep -q " T ps5_localeconv$" <<<"$("$sdk/bin/llvm-nm" --defined-only "$sdk/target/lib/libps5platform.a" 2>/dev/null)" &&
        [[ " ${radv_link_flags[*]} " != *" --defsym=localeconv=ps5_localeconv "* ]]; then
    printf '{\n    local:\n        localeconv;\n};\n' > "$work/localeconv-local.map"
    radv_link_flags+=(--defsym=localeconv=ps5_localeconv --version-script "$work/localeconv-local.map")
fi

cat > "$work/mariachii-local.map" <<'EOF'
{
    local:
        __wrap_clock_gettime;
        __wrap_sceKernelAllocateDirectMemory;
        __wrap_sceKernelReleaseDirectMemory;
        __wrap_ps5_memory_query;
        __wrap_sceVideoOutSubmitFlip;
        __wrap_linear_context_with_opts;
        __wrap_ps5_heap_malloc;
        __wrap_ps5_heap_calloc;
        __wrap_ps5_heap_memalign;
        __wrap_ps5_heap_realloc;
        __wrap_ps5_heap_free;
        __wrap_ps5_heap_usable_size;
        __wrap_ps5_heap_owns;
        isatty;
};
EOF
radv_link_flags+=(--version-script "$work/mariachii-local.map")

recipe_inputs=()
runtime_count=0
for input in "${radv_link_inputs[@]}"; do
    case $input in
        --start-group | --end-group) continue ;;
        */libc++.a | */libc++abi.a | */libunwind.a | */libclang_rt.builtins-x86_64.a)
            if [[ -n $runtime_dir ]]; then
                input="$runtime_dir/${input##*/}"
                (( ++runtime_count ))
            fi ;;
    esac
    recipe_inputs+=("$input")
done
if [[ -n $runtime_dir && $runtime_count != 4 ]]; then
    echo "link-title.sh: expected four replacement runtime libraries" >&2
    exit 2
fi

exported() {
    for library in "$sdk"/target/lib/*.so "$work"/stubs/*.so; do
        case ${library##*/} in libkernel_sys.so | libScePosixForWebKit.so) continue ;; esac
        "$sdk/bin/llvm-nm" -D --defined-only "$library" 2>/dev/null | awk '{ print $NF }'
    done | sort -u
}

link() {
    "$sdk/bin/prospero-lld" "${radv_linker_script[@]}" --eh-frame-hdr "${radv_link_flags[@]}" \
        --version-script "$native/app-symbols.map" --exclude-libs=ALL --gc-sections --error-limit=0 \
        -e _start -o "$work/llvm-pie.elf" -Map="$work/llvm-pie.map" "$@" \
        "$work/obj/app_crt.o" --start-group "${inputs[@]}" "${recipe_inputs[@]}" --end-group \
        "$work/stubs/libSceAgc.so" "$work/stubs/libSceAgcDriver.so" \
        --as-needed "$work/stubs/libSceCommonDialog.so" "$sdk"/target/lib/*.so
}
link

weak=$(comm -23 <("$sdk/bin/llvm-nm" -D --undefined-only "$work/llvm-pie.elf" | awk '$1 == "w" { sub(/@.*/, "", $2); print $2 }' | sort -u) \
    <(exported))
if [[ -n $weak ]]; then
    printf -- '--defsym=%s=0\n' $weak > "$work/weak.rsp"
    link "@$work/weak.rsp"
fi

null_imports=$(comm -23 \
    <("$sdk/bin/llvm-nm" -D --undefined-only "$work/llvm-pie.elf" | awk '$1 == "U" { sub(/@.*/, "", $2); print $2 }' | sort -u) \
    <(exported))
if [[ -n $null_imports ]]; then
    echo "link-title.sh: unresolved imports (null at run time): ${null_imports//$'\n'/ }" >&2
    exit 1
fi

"$tool" link --in "$work/llvm-pie.elf" --out "$work/eboot.elf" \
    --stub-dir "$sdk/target/lib" --stub "$work/stubs/libSceAgc.so" --stub "$work/stubs/libSceAgcDriver.so" \
    --stub "$work/stubs/libSceCommonDialog.so" \
    --module-sdk 0x02000009 --companion-sdk 0x08050001 --file-name eboot.elf

title_id=$(python3 -B "$root/tools/package_homebrew.py" --title-id)
app="$root/dist/$title_id"
mkdir -p "$app/sce_sys" "$app/sce_module"
"$tool" self --sign --in "$work/eboot.elf" --out "$app/eboot.bin" --magic 0x1D3D154F
"$tool" self --inspect --file "$app/eboot.bin" > /dev/null
cp "$param" "$app/sce_sys/"
if [[ -f "$root/platform/ps5/sce_sys/icon0.png" ]]; then
    cp "$root/platform/ps5/sce_sys/icon0.png" "$app/sce_sys/"
elif [[ -f "$root/../PS5_Lichii/ps5/sce_sys/icon0.png" ]]; then
    cp "$root/../PS5_Lichii/ps5/sce_sys/icon0.png" "$app/sce_sys/"
fi
(cd "$vulkan/runtime" && sha256sum --check --strict --quiet libc.prx.sha256)
cp "$vulkan/runtime/libc.prx" "$app/sce_module/libc.prx"
cp "$work/llvm-pie.elf" "$output"
printf '==> %s: %s (eboot.bin %s bytes)\n' "$title_id" "$app" "$(stat -c %s "$app/eboot.bin")"
