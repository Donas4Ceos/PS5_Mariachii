#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Compiles a real Clang -O2 AArch64 Switch NSO0 binary (with LZ4-compressed .text)
that exercises Phase 2c Horizon OS primitives:
  - SVC 0x01 SetHeapSize (2 MiB) + heap read/write
  - SVC 0x29 GetInfo(TotalMemorySize) + SVC 0x06 QueryMemory
  - SVC 0x08 CreateThread + SVC 0x09 StartThread + SVC 0x18 WaitSynchronization (real 2nd AArch64 guest thread!)
  - Horizon CMIF IPC: sm: -> time:u, set, appletOE, fsp-srv, audout:u, hid (256 KiB shared-memory ring via SVC 0x13)
"""
import os, struct, subprocess, tempfile
from pathlib import Path

C_SRC = r"""
#include <stdint.h>

static inline uint32_t* get_tls(void) {
    uint64_t tls;
    __asm__ volatile("mrs %0, tpidrro_el0" : "=r"(tls));
    return (uint32_t*)tls;
}

static inline void svc_debug(const char* msg, uint64_t len) {
    register uint64_t x0 __asm__("x0") = (uint64_t)msg;
    register uint64_t x1 __asm__("x1") = len;
    __asm__ volatile("svc #0x27" : "+r"(x0) : "r"(x1) : "memory");
}

static inline uint64_t svc_set_heap_size(uint64_t bytes) {
    register uint64_t x0 __asm__("x0") = 0;
    register uint64_t x1 __asm__("x1") = bytes;
    __asm__ volatile("svc #0x01" : "+r"(x0), "+r"(x1) : : "memory");
    return (x0 == 0) ? x1 : 0;
}

static inline uint64_t svc_get_info(uint32_t type) {
    register uint64_t x0 __asm__("x0") = 0;
    register uint64_t x1 __asm__("x1") = type;
    register uint64_t x2 __asm__("x2") = 0;
    register uint64_t x3 __asm__("x3") = 0;
    __asm__ volatile("svc #0x29" : "+r"(x0), "+r"(x1) : "r"(x2), "r"(x3) : "memory");
    return (x0 == 0) ? x1 : 0;
}

static inline uint32_t svc_create_thread(uint64_t entry, uint64_t arg, uint64_t sp, int32_t core) {
    register uint64_t x0 __asm__("x0") = 0;
    register uint64_t x1 __asm__("x1") = entry;
    register uint64_t x2 __asm__("x2") = arg;
    register uint64_t x3 __asm__("x3") = sp;
    register uint64_t x4 __asm__("x4") = 44;
    register uint64_t x5 __asm__("x5") = (uint64_t)core;
    __asm__ volatile("svc #0x08" : "+r"(x0), "+r"(x1) : "r"(x2), "r"(x3), "r"(x4), "r"(x5) : "memory");
    return (x0 == 0) ? (uint32_t)x1 : 0u;
}

static inline uint64_t svc_start_thread(uint32_t h) {
    register uint64_t x0 __asm__("x0") = h;
    __asm__ volatile("svc #0x09" : "+r"(x0) : : "memory");
    return x0;
}

static inline uint64_t svc_wait_sync(uint32_t* handles, uint32_t count) {
    register uint64_t x0 __asm__("x0") = 0;
    register uint64_t x1 __asm__("x1") = (uint64_t)handles;
    register uint64_t x2 __asm__("x2") = count;
    register uint64_t x3 __asm__("x3") = ~0ull;
    __asm__ volatile("svc #0x18" : "+r"(x0), "+r"(x1) : "r"(x2), "r"(x3) : "memory");
    return x0;
}

static inline uint64_t svc_map_shmem(uint32_t h, uint64_t addr, uint64_t size) {
    register uint64_t x0 __asm__("x0") = h;
    register uint64_t x1 __asm__("x1") = addr;
    register uint64_t x2 __asm__("x2") = size;
    register uint64_t x3 __asm__("x3") = 1; // R
    __asm__ volatile("svc #0x13" : "+r"(x0) : "r"(x1), "r"(x2), "r"(x3) : "memory");
    return x0;
}

static inline uint32_t svc_connect_port(const char* name) {
    register uint64_t x0 __asm__("x0") = 0;
    register uint64_t x1 __asm__("x1") = (uint64_t)name;
    __asm__ volatile("svc #0x1f" : "+r"(x0), "+r"(x1) : : "memory");
    return (x0 == 0) ? (uint32_t)x1 : 0u;
}

static inline uint64_t svc_send_sync(uint32_t h) {
    register uint64_t x0 __asm__("x0") = h;
    __asm__ volatile("svc #0x21" : "+r"(x0) : : "memory");
    return x0;
}

static inline void svc_exit_thread(uint64_t ret) {
    register uint64_t x0 __asm__("x0") = ret;
    __asm__ volatile("svc #0x0a" : "+r"(x0) : : "memory");
}

static uint32_t sm_get(uint32_t sm, uint64_t name) {
    uint32_t* tls = get_tls();
    tls[0] = 4; tls[1] = 8; tls[2] = 0; tls[3] = 0;
    tls[4] = 0x49434653u; tls[5] = 0; tls[6] = 1; tls[7] = 0;
    tls[8] = (uint32_t)name; tls[9] = (uint32_t)(name >> 32);
    if (svc_send_sync(sm) != 0) return 0;
    return (tls[1] & 0x80000000u) ? tls[3] : 0u;
}

static uint64_t cmif_call0(uint32_t h, uint32_t cmd) {
    uint32_t* tls = get_tls();
    tls[0] = 4; tls[1] = 4; tls[2] = 0; tls[3] = 0;
    tls[4] = 0x49434653u; tls[5] = 0; tls[6] = cmd; tls[7] = 0;
    if (svc_send_sync(h) != 0) return 0;
    return ((uint64_t)tls[9] << 32) | tls[8];
}

static uint32_t cmif_call_handle(uint32_t h, uint32_t cmd) {
    uint32_t* tls = get_tls();
    tls[0] = 4; tls[1] = 4; tls[2] = 0; tls[3] = 0;
    tls[4] = 0x49434653u; tls[5] = 0; tls[6] = cmd; tls[7] = 0;
    if (svc_send_sync(h) != 0) return 0;
    return (tls[1] & 0x80000000u) ? tls[3] : 0u;
}

static uint8_t g_worker_stack[16384] __attribute__((aligned(16)));

static void worker_entry(uint64_t ptr) {
    volatile uint64_t* out = (volatile uint64_t*)ptr;
    uint64_t acc = 0;
    for (uint64_t i = 1; i <= 1000; ++i) acc += i; // 500500
    *out = acc;
    svc_exit_thread(0);
}

__attribute__((section(".text.entry"), used))
uint64_t _nso_entry(void) {
    static const char kMsg[] = "NSO0 (LZ4) booted! Testing Heap, CreateThread, time:u, set, am, audout:u, hid shmem...";
    svc_debug(kMsg, sizeof(kMsg) - 1);

    uint32_t checks = 0;

    // 1. SetHeapSize (2 MiB) + read/write
    uint64_t heap = svc_set_heap_size(2u * 1024u * 1024u);
    if (heap != 0) {
        volatile uint64_t* hp = (volatile uint64_t*)heap;
        hp[0] = 0x1122334455667788ull;
        hp[1024] = 0;
        if (hp[0] == 0x1122334455667788ull) checks |= 1u;

        // 2. Spawn real 2nd AArch64 guest thread on core 1 via SVC 0x08/0x09/0x18!
        uint32_t th = svc_create_thread((uint64_t)&worker_entry, (uint64_t)&hp[1024],
                                        (uint64_t)(g_worker_stack + sizeof(g_worker_stack)), 1);
        if (th != 0 && svc_start_thread(th) == 0) {
            uint32_t hs[1] = {th};
            svc_wait_sync(hs, 1);
            if (hp[1024] == 500500ull) checks |= 2u;
        }
    }

    // 3. GetInfo(TotalMemorySize == 4 GiB)
    if (svc_get_info(6) == (4ull * 1024 * 1024 * 1024)) checks |= 4u;

    // 4. Horizon services via sm:
    static const char kSm[] = "sm:";
    uint32_t sm = svc_connect_port(kSm);
    if (sm != 0) {
        uint32_t h_time = sm_get(sm, 0x0000753a656d6974ull);   // "time:u"
        uint32_t h_set  = sm_get(sm, 0x0000000000746573ull);   // "set"
        uint32_t h_am   = sm_get(sm, 0x454f74656c707061ull);   // "appletOE"
        uint32_t h_aud  = sm_get(sm, 0x753a74756f647561ull);   // "audout:u"
        uint32_t h_hid  = sm_get(sm, 0x0000000000646968ull);   // "hid"

        if (h_time && cmif_call0(h_time, 0) > 1700000000ull) checks |= 8u;
        if (h_set  && cmif_call0(h_set, 0) == 0x00000053552d6e65ull) checks |= 16u; // "en-US"
        if (h_am   && cmif_call0(h_am, 0) == 1ull) checks |= 32u;                   // InFocus
        if (h_aud  && (cmif_call0(h_aud, 0) & 0xFFFFFFFFu) == 48000u) checks |= 64u;
        if (h_hid) {
            uint32_t shm = cmif_call_handle(h_hid, 1);
            if (shm != 0 && svc_map_shmem(shm, 0x30000000ull, 0x40000ull) == 0) {
                volatile uint64_t* npad = (volatile uint64_t*)(0x30000000ull + 0x9A00ull);
                if (npad[0] == 0x4441504E30303031ull) checks |= 128u;
            }
        }
    }

    uint64_t result = (checks == 0xFFu) ? 0x2C00CAFEull : checks;
    svc_exit_thread(result);
    return result;
}
"""

LD_SCRIPT = r"""
ENTRY(_nso_entry)
SECTIONS {
    . = 0x0C000000;
    .text : { *(.text.entry) *(.text*) }
    .rodata : { *(.rodata*) }
    .data : { *(.data*) }
    .bss : { *(.bss*) *(COMMON) }
    /DISCARD/ : { *(.comment) *(.note*) *(.eh_frame*) }
}
"""

def lz4_compress_block(src: bytes) -> bytes:
    """Minimal valid LZ4 block compressor (finds 4-byte matches, falls back to literals)."""
    out = bytearray()
    n = len(src)
    anchor = 0
    pos = 0
    ht = {}
    while pos + 12 < n:
        key = src[pos:pos+4]
        prev = ht.get(key)
        ht[key] = pos
        if prev is not None and 0 < (pos - prev) <= 65535 and src[prev:prev+4] == key:
            ml = 4
            while pos + ml < n and src[prev + ml] == src[pos + ml]:
                ml += 1
            lit_len = pos - anchor
            tok_lit = min(lit_len, 15)
            tok_m = min(ml - 4, 15)
            out.append((tok_lit << 4) | tok_m)
            if lit_len >= 15:
                rem = lit_len - 15
                while rem >= 255:
                    out.append(255); rem -= 255
                out.append(rem)
            out.extend(src[anchor:pos])
            off = pos - prev
            out.append(off & 0xFF)
            out.append((off >> 8) & 0xFF)
            if ml - 4 >= 15:
                rem = (ml - 4) - 15
                while rem >= 255:
                    out.append(255); rem -= 255
                out.append(rem)
            pos += ml
            anchor = pos
        else:
            pos += 1
    # Final literals
    lit_len = n - anchor
    tok_lit = min(lit_len, 15)
    out.append(tok_lit << 4)
    if lit_len >= 15:
        rem = lit_len - 15
        while rem >= 255:
            out.append(255); rem -= 255
        out.append(rem)
    out.extend(src[anchor:n])
    return bytes(out)

def main():
    with tempfile.TemporaryDirectory() as td:
        c_path = os.path.join(td, "nso.c")
        ld_path = os.path.join(td, "nso.ld")
        o_path = os.path.join(td, "nso.o")
        elf_path = os.path.join(td, "nso.elf")
        bin_path = os.path.join(td, "nso.bin")

        open(c_path, "w").write(C_SRC)
        open(ld_path, "w").write(LD_SCRIPT)

        subprocess.run([
            "clang", "--target=aarch64-none-elf", "-O2", "-ffreestanding",
            "-nostdlib", "-fno-builtin", "-fno-stack-protector", "-mstrict-align",
            "-mno-outline-atomics", "-fno-vectorize", "-fno-slp-vectorize",
            "-mgeneral-regs-only", "-c", c_path, "-o", o_path
        ], check=True)
        subprocess.run(["ld.lld", "-T", ld_path, "--gc-sections", "-o", elf_path, o_path], check=True)
        subprocess.run(["llvm-objcopy", "-O", "binary", "--remove-section=.bss", elf_path, bin_path], check=True)

        raw = open(bin_path, "rb").read()
        comp = lz4_compress_block(raw)

        hdr = bytearray(0x100)
        hdr[0:4] = b"NSO0"
        struct.pack_into("<III", hdr, 0x04, 0, 0, 1)            # flags = 1 (text LZ4 compressed!)
        struct.pack_into("<III", hdr, 0x10, 0x100, 0, len(raw)) # text: file_off=0x100, mem_off=0, decomp=len(raw)
        struct.pack_into("<III", hdr, 0x20, 0x100 + len(comp), len(raw), 0) # ro
        struct.pack_into("<III", hdr, 0x30, 0x100 + len(comp), len(raw), 0) # data
        struct.pack_into("<I", hdr, 0x3C, 32768)                # bss = 32 KiB
        struct.pack_into("<III", hdr, 0x60, len(comp), 0, 0)    # compressed sizes

        nso = bytes(hdr) + comp
        out_path = Path(__file__).resolve().parents[1] / "loader/sample_nso.h"
        with open(out_path, "w") as out:
            out.write("#pragma once\n#include <cstdint>\n\nnamespace mariachii::loader {\n\n")
            out.write(f"inline constexpr uint8_t kSampleNso[{len(nso)}] = {{\n")
            for i in range(0, len(nso), 16):
                out.write("    " + ", ".join(f"0x{b:02x}" for b in nso[i:i+16]) + ",\n")
            out.write("};\n\n} // namespace mariachii::loader\n")
        print(f"Built real LZ4-compressed Clang -O2 AArch64 NSO0: {len(nso)} B (raw={len(raw)} B -> lz4={len(comp)} B)")

if __name__ == "__main__":
    main()
