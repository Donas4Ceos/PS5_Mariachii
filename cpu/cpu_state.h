// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstddef>
#include <cstdint>

namespace mariachii::cpu {

enum class HaltReason : uint32_t {
    None = 0,
    Svc = 1,
    Brk = 2,
    Return = 3,
    UncompiledBranch = 4,
    InvalidInsn = 5,
    SliceDone = 6,
};

// R14 points inside CpuState so every unpinned GPR uses a signed disp8.
// The hot code, helper ABI and fault handler must agree on this bias.
inline constexpr int32_t kJitStateBias = 160;
// Host register R15 holds fastmem_base.
struct alignas(64) CpuState {
    uint64_t x[31]{};           // 0x000..0x0F7: X0..X30
    uint64_t sp = 0;            // 0x0F8: SP_EL0
    uint64_t pc = 0;            // 0x100: Current guest PC
    uint32_t nzcv = 0;          // 0x108: N(31) Z(30) C(29) V(28)
    uint32_t halt_reason = 0;   // 0x10C: HaltReason
    uint32_t svc_num = 0;       // 0x110: SVC immediate
    uint32_t core_id = 0;       // 0x114: Guest core index (0..3)
    uint64_t tpidr_el0 = 0;     // 0x118: Guest writable TLS register
    uint64_t tpidrro_el0 = 0;   // 0x120: Guest read-only TLS register (TLS base)
    uint8_t* fastmem_base = nullptr; // 0x128: Base of 256 GiB fastmem window
    uint64_t cntpct_mul = 0;    // 0x130: 32.32 fixed-point (guest_hz / host_tsc_hz)
    uint64_t cntpct_base = 0;   // 0x138: Host rdtsc at guest boot
    uint64_t excl_addr = 0;     // 0x140: Exclusive monitor address
    uint64_t excl_val = 0;      // 0x148: Exclusive monitor value
    uint64_t excl_valid = 0;    // 0x150: Exclusive monitor active flag
    const volatile uint32_t* preempt_ptr = nullptr; // 0x158: Per-core priority preemption flag (non-null)
    alignas(16) uint64_t v[32][2]{}; // 0x160..0x35F: V0..V31 (128-bit NEON/FP)
    uint32_t rsb_idx = 0;       // 0x360: 16-slot software Return Stack Buffer head (0..15)
    uint32_t jit_flags = 0;     // 0x364: private condition flags while executing translated blocks
    uint64_t rsb_guest[16]{};   // 0x368..0x3E7: Guest return PCs pushed by BL/BLR
    uint64_t rsb_host[16]{};    // 0x3E8..0x467: Host RX return addresses
    uint64_t excl_val_hi = 0;   // 0x468: Exclusive monitor value, upper 64 bits (LDXP/STXP of X registers)
    uint64_t trampoline_rsp = 0; // 0x470: Host RSP inside trampoline CallReg frame for O(1) HW-RSB unwind
    uint8_t* dirty_pages = nullptr; // 0x478: 8 MiB lock-free byte table indexed by (cpu_va >> 12) & 0x7FFFFFu
    static constexpr uint32_t kIcacheEntries = 1024;
    struct IcacheEntry {
        uint64_t guest_pc = ~0ull;
        uint64_t host_rx = 0;
    };
    alignas(16) IcacheEntry icache[kIcacheEntries]{}; // 0x480: 16 KiB L1D-resident XOR-hashed BLR/BR jump cache
    uint8_t* const* dirty_pages_ptr = nullptr;        // 0x4480: optional pointer to rotating active dirty-page table
    const volatile uint32_t* waiters_ptr = nullptr;   // 0x4488: optional per-core has_waiters flag for WFE/YIELD
    uint32_t jit_epoch = 0;                           // 0x4490: synced with A64Jit::jit_epoch_ to flush icache/RSB on reclaim
    uint32_t pad_rw_ = 0;
    const uint8_t* read_watch_table = nullptr;        // 0x4498: 512 KiB read-only bloom byte table indexed by (cpu_va >> 10) & 0x7FFFF
    void (*read_watch_fn)(uint64_t, void*) = nullptr; // 0x44A0: cold-stub callback on bloom hit
    void* read_watch_ctx = nullptr;                   // 0x44A8: SsboReadWatcher* context
};

static_assert(offsetof(CpuState, x) == 0x000);
static_assert(offsetof(CpuState, sp) == 0x0F8);
static_assert(offsetof(CpuState, pc) == 0x100);
static_assert(offsetof(CpuState, nzcv) == 0x108);
static_assert(offsetof(CpuState, halt_reason) == 0x10C);
static_assert(offsetof(CpuState, svc_num) == 0x110);
static_assert(offsetof(CpuState, core_id) == 0x114);
static_assert(offsetof(CpuState, tpidr_el0) == 0x118);
static_assert(offsetof(CpuState, tpidrro_el0) == 0x120);
static_assert(offsetof(CpuState, fastmem_base) == 0x128);
static_assert(offsetof(CpuState, cntpct_mul) == 0x130);
static_assert(offsetof(CpuState, cntpct_base) == 0x138);
static_assert(offsetof(CpuState, excl_addr) == 0x140);
static_assert(offsetof(CpuState, excl_val) == 0x148);
static_assert(offsetof(CpuState, excl_valid) == 0x150);
static_assert(offsetof(CpuState, preempt_ptr) == 0x158);
static_assert(offsetof(CpuState, v) == 0x160);
static_assert(offsetof(CpuState, rsb_idx) == 0x360);
static_assert(offsetof(CpuState, rsb_guest) == 0x368);
static_assert(offsetof(CpuState, rsb_host) == 0x3E8);
static_assert(offsetof(CpuState, excl_val_hi) == 0x468);
static_assert(offsetof(CpuState, trampoline_rsp) == 0x470);
static_assert(offsetof(CpuState, dirty_pages) == 0x478);
static_assert(offsetof(CpuState, icache) == 0x480);

static constexpr uint32_t kDirtyPageShift = 14u;              // 16 KiB page granularity (2 MiB table fits in L3/L1D)
static constexpr uint32_t kDirtyPageSize = 1u << kDirtyPageShift;
static constexpr size_t kDirtyPageEntries = 1ull << 21;       // 2 MiB table (32 GiB unique 16 KiB pages)
static constexpr uint64_t kDirtyPageMask = kDirtyPageEntries - 1ull; // 0x1FFFFFu
static constexpr uint8_t kDirtyPageCpuBit = 1u;               // Guest CPU / JIT / DMA write
static constexpr uint8_t kDirtyPageGpuReadbackBit = 4u;       // GPU->guest SSBO readback (invalidates RO/VB/tex, skipped by GW PreSync)

static constexpr uint32_t kReadWatchShift = 10u;              // 1 KiB block granularity for SSBO read-watch bloom
static constexpr size_t kReadWatchEntries = 1ull << 19;       // 512 KiB read-only byte table
static constexpr uint64_t kReadWatchMask = kReadWatchEntries - 1ull; // 0x7FFFFu

// Lock-free relaxed write-marking for HLE / JIT runtime helper guest memory writes.
inline void MarkGuestDirtyPages(uint8_t* dirty_pages, uint64_t cpu_va, uint64_t bytes) {
    if (dirty_pages == nullptr || bytes == 0ull) return;
    const uint64_t p0 = cpu_va >> kDirtyPageShift;
    const uint64_t p1 = (cpu_va + bytes - 1ull) >> kDirtyPageShift;
    const uint64_t npages = (p1 - p0) + 1ull;
    if (npages >= kDirtyPageEntries) {
        for (size_t i = 0; i < kDirtyPageEntries; ++i) {
            __atomic_store_n(&dirty_pages[i], kDirtyPageCpuBit, __ATOMIC_RELAXED);
        }
        return;
    }
    for (uint64_t p = p0; p <= p1; ++p) {
        __atomic_store_n(&dirty_pages[p & kDirtyPageMask], kDirtyPageCpuBit, __ATOMIC_RELAXED);
    }
}

// Marks guest pages touched exclusively by GPU SSBO readbacks (ORs bit 2 without setting CPU bit 0).
inline void MarkGuestGpuReadbackPages(uint8_t* dirty_pages, uint64_t cpu_va, uint64_t bytes) {
    if (dirty_pages == nullptr || bytes == 0ull) return;
    const uint64_t p0 = cpu_va >> kDirtyPageShift;
    const uint64_t p1 = (cpu_va + bytes - 1ull) >> kDirtyPageShift;
    const uint64_t npages = (p1 - p0) + 1ull;
    if (npages >= kDirtyPageEntries) {
        for (size_t i = 0; i < kDirtyPageEntries; ++i) {
            __atomic_fetch_or(&dirty_pages[i], kDirtyPageGpuReadbackBit, __ATOMIC_RELAXED);
        }
        return;
    }
    for (uint64_t p = p0; p <= p1; ++p) {
        __atomic_fetch_or(&dirty_pages[p & kDirtyPageMask], kDirtyPageGpuReadbackBit, __ATOMIC_RELAXED);
    }
}

inline bool IsGuestDirtyPageRange(const uint8_t* dirty_pages, uint64_t cpu_va, uint64_t bytes) {
    if (dirty_pages == nullptr || bytes == 0ull) return true;
    const uint64_t p0 = cpu_va >> kDirtyPageShift;
    const uint64_t p1 = (cpu_va + bytes - 1ull) >> kDirtyPageShift;
    if ((p1 - p0) + 1ull >= kDirtyPageEntries) return true;
    for (uint64_t p = p0; p <= p1; ++p) {
        if (__atomic_load_n(&dirty_pages[p & kDirtyPageMask], __ATOMIC_RELAXED) != 0u) return true;
    }
    return false;
}

} // namespace mariachii::cpu
