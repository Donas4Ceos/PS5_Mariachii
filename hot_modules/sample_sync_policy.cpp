// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// Sample native hot-reloadable SyncPolicy module (ELF64 ET_REL x86-64 .o, ABI v2).
// Build: -O3 -fPIC -fno-exceptions -fno-rtti -fno-stack-protector -Wall -Wextra -Werror -c

#include "platform/hot_abi.h"

#include <cstddef>
#include <cstdint>

namespace {

constexpr uint32_t kSampleStateMagic = 0x53594E43u; // "SYNC"

// Exercises .rodata PC-relative relocations inside the RX slab.
constexpr uint32_t kDecisionTable[4] = {0x11u, 0x22u, 0x33u, 0x44u};

// Exercises writable .data/.bss relocations inside the RW tail page.
uint32_t g_module_touch_counter = 1u;

struct SampleSyncState {
    uint32_t magic;
    uint32_t reload_gen;
    uint32_t call_count;
    uint32_t last_decision;
    uint64_t last_ns;
    const mariachii::hot::HotHostApi* host;
};

struct SampleSemInput {
    uint32_t kind;
    uint32_t payload;
};

struct SampleSemResult {
    uint32_t decision;
    uint32_t reload_gen;
    uint32_t call_count;
    uint32_t payload_echo;
    uint64_t timestamp_ns;
};

bool ClassifySem(const void* input_pod, void* /*order_obj*/, void* /*shadow_order_obj*/,
                 void* out_result, void* mod_state) {
    auto* st = static_cast<SampleSyncState*>(mod_state);
    if (!st || st->magic != kSampleStateMagic || !st->host || !input_pod || !out_result) {
        return false;
    }
    SampleSemInput in{};
    st->host->mem_copy(&in, input_pod, sizeof(in));

    const uint32_t decision = kDecisionTable[in.kind & 3u];
    const uint64_t ts = st->host->now_ns ? st->host->now_ns() : 0ull;
    const uint32_t calls = __atomic_add_fetch(&st->call_count, 1u, __ATOMIC_RELAXED);
    __atomic_store_n(&st->last_decision, decision, __ATOMIC_RELAXED);
    __atomic_store_n(&st->last_ns, ts, __ATOMIC_RELAXED);
    (void)__atomic_add_fetch(&g_module_touch_counter, 1u, __ATOMIC_RELAXED);

    SampleSemResult res{};
    res.decision = decision;
    res.reload_gen = st->reload_gen;
    res.call_count = calls;
    res.payload_echo = in.payload ^ 0xA5A5u;
    res.timestamp_ns = ts;
    st->host->mem_copy(out_result, &res, sizeof(res));
    return true;
}

const mariachii::hot::HotSyncOps kSyncOps = {
    static_cast<uint32_t>(sizeof(mariachii::hot::HotSyncOps)),
    0u,
    &ClassifySem,
};

} // namespace

extern "C" int mariachii_hot_init(const mariachii::hot::HotHostApi* host, uint32_t slot,
                                  void* prev_state, void** out_state,
                                  const void** out_ops, uint32_t* out_ops_size) {
    if (!host || host->abi_version != mariachii::hot::kHotAbiVersion ||
        host->struct_size < sizeof(mariachii::hot::HotHostApi) ||
        !host->alloc_bytes || !host->free_bytes || !host->mem_copy) {
        return -1;
    }
    if (slot != static_cast<uint32_t>(mariachii::hot::HotSlot::SyncPolicy)) {
        return -2;
    }
    auto* st = static_cast<SampleSyncState*>(host->alloc_bytes(sizeof(SampleSyncState), 16u));
    if (!st) return -3;

    st->magic = kSampleStateMagic;
    st->host = host;
    if (prev_state != nullptr) {
        const auto* prev = static_cast<const SampleSyncState*>(prev_state);
        if (__atomic_load_n(&prev->magic, __ATOMIC_ACQUIRE) == kSampleStateMagic) {
            st->reload_gen = prev->reload_gen + 1u;
            st->call_count = __atomic_load_n(&prev->call_count, __ATOMIC_RELAXED);
            st->last_decision = __atomic_load_n(&prev->last_decision, __ATOMIC_RELAXED);
            st->last_ns = __atomic_load_n(&prev->last_ns, __ATOMIC_RELAXED);
        } else {
            st->reload_gen = 1u;
        }
    } else {
        st->reload_gen = 1u;
    }

    *out_state = st;
    *out_ops = &kSyncOps;
    *out_ops_size = static_cast<uint32_t>(sizeof(mariachii::hot::HotSyncOps));
    return 0;
}

extern "C" void mariachii_hot_detach(void* state) {
    if (!state) return;
    auto* st = static_cast<SampleSyncState*>(state);
    if (st->magic != kSampleStateMagic || !st->host || !st->host->free_bytes) return;
    auto free_fn = st->host->free_bytes;
    st->magic = 0u;
    free_fn(st);
}
