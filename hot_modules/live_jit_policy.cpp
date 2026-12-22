// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// Freestanding hot-reloadable JitTier2Emit policy module (ELF64 ET_REL x86-64 .o, ABI v2).
// Build: -std=c++20 -O3 -fPIC -fno-exceptions -fno-rtti -fno-stack-protector -Wall -Wextra -Werror -c

#include "platform/hot_abi.h"

#include <cstdint>

namespace {

constexpr uint32_t kJitMagic = 0x4A495432u; // "JIT2"

struct JitState {
    uint32_t magic;
    uint32_t reload_gen;
    uint64_t promote_queries;
    uint64_t reclaim_queries;
    const mariachii::hot::HotHostApi* host;
};

bool ShouldPromoteTier2(uint64_t /*guest_pc*/, uint32_t exec_count, uint32_t insn_count,
                        void* mod_state) {
    auto* st = static_cast<JitState*>(mod_state);
    if (!st || st->magic != kJitMagic) return false;
    (void)__atomic_add_fetch(&st->promote_queries, 1ull, __ATOMIC_RELAXED);
    return exec_count >= 128u && insn_count >= 6u && insn_count <= 256u;
}

uint32_t PickReclaimThresholdMib(uint64_t dm_free_bytes, uint32_t committed_mib, void* mod_state) {
    auto* st = static_cast<JitState*>(mod_state);
    if (!st || st->magic != kJitMagic) return 0u;
    (void)__atomic_add_fetch(&st->reclaim_queries, 1ull, __ATOMIC_RELAXED);
    constexpr uint64_t kMiB = 1024ull * 1024ull;
    if (dm_free_bytes < 1024ull * kMiB && committed_mib > 256u) {
        return 256u;
    }
    return 0u; // default
}

const mariachii::hot::HotJitOps kJitOps = {
    static_cast<uint32_t>(sizeof(mariachii::hot::HotJitOps)),
    0u,
    &ShouldPromoteTier2,
    &PickReclaimThresholdMib,
};

} // namespace

extern "C" int mariachii_hot_init(const mariachii::hot::HotHostApi* host, uint32_t slot,
                                  void* prev_state, void** out_state,
                                  const void** out_ops, uint32_t* out_ops_size) {
    if (!host || host->abi_version != mariachii::hot::kHotAbiVersion ||
        host->struct_size < sizeof(mariachii::hot::HotHostApi) ||
        !host->alloc_bytes || !host->free_bytes) {
        return -1;
    }
    if (slot != static_cast<uint32_t>(mariachii::hot::HotSlot::JitTier2Emit)) return -2;
    auto* st = static_cast<JitState*>(host->alloc_bytes(sizeof(JitState), 16u));
    if (!st) return -3;
    st->magic = kJitMagic;
    st->host = host;
    if (prev_state != nullptr) {
        const auto* prev = static_cast<const JitState*>(prev_state);
        if (__atomic_load_n(&prev->magic, __ATOMIC_ACQUIRE) == kJitMagic) {
            st->reload_gen = prev->reload_gen + 1u;
            st->promote_queries = __atomic_load_n(&prev->promote_queries, __ATOMIC_RELAXED);
            st->reclaim_queries = __atomic_load_n(&prev->reclaim_queries, __ATOMIC_RELAXED);
        } else {
            st->reload_gen = 1u;
        }
    } else {
        st->reload_gen = 1u;
    }
    *out_state = st;
    *out_ops = &kJitOps;
    *out_ops_size = static_cast<uint32_t>(sizeof(mariachii::hot::HotJitOps));
    return 0;
}

extern "C" void mariachii_hot_detach(void* state) {
    if (!state) return;
    auto* st = static_cast<JitState*>(state);
    if (st->magic != kJitMagic || !st->host || !st->host->free_bytes) return;
    auto free_fn = st->host->free_bytes;
    st->magic = 0u;
    free_fn(st);
}
