// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// Freestanding hot-reloadable HleServiceHook module (ELF64 ET_REL x86-64 .o, ABI v2).
// Build: -std=c++20 -O3 -fPIC -fno-exceptions -fno-rtti -fno-stack-protector -Wall -Wextra -Werror -c

#include "platform/hot_abi.h"

#include <cstdint>

namespace {

constexpr uint32_t kHleMagic = 0x484C4548u; // "HLEH"

struct HleState {
    uint32_t magic;
    uint32_t reload_gen;
    uint64_t observed_calls;
    uint64_t overridden_calls;
    const mariachii::hot::HotHostApi* host;
};

bool OnServiceCall(const char* svc_name, uint32_t cmd_id, uint32_t /*dom_kind*/,
                   uint32_t* args4, int32_t* out_rc, void* mod_state) {
    auto* st = static_cast<HleState*>(mod_state);
    if (!st || st->magic != kHleMagic) return false;
    (void)__atomic_add_fetch(&st->observed_calls, 1ull, __ATOMIC_RELAXED);
    // Synthetic probe hook for testing/live overrides: cmd_id == 0x7FFF0001u returns args4[0] + 1.
    if (svc_name != nullptr && cmd_id == 0x7FFF0001u && out_rc != nullptr) {
        (void)__atomic_add_fetch(&st->overridden_calls, 1ull, __ATOMIC_RELAXED);
        const uint32_t arg0 = args4 ? args4[0] : 0u;
        *out_rc = static_cast<int32_t>(arg0 + 1u);
        return true;
    }
    return false; // fall through to normal built-in HLE dispatch
}

const mariachii::hot::HotHleOps kHleOps = {
    static_cast<uint32_t>(sizeof(mariachii::hot::HotHleOps)),
    0u,
    &OnServiceCall,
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
    if (slot != static_cast<uint32_t>(mariachii::hot::HotSlot::HleServiceHook)) return -2;
    auto* st = static_cast<HleState*>(host->alloc_bytes(sizeof(HleState), 16u));
    if (!st) return -3;
    st->magic = kHleMagic;
    st->host = host;
    if (prev_state != nullptr) {
        const auto* prev = static_cast<const HleState*>(prev_state);
        if (__atomic_load_n(&prev->magic, __ATOMIC_ACQUIRE) == kHleMagic) {
            st->reload_gen = prev->reload_gen + 1u;
            st->observed_calls = __atomic_load_n(&prev->observed_calls, __ATOMIC_RELAXED);
            st->overridden_calls = __atomic_load_n(&prev->overridden_calls, __ATOMIC_RELAXED);
        } else {
            st->reload_gen = 1u;
        }
    } else {
        st->reload_gen = 1u;
    }
    *out_state = st;
    *out_ops = &kHleOps;
    *out_ops_size = static_cast<uint32_t>(sizeof(mariachii::hot::HotHleOps));
    return 0;
}

extern "C" void mariachii_hot_detach(void* state) {
    if (!state) return;
    auto* st = static_cast<HleState*>(state);
    if (st->magic != kHleMagic || !st->host || !st->host->free_bytes) return;
    auto free_fn = st->host->free_bytes;
    st->magic = 0u;
    free_fn(st);
}
