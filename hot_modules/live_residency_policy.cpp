// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// Freestanding hot-reloadable ResidencyPolicy module (ELF64 ET_REL x86-64 .o, ABI v2).
// Build: -std=c++20 -O3 -fPIC -fno-exceptions -fno-rtti -fno-stack-protector -Wall -Wextra -Werror -c

#include "platform/hot_abi.h"

#include <cstdint>

namespace {

constexpr uint32_t kResidencyMagic = 0x52455344u; // "RESD"

struct ResidencyState {
    uint32_t magic;
    uint32_t reload_gen;
    uint64_t score_calls;
    uint64_t age_calls;
    const mariachii::hot::HotHostApi* host;
};

uint32_t ScoreEvictBudget(uint64_t dm_free_bytes, uint32_t vram_mib, void* mod_state) {
    auto* st = static_cast<ResidencyState*>(mod_state);
    if (!st || st->magic != kResidencyMagic) return 0u;
    (void)__atomic_add_fetch(&st->score_calls, 1ull, __ATOMIC_RELAXED);
    constexpr uint64_t kMiB = 1024ull * 1024ull;
    if (dm_free_bytes < 512ull * kMiB && vram_mib > 1024u) {
        return 256u; // emergency trim target in MiB
    }
    if (dm_free_bytes < 1280ull * kMiB && vram_mib > 2400u) {
        return 128u;
    }
    return 0u; // defer to default policy when headroom is healthy
}

uint32_t PickStaleAge(uint64_t dm_free_bytes, uint32_t vram_mib, uint32_t base_age, void* mod_state) {
    auto* st = static_cast<ResidencyState*>(mod_state);
    if (!st || st->magic != kResidencyMagic) return 0u;
    (void)__atomic_add_fetch(&st->age_calls, 1ull, __ATOMIC_RELAXED);
    constexpr uint64_t kMiB = 1024ull * 1024ull;
    if (dm_free_bytes >= 2048ull * kMiB && vram_mib <= 2750u) {
        return base_age < 2400u ? 2400u : base_age;
    }
    return 0u; // default
}

const mariachii::hot::HotResidencyOps kResidencyOps = {
    static_cast<uint32_t>(sizeof(mariachii::hot::HotResidencyOps)),
    0u,
    &ScoreEvictBudget,
    &PickStaleAge,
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
    if (slot != static_cast<uint32_t>(mariachii::hot::HotSlot::ResidencyPolicy)) return -2;
    auto* st = static_cast<ResidencyState*>(host->alloc_bytes(sizeof(ResidencyState), 16u));
    if (!st) return -3;
    st->magic = kResidencyMagic;
    st->host = host;
    if (prev_state != nullptr) {
        const auto* prev = static_cast<const ResidencyState*>(prev_state);
        if (__atomic_load_n(&prev->magic, __ATOMIC_ACQUIRE) == kResidencyMagic) {
            st->reload_gen = prev->reload_gen + 1u;
            st->score_calls = __atomic_load_n(&prev->score_calls, __ATOMIC_RELAXED);
            st->age_calls = __atomic_load_n(&prev->age_calls, __ATOMIC_RELAXED);
        } else {
            st->reload_gen = 1u;
        }
    } else {
        st->reload_gen = 1u;
    }
    *out_state = st;
    *out_ops = &kResidencyOps;
    *out_ops_size = static_cast<uint32_t>(sizeof(mariachii::hot::HotResidencyOps));
    return 0;
}

extern "C" void mariachii_hot_detach(void* state) {
    if (!state) return;
    auto* st = static_cast<ResidencyState*>(state);
    if (st->magic != kResidencyMagic || !st->host || !st->host->free_bytes) return;
    auto free_fn = st->host->free_bytes;
    st->magic = 0u;
    free_fn(st);
}
