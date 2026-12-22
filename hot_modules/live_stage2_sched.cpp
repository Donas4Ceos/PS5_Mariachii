// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// Freestanding hot-reloadable Stage2Sched module (ELF64 ET_REL x86-64 .o, ABI v2).
// Build: -std=c++20 -O3 -fPIC -fno-exceptions -fno-rtti -fno-stack-protector -Wall -Wextra -Werror -c

#include "platform/hot_abi.h"

#include <cstdint>

namespace {

constexpr uint32_t kStage2Magic = 0x53544732u; // "STG2"

struct Stage2State {
    uint32_t magic;
    uint32_t reload_gen;
    uint64_t chunk_picks;
    uint64_t worker_picks;
    const mariachii::hot::HotHostApi* host;
};

uint32_t PickChunkDraws(uint32_t total_draws, uint32_t workers, void* mod_state) {
    auto* st = static_cast<Stage2State*>(mod_state);
    if (!st || st->magic != kStage2Magic || workers == 0u) return 0u;
    (void)__atomic_add_fetch(&st->chunk_picks, 1ull, __ATOMIC_RELAXED);
    if (total_draws < 256u) return 48u;
    if (total_draws < 1500u) return 64u;
    const uint32_t target = total_draws / (workers * 6u);
    if (target < 48u) return 48u;
    if (target > 160u) return 160u;
    return target;
}

uint32_t PickWorkerCount(uint32_t total_draws, uint32_t max_workers, void* mod_state) {
    auto* st = static_cast<Stage2State*>(mod_state);
    if (!st || st->magic != kStage2Magic || max_workers == 0u) return 0u;
    (void)__atomic_add_fetch(&st->worker_picks, 1ull, __ATOMIC_RELAXED);
    if (total_draws < 96u) return 1u;
    if (total_draws < 320u) return max_workers < 2u ? max_workers : 2u;
    return max_workers;
}

const mariachii::hot::HotStage2Ops kStage2Ops = {
    static_cast<uint32_t>(sizeof(mariachii::hot::HotStage2Ops)),
    0u,
    &PickChunkDraws,
    &PickWorkerCount,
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
    if (slot != static_cast<uint32_t>(mariachii::hot::HotSlot::Stage2Sched)) return -2;
    auto* st = static_cast<Stage2State*>(host->alloc_bytes(sizeof(Stage2State), 16u));
    if (!st) return -3;
    st->magic = kStage2Magic;
    st->host = host;
    if (prev_state != nullptr) {
        const auto* prev = static_cast<const Stage2State*>(prev_state);
        if (__atomic_load_n(&prev->magic, __ATOMIC_ACQUIRE) == kStage2Magic) {
            st->reload_gen = prev->reload_gen + 1u;
            st->chunk_picks = __atomic_load_n(&prev->chunk_picks, __ATOMIC_RELAXED);
            st->worker_picks = __atomic_load_n(&prev->worker_picks, __ATOMIC_RELAXED);
        } else {
            st->reload_gen = 1u;
        }
    } else {
        st->reload_gen = 1u;
    }
    *out_state = st;
    *out_ops = &kStage2Ops;
    *out_ops_size = static_cast<uint32_t>(sizeof(mariachii::hot::HotStage2Ops));
    return 0;
}

extern "C" void mariachii_hot_detach(void* state) {
    if (!state) return;
    auto* st = static_cast<Stage2State*>(state);
    if (st->magic != kStage2Magic || !st->host || !st->host->free_bytes) return;
    auto free_fn = st->host->free_bytes;
    st->magic = 0u;
    free_fn(st);
}
