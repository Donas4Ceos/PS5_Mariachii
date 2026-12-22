// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// Freestanding hot-reloadable Stage1Prep module (ELF64 ET_REL x86-64 .o, ABI v2).
// Build: -std=c++20 -O3 -fPIC -fno-exceptions -fno-rtti -fno-stack-protector -Wall -Wextra -Werror -c

#include "platform/hot_abi.h"

#include <cstdint>

namespace {

constexpr uint32_t kStage1Magic = 0x53544731u; // "STG1"

struct Stage1State {
    uint32_t magic;
    uint32_t reload_gen;
    uint64_t frames_begun;
    uint64_t prefix_queries;
    uint64_t mme_macros;
    const mariachii::hot::HotHostApi* host;
};

bool OnFrameBegin(uint32_t /*slot*/, uint64_t frame_seq, void* mod_state) {
    auto* st = static_cast<Stage1State*>(mod_state);
    if (!st || st->magic != kStage1Magic) return false;
    const uint64_t n = __atomic_add_fetch(&st->frames_begun, 1ull, __ATOMIC_RELAXED);
    if (n == 1ull && st->host && st->host->log_msg) {
        st->host->log_msg("hot_stage1[gen=%u]: active at frame=%llu",
                          st->reload_gen, static_cast<unsigned long long>(frame_seq));
    }
    return true;
}

int32_t ShouldPreparePrefix(uint32_t draw_count, uint32_t planned_count, void* mod_state) {
    auto* st = static_cast<Stage1State*>(mod_state);
    if (!st || st->magic != kStage1Magic) return -1;
    (void)__atomic_add_fetch(&st->prefix_queries, 1ull, __ATOMIC_RELAXED);
    // Prepare early prefix when draw stream has grown by at least 64 draws beyond planned prefix.
    if (draw_count >= planned_count + 64u) return 1;
    return 0;
}

bool OnMme64Macro(uint32_t /*method*/, uint32_t /*param_count*/, uint32_t /*subch*/, void* mod_state) {
    auto* st = static_cast<Stage1State*>(mod_state);
    if (!st || st->magic != kStage1Magic) return false;
    (void)__atomic_add_fetch(&st->mme_macros, 1ull, __ATOMIC_RELAXED);
    return false; // observe without overriding default MME64 execution
}

const mariachii::hot::HotStage1Ops kStage1Ops = {
    static_cast<uint32_t>(sizeof(mariachii::hot::HotStage1Ops)),
    0u,
    &OnFrameBegin,
    &ShouldPreparePrefix,
    &OnMme64Macro,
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
    if (slot != static_cast<uint32_t>(mariachii::hot::HotSlot::Stage1Prep)) return -2;
    auto* st = static_cast<Stage1State*>(host->alloc_bytes(sizeof(Stage1State), 16u));
    if (!st) return -3;
    st->magic = kStage1Magic;
    st->host = host;
    if (prev_state != nullptr) {
        const auto* prev = static_cast<const Stage1State*>(prev_state);
        if (__atomic_load_n(&prev->magic, __ATOMIC_ACQUIRE) == kStage1Magic) {
            st->reload_gen = prev->reload_gen + 1u;
            st->frames_begun = __atomic_load_n(&prev->frames_begun, __ATOMIC_RELAXED);
            st->prefix_queries = __atomic_load_n(&prev->prefix_queries, __ATOMIC_RELAXED);
            st->mme_macros = __atomic_load_n(&prev->mme_macros, __ATOMIC_RELAXED);
        } else {
            st->reload_gen = 1u;
        }
    } else {
        st->reload_gen = 1u;
    }
    *out_state = st;
    *out_ops = &kStage1Ops;
    *out_ops_size = static_cast<uint32_t>(sizeof(mariachii::hot::HotStage1Ops));
    return 0;
}

extern "C" void mariachii_hot_detach(void* state) {
    if (!state) return;
    auto* st = static_cast<Stage1State*>(state);
    if (st->magic != kStage1Magic || !st->host || !st->host->free_bytes) return;
    auto free_fn = st->host->free_bytes;
    st->magic = 0u;
    free_fn(st);
}
