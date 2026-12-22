// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// Production-ABI native hot-reloadable SyncPolicy module (ELF64 ET_REL x86-64 .o).
// Compiles in ~60 ms with prospero-clang++ -O3 -march=znver2 -fPIC -fno-exceptions -fno-rtti -fno-stack-protector -c
// and streams directly over TCP :6546 into ps5_exec_alloc() without closing the running game.

#include <cstdint>
#include <utility>

#include "gpu/sync_classifier.h"
#include "platform/hot_abi.h"

namespace {

constexpr uint32_t kLiveSyncMagic = 0x4C53594Eu; // "LSYN"

struct LiveSyncState {
    uint32_t magic;
    uint32_t reload_gen;
    uint64_t calls;
    uint64_t early_releases;
    uint64_t defers;
    const mariachii::hot::HotHostApi* host;
};

bool ClassifySemLive(const void* input_pod, void* order_obj, void* shadow_order_obj,
                     void* out_result, void* mod_state) {
    auto* st = static_cast<LiveSyncState*>(mod_state);
    if (!st || st->magic != kLiveSyncMagic || !input_pod || !order_obj || !out_result) {
        return false;
    }
    const auto& in = *static_cast<const mariachii::gpu::SemClassifyInput*>(input_pod);
    auto& order = *static_cast<mariachii::gpu::CrossPageSemaphoreOrder*>(order_obj);
    auto* shadow_order = static_cast<mariachii::gpu::CrossPageSemaphoreOrder*>(shadow_order_obj);
    auto& out = *static_cast<mariachii::gpu::SemClassifyResult*>(out_result);

    out = mariachii::gpu::ClassifySemaphore(in, order, shadow_order);
    const uint64_t n = __atomic_add_fetch(&st->calls, 1ull, __ATOMIC_RELAXED);
    if (out.defer) {
        __atomic_add_fetch(&st->defers, 1ull, __ATOMIC_RELAXED);
    } else {
        __atomic_add_fetch(&st->early_releases, 1ull, __ATOMIC_RELAXED);
    }
    if ((n == 1ull || (n & 0x3FFFull) == 0ull) && st->host && st->host->log_msg) {
        st->host->log_msg("hot_sync[gen=%u]: calls=%llu early=%llu defer=%llu",
                          st->reload_gen,
                          static_cast<unsigned long long>(n),
                          static_cast<unsigned long long>(__atomic_load_n(&st->early_releases, __ATOMIC_RELAXED)),
                          static_cast<unsigned long long>(__atomic_load_n(&st->defers, __ATOMIC_RELAXED)));
    }
    return true;
}

const mariachii::hot::HotSyncOps kLiveSyncOps = {
    static_cast<uint32_t>(sizeof(mariachii::hot::HotSyncOps)),
    0u,
    &ClassifySemLive,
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
    if (slot != static_cast<uint32_t>(mariachii::hot::HotSlot::SyncPolicy)) {
        return -2;
    }
    auto* st = static_cast<LiveSyncState*>(host->alloc_bytes(sizeof(LiveSyncState), 16u));
    if (!st) return -3;

    st->magic = kLiveSyncMagic;
    st->host = host;
    if (prev_state != nullptr) {
        const auto* prev = static_cast<const LiveSyncState*>(prev_state);
        if (__atomic_load_n(&prev->magic, __ATOMIC_ACQUIRE) == kLiveSyncMagic) {
            st->reload_gen = prev->reload_gen + 1u;
            st->calls = __atomic_load_n(&prev->calls, __ATOMIC_RELAXED);
            st->early_releases = __atomic_load_n(&prev->early_releases, __ATOMIC_RELAXED);
            st->defers = __atomic_load_n(&prev->defers, __ATOMIC_RELAXED);
        } else {
            st->reload_gen = 1u;
            st->calls = st->early_releases = st->defers = 0ull;
        }
    } else {
        st->reload_gen = 1u;
        st->calls = st->early_releases = st->defers = 0ull;
    }

    *out_state = st;
    *out_ops = &kLiveSyncOps;
    *out_ops_size = static_cast<uint32_t>(sizeof(mariachii::hot::HotSyncOps));
    return 0;
}

extern "C" void mariachii_hot_detach(void* state) {
    if (!state) return;
    auto* st = static_cast<LiveSyncState*>(state);
    if (st->magic != kLiveSyncMagic || !st->host || !st->host->free_bytes) return;
    auto free_fn = st->host->free_bytes;
    st->magic = 0u;
    free_fn(st);
}
