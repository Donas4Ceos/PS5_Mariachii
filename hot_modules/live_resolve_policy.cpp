// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// Freestanding hot-reloadable ResolvePolicy module (ELF64 ET_REL x86-64 .o, ABI v2).
// Allows live hot-swap tuning of 2D-Array promotion, compute sub-slice routing, and volume clear values
// without restarting Mariachii or redeploying eboot.bin.
// Build: -std=c++20 -O3 -fPIC -fno-exceptions -fno-rtti -fno-stack-protector -Wall -Wextra -Werror -c

#include "platform/hot_abi.h"

#include <cstdint>

namespace {

constexpr uint32_t kResolveMagic = 0x52534C56u; // "RSLV"

struct ResolvePolicyState {
    uint32_t magic;
    uint32_t reload_gen;
    uint64_t promo_queries;
    uint64_t promo_allows;
    uint64_t subslice_queries;
    uint64_t clear_queries;
    const mariachii::hot::HotHostApi* host;
};

uint32_t Check2dArrayPromo(uint64_t /*tex_gva*/, uint32_t width, uint32_t height,
                           uint32_t depth, uint32_t /*nmip*/, uint32_t /*vk_fmt*/,
                           uint32_t hit_layers, uint32_t flags, void* mod_state) {
    auto* st = static_cast<ResolvePolicyState*>(mod_state);
    if (!st || st->magic != kResolveMagic) return 0u;
    (void)__atomic_add_fetch(&st->promo_queries, 1ull, __ATOMIC_RELAXED);
    if ((flags & mariachii::hot::kHotResolveFlagEligibility) != 0u) {
        const bool allow =
            (depth >= 2u && depth <= 24u && width <= 2048u && height <= 2048u) ||
            (depth > 24u && depth <= 128u && width <= 512u && height <= 512u);
        if (allow) {
            (void)__atomic_add_fetch(&st->promo_allows, 1ull, __ATOMIC_RELAXED);
            return 1u;
        }
        return 2u;
    }
    const bool hit_l0m0 = (flags & mariachii::hot::kHotResolveFlagHitLayer0Mip0) != 0u;
    const bool vol_t5 = (flags & mariachii::hot::kHotResolveFlagVolIsType5) != 0u;
    if (hit_l0m0 || vol_t5 || hit_layers >= 2u) {
        (void)__atomic_add_fetch(&st->promo_allows, 1ull, __ATOMIC_RELAXED);
        return 1u;
    }
    return 0u;
}

uint32_t ShouldRouteVolSubslice(uint64_t /*tex_gva*/, uint64_t /*vol_gva*/,
                                uint32_t /*width*/, uint32_t /*height*/, uint32_t /*layer*/,
                                uint32_t base_mip, uint32_t vl_mips,
                                uint32_t /*is_storage*/, void* mod_state) {
    auto* st = static_cast<ResolvePolicyState*>(mod_state);
    if (!st || st->magic != kResolveMagic) return 0u;
    (void)__atomic_add_fetch(&st->subslice_queries, 1ull, __ATOMIC_RELAXED);
    return (base_mip < vl_mips) ? 1u : 2u;
}

bool PickVolClearRgba(uint64_t /*tex_gva*/, uint32_t /*width*/, uint32_t /*height*/,
                      uint32_t /*depth*/, uint32_t /*vk_fmt*/,
                      float out_rgba[4], void* mod_state) {
    auto* st = static_cast<ResolvePolicyState*>(mod_state);
    if (!st || st->magic != kResolveMagic || !out_rgba) return false;
    (void)__atomic_add_fetch(&st->clear_queries, 1ull, __ATOMIC_RELAXED);
    return false; // default {0,0,0,1}
}

const mariachii::hot::HotResolveOps kResolveOps = {
    static_cast<uint32_t>(sizeof(mariachii::hot::HotResolveOps)),
    0u,
    &Check2dArrayPromo,
    &ShouldRouteVolSubslice,
    &PickVolClearRgba,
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
    if (slot != static_cast<uint32_t>(mariachii::hot::HotSlot::ResolvePolicy)) return -2;
    auto* st = static_cast<ResolvePolicyState*>(host->alloc_bytes(sizeof(ResolvePolicyState), 16u));
    if (!st) return -3;
    st->magic = kResolveMagic;
    st->host = host;
    if (prev_state != nullptr) {
        const auto* prev = static_cast<const ResolvePolicyState*>(prev_state);
        if (__atomic_load_n(&prev->magic, __ATOMIC_ACQUIRE) == kResolveMagic) {
            st->reload_gen = prev->reload_gen + 1u;
            st->promo_queries = __atomic_load_n(&prev->promo_queries, __ATOMIC_RELAXED);
            st->promo_allows = __atomic_load_n(&prev->promo_allows, __ATOMIC_RELAXED);
            st->subslice_queries = __atomic_load_n(&prev->subslice_queries, __ATOMIC_RELAXED);
            st->clear_queries = __atomic_load_n(&prev->clear_queries, __ATOMIC_RELAXED);
        } else {
            st->reload_gen = 1u;
        }
    } else {
        st->reload_gen = 1u;
    }
    *out_state = st;
    *out_ops = &kResolveOps;
    *out_ops_size = static_cast<uint32_t>(sizeof(mariachii::hot::HotResolveOps));
    return 0;
}

extern "C" void mariachii_hot_detach(void* state) {
    if (!state) return;
    auto* st = static_cast<ResolvePolicyState*>(state);
    if (st->magic != kResolveMagic || !st->host || !st->host->free_bytes) return;
    auto free_fn = st->host->free_bytes;
    st->magic = 0u;
    free_fn(st);
}
