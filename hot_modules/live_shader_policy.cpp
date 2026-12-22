// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// Freestanding hot-reloadable ShaderPolicy module (ELF64 ET_REL x86-64 .o, ABI v2).
// Build: -std=c++20 -O3 -fPIC -fno-exceptions -fno-rtti -fno-stack-protector -Wall -Wextra -Werror -c

#include "platform/hot_abi.h"

#include <cstdint>

namespace {

constexpr uint32_t kShaderMagic = 0x53484452u; // "SHDR"

struct ShaderPolicyState {
    uint32_t magic;
    uint32_t reload_gen;
    uint64_t queries;
    uint64_t force_sync;
    uint64_t force_bg;
    const mariachii::hot::HotHostApi* host;
};

uint32_t ShouldDeferBgAco(uint64_t /*vs_va*/, uint64_t /*fs_va*/, uint32_t color_att_count,
                          uint32_t flags, void* mod_state) {
    auto* st = static_cast<ShaderPolicyState*>(mod_state);
    if (!st || st->magic != kShaderMagic) return 0u;
    (void)__atomic_add_fetch(&st->queries, 1ull, __ATOMIC_RELAXED);
    const bool has_ssbo_write = (flags & mariachii::hot::kHotShaderFlagHasSsboWrite) != 0u;
    const bool gpl_ready = (flags & mariachii::hot::kHotShaderFlagGplReady) != 0u;
    const bool is_mesh = (flags & mariachii::hot::kHotShaderFlagIsMesh) != 0u;
    if (has_ssbo_write || is_mesh) {
        (void)__atomic_add_fetch(&st->force_sync, 1ull, __ATOMIC_RELAXED);
        return 1u; // force sync compile
    }
    if (gpl_ready && color_att_count > 0u) {
        (void)__atomic_add_fetch(&st->force_bg, 1ull, __ATOMIC_RELAXED);
        return 2u; // force background ACO optimization while GPL fast-link draws immediately
    }
    return 0u; // default
}

const mariachii::hot::HotShaderOps kShaderOps = {
    static_cast<uint32_t>(sizeof(mariachii::hot::HotShaderOps)),
    0u,
    &ShouldDeferBgAco,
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
    if (slot != static_cast<uint32_t>(mariachii::hot::HotSlot::ShaderPolicy)) return -2;
    auto* st = static_cast<ShaderPolicyState*>(host->alloc_bytes(sizeof(ShaderPolicyState), 16u));
    if (!st) return -3;
    st->magic = kShaderMagic;
    st->host = host;
    if (prev_state != nullptr) {
        const auto* prev = static_cast<const ShaderPolicyState*>(prev_state);
        if (__atomic_load_n(&prev->magic, __ATOMIC_ACQUIRE) == kShaderMagic) {
            st->reload_gen = prev->reload_gen + 1u;
            st->queries = __atomic_load_n(&prev->queries, __ATOMIC_RELAXED);
            st->force_sync = __atomic_load_n(&prev->force_sync, __ATOMIC_RELAXED);
            st->force_bg = __atomic_load_n(&prev->force_bg, __ATOMIC_RELAXED);
        } else {
            st->reload_gen = 1u;
        }
    } else {
        st->reload_gen = 1u;
    }
    *out_state = st;
    *out_ops = &kShaderOps;
    *out_ops_size = static_cast<uint32_t>(sizeof(mariachii::hot::HotShaderOps));
    return 0;
}

extern "C" void mariachii_hot_detach(void* state) {
    if (!state) return;
    auto* st = static_cast<ShaderPolicyState*>(state);
    if (st->magic != kShaderMagic || !st->host || !st->host->free_bytes) return;
    auto free_fn = st->host->free_bytes;
    st->magic = 0u;
    free_fn(st);
}
