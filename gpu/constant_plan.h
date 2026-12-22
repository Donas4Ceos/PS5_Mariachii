// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: MIT
#pragma once

#include "gpu/draw_packet.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <atomic>
#include <cstdint>

namespace mariachii::gpu {

inline uint32_t ConstantExtent(uint32_t bound, uint32_t need) {
    uint32_t size = bound ? bound : 256u;
    if (size > 65536u) size = 65536u;
    if (need && need < size) {
        const uint32_t aligned = (need + 255u) & ~255u;
        if (aligned < size) size = aligned;
    }
    return size;
}

// Built from stable draw metadata. Never read guest bytes or reserve ring
// space while parsing. Inline snapshots can still supersede any reference.
struct ConstantPlan {
    static constexpr uint32_t kSlots = 16384u;
    static constexpr uint32_t kReferences = 131072u;
    static constexpr uint32_t kDraws = 16384u;
    struct Slot {
        uint64_t gva, cpu;
        uint32_t bytes, epoch;
        std::atomic<uint64_t> destination;
    };
    struct Reference {
        uint16_t slot;
        uint8_t stage, binding;
    };
    struct Range {
        uint32_t pipeline, first, count;
    };
    Slot slots[kSlots]{};
    Reference refs[kReferences]{};
    Range ranges[kDraws]{};
    uint32_t epoch = 0, count = 0, draws = 0, unique = 0;

    void Begin() {
        if (++epoch == 0) {
            for (auto& entry : slots) entry.epoch = 0;
            epoch = 1;
        }
        count = draws = unique = 0;
    }

    // Rejected draws take the original resolver in full. A slot created
    // before a bounded probe failed costs no ring space and owns no bytes.
    template<class Pipeline, class Translate>
    void Append(uint32_t di, const DrawResources& dr, uint32_t pid, const Pipeline* pipeline,
                Translate translate) {
        if (di != draws || di >= kDraws) return;
        auto& range = ranges[draws++];
        range = {};
        if (!pipeline || pid == 0 || !dr.cbufs) return;
        const DrawCbufBlock* blk = dr.cbufs;
        if (blk->owner_draw != di && blk->owner_draw < draws && ranges[blk->owner_draw].pipeline != 0u) {
            // Owner draw already planned every deferred cbuf slot for this shared DrawCbufBlock.
            range = {pid, count, 0u};
            return;
        }
        uint32_t cursor = count;
        for (uint32_t stage = 0; stage < 3; ++stage) {
            const uint32_t gm = blk->guest_mask[stage] & pipeline->cbuf_need_mask[stage];
            if (gm == 0u) continue;
            // The producer may promote a deferred binding after publication.
            // A set bit can never be revoked before this plan is consumed.
            const auto ready = __atomic_load_n(&blk->valid_mask[stage], __ATOMIC_ACQUIRE);
            uint32_t mask = gm & ~ready;
            while (mask) {
                const auto binding = static_cast<uint8_t>(__builtin_ctz(mask));
                mask &= mask - 1u;
                const auto& ce = blk->Entry(stage, binding);
                const uint64_t va = ce.guest_va;
                if (va < 0x100000ull) continue;
                if (cursor >= kReferences) return;
                const uint32_t bytes = ConstantExtent(ce.size,
                                                       pipeline->cbuf_need_sizes[stage][binding]);
                const uint64_t hash = ((va >> 8) ^ (va >> 22) ^ bytes) * 0x9e3779b97f4a7c15ull;
                const uint32_t start = static_cast<uint32_t>(hash >> 50);
                uint32_t probe = 0;
                for (; probe < 16; ++probe) {
                    const auto id = static_cast<uint16_t>((start + probe) & (kSlots - 1u));
                    auto& entry = slots[id];
                    if (entry.epoch != epoch) {
                        entry.epoch = epoch;
                        entry.gva = va;
                        entry.bytes = bytes;
                        entry.cpu = translate(va, bytes);
                        entry.destination.store(0, std::memory_order_relaxed);
                        ++unique;
                    } else if (entry.gva != va || entry.bytes != bytes) {
                        continue;
                    }
                    refs[cursor++] = {id, static_cast<uint8_t>(stage), binding};
                    break;
                }
                if (probe == 16) return;
            }
        }
        range = {pid, count, cursor - count};
        count = cursor;
    }

    // Each worker patches only its own draws (and unique DrawCbufBlock owners). A published
    // destination is an address, not a completion flag. Bytes are consumed after the join.
    template<class Allocate, class Copy>
    bool Apply(uint32_t di, uint32_t pid, DrawResources& dr, Allocate allocate, Copy copy) {
        if (di >= draws || !pid || ranges[di].pipeline != pid) return false;
        const auto range = ranges[di];
        if (range.count == 0u || !dr.cbufs) return true;
        DrawCbufBlock* blk = dr.cbufs;
        for (uint32_t i = range.first; i < range.first + range.count; ++i) {
            const auto ref = refs[i];
            const uint32_t bit = 1u << ref.binding;
            if (blk->valid_mask[ref.stage] & bit) continue;
            auto& slot = slots[ref.slot];
            uint64_t address = slot.destination.load(std::memory_order_acquire);
            if (!address && slot.destination.compare_exchange_strong(address, 1u, std::memory_order_acq_rel)) {
                void* dst = nullptr;
                if (!allocate(slot.bytes, &dst, &address)) {
                    slot.destination.store(0, std::memory_order_release);
                    return false;
                }
                slot.destination.store(address, std::memory_order_release);
                copy(slot, static_cast<uint8_t*>(dst));
            }
            // Allocation takes ~2 ns on the winning worker's local bump chunk; spin briefly
            // with a strict bound so a blocked/preempted peer still falls back cleanly.
            for (uint32_t sp = 0; sp < 64u && address == 1u; ++sp) {
#if defined(__x86_64__) || defined(_M_X64)
                _mm_pause();
#endif
                address = slot.destination.load(std::memory_order_acquire);
            }
            if (address <= 1u) return false;
            auto& ce = blk->Entry(ref.stage, ref.binding);
            ce.host_va = address;
            ce.size = slot.bytes;
            blk->valid_mask[ref.stage] |= bit;
        }
        return true;
    }
};

} // namespace mariachii::gpu
