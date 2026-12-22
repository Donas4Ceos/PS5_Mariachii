// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: MIT
#pragma once

#include "gpu/geometry_plan.h"

#include <atomic>
#include <cstring>

namespace mariachii::gpu {

// Look up only committed static ranges. The owner of the upload ring applies
// the results after the readback generation has been checked. Until then, an
// abandoned lookup changes neither host offsets nor last-use timestamps.
struct GeometryResidency {
    static constexpr uint32_t kSlots = 16384u;
    static constexpr uint16_t kMiss = UINT16_MAX;
    struct Slot {
        uint64_t cpu_va, sz, host_off;
        uint64_t h0, h1, h2, h3, hm, h4, h5;
        uint32_t stable, last_frame;
    };
    struct View {
        GeometryPlan* plan;
        const Slot* slots;
        std::atomic<uint32_t>* last_frame;
        const uint8_t* guest;
        const uint8_t* ring;
        uint32_t frame;
        bool tracking;
    };

    static uint32_t Hash(uint64_t va) {
        return static_cast<uint32_t>(((va >> 4) ^ (va >> 18)) & (kSlots - 1u));
    }

    struct Samples {
        uint64_t h0, h1, h2, h3, hm, h4, h5;
    };
    static constexpr uint8_t kMissNone = 0u;
    static constexpr uint8_t kMissSkipStatic = 1u;   // dirty or out-of-range and not present in s_static_vb
    static constexpr uint8_t kMissCleanSampled = 2u; // clean & in-range; miss_samples[i] already computed

    View view{};
    uint16_t matches[GeometryPlan::kSlots];
    uint8_t miss_state[GeometryPlan::kSlots];
    Samples miss_samples[GeometryPlan::kSlots];
    uint32_t checked = 0;
    uint64_t revision = 0;
    std::atomic<bool> stop{false};

    void Begin(View v, uint64_t generation) {
        view = v;
        revision = generation;
        checked = 0;
        stop.store(false, std::memory_order_relaxed);
    }

    static Samples ReadSamples(const uint8_t* ptr, uint64_t sz) {
        Samples s{};
        std::memcpy(&s.h0, ptr, 8);
        std::memcpy(&s.h1, ptr + 8, 8);
        std::memcpy(&s.h4, ptr + ((sz >> 2) & ~7ull), 8);
        std::memcpy(&s.hm, ptr + ((sz >> 1) & ~7ull), 8);
        std::memcpy(&s.h5, ptr + (((sz * 3ull) >> 2) & ~7ull), 8);
        std::memcpy(&s.h2, ptr + sz - 16, 8);
        std::memcpy(&s.h3, ptr + sz - 8, 8);
        return s;
    }

    static bool SamplesMatch(const Slot& e, const uint8_t* ptr) {
        auto read = [&](uint64_t offset) {
            uint64_t value;
            std::memcpy(&value, ptr + offset, sizeof(value));
            return value;
        };
        return e.h0 == read(0) && e.h1 == read(8) &&
               e.h2 == read(e.sz - 16) && e.h3 == read(e.sz - 8) &&
               e.hm == read((e.sz >> 1) & ~7ull) && e.h4 == read((e.sz >> 2) & ~7ull) &&
               e.h5 == read(((e.sz * 3) >> 2) & ~7ull);
    }

    template<class Dirty>
    uint16_t Lookup(const GeometryPlan::VbDedupSlot& root, Dirty dirty,
                    uint8_t* out_miss_state = nullptr, Samples* out_samples = nullptr) const {
        if (out_miss_state) *out_miss_state = kMissNone;
        const auto cpu = root.cpu_va;
        if (root.sz < 64 || root.sz > 33554432u) {
            if (out_miss_state) *out_miss_state = kMissSkipStatic;
            return kMiss;
        }
        const auto first = Hash(cpu);
        bool in_table = false;
        for (unsigned w = 0; w < 2; ++w) {
            const auto idx = (first + w) & (kSlots - 1u);
            const auto& e = view.slots[idx];
            if (e.cpu_va != cpu) continue;
            in_table = true;
            if (e.host_off == UINT64_MAX || e.sz < root.sz || e.sz > 33554432u ||
                cpu + e.sz >= 0x4000000000ull || dirty(cpu, e.sz)) {
                break;
            }
            const auto last = std::max(view.last_frame[idx].load(std::memory_order_relaxed), e.last_frame);
            const auto* ptr = view.guest + cpu;
            // Two dirty tables cannot certify a skipped frame. Do not touch
            // the tail of a dormant allocation beyond the current mapping.
            if (!view.tracking || view.frame - last > 1u) {
                if (e.sz != root.sz || std::memcmp(view.ring + e.host_off, ptr, e.sz) != 0) break;
            }
            if (SamplesMatch(e, ptr)) return static_cast<uint16_t>(idx);
            break;
        }
        if (out_miss_state && out_samples) {
            if (cpu + root.sz >= 0x4000000000ull || dirty(cpu, root.sz)) {
                *out_miss_state = in_table ? kMissNone : kMissSkipStatic;
            } else {
                *out_samples = ReadSamples(view.guest + cpu, root.sz);
                *out_miss_state = kMissCleanSampled;
            }
        }
        return kMiss;
    }

    template<class Dirty>
    void Probe(uint32_t first, uint32_t end, Dirty dirty) {
        const auto& p = *view.plan;
        for (auto i = first; i < end; ++i) {
            matches[i] = Lookup(p.table[p.roots[i]], dirty, &miss_state[i], &miss_samples[i]);
        }
    }

    // Only the helper advances checked. Each bounded read excludes GPU
    // writeback. A waiting renderer can reclaim the remaining roots.
    template<class Read, class Dirty>
    void Assist(Read read, Dirty dirty) {
        if (!view.plan || view.plan->roots.size() < 64) return;
        const auto n = static_cast<uint32_t>(view.plan->roots.size());
        while (checked < n && !stop.load(std::memory_order_relaxed)) {
            const auto end = std::min(n, checked + 32u);
            if (!read(revision, [&] { Probe(checked, end, dirty); })) break;
            checked = end;
        }
    }

    uint32_t Accept(uint64_t generation) const { return generation == revision ? checked : 0u; }

    uint32_t Publish() {
        auto& p = *view.plan;
        uint32_t count = 0;
        for (size_t i = 0; i < p.roots.size(); ++i) {
            const auto idx = matches[i];
            if (idx == kMiss) continue;
            auto& root = p.table[p.roots[i]];
            root.host_off = view.slots[idx].host_off;
            root.copied = root.static_hit = true;
            view.last_frame[idx].store(view.frame, std::memory_order_relaxed);
            ++count;
        }
        return count;
    }
};

} // namespace mariachii::gpu
