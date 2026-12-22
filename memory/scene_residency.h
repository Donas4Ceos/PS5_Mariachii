// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstdint>

namespace mariachii::memory {

// A separate budget for idle, already-unmapped pages. It must never raise the
// threshold for parking mapped memory, writing to storage or evicting textures.
struct ColdReserve {
    static constexpr uint64_t kTarget = 5120ull << 20;
    static constexpr uint64_t kEnter = kTarget - (256ull << 20);
    static constexpr uint64_t kExit = kTarget + (256ull << 20);
    static constexpr uint64_t kStorageFloor = 1536ull << 20;
    static constexpr uint64_t kFastWrites = 30500;
    static constexpr uint64_t kSlabLimit = 1536ull << 20;
    static constexpr uint32_t kMaxPayload = 32u << 10;
    static constexpr uint32_t kMinAge = 50;
    static constexpr uint32_t kBatch = 64;
    static constexpr uint64_t kQuietNs = 250'000'000;

    bool active = false;
    uint64_t last_faults = 0, last_change_ns = 0;
    uint64_t sample_ns = 0, sample_faults = 0, pause_until_ns = 0;

    constexpr bool Update(bool gameplay, uint64_t free, uint64_t now, uint64_t faults,
                          uint64_t reserve_faults = 0) {
        if (!gameplay || free > kExit) active = false;
        else if (free < kEnter) active = true;
        if (faults != last_faults) {
            last_faults = faults;
            last_change_ns = now;
        }
        // A burst of demand restores from this tier is stronger evidence
        // than unrelated I/O. Back off without changing emergency reclaim.
        if (reserve_faults - sample_faults >= 16) {
            pause_until_ns = now + 30'000'000'000ull;
            sample_faults = reserve_faults;
            sample_ns = now;
        } else if (now - sample_ns >= 1'000'000'000ull) {
            sample_faults = reserve_faults;
            sample_ns = now;
        }
        return active && free >= kStorageFloor && now >= pause_until_ns &&
               now >= last_change_ns && now - last_change_ns >= kQuietNs;
    }

    static constexpr bool StorageCapped(uint64_t free, uint64_t writes) {
        return free >= kStorageFloor && writes >= kFastWrites;
    }
    // Grow only as physical headroom improves. Every compressed payload
    // must fit in at most half of a 64 KiB guest unit, including rounding.
    static constexpr uint64_t SlabBudget(uint64_t free) {
        if (free < kStorageFloor || free == UINT64_MAX) return 0;
        return free >= kSlabLimit * 2 ? kSlabLimit : (free / 2) & ~((2ull << 20) - 1u);
    }
    static constexpr bool Eligible(uint32_t now, uint32_t parked, uint32_t protect_until) {
        return parked && parked <= now && now - parked >= kMinAge && now >= protect_until;
    }
};

// The renderer can identify interactive 3D workloads before the conservative
// boot window expires. Loading, fragmented and pressure paths keep their reserve.
struct SceneResidency {
    static constexpr bool Steady(uint32_t streak, uint32_t video_cooldown, bool transition) {
        return streak >= 20u && !video_cooldown && !transition;
    }
    static constexpr bool Early(bool steady, uint64_t free, uint64_t largest, uint32_t policy) {
        // Exit boot-load packing early only while generous contiguous DM headroom remains
        // (>= 3.25-3.5 GiB free and >= 192 MiB largest extent). Heavy initial map loads on both
        // PS5 Pro and PS5 Fat/Slim stay protected by boot reclaim instead of plunging toward OOM.
        return (policy & 1u) && steady && free != UINT64_MAX && largest != UINT64_MAX &&
               ((free >= (3584ull << 20) && largest >= (192ull << 20)) ||
                ((policy & 4u) && free >= (3328ull << 20) && largest >= (192ull << 20)));
    }
    static constexpr uint32_t ParkReserve(bool steady, uint64_t largest, uint32_t policy,
                                          uint32_t reserve) {
        // When large contiguous allocations remain possible, give streaming
        // textures and their backing pages a slight reuse margin while keeping
        // the ~3.25 GiB Fat/Slim-safe active-gameplay Direct Memory reserve.
        if ((policy & 4u) && steady && largest != UINT64_MAX && largest >= (192ull << 20)) {
            if (reserve == 3328u) return 3200u;
            if (reserve == 2048u) return 1920u;
        }
        return reserve;
    }
    struct Watermarks { uint64_t low, high; };
    static constexpr Watermarks TextureLimits(bool steady, bool playing, uint64_t largest,
                                               uint64_t vram, uint64_t soft_budget,
                                               uint32_t low, uint32_t high, uint32_t policy) {
        if ((policy & 2u) && steady && playing && largest >= (128ull << 20) &&
            vram < soft_budget) {
            if (low == 2560u && high == 2816u) {
                low = 2304u;
                high = 2560u;
            } else if (low == 1536u && high == 1792u) {
                low = 1280u;
                high = 1536u;
            } else if (low == 1024u && high == 1280u) {
                low = 800u;
                high = 928u;
            }
        }
        return {uint64_t{low} << 20, uint64_t{high < low ? low : high} << 20};
    }
};

} // namespace mariachii::memory
