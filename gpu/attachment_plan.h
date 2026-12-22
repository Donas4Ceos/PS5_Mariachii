// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/arena_allocator.h"

#include <algorithm>
#include <cstdint>

namespace mariachii::gpu {

// A render target can report a GOB-padded width for a small cube face.
// Reusing one address for successively smaller packed cubes is distinct
// from writing a lower mip inside each face of a single mipmapped cube.
inline uint32_t CubeSide(uint32_t width, uint32_t height, uint32_t bpp) {
    if (!height || !bpp) return 0;
    if (width == height || (width == 64u / bpp && height < width)) return height;
    return 0;
}

inline int CubeMip(uint32_t side, uint32_t requested_side, uint64_t offset,
                   uint64_t stride, uint32_t pass_stride, const uint32_t* offsets, uint32_t count) {
    if (!requested_side || !stride || (pass_stride && stride != pass_stride)) return -1;
    for (uint32_t m = 0; m < count; ++m) {
        if (offset == offsets[m] && requested_side == std::max(1u, side >> m)) return static_cast<int>(m);
    }
    return -1;
}

// A pass can reveal one more layer of the same target. Allocate its final
// shape once, before the binding workers see it, largest requests first.
template<uint32_t Slots>
class DepthPlan {
public:
    void Request(uint32_t slot, uint32_t layers) {
        if (!wanted_[slot]) order_[count_++] = static_cast<uint16_t>(slot);
        const uint32_t clamped = std::clamp(layers, 1u, 8u);
        if (clamped > wanted_[slot]) wanted_[slot] = static_cast<uint8_t>(clamped);
    }

    template<class Match>
    bool Contains(Match match) const {
        for (uint32_t i = 0; i < count_; ++i)
            if (match(order_[i], wanted_[order_[i]])) return true;
        return false;
    }

    template<class Area, class Allocate>
    void Apply(Area area, Allocate allocate) {
        std::sort(order_, order_ + count_, [&](uint16_t a, uint16_t b) {
            const uint64_t lhs = uint64_t(area(a)) * wanted_[a];
            const uint64_t rhs = uint64_t(area(b)) * wanted_[b];
            return lhs != rhs ? lhs > rhs : a < b;
        });
        for (uint32_t i = 0; i < count_; ++i) {
            const auto slot = order_[i];
            allocate(slot, wanted_[slot]);
        }
    }

private:
    static_assert(Slots <= UINT16_MAX);
    uint8_t wanted_[Slots]{};
    uint16_t order_[Slots];
    uint32_t count_ = 0;
};

struct AttachmentPlacement {
    // Keep whole empty arenas releasable. Prefer the tightest aligned hole
    // among partially occupied arenas, breaking ties toward fuller arenas.
    int arena = -1;
    uint64_t offset = 0;
    uint64_t slack = UINT64_MAX;
    uint64_t free = UINT64_MAX;
    bool empty = true;

    void Consider(int index, const FreeListAllocator& pool, uint64_t bytes, uint64_t alignment, bool high) {
        const bool unused = !pool.UsedBytes();
        if (!empty && unused) return;
        uint64_t pos = 0, waste = 0;
        if (!pool.BestHole(bytes, alignment, high, pos, waste)) return;
        if ((empty && !unused) || waste < slack || (waste == slack && pool.FreeBytes() < free)) {
            *this = {index, pos, waste, pool.FreeBytes(), unused};
        }
    }

    static constexpr uint64_t Growth(uint64_t request, uint64_t arena_bytes, uint64_t available,
                                     uint64_t largest) {
        const uint64_t usual = request <= arena_bytes / 2 ? arena_bytes / 2 : arena_bytes;
        if (available >= (2048ull << 20) && largest >= usual) return usual;
        // Keep small allocations pooled. When fragmented, avoid buying an
        // extra 64-128 MiB solely for the tail of a single large attachment.
        constexpr uint64_t quantum = 2ull << 20;
        const auto rounded = (request + quantum - 1) & ~(quantum - 1);
        const uint64_t floor = available < (768ull << 20) ? 16ull << 20 : 32ull << 20;
        return std::min(usual, std::max(floor, rounded));
    }
};

// The top of each boot arena normally holds one large atlas. Lend unbound
// space to other attachments under pressure, consolidating the loans so that
// the remaining whole spans stay usable. No live allocation moves.
struct AttachmentReserve {
    static constexpr uint64_t kSpan = 84ull << 20;
    static constexpr uint32_t kCount = 3;
    FreeListAllocator* pools[kCount]{};

    int TryAllocate(uint64_t bytes, uint64_t alignment, uint32_t keep, uint64_t& offset) const {
        bool intact[kCount]{};
        uint32_t available = 0;
        for (uint32_t i = 0; i < kCount; ++i) {
            if (!pools[i] || pools[i]->TotalSize() < kSpan) continue;
            intact[i] = pools[i]->IsRangeCompletelyFree(pools[i]->TotalSize() - kSpan, kSpan);
            available += intact[i];
            if (!intact[i] && pools[i]->AllocTop(bytes, alignment, &offset)) return static_cast<int>(i);
        }
        if (available > keep) {
            for (uint32_t i = 0; i < kCount; ++i)
                if (intact[i] && pools[i]->AllocTop(bytes, alignment, &offset)) return static_cast<int>(i);
        }
        return -1;
    }
};

} // namespace mariachii::gpu
