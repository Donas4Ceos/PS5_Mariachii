// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#include "memory/packed_slab.h"
#include "memory/scene_residency.h"

namespace mariachii::memory {

// Only for optional reclaim of already parked 64 KiB units. Bound the work a
// surprise CPU fault can create: a repeated span or one forward SIMD pass.
// A page that does not fit stays parked. Ordinary reclaim still uses Zstd.
struct IdlePage {
    static constexpr uint32_t kBytes = 65536;
    static constexpr uint32_t kLimit = ColdReserve::kMaxPayload;
    static constexpr uint32_t kTiles = kBytes / 16;
    static constexpr uint32_t kHeader = sizeof(uint16_t);
    static constexpr uint32_t kMasks = kHeader + kTiles / 2;
    static constexpr uint32_t kMaskBytes = kTiles * 2;
    static constexpr uint32_t kMapBytes = kMaskBytes / 8;
    static constexpr uint32_t kLiterals = kMasks + kMaskBytes;
    static constexpr uint16_t kCompact = UINT16_MAX;
    static constexpr uint32_t kPad = 64; // four unaligned vector loads at the end
    static_assert(kLiterals + kPad < kLimit && kLimit <= UINT16_MAX);
    static_assert(kLimit % PackedSlab::kChunk == 0);

    // Each nibble selects a prior 16-byte tile, or the all-zero predictor.
    static constexpr uint16_t kDistance[16]{0, 1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64, 128, 256};
    // Two independent lookups form one shuffle. A set high bit selects the
    // predictor. The low half offsets the high indices by its literal count.
    struct alignas(16) MaskPair {
        uint8_t low[16], high[16];
    };
    alignas(64) static constexpr auto kExpand = [] {
        std::array<MaskPair, 256> table{};
        for (unsigned mask = 0; mask < 256; ++mask) {
            uint8_t offset = 0;
            for (unsigned i = 0; i < 8; ++i) {
                const uint8_t lane = mask & (1u << i) ? offset++ : 0x80;
                table[mask].low[i] = table[mask].high[8 + i] = lane;
            }
            for (unsigned i = 8; i < 16; ++i) table[mask].low[i] = offset;
        }
        return table;
    }();

    // The packer and each reader supply their own kMaskBytes scratch space.
    // A zero size leaves the original unit parked.
    __attribute__((target("ssse3,sse4.1,popcnt")))
    static uint32_t Store(const uint8_t* src, uint8_t* dst, uint8_t* masks) {
        // Repeated records need not have a vector-aligned stride. Filter
        // sixteen offsets at once, then verify the entire period bytewise.
        const auto first = _mm_set1_epi8(static_cast<char>(src[0]));
        const auto last = _mm_set1_epi8(static_cast<char>(src[15]));
        unsigned probes = 0;
        for (unsigned i = 16; i <= kLimit - kHeader && probes < 4; i += 16) {
            const auto a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
            const auto b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 15));
            unsigned hits = _mm_movemask_epi8(_mm_and_si128(_mm_cmpeq_epi8(first, a), _mm_cmpeq_epi8(last, b)));
            while (hits && probes < 4) {
                const auto n = static_cast<uint16_t>(i + __builtin_ctz(hits));
                hits &= hits - 1;
                if (n > kLimit - kHeader || std::memcmp(src, src + n, 16) != 0) continue;
                ++probes;
                if (std::memcmp(src, src + n, kBytes - n) != 0) continue;
                std::memcpy(dst, &n, kHeader);
                std::memcpy(dst + kHeader, src, n);
                return kHeader + n;
            }
        }
        dst[0] = dst[1] = 0;
        uint32_t end = kMasks, occupied = 0;
        for (unsigned i = 0; i < kTiles; ++i) {
            const auto* p = src + 16 * i;
            const auto v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
            auto mismatch = [&](const uint8_t* ref) {
                const auto base = ref ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(ref)) : _mm_setzero_si128();
                return static_cast<unsigned>(_mm_movemask_epi8(_mm_cmpeq_epi8(base, v))) ^ 0xffffu;
            };
            unsigned mode = 0, mask = mismatch(nullptr);
            int best = __builtin_popcount(mask);
            for (unsigned j = 1; j < 16 && best && kDistance[j] <= i; ++j) {
                const unsigned bits = mismatch(p - 16 * kDistance[j]);
                const int count = __builtin_popcount(bits);
                if (count < best) {
                    mode = j;
                    mask = bits;
                    best = count;
                }
            }
            if (end + best > kLimit - kPad) return 0;
            auto& pair = dst[kHeader + i / 2];
            if (i & 1u) pair |= static_cast<uint8_t>(mode << 4);
            else pair = static_cast<uint8_t>(mode);
            const auto bits = static_cast<uint16_t>(mask);
            std::memcpy(masks + 2 * i, &bits, 2);
            occupied += (mask & 255u) != 0;
            occupied += (mask >> 8) != 0;
            while (mask) {
                dst[end++] = p[__builtin_ctz(mask)];
                mask &= mask - 1;
            }
        }
        // Pay for a compact mask only if the slab actually needs fewer
        // chunks. Count the literal tail and decoder padding in both cases.
        const uint32_t compact_size = sizeof(uint16_t) + kMapBytes + occupied;
        const auto chunks = [end](uint32_t size) {
            return (end + kPad + size + PackedSlab::kChunk - 1) / PackedSlab::kChunk;
        };
        const bool compact = chunks(compact_size) < chunks(kMaskBytes);
        const uint32_t size = compact ? compact_size : kMaskBytes;
        if (end + size > kLimit - kPad) return 0;
        std::memmove(dst + kMasks + size, dst + kMasks, end - kMasks);
        end += size;
        if (compact) {
            std::memcpy(dst, &kCompact, kHeader);
            const auto count = static_cast<uint16_t>(occupied);
            std::memcpy(dst + kMasks, &count, sizeof(count));
            auto* map = dst + kMasks + sizeof(count);
            auto* stream = map + kMapBytes;
            for (unsigned i = 0; i < kMaskBytes; i += 8) {
                unsigned flags = 0;
                for (unsigned j = 0; j < 8; ++j) {
                    const uint8_t v = masks[i + j];
                    if (v) *stream++ = v;
                    flags |= unsigned(v != 0) << j;
                }
                map[i / 8] = static_cast<uint8_t>(flags);
            }
        } else {
            std::memcpy(dst + kMasks, masks, kMaskBytes);
        }
        std::memset(dst + end, 0, kPad);
        return end + kPad;
    }

    // Validate every backreference and the byte count before publishing the
    // result. No allocation, system call, lock or shared scratch on a fault.
    __attribute__((target("ssse3,sse4.1,popcnt")))
    static bool Load(const uint8_t* src, uint32_t len, uint8_t* dst, uint8_t* scratch) {
        if (len < kHeader || len > kLimit) return false;
        uint16_t repeat;
        std::memcpy(&repeat, src, kHeader);
        if (repeat && repeat != kCompact) {
            if (repeat < 16 || len != kHeader + repeat) return false;
            std::memcpy(dst, src + kHeader, repeat);
            for (uint32_t n = repeat; n < kBytes; n *= 2)
                std::memcpy(dst + n, dst, std::min(n, kBytes - n));
            return true;
        }
        if (len < kMasks + kPad) return false;
        uint32_t pos = kLiterals;
        const uint8_t* masks = src + kMasks;
        if (repeat == kCompact) {
            pos = kMasks + sizeof(uint16_t) + kMapBytes;
            if (len < pos + kPad) return false;
            uint16_t size;
            std::memcpy(&size, masks, sizeof(size));
            if (size > kMaskBytes || pos + size + kPad > len) return false;
            const auto* map = masks + sizeof(size);
            unsigned count = 0;
            for (unsigned i = 0; i < kMapBytes; i += 4) {
                // The validated pad also bounds these four 8-byte loads.
                if (count > size) return false;
                for (unsigned j = 0; j < 4; ++j) {
                    const unsigned flags = map[i + j];
                    const auto pick = _mm_load_si128(reinterpret_cast<const __m128i*>(kExpand[flags].low));
                    const auto v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + pos + count));
                    _mm_storel_epi64(reinterpret_cast<__m128i*>(scratch + 8 * (i + j)), _mm_shuffle_epi8(v, pick));
                    count += __builtin_popcount(flags);
                }
            }
            if (count != size) return false;
            pos += size;
            masks = scratch;
        } else if (len < pos + kPad) {
            return false;
        }
        for (unsigned row = 0; row < kTiles; row += 4) {
            if (pos > len - kPad) return false;
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 4
#endif
            for (unsigned i = row; i < row + 4; ++i) {
                const unsigned mode = (src[kHeader + i / 2] >> (4 * (i & 1u))) & 15u;
                const unsigned dist = kDistance[mode];
                if (dist > i) return false;
                const auto* ref = dist ? dst + (i - dist) * 16 : src + len - kPad;
                uint16_t mask;
                std::memcpy(&mask, masks + 2 * i, 2);
                const auto lo = _mm_load_si128(reinterpret_cast<const __m128i*>(kExpand[mask & 255u].low));
                const auto hi = _mm_load_si128(reinterpret_cast<const __m128i*>(kExpand[mask >> 8].high));
                const auto pick = _mm_add_epi8(lo, hi);
                const auto literals = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + pos));
                const auto base = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ref));
                const auto tile = _mm_blendv_epi8(_mm_shuffle_epi8(literals, pick), base, pick);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 16), tile);
                pos += __builtin_popcount(mask);
            }
        }
        return pos == len - kPad;
    }
};

} // namespace mariachii::memory
