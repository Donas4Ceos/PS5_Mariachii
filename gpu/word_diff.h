// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once
#include <cstdint>
#include <immintrin.h>

namespace mariachii::gpu {

// The visitor may update the reported word. Both spans may be unaligned to SIMD width.
template <class Visit>
inline void ForEachChangedWord(const uint32_t* current, const uint32_t* previous, uint32_t count, Visit visit) {
    uint32_t i = 0;
#ifdef __AVX2__
    for (; count - i >= 16u; i += 16u) {
        if (i + 64u < count) {
            _mm_prefetch(reinterpret_cast<const char*>(current + i + 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(previous + i + 64u), _MM_HINT_T0);
        }
        const auto a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(current + i));
        const auto b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(previous + i));
        const auto a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(current + i + 8u));
        const auto b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(previous + i + 8u));
        const auto x01 = _mm256_or_si256(_mm256_xor_si256(a0, b0), _mm256_xor_si256(a1, b1));
        if (_mm256_testz_si256(x01, x01)) continue;
        const unsigned s0 = static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a0, b0))));
        const unsigned s1 = static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a1, b1))));
        for (unsigned mask = 255u ^ s0; mask; mask &= mask - 1u) visit(i + static_cast<uint32_t>(__builtin_ctz(mask)));
        for (unsigned mask = 255u ^ s1; mask; mask &= mask - 1u) visit(i + 8u + static_cast<uint32_t>(__builtin_ctz(mask)));
    }
#endif
    for (; count - i >= 8u; i += 8u) {
#ifdef __AVX2__
        const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(current + i));
        const auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(previous + i));
        const unsigned same = static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a, b))));
#else
        auto compare = [&](uint32_t offset) {
            const auto a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(current + offset));
            const auto b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(previous + offset));
            return static_cast<unsigned>(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(a, b))));
        };
        const unsigned same = compare(i) | (compare(i + 4u) << 4);
#endif
        for (unsigned mask = 255u ^ same; mask; mask &= mask - 1u) visit(i + static_cast<uint32_t>(__builtin_ctz(mask)));
    }
    for (; i < count; ++i) if (current[i] != previous[i]) visit(i);
}

} // namespace mariachii::gpu
