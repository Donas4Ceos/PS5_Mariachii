// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "fast_mem.h"
#include "log.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

extern "C" {

__attribute__((visibility("hidden")))
int mariachii_avx2_memcmp(const void* lhs, const void* rhs, size_t n) {
    const auto* a = static_cast<const uint8_t*>(lhs);
    const auto* b = static_cast<const uint8_t*>(rhs);
    if (n == 0 || a == b) {
        return 0;
    }

    size_t i = 0;
    if (n >= 32) {
        for (; i + 32 <= n; i += 32) {
            const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
            const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
            const uint32_t eq = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb)));
            if (eq != 0xffffffffu) {
                const unsigned diff = static_cast<unsigned>(__builtin_ctz(~eq));
                return static_cast<int>(a[i + diff]) - static_cast<int>(b[i + diff]);
            }
        }
        if (i < n) {
            const size_t tail = n - 32;
            const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + tail));
            const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + tail));
            const uint32_t eq = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb)));
            if (eq != 0xffffffffu) {
                const unsigned diff = static_cast<unsigned>(__builtin_ctz(~eq));
                return static_cast<int>(a[tail + diff]) - static_cast<int>(b[tail + diff]);
            }
        }
        return 0;
    }

    for (; i + 8 <= n; i += 8) {
        uint64_t va, vb;
        std::memcpy(&va, a + i, 8);
        std::memcpy(&vb, b + i, 8);
        if (va != vb) {
            const unsigned diff = static_cast<unsigned>(__builtin_ctzll(va ^ vb)) >> 3;
            return static_cast<int>(a[i + diff]) - static_cast<int>(b[i + diff]);
        }
    }
    for (; i < n; ++i) {
        if (a[i] != b[i]) {
            return static_cast<int>(a[i]) - static_cast<int>(b[i]);
        }
    }
    return 0;
}

__asm__(
    ".globl memcmp\n"
    ".hidden memcmp\n"
    ".set memcmp, mariachii_avx2_memcmp\n"
    ".globl bcmp\n"
    ".hidden bcmp\n"
    ".set bcmp, mariachii_avx2_memcmp\n");

} // extern "C"

namespace mariachii::platform {

bool FastMemSelfCheck() {
    alignas(64) static uint8_t buf_a[4096];
    alignas(64) static uint8_t buf_b[4096];
    for (size_t i = 0; i < sizeof(buf_a); ++i) {
        buf_a[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xffu);
        buf_b[i] = buf_a[i];
    }

    bool ok = true;
    // Test sizes 0..4096 and boundary mismatches
    constexpr size_t kSizes[] = {0, 1, 7, 8, 15, 31, 32, 33, 63, 64, 65, 129, 4096};
    for (size_t sz : kSizes) {
        if (mariachii_avx2_memcmp(buf_a, buf_b, sz) != 0) ok = false;
        if (sz > 0) {
            const size_t pos = sz - 1;
            buf_b[pos] ^= 1;
            const int expected = static_cast<int>(buf_a[pos]) - static_cast<int>(buf_b[pos]);
            const int got = mariachii_avx2_memcmp(buf_a, buf_b, sz);
            if ((expected < 0 && got >= 0) || (expected > 0 && got <= 0)) ok = false;
            buf_b[pos] = buf_a[pos];
        }
    }

    // Throughput benchmark on 4 KiB
    constexpr int kIters = 100'000;
    volatile int sink = 0;
    const uint64_t t0 = NowNs();
    for (int i = 0; i < kIters; ++i) {
        sink += mariachii_avx2_memcmp(buf_a, buf_b, 4096);
    }
    const uint64_t t1 = NowNs();
    const double gbps = (static_cast<double>(kIters) * 4096.0) / static_cast<double>(t1 - t0);
    Log("fast_mem: %s | 4 KiB AVX2 memcmp = %.2f GB/s (%.1f ns/4KiB)",
        ok ? "PASS" : "FAIL", gbps, static_cast<double>(t1 - t0) / kIters);
    return ok;
}

} // namespace mariachii::platform
