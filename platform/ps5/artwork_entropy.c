// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// mbedTLS hardware entropy for native Home downloads. The Payload SDK's
// arc4random shim is non-cryptographic. Fail closed without hardware support.
#include <cpuid.h>
#include <immintrin.h>
#include <mbedtls/entropy.h>
#include <stdbool.h>
#include <string.h>

int mbedtls_hardware_poll(void* ctx, unsigned char* out, size_t length, size_t* count) {
    (void)ctx;
    *count = 0;
    unsigned a, b, c, d;
    const bool seed = __get_cpuid_count(7, 0, &a, &b, &c, &d) && (b & bit_RDSEED);
    const bool random = __get_cpuid(1, &a, &b, &c, &d) && (c & bit_RDRND);
    const size_t want = length < 48 ? length : 48;
    while (*count < want) {
        unsigned long long word;
        bool ok = false;
        for (int retry = 0; retry < 64; ++retry) {
            if ((seed && _rdseed64_step(&word)) || (random && _rdrand64_step(&word))) {
                ok = true;
                break;
            }
            _mm_pause();
        }
        if (!ok) {
            *count = 0;
            return MBEDTLS_ERR_ENTROPY_SOURCE_FAILED;
        }
        const size_t left = want - *count;
        const size_t bytes = left < sizeof(word) ? left : sizeof(word);
        memcpy(out + *count, &word, bytes);
        *count += bytes;
    }
    return 0;
}
