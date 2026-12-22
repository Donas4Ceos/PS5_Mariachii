// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "clock.h"
#include "log.h"

#include <atomic>
#include <climits>
#include <cstdint>
#include <ctime>
#include <unistd.h>
#include <x86intrin.h>

#include <ps5platform/kernel.h>

extern "C" int __real_clock_gettime(clockid_t id, struct timespec* out);

namespace {

struct Anchor {
    uint64_t tsc;           // rdtsc at anchor
    uint64_t mono_ns;       // calibrated CLOCK_MONOTONIC at anchor
    uint64_t real_mono_ns;  // kernel CLOCK_MONOTONIC at anchor
    int64_t realtime_off;   // kernel CLOCK_REALTIME - mono_ns at anchor
    uint64_t rate;          // ns per tsc tick in 32.32 fixed-point
    uint64_t period;        // tsc ticks until recalibration
};

Anchor g_anchors[64];
std::atomic<const Anchor*> g_anchor{nullptr};
std::atomic<unsigned> g_checks{0};
std::atomic_flag g_checking = ATOMIC_FLAG_INIT;

uint64_t KernelClockNs(clockid_t id) {
    struct timespec now {};
    __real_clock_gettime(id, &now);
    return static_cast<uint64_t>(now.tv_sec) * 1'000'000'000ull +
           static_cast<uint64_t>(now.tv_nsec);
}

uint64_t AtMono(const Anchor& a, uint64_t tsc) {
    const uint64_t dt = tsc >= a.tsc ? (tsc - a.tsc) : 0;
    return a.mono_ns +
           static_cast<uint64_t>((static_cast<unsigned __int128>(dt) * a.rate) >> 32);
}

const Anchor* Recalibrate() {
    if (g_checking.test_and_set(std::memory_order_acquire)) {
        return g_anchor.load(std::memory_order_acquire);
    }
    const Anchor* const old = g_anchor.load(std::memory_order_acquire);
    const uint64_t freq = sceKernelGetTscFrequency();
    const uint64_t ticks_per_sec = (freq != 0) ? freq : 1'000'000'000ull;
    const uint64_t nominal_rate = static_cast<uint64_t>(
        (static_cast<unsigned __int128>(1'000'000'000ull) << 32) / ticks_per_sec);
    // Reject preempted samples (> 50 us across the single CLOCK_MONOTONIC syscall) so a low-priority
    // thread paused by the scheduler can never warp the TSC rate or trigger a 100-240 ms step-jump.
    const uint64_t max_bracket = (freq != 0) ? (freq / 20'000ull) : 100'000ull;
    uint64_t before = 0;
    uint64_t after = 0;
    uint64_t real_mono = 0;
    bool clean_sample = false;
    for (int tries = 0; tries < 4; ++tries) {
        before = __rdtsc();
        real_mono = KernelClockNs(CLOCK_MONOTONIC);
        after = __rdtsc();
        if (after >= before && (after - before) <= max_bracket) {
            clean_sample = true;
            break;
        }
    }
    if (!clean_sample && old != nullptr) {
        g_checking.clear(std::memory_order_release);
        return old;
    }
    const uint64_t tsc = before + ((after >= before) ? ((after - before) / 2) : 0ull);
    const uint64_t real_wall = KernelClockNs(CLOCK_REALTIME);

    Anchor& next = g_anchors[g_checks.fetch_add(1, std::memory_order_relaxed) % 64];
    if (old == nullptr || tsc <= old->tsc || freq == 0) {
        next = {tsc, real_mono, real_mono,
                static_cast<int64_t>(real_wall - real_mono), nominal_rate, ticks_per_sec};
    } else {
        const uint64_t ticks = tsc - old->tsc;
        const uint64_t now = AtMono(*old, tsc);
        const int64_t behind = static_cast<int64_t>(real_mono - now);
        const uint64_t max_ppm_delta = nominal_rate / 2000ull; // +/- 500 ppm around hardware TSC freq
        const uint64_t min_rate = nominal_rate - max_ppm_delta;
        const uint64_t max_rate = nominal_rate + max_ppm_delta;
        uint64_t rate = (real_mono > old->real_mono_ns)
                            ? static_cast<uint64_t>(
                                  (static_cast<unsigned __int128>(real_mono - old->real_mono_ns) << 32) / ticks)
                            : nominal_rate;
        if (rate < min_rate) rate = min_rate;
        if (rate > max_rate) rate = max_rate;
        uint64_t base_mono = now;
        if (behind > 50'000'000 || behind < -50'000'000) {
            base_mono = real_mono > now ? real_mono : now;
        } else {
            int64_t corr = static_cast<int64_t>(
                (static_cast<__int128>(behind) << 32) / static_cast<int64_t>(ticks));
            const int64_t max_corr = static_cast<int64_t>(nominal_rate / 2000ull);
            if (corr > max_corr) corr = max_corr;
            if (corr < -max_corr) corr = -max_corr;
            int64_t adj = static_cast<int64_t>(rate) + corr;
            if (adj < static_cast<int64_t>(min_rate)) adj = static_cast<int64_t>(min_rate);
            if (adj > static_cast<int64_t>(max_rate)) adj = static_cast<int64_t>(max_rate);
            rate = static_cast<uint64_t>(adj);
        }
        if (base_mono < old->mono_ns) base_mono = old->mono_ns;
        next = {tsc, base_mono, real_mono,
                static_cast<int64_t>(real_wall - base_mono), rate, old->period};
    }
    g_anchor.store(&next, std::memory_order_release);
    g_checking.clear(std::memory_order_release);
    return &next;
}

} // namespace

extern "C" int __wrap_clock_gettime(clockid_t id, struct timespec* out) {
    if ((id != CLOCK_MONOTONIC && id != CLOCK_REALTIME) || out == nullptr) {
        return __real_clock_gettime(id, out);
    }
    const Anchor* anchor = g_anchor.load(std::memory_order_acquire);
    uint64_t tsc = __rdtsc();
    if (anchor == nullptr || tsc - anchor->tsc > anchor->period) {
        anchor = Recalibrate();
        if (anchor == nullptr) {
            return __real_clock_gettime(id, out);
        }
        tsc = __rdtsc();
    }
    uint64_t ns = AtMono(*anchor, tsc);
    if (id == CLOCK_REALTIME) {
        ns = static_cast<uint64_t>(static_cast<int64_t>(ns) + anchor->realtime_off);
    }
    out->tv_sec = static_cast<time_t>(ns / 1'000'000'000ull);
    out->tv_nsec = static_cast<long>(ns % 1'000'000'000ull);
    return 0;
}

namespace mariachii::platform {

bool ClockSelfCheck() {
    int64_t mono_min = INT64_MAX, mono_max = INT64_MIN;
    int64_t real_min = INT64_MAX, real_max = INT64_MIN;
    uint64_t mono_back = 0;
    uint64_t last_mono = 0;

    for (int i = 0; i < 500; ++i) {
        struct timespec m {}, r {};
        __wrap_clock_gettime(CLOCK_MONOTONIC, &m);
        __wrap_clock_gettime(CLOCK_REALTIME, &r);
        const uint64_t m_ns = static_cast<uint64_t>(m.tv_sec) * 1'000'000'000ull + m.tv_nsec;
        const uint64_t r_ns = static_cast<uint64_t>(r.tv_sec) * 1'000'000'000ull + r.tv_nsec;
        const int64_t m_err = static_cast<int64_t>(m_ns - KernelClockNs(CLOCK_MONOTONIC));
        const int64_t r_err = static_cast<int64_t>(r_ns - KernelClockNs(CLOCK_REALTIME));
        if (m_err < mono_min) mono_min = m_err;
        if (m_err > mono_max) mono_max = m_err;
        if (r_err < real_min) real_min = r_err;
        if (r_err > real_max) real_max = r_err;
        if (m_ns < last_mono) ++mono_back;
        last_mono = m_ns;
        usleep(1000);
    }

    constexpr uint64_t kIters = 1'000'000;
    struct timespec sink {};
    const uint64_t t0 = NowNs();
    for (uint64_t i = 0; i < kIters; ++i) {
        __wrap_clock_gettime(CLOCK_MONOTONIC, &sink);
        asm volatile("" : "+m"(sink));
    }
    const uint64_t t1 = NowNs();
    const double ns_per_call = static_cast<double>(t1 - t0) / static_cast<double>(kIters);

    const uint64_t k0 = NowNs();
    for (uint64_t i = 0; i < 10'000; ++i) {
        __real_clock_gettime(CLOCK_MONOTONIC, &sink);
        asm volatile("" : "+m"(sink));
    }
    const uint64_t k1 = NowNs();
    const double kernel_ns = static_cast<double>(k1 - k0) / 10'000.0;

    const bool ok = (mono_back == 0) && (ns_per_call < 50.0);
    Log("clock: %s | rdtsc=%.1f ns/call (kernel=%.1f ns/call, %.1fx faster) | mono_err=[%lld..%lld] ns | real_err=[%lld..%lld] ns | back=%llu | tsc_freq=%llu Hz",
        ok ? "PASS" : "FAIL", ns_per_call, kernel_ns, kernel_ns / ns_per_call,
        static_cast<long long>(mono_min), static_cast<long long>(mono_max),
        static_cast<long long>(real_min), static_cast<long long>(real_max),
        static_cast<unsigned long long>(mono_back),
        static_cast<unsigned long long>(sceKernelGetTscFrequency()));
    return ok;
}

} // namespace mariachii::platform
