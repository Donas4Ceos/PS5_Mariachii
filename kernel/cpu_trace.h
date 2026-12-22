// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstdint>

#if !defined(MARIACHII_PUBLIC_BUILD) && !defined(MARIACHII_HOST_BUILD)
#include "platform/ps5/log.h"
#include <atomic>
#include <cpuid.h>
#include <ctime>
#include <ps5platform/kernel.h>
#include <pthread.h>
#endif

namespace mariachii::cpu_trace {

enum class Work : uint8_t {
    Guest, Service, Schedule, Parse, Preflight, Geometry, Prepare, Record,
    Submit, Retire, Acquire, WaitWorker, WaitGpu, WaitInput, WaitRenderer,
    WaitGuest, WaitJobs, Present, Compile, Worker, WaitPipeline, WaitPrefix, WakeDelay,
};

#if !defined(MARIACHII_PUBLIC_BUILD) && !defined(MARIACHII_HOST_BUILD)
// Captured only on request, outside a clean presentation measurement. Wall
// time includes sleep and preemption. A migrating span is labeled at both
// ends so the analyser need not charge a whole sleep to the CPU it woke on.
struct Sample {
    uint64_t begin;
    uint32_t duration, cpu_ns, thread;
    Work work;
    uint8_t detail, from, to;
};
static_assert(sizeof(Sample) == 24);
struct Header {
    uint64_t start, stop;
    uint32_t count, lost;
    uint8_t apic[16];
};
static_assert(sizeof(Header) == 40);

inline constexpr uint32_t kLimit = 131072;
inline std::atomic<uint64_t> session{0};
inline std::atomic<uint32_t> writers{0}, index{0};
inline std::atomic<uint32_t> apic[16]{};
inline Sample* samples = nullptr;

// An interval inside a service span. It attributes no CPU time to the sleeper.
struct WakeStamp {
    uint64_t at = 0;
    void Start() {
        if (__builtin_expect(session.load(std::memory_order_relaxed) != 0, 0)) at = platform::NowNs();
    }
    void Finish(uint8_t priority) const {
        if (__builtin_expect(at != 0, 0)) Record(priority);
    }
private:
    [[gnu::noinline]] void Record(uint8_t priority) const {
        const auto elapsed = platform::NowNs() - at;
        const auto cpu = static_cast<uint8_t>(sceKernelGetCurrentCpu());
        const auto thread = reinterpret_cast<uintptr_t>(pthread_self());
        const uint32_t tag = static_cast<uint32_t>((thread * 0x9e3779b97f4a7c15ull) >> 32);
        writers.fetch_add(1);
        const auto active = session.load();
        if (active && at >= active && elapsed < UINT32_MAX) {
            const auto i = index.fetch_add(1, std::memory_order_relaxed);
            if (i < kLimit) samples[i] = {at, static_cast<uint32_t>(elapsed), 0u, tag,
                                         Work::WakeDelay, priority, cpu, cpu};
        }
        writers.fetch_sub(1);
    }
};

inline uint64_t CpuTime() {
    timespec ts{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0) return UINT64_MAX;
    return static_cast<uint64_t>(ts.tv_sec) * 1'000'000'000u + ts.tv_nsec;
}

class Span {
public:
    explicit Span(Work work, uint32_t detail = 0) : epoch_(session.load(std::memory_order_relaxed)) {
        if (__builtin_expect(epoch_ != 0, 0)) Start(work, detail);
    }
    Span(const Span&) = delete;
    Span& operator=(const Span&) = delete;
    ~Span() { Finish(); }
    void Finish() {
        if (__builtin_expect(epoch_ != 0, 0)) Record();
    }
private:
    [[gnu::noinline]] void Start(Work work, uint32_t detail) {
        work_ = work;
        detail_ = static_cast<uint8_t>(detail);
        from_ = static_cast<uint8_t>(sceKernelGetCurrentCpu());
        if (from_ < 16 && !apic[from_].load(std::memory_order_relaxed)) {
            unsigned a, b, c, d;
            __cpuid(1, a, b, c, d);
            if (from_ == sceKernelGetCurrentCpu()) apic[from_].store(1u + (b >> 24), std::memory_order_relaxed);
        }
        start_ = platform::NowNs();
        cpu_ = CpuTime();
    }
    [[gnu::noinline]] void Record() {
        const auto cpu_end = CpuTime();
        const auto elapsed = platform::NowNs() - start_;
        const uint8_t to = static_cast<uint8_t>(sceKernelGetCurrentCpu());
        const auto thread = reinterpret_cast<uintptr_t>(pthread_self());
        const uint32_t tag = static_cast<uint32_t>((thread * 0x9e3779b97f4a7c15ull) >> 32);
        writers.fetch_add(1);
        if (epoch_ == session.load() && elapsed < UINT32_MAX) {
            const auto i = index.fetch_add(1, std::memory_order_relaxed);
            if (i < kLimit) {
                const auto used =
                    (cpu_ == UINT64_MAX || cpu_end == UINT64_MAX || cpu_end < cpu_ ||
                     cpu_end - cpu_ >= UINT32_MAX)
                        ? UINT32_MAX
                        : static_cast<uint32_t>(cpu_end - cpu_);
                samples[i] = {start_, static_cast<uint32_t>(elapsed), used, tag, work_, detail_, from_, to};
            }
        }
        writers.fetch_sub(1);
        epoch_ = 0;
    }
    uint64_t epoch_, start_, cpu_;
    Work work_;
    uint8_t detail_, from_;
};
#else
struct WakeStamp {
    void Start() {}
    void Finish(uint8_t) const {}
};
struct Span {
    explicit Span(Work, uint32_t = 0) {}
    void Finish() {}
};
#endif
} // namespace mariachii::cpu_trace
