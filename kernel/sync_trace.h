// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <atomic>
#include <cstdint>
#include <cstring>

#if !defined(MARIACHII_PUBLIC_BUILD)
#include "platform/ps5/log.h"
#include <pthread.h>
#if !defined(MARIACHII_HOST_BUILD)
#include <ps5platform/kernel.h>
#endif
#endif

namespace mariachii::sync_trace {

enum class Kind : uint8_t {
    None = 0,
    SemParsed = 1,
    SemClassified = 2,
    SemPublished = 3,
    SyncptSubmitted = 4,
    WaitArmed = 5,
    ThreadBlock = 6,
    ThreadWake = 7,
    FenceObserved = 8,
    ReadbackPublished = 9,
    FirstResumedWork = 10,
    SsboAudit = 11,
};

struct alignas(64) Event {
    uint64_t ts_ns;
    uint64_t frame_seq;
    uint64_t gpu_va;
    uint32_t submit_seq;
    uint32_t slot_gen;
    uint32_t channel_id;
    uint32_t tid_kind;    // [0..15]=tid16, [16..23]=cpu, [24..31]=Kind
    uint32_t sp_scope;    // [0..7]=sp, [8..15]=scope/flags, [16..23]=producer_mask, [24..31]=verdict
    uint32_t target_val;
    uint32_t observed_val;
    uint32_t aux0;
    uint32_t aux1;
    uint32_t pad;
};
static_assert(sizeof(Event) == 64, "sync_trace::Event must be exactly 1 cache line (64 bytes)");

struct alignas(64) Header {
    uint32_t magic;    // 'SYNT' = 0x544E5953u
    uint32_t version;  // 1
    uint64_t start_ns;
    uint64_t stop_ns;
    uint32_t count;
    uint32_t lost;
    uint64_t pad[4];
};
static_assert(sizeof(Header) == 64, "sync_trace::Header must be 64-byte aligned with zero padding before Event[]");

inline constexpr uint32_t kMagic = 0x544E5953u;
inline constexpr uint32_t kVersion = 1u;
inline constexpr uint32_t kLimit = 32768u; // 32768 * 64 B = 2 MiB bounded ring

#if !defined(MARIACHII_PUBLIC_BUILD)

inline std::atomic<uint64_t> session{0};
inline std::atomic<uint32_t> writers{0};
inline std::atomic<uint32_t> index{0};
inline Event* events = nullptr;

inline bool Active() {
    return session.load(std::memory_order_relaxed) != 0ull;
}

inline uint32_t PackTidKind(Kind kind) {
    const uintptr_t self = reinterpret_cast<uintptr_t>(pthread_self());
    const uint32_t tid16 = static_cast<uint32_t>(((self * 0x9e3779b97f4a7c15ull) >> 32) & 0xFFFFu);
#if !defined(MARIACHII_HOST_BUILD)
    const uint32_t cpu = static_cast<uint32_t>(sceKernelGetCurrentCpu()) & 0xFFu;
#else
    const uint32_t cpu = 0u;
#endif
    return tid16 | (cpu << 16) | (static_cast<uint32_t>(kind) << 24);
}

inline uint32_t PackSpScope(uint8_t sp, uint8_t scope, uint8_t producer_mask, uint8_t verdict) {
    return static_cast<uint32_t>(sp) |
           (static_cast<uint32_t>(scope) << 8) |
           (static_cast<uint32_t>(producer_mask) << 16) |
           (static_cast<uint32_t>(verdict) << 24);
}

[[gnu::noinline]] inline void RecordSlow(uint64_t epoch, Kind kind, uint64_t frame_seq, uint64_t gpu_va,
                                         uint32_t submit_seq, uint32_t slot_gen, uint32_t channel_id,
                                         uint32_t sp_scope, uint32_t target_val, uint32_t observed_val,
                                         uint32_t aux0, uint32_t aux1) {
    writers.fetch_add(1u, std::memory_order_acq_rel);
    if (epoch == session.load(std::memory_order_acquire) && events != nullptr) {
        const uint32_t i = index.fetch_add(1u, std::memory_order_relaxed);
        if (i < kLimit) {
            events[i] = Event{
                platform::NowNs(),
                frame_seq,
                gpu_va,
                submit_seq,
                slot_gen,
                channel_id,
                PackTidKind(kind),
                sp_scope,
                target_val,
                observed_val,
                aux0,
                aux1,
                0u,
            };
        }
    }
    writers.fetch_sub(1u, std::memory_order_release);
}

inline void Record(Kind kind, uint64_t frame_seq, uint64_t gpu_va,
                   uint32_t submit_seq, uint32_t slot_gen, uint32_t channel_id,
                   uint32_t sp_scope, uint32_t target_val = 0u, uint32_t observed_val = 0u,
                   uint32_t aux0 = 0u, uint32_t aux1 = 0u) {
    const uint64_t ep = session.load(std::memory_order_relaxed);
    if (__builtin_expect(ep != 0ull, 0)) {
        RecordSlow(ep, kind, frame_seq, gpu_va, submit_seq, slot_gen, channel_id,
                   sp_scope, target_val, observed_val, aux0, aux1);
    }
}

#else

inline bool Active() { return false; }
inline uint32_t PackSpScope(uint8_t, uint8_t, uint8_t, uint8_t) { return 0u; }
inline void Record(Kind, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t,
                   uint32_t, uint32_t = 0u, uint32_t = 0u, uint32_t = 0u, uint32_t = 0u) {}

#endif

} // namespace mariachii::sync_trace
