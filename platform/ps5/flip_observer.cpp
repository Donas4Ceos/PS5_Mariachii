// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "platform/ps5/flip_observer.h"

#include "kernel/deadline_sched.h"
#include "kernel/frame_timeline.h"
#include "platform/hot_config.h"
#include "platform/ps5/log.h"

#include <atomic>
#include <ps5platform/videoout.h>
#include <pthread.h>

extern "C" int __real_sceVideoOutSubmitFlip(int32_t, int32_t, uint32_t, int64_t);
extern "C" int scePthreadSetaffinity(pthread_t, uint64_t);
extern "C" int scePthreadSetprio(pthread_t, int);
extern "C" int sceKernelUsleep(uint32_t);

namespace mariachii::platform {
namespace {

// PS5_Mesa wsi_common_videoout.c keeps the acquired image held or pending
// until its SubmitFlip. Only the first registered set maps index i to image i.
// Never match by FIFO position: menu presents and failures have no guest seq.
constexpr uint32_t kImages = 5;
std::atomic<uint64_t> expected[kImages]{};
struct Observation {
    std::atomic<uint64_t> marker{}, seq{};
};
Observation submitted[16];
std::atomic<int> output{-1};
std::atomic<bool> running{};
std::atomic<bool> observing{};
std::atomic<uint64_t> last_hw_vblank_ns{0};
std::atomic<uint64_t> hw_vblank_period_ns{0};
pthread_t observer{};
bool started = false;
uint32_t refresh = 0;
std::atomic<uint32_t> live_divisor{0};

void* Observe(void*) {
    uint64_t disp_mask = sched::SanitizeAffinityMask(HOT_PARAM(aff_display_mask), sched::kDisplayCpuMask);
    (void)scePthreadSetaffinity(pthread_self(), disp_mask);
    (void)scePthreadSetprio(pthread_self(), sched::kPrioFlipObserver);
    const uint64_t period_ns = 1'000'000'000'000ull / refresh;
    const uint32_t init_div = live_divisor.load(std::memory_order_acquire);
    hw_vblank_period_ns.store(period_ns * static_cast<uint64_t>(init_div > 0u ? init_div : 1u),
                              std::memory_order_release);
    uint64_t previous_ns = 0, previous_marker = 0, epoch = 0, tick = 0;
    while (running.load(std::memory_order_acquire)) {
        const uint64_t want_mask = sched::SanitizeAffinityMask(HOT_PARAM(aff_display_mask), sched::kDisplayCpuMask);
        if (want_mask != disp_mask) {
            disp_mask = want_mask;
            (void)scePthreadSetaffinity(pthread_self(), disp_mask);
        }
        const int handle = output.load(std::memory_order_acquire);
        if (handle < 0) {
            sceKernelUsleep(10'000);
            continue;
        }
        uint64_t status[PS5_VIDEO_OUT_FLIP_STATUS_WORDS]{};
        const int wait_result = sceVideoOutWaitVblank(handle);
        // Keep observation time intact. The wake sample separates scheduler
        // jitter from the cost of querying the displayed marker.
        const uint64_t wake = NowNs();
        if (wait_result != 0 || sceVideoOutGetFlipStatus(handle, status) != 0) {
            previous_ns = 0;
            sceKernelUsleep(10'000);
            continue;
        }
        // A missed/late observation invalidates the crossing interval. We have
        // a shown marker and the observation time, not a display timestamp.
        const uint64_t now = NowNs();
        const uint64_t delta = now - previous_ns;
        const bool consecutive = previous_ns && delta >= period_ns * 3 / 4 && delta <= period_ns * 5 / 4;
        previous_ns = now;
        ++tick;
        const uint32_t cur_div = live_divisor.load(std::memory_order_acquire);
        const uint32_t safe_div = cur_div > 0u ? cur_div : 1u;
        hw_vblank_period_ns.store(period_ns * static_cast<uint64_t>(safe_div), std::memory_order_release);
        if (consecutive && (safe_div <= 1u || (tick % safe_div) == 0u)) {
            last_hw_vblank_ns.store(now, std::memory_order_release);
        }
        if (!observing.load(std::memory_order_acquire)) continue;
        const uint64_t marker = status[PS5_VIDEO_OUT_FLIP_STATUS_SHOWN_ARGUMENT];
        if (!consecutive) {
            // The marker may already have shown during the gap. It cannot
            // anchor the next interval either, even if sampling has recovered.
            previous_marker = marker;
            ++epoch;
            continue;
        }
        if (marker == previous_marker) continue;
        previous_marker = marker;
        auto& slot = submitted[marker % 16];
        if (!marker || slot.marker.load(std::memory_order_acquire) != marker) continue;
        const uint64_t seq = slot.seq.load(std::memory_order_acquire);
        if (!seq || slot.marker.load(std::memory_order_acquire) != marker) continue;
        timeline::Set(seq, timeline::RefreshMilliHz, refresh);
        timeline::Set(seq, timeline::FlipDivisor, safe_div);
        timeline::Set(seq, timeline::FlipEpoch, epoch);
        timeline::Set(seq, timeline::FlipVblank, tick);
        timeline::Set(seq, timeline::FlipWakeNs, wake);
#ifndef MARIACHII_PUBLIC_BUILD
        // Record raw VideoOut samples alongside the independently observed
        // marker. No assumptions about their units enter pacing or scoring.
        timeline::Set(seq, timeline::FlipStatus0, status[0]);
        timeline::Set(seq, timeline::FlipStatus1, status[1]);
        timeline::Set(seq, timeline::FlipStatus2, status[2]);
#endif
        timeline::Set(seq, timeline::FlipShownNs, now);
    }
    return nullptr;
}

} // namespace

void SetFlipCadence(uint32_t refresh_millihz, uint32_t vblanks) {
    if (started) return;
    refresh = refresh_millihz;
    live_divisor.store(vblanks, std::memory_order_release);
}

void UpdateFlipDivisor(uint32_t vblanks) {
    if (!refresh || !vblanks) return;
    live_divisor.store(vblanks, std::memory_order_release);
    const uint64_t period_ns = 1'000'000'000'000ull / refresh;
    hw_vblank_period_ns.store(period_ns * static_cast<uint64_t>(vblanks), std::memory_order_release);
}

void StartFlipObserver() {
    if (started || !refresh || live_divisor.load(std::memory_order_acquire) == 0u) return;
    output.store(-1);
    last_hw_vblank_ns.store(0, std::memory_order_relaxed);
    for (auto& seq : expected) seq.store(0);
    for (auto& slot : submitted) slot.marker.store(0);
    running.store(true, std::memory_order_release);
    observing.store(true, std::memory_order_release);
    started = pthread_create(&observer, nullptr, Observe, nullptr) == 0;
    if (started) {
        const uint64_t disp_mask = sched::SanitizeAffinityMask(HOT_PARAM(aff_display_mask), sched::kDisplayCpuMask);
        (void)scePthreadSetaffinity(observer, disp_mask);
        (void)scePthreadSetprio(observer, sched::kPrioFlipObserver);
    } else {
        running.store(false, std::memory_order_release);
        observing.store(false, std::memory_order_release);
    }
}

void StopFlipObserver() {
    running.store(false, std::memory_order_release);
    observing.store(false, std::memory_order_release);
    if (started) pthread_join(observer, nullptr);
    started = false;
}

bool GetLastHardwareVblank(uint64_t* out_vblank_ns, uint64_t* out_period_ns) {
    const uint64_t vb = last_hw_vblank_ns.load(std::memory_order_acquire);
    const uint64_t per = hw_vblank_period_ns.load(std::memory_order_acquire);
    if (vb == 0ull || per == 0ull) return false;
    if (out_vblank_ns) *out_vblank_ns = vb;
    if (out_period_ns) *out_period_ns = per;
    return true;
}

void ExpectFlip(uint64_t seq, uint32_t image) {
    if (!seq || !observing.load(std::memory_order_acquire)) return;
    if (image >= kImages || expected[image].exchange(seq, std::memory_order_acq_rel) != 0)
        observing.store(false, std::memory_order_release);
}

void CancelFlip(uint64_t seq, uint32_t image) {
    if (image < kImages) expected[image].compare_exchange_strong(seq, 0);
}

// This runs inside Mesa's flip-thread lock. No waiting, allocation or logging.
extern "C" int __wrap_sceVideoOutSubmitFlip(int32_t handle, int32_t buffer, uint32_t mode, int64_t arg) {
    const int rc = __real_sceVideoOutSubmitFlip(handle, buffer, mode, arg);
    if (rc == 0 && handle >= 0) {
        output.store(handle, std::memory_order_release);
    }
    if (!observing.load(std::memory_order_acquire)) return rc;
    if (static_cast<uint32_t>(buffer) >= kImages || mode != PS5_VIDEO_OUT_FLIP_VSYNC || arg <= 0) {
        observing.store(false, std::memory_order_release);
        return rc;
    }
    const uint64_t seq = expected[buffer].exchange(0, std::memory_order_acq_rel);
    if (seq && rc == 0) {
        const uint64_t marker = static_cast<uint64_t>(arg);
        timeline::Set(seq, timeline::FlipSubmitNs, NowNs());
        timeline::Set(seq, timeline::FlipMarker, marker);
        auto& slot = submitted[marker % 16];
        slot.marker.store(0, std::memory_order_release);
        slot.seq.store(seq, std::memory_order_release);
        slot.marker.store(marker, std::memory_order_release);
        output.store(handle, std::memory_order_release);
    }
    return rc;
}

} // namespace mariachii::platform
