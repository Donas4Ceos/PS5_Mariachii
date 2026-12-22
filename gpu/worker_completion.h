// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <atomic>
#include <cstdint>
#include <pthread.h>

namespace mariachii::gpu {

// One coordinator, up to 65535 completions. Reset only after joining the
// previous batch and before publishing the next job ticket to its workers.
class WorkerCompletion {
public:
    WorkerCompletion() {
        pthread_mutexattr_t attr;
        pthread_mutexattr_init(&attr);
        pthread_mutexattr_setprotocol(&attr, PTHREAD_PRIO_INHERIT);
        if (pthread_mutex_init(&mutex_, &attr) != 0) pthread_mutex_init(&mutex_, nullptr);
        pthread_mutexattr_destroy(&attr);
        pthread_cond_init(&done_, nullptr);
    }
    ~WorkerCompletion() {
        pthread_cond_destroy(&done_);
        pthread_mutex_destroy(&mutex_);
    }
    void Reset() { state_.store(0u, std::memory_order_relaxed); }
    uint32_t Count() const { return state_.load(std::memory_order_acquire) & kCount; }

    void Finish() {
        const uint32_t after = state_.fetch_add(1u, std::memory_order_release) + 1u;
        if ((after >> 16) != (after & kCount)) return;
        pthread_mutex_lock(&mutex_);
        pthread_cond_signal(&done_);
        pthread_mutex_unlock(&mutex_);
    }

    void Wait(uint32_t count) {
        if (Count() >= count) return;
        pthread_mutex_lock(&mutex_);
        // Arming the wakeup and counting arrivals share one modification
        // order. Either the arrival is already visible or it will signal.
        state_.fetch_or(count << 16, std::memory_order_acquire);
        while (Count() < count) pthread_cond_wait(&done_, &mutex_);
        state_.fetch_and(kCount, std::memory_order_relaxed);
        pthread_mutex_unlock(&mutex_);
    }

private:
    static constexpr uint32_t kCount = 0xffffu;
    alignas(64) std::atomic<uint32_t> state_{0};
    pthread_mutex_t mutex_{};
    pthread_cond_t done_{};
};

} // namespace mariachii::gpu
