// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: MIT
#pragma once

#include "cpu/cpu_state.h"

#include <atomic>
#include <cstdint>
#include <pthread.h>

namespace mariachii::guest_trace {

// Sample at existing JIT backedge/indirect-branch safepoints. This is a
// distribution of resume PCs, not a count of executed instructions.
struct Sample {
    uint64_t ns, pc, lr, tls;
    uint32_t core, reason;
};
struct Buffer {
    uint64_t start, stop;
    uint32_t count, lost;
    Sample samples[65536];
};
static_assert(sizeof(Sample) == 40 && offsetof(Buffer, samples) == 24);

inline constexpr uint32_t kRequest = 1u << 30;
inline std::atomic<bool> enabled{false};

class Sampler {
public:
    Sampler() {
        pthread_mutexattr_t attr;
        pthread_mutexattr_init(&attr);
        pthread_mutexattr_setprotocol(&attr, PTHREAD_PRIO_INHERIT);
        if (pthread_mutex_init(&lock_, &attr) != 0) pthread_mutex_init(&lock_, nullptr);
        pthread_mutexattr_destroy(&attr);
    }
    ~Sampler() { pthread_mutex_destroy(&lock_); }
    Sampler(const Sampler&) = delete;
    Sampler& operator=(const Sampler&) = delete;

    void Begin(Buffer& buffer) {
        pthread_mutex_lock(&lock_);
        out_ = &buffer;
        enabled.store(true, std::memory_order_release);
        pthread_mutex_unlock(&lock_);
    }
    void Tick() {
        pthread_mutex_lock(&lock_);
        for (auto* ptr : active_) {
            if (ptr) ptr->fetch_or(kRequest, std::memory_order_release);
        }
        pthread_mutex_unlock(&lock_);
    }
    void End() {
        pthread_mutex_lock(&lock_);
        enabled.store(false, std::memory_order_release);
        for (auto& ptr : active_) {
            if (ptr) ptr->fetch_and(~kRequest, std::memory_order_acq_rel);
            ptr = nullptr;
        }
        out_ = nullptr;
        pthread_mutex_unlock(&lock_);
    }

    // Only publish the flag while this core is executing a guest batch.
    // The debug thread never dereferences a CpuState or owns a kernel pointer.
    void Enter(uint32_t core, std::atomic<uint32_t>& flag) {
        pthread_mutex_lock(&lock_);
        if (out_) active_[core] = &flag;
        pthread_mutex_unlock(&lock_);
    }
    bool Leave(uint32_t core, std::atomic<uint32_t>& flag, const Sample& sample) {
        uint32_t bits = 0;
        pthread_mutex_lock(&lock_);
        if (active_[core] == &flag) {
            active_[core] = nullptr;
            bits = flag.fetch_and(~kRequest, std::memory_order_acq_rel);
            if (bits & kRequest) {
                if (out_->count < sizeof(out_->samples) / sizeof(Sample))
                    out_->samples[out_->count++] = sample;
                else
                    ++out_->lost;
            }
        }
        pthread_mutex_unlock(&lock_);
        return bits == kRequest && sample.reason == static_cast<uint32_t>(cpu::HaltReason::SliceDone);
    }
private:
    pthread_mutex_t lock_{};
    std::atomic<uint32_t>* active_[8]{};
    Buffer* out_ = nullptr;
};

inline Sampler& Instance() {
    static Sampler sampler;
    return sampler;
}

} // namespace mariachii::guest_trace
