// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <pthread.h>

namespace mariachii::platform {

// Real PS5 libSceAudioOut 48 kHz stereo S16LE output pump (256-sample grains = 5.33 ms).
// Runs on a dedicated background thread (CPUs 4,6,8,10, prio 550) so audio never blocks
// guest threads or GPU frame pacing. No-op ring sink on MARIACHII_HOST_BUILD.
class Ps5AudioOut {
public:
    static constexpr uint32_t kSampleRate = 48000u;
    static constexpr uint32_t kChannels = 2u;
    static constexpr uint32_t kGrainFrames = 256u;
    static constexpr size_t kRingFrames = 16384u; // ~341 ms capacity (power of 2)
    static constexpr size_t kMaxLatencyFrames = 3840u; // ~80 ms cap to prevent drift buildup

    using ConsumedCallback = void (*)(uint32_t stereo_frames, void* user);

    Ps5AudioOut() = default;
    ~Ps5AudioOut() { Shutdown(); }

    Ps5AudioOut(const Ps5AudioOut&) = delete;
    Ps5AudioOut& operator=(const Ps5AudioOut&) = delete;

    bool Init(ConsumedCallback on_consumed = nullptr, void* user = nullptr);
    void Shutdown();

    // Appends interleaved stereo S16LE frames into the primary output ring (audout / direct, non-blocking).
    void PushStereoS16(const int16_t* interleaved_lr, size_t stereo_frames);
    // Appends interleaved stereo S16LE frames into the independent auxiliary ring (audren, non-blocking).
    void PushAuxStereoS16(const int16_t* interleaved_lr, size_t stereo_frames);
    // Clears only the auxiliary ring (e.g. when reopening the audio renderer session).
    void ClearAux();

    // Pops up to `max_frames` interleaved stereo S16LE frames, summing active main and aux rings
    // with int16 saturation. Used by the PS5 output thread and host unit tests.
    size_t PopMixedGrain(int16_t* out_grain, size_t max_frames);

    // Optional volume scale [0.0 .. 1.0].
    void SetMasterVolume(float vol);

    bool IsRunning() const { return running_.load(std::memory_order_acquire); }
    uint64_t TotalFramesPushed() const { return frames_pushed_.load(std::memory_order_relaxed); }
    uint64_t TotalFramesOutput() const { return frames_output_.load(std::memory_order_relaxed); }
    uint64_t UnderrunGrains() const { return underrun_grains_.load(std::memory_order_relaxed); }
    size_t BufferedFrames() const;
    size_t AuxBufferedFrames() const;

private:
    struct RingChannel {
        int16_t samples[kRingFrames * kChannels]{};
        size_t read_pos = 0;
        size_t write_pos = 0;
        size_t buffered = 0;

        void Reset() {
            read_pos = 0;
            write_pos = 0;
            buffered = 0;
        }
        void Push(const int16_t* interleaved_lr, size_t stereo_frames, size_t max_latency_frames);
        size_t Pop(int16_t* out, size_t max_frames);
    };

    void PushChannel(RingChannel& ch, const int16_t* interleaved_lr, size_t stereo_frames);
    static void* ThreadEntry(void* arg);
    void ThreadLoop();

    int32_t port_handle_ = -1;
    pthread_t thread_{};
    bool thread_started_ = false;
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_{false};

    mutable pthread_mutex_t ring_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    RingChannel main_ring_{};
    RingChannel aux_ring_{};

    std::atomic<float> master_vol_{1.0f};
    std::atomic<uint64_t> frames_pushed_{0};
    std::atomic<uint64_t> frames_output_{0};
    std::atomic<uint64_t> underrun_grains_{0};

    ConsumedCallback on_consumed_ = nullptr;
    void* on_consumed_user_ = nullptr;
};

} // namespace mariachii::platform
