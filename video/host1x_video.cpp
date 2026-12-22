// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "video/host1x_video.h"
#include "platform/ps5/log.h"

#include <deque>
#include <time.h>
#include <vector>

#ifndef MARIACHII_HOST_BUILD
extern "C" {
int scePthreadSetaffinity(pthread_t thread, uint64_t mask);
int scePthreadSetprio(pthread_t thread, int prio);
}
#endif

namespace mariachii::video {

struct Host1xEngine::ChannelWorker {
    Host1xEngine* engine = nullptr;
    uint32_t ch_id = 0;
    Host1xChannelKind kind = Host1xChannelKind::NvDec;
    uint32_t syncpt_id = 0;

    pthread_t thread{};
    bool thread_started = false;
    pthread_mutex_t mtx{};
    pthread_cond_t cv = PTHREAD_COND_INITIALIZER;
    pthread_cond_t done_cv = PTHREAD_COND_INITIALIZER;
    std::atomic<bool> stop{false};
    bool busy = false;
    std::deque<std::vector<uint32_t>> queue;

    Host1xCdmaParser parser;
    std::unique_ptr<Host1xNvdec> nvdec;
    std::unique_ptr<Host1xVic> vic;

    ChannelWorker(Host1xEngine* eng, uint32_t id, Host1xChannelKind k, uint32_t sp)
        : engine(eng),
          ch_id(id),
          kind(k),
          syncpt_id(sp),
          parser(k == Host1xChannelKind::NvDec ? Host1xClassId::NvDec : Host1xClassId::GraphicsVic) {
        InitPrioInheritMutex(&mtx);
    }

    ~ChannelWorker() {
        pthread_cond_destroy(&done_cv);
        pthread_cond_destroy(&cv);
        pthread_mutex_destroy(&mtx);
    }
};

Host1xEngine::Host1xEngine() {
    InitPrioInheritMutex(&channels_mtx_);
    InitPrioInheritMutex(&syncpt_mtx_);
    for (auto& s : syncpt_vals_) {
        s.store(0u, std::memory_order_relaxed);
    }
}

Host1xEngine::~Host1xEngine() {
    Shutdown();
    pthread_cond_destroy(&syncpt_cv_);
    pthread_mutex_destroy(&syncpt_mtx_);
    pthread_mutex_destroy(&channels_mtx_);
}

void Host1xEngine::Init(uint8_t* fastmem_base, const Host1xCallbacks& callbacks) {
    Shutdown();
    fastmem_base_ = fastmem_base;
    callbacks_ = callbacks;
    iova_table_.Reset();
    frame_queue_.Clear();
    for (auto& s : syncpt_vals_) {
        s.store(0u, std::memory_order_relaxed);
    }
    nvdec_frames_decoded_.store(0u, std::memory_order_relaxed);
    vic_frames_written_.store(0u, std::memory_order_relaxed);
}

void Host1xEngine::Shutdown() {
    std::vector<std::shared_ptr<ChannelWorker>> to_stop;
    pthread_mutex_lock(&channels_mtx_);
    to_stop.reserve(channels_.size());
    for (auto& [id, ch] : channels_) {
        to_stop.push_back(std::move(ch));
    }
    channels_.clear();
    pthread_mutex_unlock(&channels_mtx_);

    // First signal all workers and broadcast syncpt_cv_ before joining any thread,
    // preventing shutdown deadlocks when a VIC channel is waiting on an NVDEC syncpoint.
    for (auto& ch : to_stop) {
        pthread_mutex_lock(&ch->mtx);
        ch->stop.store(true, std::memory_order_release);
        ch->queue.clear();
        pthread_cond_broadcast(&ch->cv);
        pthread_cond_broadcast(&ch->done_cv);
        pthread_mutex_unlock(&ch->mtx);
    }
    pthread_mutex_lock(&syncpt_mtx_);
    pthread_cond_broadcast(&syncpt_cv_);
    pthread_mutex_unlock(&syncpt_mtx_);

    for (auto& ch : to_stop) {
        if (ch->thread_started) {
            pthread_join(ch->thread, nullptr);
            ch->thread_started = false;
        }
        ch->nvdec.reset();
        ch->vic.reset();
    }
    frame_queue_.Clear();
}

void Host1xEngine::Reset() {
    Shutdown();
    iova_table_.Reset();
    for (auto& s : syncpt_vals_) {
        s.store(0u, std::memory_order_relaxed);
    }
    nvdec_frames_decoded_.store(0u, std::memory_order_relaxed);
    vic_frames_written_.store(0u, std::memory_order_relaxed);
}

uint32_t Host1xEngine::OpenChannel(Host1xChannelKind kind, uint32_t syncpt_id) {
    pthread_mutex_lock(&channels_mtx_);
    const uint32_t ch_id = next_ch_id_++;
    if (next_ch_id_ == 0u) next_ch_id_ = 1u;
    auto ch = std::make_shared<ChannelWorker>(this, ch_id, kind, syncpt_id);
    if (kind == Host1xChannelKind::NvDec) {
        ch->nvdec = std::make_unique<Host1xNvdec>(ch_id, fastmem_base_, &iova_table_,
                                                  &frame_queue_, &nvdec_frames_decoded_);
    } else {
        ch->vic = std::make_unique<Host1xVic>(ch_id, fastmem_base_, &iova_table_,
                                              &frame_queue_, callbacks_, &vic_frames_written_);
    }
    channels_.emplace(ch_id, ch);
    if (pthread_create(&ch->thread, nullptr, ChannelThreadEntry, ch.get()) == 0) {
        ch->thread_started = true;
    } else {
        platform::Log("host1x: failed to spawn worker thread for ch=%u", ch_id);
    }
    pthread_mutex_unlock(&channels_mtx_);
    return ch_id;
}

void Host1xEngine::Submit(uint32_t ch_id, const uint32_t* words, size_t word_count) {
    if (ch_id == 0u || words == nullptr || word_count == 0u) return;
    std::shared_ptr<ChannelWorker> ch;
    pthread_mutex_lock(&channels_mtx_);
    auto it = channels_.find(ch_id);
    if (it != channels_.end()) {
        ch = it->second;
    }
    pthread_mutex_unlock(&channels_mtx_);
    if (!ch) return;

    std::vector<uint32_t> copy(words, words + word_count);
    pthread_mutex_lock(&ch->mtx);
    if (!ch->stop.load(std::memory_order_acquire)) {
        ch->queue.push_back(std::move(copy));
        pthread_cond_signal(&ch->cv);
    }
    pthread_mutex_unlock(&ch->mtx);
}

void Host1xEngine::CloseChannel(uint32_t ch_id) {
    if (ch_id == 0u) return;
    std::shared_ptr<ChannelWorker> ch;
    pthread_mutex_lock(&channels_mtx_);
    auto it = channels_.find(ch_id);
    if (it != channels_.end()) {
        ch = std::move(it->second);
        channels_.erase(it);
    }
    pthread_mutex_unlock(&channels_mtx_);
    if (!ch) return;

    pthread_mutex_lock(&ch->mtx);
    ch->stop.store(true, std::memory_order_release);
    ch->queue.clear();
    pthread_cond_broadcast(&ch->cv);
    pthread_cond_broadcast(&ch->done_cv);
    pthread_mutex_unlock(&ch->mtx);

    pthread_mutex_lock(&syncpt_mtx_);
    pthread_cond_broadcast(&syncpt_cv_);
    pthread_mutex_unlock(&syncpt_mtx_);

    if (ch->thread_started) {
        pthread_join(ch->thread, nullptr);
        ch->thread_started = false;
    }
    ch->nvdec.reset();
    ch->vic.reset();
}

void Host1xEngine::FlushChannel(uint32_t ch_id) {
    if (ch_id == 0u) return;
    std::shared_ptr<ChannelWorker> ch;
    pthread_mutex_lock(&channels_mtx_);
    auto it = channels_.find(ch_id);
    if (it != channels_.end()) {
        ch = it->second;
    }
    pthread_mutex_unlock(&channels_mtx_);
    if (!ch) return;

    pthread_mutex_lock(&ch->mtx);
    while (!ch->stop.load(std::memory_order_acquire) && (!ch->queue.empty() || ch->busy)) {
        pthread_cond_wait(&ch->done_cv, &ch->mtx);
    }
    pthread_mutex_unlock(&ch->mtx);
}

void Host1xEngine::NotifySyncptValue(uint32_t syncpt_id, uint32_t value) {
    const uint32_t slot = syncpt_id % kMaxSyncpoints;
    pthread_mutex_lock(&syncpt_mtx_);
    uint32_t cur = syncpt_vals_[slot].load(std::memory_order_relaxed);
    if (static_cast<int32_t>(value - cur) > 0) {
        syncpt_vals_[slot].store(value, std::memory_order_release);
        pthread_cond_broadcast(&syncpt_cv_);
    }
    pthread_mutex_unlock(&syncpt_mtx_);
}

uint32_t Host1xEngine::CompletedSyncpt(uint32_t syncpt_id) const {
    return syncpt_vals_[syncpt_id % kMaxSyncpoints].load(std::memory_order_acquire);
}

void Host1xEngine::OnChannelIncSyncpt(uint32_t syncpt_id, uint32_t /*cond*/) {
    const uint32_t slot = syncpt_id % kMaxSyncpoints;
    pthread_mutex_lock(&syncpt_mtx_);
    syncpt_vals_[slot].fetch_add(1u, std::memory_order_acq_rel);
    pthread_cond_broadcast(&syncpt_cv_);
    pthread_mutex_unlock(&syncpt_mtx_);

    if (callbacks_.on_inc_syncpt != nullptr) {
        callbacks_.on_inc_syncpt(syncpt_id, 1u, callbacks_.user);
    }
}

void Host1xEngine::OnChannelWaitSyncpt(ChannelWorker* ch, uint32_t syncpt_id, uint32_t threshold) {
    if (ch->stop.load(std::memory_order_acquire)) return;
    if (callbacks_.on_wait_syncpt != nullptr) {
        callbacks_.on_wait_syncpt(syncpt_id, threshold, callbacks_.user);
        return;
    }

    const uint32_t slot = syncpt_id % kMaxSyncpoints;
    if (static_cast<int32_t>(syncpt_vals_[slot].load(std::memory_order_acquire) - threshold) >= 0) {
        return;
    }

    struct timespec deadline {};
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_sec += 2; // Bounded safety timeout prevents hang on orphaned guest waits.

    pthread_mutex_lock(&syncpt_mtx_);
    while (!ch->stop.load(std::memory_order_acquire) &&
           static_cast<int32_t>(syncpt_vals_[slot].load(std::memory_order_acquire) - threshold) < 0) {
        if (pthread_cond_timedwait(&syncpt_cv_, &syncpt_mtx_, &deadline) != 0) {
            break;
        }
    }
    pthread_mutex_unlock(&syncpt_mtx_);
}

void* Host1xEngine::ChannelThreadEntry(void* arg) {
    auto* ch = static_cast<ChannelWorker*>(arg);
    ch->engine->ChannelThreadLoop(ch);
    return nullptr;
}

void Host1xEngine::ChannelThreadLoop(ChannelWorker* ch) {
#ifndef MARIACHII_HOST_BUILD
    (void)scePthreadSetaffinity(pthread_self(), 0x0022ull); // Background CCX-0 SMT CPUs 1,5
    (void)scePthreadSetprio(pthread_self(), 690);           // Below guest (600) & GPU (384)
#endif

    Host1xCdmaParser::Sink sink{};
    sink.ctx = ch;
    sink.on_device_method = [](uint32_t method, uint32_t arg, void* ctx) {
        auto* w = static_cast<ChannelWorker*>(ctx);
        if (w->nvdec) {
            w->nvdec->ProcessMethod(method, arg);
        } else if (w->vic) {
            w->vic->ProcessMethod(method, arg);
        }
    };
    sink.on_inc_syncpt = [](uint32_t sp_id, uint32_t cond, void* ctx) {
        auto* w = static_cast<ChannelWorker*>(ctx);
        w->engine->OnChannelIncSyncpt(sp_id, cond);
    };
    sink.on_wait_syncpt = [](uint32_t sp_id, uint32_t thresh, void* ctx) {
        auto* w = static_cast<ChannelWorker*>(ctx);
        w->engine->OnChannelWaitSyncpt(w, sp_id, thresh);
    };

    for (;;) {
        std::vector<uint32_t> batch;
        pthread_mutex_lock(&ch->mtx);
        while (!ch->stop.load(std::memory_order_acquire) && ch->queue.empty()) {
            ch->busy = false;
            pthread_cond_broadcast(&ch->done_cv);
            pthread_cond_wait(&ch->cv, &ch->mtx);
        }
        if (ch->stop.load(std::memory_order_acquire)) {
            ch->busy = false;
            pthread_cond_broadcast(&ch->done_cv);
            pthread_mutex_unlock(&ch->mtx);
            break;
        }
        batch = std::move(ch->queue.front());
        ch->queue.pop_front();
        ch->busy = true;
        pthread_mutex_unlock(&ch->mtx);

        ch->parser.ProcessWords(batch.data(), batch.size(), sink);
    }
}

} // namespace mariachii::video
