// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "video/host1x_cdma.h"
#include "video/host1x_nvdec.h"
#include "video/host1x_vic.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <pthread.h>
#include <unordered_map>

namespace mariachii::video {

// Self-contained Switch 1 Host1x NVDEC + VIC engine for Mariachii.
//
// Integration contract with IpcHle:
//   1. Call Init(fastmem_base, callbacks) once during IpcHle::Init().
//   2. Forward /dev/nvhost-nvdec and /dev/nvhost-vic MapBuffer/UnmapBuffer and
//      /dev/nvmap NVMAP_IOC_FREE to MapBuffer() / UnmapBuffer() / FreeNvMapHandle().
//   3. On Open("/dev/nvhost-nvdec") / Open("/dev/nvhost-vic"), call OpenChannel(kind, syncpt_id).
//   4. On Submit (0x0001), slice each CommandBuffer's words from fastmem_base_ + nvmap.cpu_va + off
//      and call Submit(ch_id, words, word_count). Do NOT pre-increment completed syncpoints_[]
//      in Submit; only bump the submitted threshold returned in fence_thresholds[], and let
//      callbacks.on_inc_syncpt(syncpt_id, delta) advance completed syncpoints_[] when execution
//      reaches ThiMethod::IncSyncpt!
//   5. On Close(fd), call CloseChannel(ch_id). On IpcHle::Shutdown(), call Shutdown().
//   6. Inside callbacks.on_guest_write(dst_cpu_va, bytes_written), mark dirty pages, invalidate
//      any mapped GPU VA textures, and bump vdec_cooldown (or check VicFramesWritten()).
class Host1xEngine {
public:
    static constexpr uint32_t kMaxSyncpoints = 288u;

    Host1xEngine();
    ~Host1xEngine();

    Host1xEngine(const Host1xEngine&) = delete;
    Host1xEngine& operator=(const Host1xEngine&) = delete;

    void Init(uint8_t* fastmem_base, const Host1xCallbacks& callbacks);
    void Shutdown();
    void Reset();

    // Host1x 32-bit IOVA management (deferred-unmap semantics).
    uint32_t MapBuffer(uint32_t nvmap_handle, uint64_t cpu_va, uint64_t size) {
        return iova_table_.MapBuffer(nvmap_handle, cpu_va, size);
    }
    void UnmapBuffer(uint32_t nvmap_handle) {
        iova_table_.UnmapBuffer(nvmap_handle);
    }
    void FreeNvMapHandle(uint32_t nvmap_handle) {
        iova_table_.FreeNvMapHandle(nvmap_handle);
    }
    bool TranslateIova(uint32_t iova, uint64_t* out_cpu_va, uint64_t* out_avail) const {
        return iova_table_.TranslateIova(iova, out_cpu_va, out_avail);
    }

    // Per-channel CDmaPusher worker queue.
    uint32_t OpenChannel(Host1xChannelKind kind, uint32_t syncpt_id);
    void Submit(uint32_t ch_id, const uint32_t* words, size_t word_count);
    void CloseChannel(uint32_t ch_id);

    // Blocks until all currently queued commands on `ch_id` have been processed.
    void FlushChannel(uint32_t ch_id);

    // Internal syncpoint visibility / external wake helper.
    void NotifySyncptValue(uint32_t syncpt_id, uint32_t value);
    uint32_t CompletedSyncpt(uint32_t syncpt_id) const;

    uint64_t NvdecFramesDecoded() const noexcept {
        return nvdec_frames_decoded_.load(std::memory_order_relaxed);
    }
    uint64_t VicFramesWritten() const noexcept {
        return vic_frames_written_.load(std::memory_order_relaxed);
    }

    Host1xIovaTable& IovaTable() noexcept { return iova_table_; }
    const Host1xIovaTable& IovaTable() const noexcept { return iova_table_; }
    Host1xFrameQueue& FrameQueue() noexcept { return frame_queue_; }

private:
    struct ChannelWorker;

    static void* ChannelThreadEntry(void* arg);
    void ChannelThreadLoop(ChannelWorker* ch);
    void OnChannelIncSyncpt(uint32_t syncpt_id, uint32_t cond);
    void OnChannelWaitSyncpt(ChannelWorker* ch, uint32_t syncpt_id, uint32_t threshold);

    uint8_t* fastmem_base_ = nullptr;
    Host1xCallbacks callbacks_{};

    Host1xIovaTable iova_table_;
    Host1xFrameQueue frame_queue_;

    mutable pthread_mutex_t channels_mtx_{};
    std::unordered_map<uint32_t, std::shared_ptr<ChannelWorker>> channels_;
    uint32_t next_ch_id_ = 1u;

    mutable pthread_mutex_t syncpt_mtx_{};
    pthread_cond_t syncpt_cv_ = PTHREAD_COND_INITIALIZER;
    std::array<std::atomic<uint32_t>, kMaxSyncpoints> syncpt_vals_{};

    std::atomic<uint64_t> nvdec_frames_decoded_{0};
    std::atomic<uint64_t> vic_frames_written_{0};
};

} // namespace mariachii::video
