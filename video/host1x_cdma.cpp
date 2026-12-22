// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "video/host1x_cdma.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <bit>
#include <cstring>

#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_HOST_FFMPEG)
#define MARIACHII_HOST1X_HAS_FFMPEG 1
extern "C" {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#include <libavutil/frame.h>
#pragma GCC diagnostic pop
}
#else
#define MARIACHII_HOST1X_HAS_FFMPEG 0
#endif

namespace mariachii::video {

// ---------------------------------------------------------------------------
// Host1xIovaTable
// ---------------------------------------------------------------------------

Host1xIovaTable::Host1xIovaTable() {
    InitPrioInheritMutex(&mtx_);
    free_ranges_.push_back({kIovaBase, kIovaEnd - kIovaBase});
}

Host1xIovaTable::~Host1xIovaTable() {
    pthread_mutex_destroy(&mtx_);
}

void Host1xIovaTable::Reset() {
    pthread_mutex_lock(&mtx_);
    by_handle_.clear();
    iova_to_handle_.clear();
    deferred_unmap_queue_.clear();
    free_ranges_.clear();
    free_ranges_.push_back({kIovaBase, kIovaEnd - kIovaBase});
    pthread_mutex_unlock(&mtx_);
}

uint32_t Host1xIovaTable::AllocIovaLocked(uint32_t aligned_size) {
    if (aligned_size == 0u) aligned_size = kPageSize;
    for (;;) {
        for (size_t i = 0; i < free_ranges_.size(); ++i) {
            if (free_ranges_[i].size >= aligned_size) {
                const uint32_t addr = free_ranges_[i].base;
                if (free_ranges_[i].size == aligned_size) {
                    free_ranges_.erase(free_ranges_.begin() + static_cast<ptrdiff_t>(i));
                } else {
                    free_ranges_[i].base += aligned_size;
                    free_ranges_[i].size -= aligned_size;
                }
                return addr;
            }
        }
        // Out of free IOVA space: evict oldest deferred-unmap handle (pin_count == 0).
        if (deferred_unmap_queue_.empty()) {
            return 0u;
        }
        const uint32_t victim = deferred_unmap_queue_.front();
        EvictHandleLocked(victim);
    }
}

void Host1xIovaTable::FreeIovaLocked(uint32_t base, uint32_t aligned_size) {
    if (base < kIovaBase || aligned_size == 0u) return;
    auto it = std::lower_bound(
        free_ranges_.begin(), free_ranges_.end(), base,
        [](const FreeRange& r, uint32_t b) { return r.base < b; });
    it = free_ranges_.insert(it, FreeRange{base, aligned_size});

    // Coalesce with next range if contiguous.
    if (it + 1 != free_ranges_.end() && it->base + it->size == (it + 1)->base) {
        it->size += (it + 1)->size;
        free_ranges_.erase(it + 1);
    }
    // Coalesce with previous range if contiguous.
    if (it != free_ranges_.begin() && (it - 1)->base + (it - 1)->size == it->base) {
        (it - 1)->size += it->size;
        free_ranges_.erase(it);
    }
}

void Host1xIovaTable::EvictHandleLocked(uint32_t nvmap_handle) {
    auto it = by_handle_.find(nvmap_handle);
    if (it == by_handle_.end()) return;
    if (it->second.in_deferred_queue) {
        deferred_unmap_queue_.erase(it->second.deferred_it);
        it->second.in_deferred_queue = false;
    }
    iova_to_handle_.erase(it->second.iova);
    FreeIovaLocked(it->second.iova, it->second.size);
    by_handle_.erase(it);
}

uint32_t Host1xIovaTable::MapBuffer(uint32_t nvmap_handle, uint64_t cpu_va, uint64_t size) {
    const uint64_t raw_sz = (size == 0ull) ? static_cast<uint64_t>(kPageSize) : size;
    const uint64_t aligned_u64 = (raw_sz + static_cast<uint64_t>(kPageSize - 1u)) &
                                 ~static_cast<uint64_t>(kPageSize - 1u);
    if (aligned_u64 == 0ull || aligned_u64 > static_cast<uint64_t>(kIovaEnd - kIovaBase)) {
        return 0u;
    }
    const uint32_t aligned_size = static_cast<uint32_t>(aligned_u64);

    pthread_mutex_lock(&mtx_);
    auto it = by_handle_.find(nvmap_handle);
    if (it != by_handle_.end()) {
        Entry& ent = it->second;
        if (ent.in_deferred_queue) {
            deferred_unmap_queue_.erase(ent.deferred_it);
            ent.in_deferred_queue = false;
        }
        // If handle ID was recycled with a new backing buffer while unpinned, re-map cleanly.
        if (ent.pin_count <= 0 &&
            ((cpu_va != 0ull && ent.cpu_va != 0ull && ent.cpu_va != cpu_va) ||
             aligned_size > ent.size)) {
            EvictHandleLocked(nvmap_handle);
        } else {
            if (ent.cpu_va == 0ull && cpu_va != 0ull) {
                ent.cpu_va = cpu_va;
            }
            if (ent.pin_count < 0) ent.pin_count = 0;
            ++ent.pin_count;
            const uint32_t existing = ent.iova;
            pthread_mutex_unlock(&mtx_);
            return existing;
        }
    }

    const uint32_t iova = AllocIovaLocked(aligned_size);
    if (iova == 0u) {
        pthread_mutex_unlock(&mtx_);
        platform::Log("host1x: MapBuffer OOM for handle=%u size=0x%x", nvmap_handle, aligned_size);
        return 0u;
    }

    Entry ent{};
    ent.nvmap_handle = nvmap_handle;
    ent.iova = iova;
    ent.cpu_va = cpu_va;
    ent.size = aligned_size;
    ent.pin_count = 1;
    ent.in_deferred_queue = false;
    by_handle_.emplace(nvmap_handle, ent);
    iova_to_handle_.emplace(iova, nvmap_handle);
    pthread_mutex_unlock(&mtx_);
    return iova;
}

void Host1xIovaTable::UnmapBuffer(uint32_t nvmap_handle) {
    pthread_mutex_lock(&mtx_);
    auto it = by_handle_.find(nvmap_handle);
    if (it != by_handle_.end()) {
        Entry& ent = it->second;
        if (ent.pin_count > 0) {
            --ent.pin_count;
        }
        // Never erase IOVA on UnmapBuffer: queue for deferred eviction only if address space fills.
        if (ent.pin_count == 0 && !ent.in_deferred_queue) {
            deferred_unmap_queue_.push_back(nvmap_handle);
            ent.deferred_it = std::prev(deferred_unmap_queue_.end());
            ent.in_deferred_queue = true;
        }
    }
    pthread_mutex_unlock(&mtx_);
}

void Host1xIovaTable::FreeNvMapHandle(uint32_t nvmap_handle) {
    pthread_mutex_lock(&mtx_);
    EvictHandleLocked(nvmap_handle);
    pthread_mutex_unlock(&mtx_);
}

bool Host1xIovaTable::TranslateIova(uint32_t iova, uint64_t* out_cpu_va, uint64_t* out_avail) const {
    if (iova < kIovaBase) return false;
    pthread_mutex_lock(&mtx_);
    if (iova_to_handle_.empty()) {
        pthread_mutex_unlock(&mtx_);
        return false;
    }
    auto it = iova_to_handle_.upper_bound(iova);
    if (it == iova_to_handle_.begin()) {
        pthread_mutex_unlock(&mtx_);
        return false;
    }
    --it;
    auto hit = by_handle_.find(it->second);
    if (hit == by_handle_.end()) {
        pthread_mutex_unlock(&mtx_);
        return false;
    }
    const Entry& ent = hit->second;
    const uint64_t off = static_cast<uint64_t>(iova - ent.iova);
    if (off >= static_cast<uint64_t>(ent.size)) {
        pthread_mutex_unlock(&mtx_);
        return false;
    }
    if (out_cpu_va != nullptr) *out_cpu_va = ent.cpu_va + off;
    if (out_avail != nullptr) *out_avail = static_cast<uint64_t>(ent.size) - off;
    pthread_mutex_unlock(&mtx_);
    return true;
}

bool Host1xIovaTable::ReadGuest(const uint8_t* fastmem_base, uint64_t iova, void* dst,
                                size_t len) const {
    if (dst == nullptr) return false;
    if (len == 0u) return true;
    auto* out = static_cast<uint8_t*>(dst);
    if (fastmem_base == nullptr || iova > 0xFFFFFFFFull) {
        std::memset(out, 0, len);
        return false;
    }

    size_t done = 0;
    while (done < len) {
        const uint64_t cur_iova = iova + done;
        if (cur_iova > 0xFFFFFFFFull) break;
        uint64_t cpu_va = 0;
        uint64_t avail = 0;
        if (!TranslateIova(static_cast<uint32_t>(cur_iova), &cpu_va, &avail) || avail == 0ull) {
            break;
        }
        const size_t rem = len - done;
        const size_t chunk = (static_cast<uint64_t>(rem) < avail) ? rem : static_cast<size_t>(avail);
        std::memcpy(out + done, fastmem_base + cpu_va, chunk);
        done += chunk;
    }
    if (done < len) {
        std::memset(out + done, 0, len - done);
        return false;
    }
    return true;
}

bool Host1xIovaTable::WriteGuest(uint8_t* fastmem_base, uint64_t iova, const void* src, size_t len,
                                 Host1xCallbacks::GuestWriteFn on_guest_write, void* user) const {
    if (src == nullptr) return false;
    if (len == 0u) return true;
    if (fastmem_base == nullptr || iova > 0xFFFFFFFFull) return false;

    const auto* in = static_cast<const uint8_t*>(src);
    size_t done = 0;
    while (done < len) {
        const uint64_t cur_iova = iova + done;
        if (cur_iova > 0xFFFFFFFFull) break;
        uint64_t cpu_va = 0;
        uint64_t avail = 0;
        if (!TranslateIova(static_cast<uint32_t>(cur_iova), &cpu_va, &avail) || avail == 0ull) {
            break;
        }
        const size_t rem = len - done;
        const size_t chunk = (static_cast<uint64_t>(rem) < avail) ? rem : static_cast<size_t>(avail);
        std::memcpy(fastmem_base + cpu_va, in + done, chunk);
        if (on_guest_write != nullptr) {
            on_guest_write(cpu_va, chunk, user);
        }
        done += chunk;
    }
    return done == len;
}

size_t Host1xIovaTable::MappedCount() const {
    pthread_mutex_lock(&mtx_);
    const size_t n = by_handle_.size();
    pthread_mutex_unlock(&mtx_);
    return n;
}

size_t Host1xIovaTable::DeferredCount() const {
    pthread_mutex_lock(&mtx_);
    const size_t n = deferred_unmap_queue_.size();
    pthread_mutex_unlock(&mtx_);
    return n;
}

// ---------------------------------------------------------------------------
// Host1xFrame & Host1xFrameQueue
// ---------------------------------------------------------------------------

Host1xFrame::~Host1xFrame() {
#if MARIACHII_HOST1X_HAS_FFMPEG
    if (av_frame != nullptr) {
        AVFrame* f = static_cast<AVFrame*>(av_frame);
        av_frame_free(&f);
        av_frame = nullptr;
    }
#else
    av_frame = nullptr;
#endif
}

std::shared_ptr<Host1xFrame> Host1xFrame::CreateSoftwareYuv420p(uint32_t w, uint32_t h,
                                                                bool full_range, int colorspace) {
    auto f = std::make_shared<Host1xFrame>();
    f->width = w;
    f->height = h;
    f->format = Host1xFrameFormat::Yuv420p;
    f->colorspace = colorspace;
    f->full_range = full_range;
    const uint32_t cw = (w + 1u) / 2u;
    const uint32_t ch = (h + 1u) / 2u;
    f->owned_planes[0].assign(static_cast<size_t>(w) * h, 16u);
    f->owned_planes[1].assign(static_cast<size_t>(cw) * ch, 128u);
    f->owned_planes[2].assign(static_cast<size_t>(cw) * ch, 128u);
    f->plane[0] = f->owned_planes[0].data();
    f->plane[1] = f->owned_planes[1].data();
    f->plane[2] = f->owned_planes[2].data();
    f->stride[0] = static_cast<int>(w);
    f->stride[1] = static_cast<int>(cw);
    f->stride[2] = static_cast<int>(cw);
    return f;
}

std::shared_ptr<Host1xFrame> Host1xFrame::CreateSoftwareNv12(uint32_t w, uint32_t h,
                                                             bool full_range, int colorspace) {
    auto f = std::make_shared<Host1xFrame>();
    f->width = w;
    f->height = h;
    f->format = Host1xFrameFormat::Nv12;
    f->colorspace = colorspace;
    f->full_range = full_range;
    const uint32_t cw_bytes = ((w + 1u) / 2u) * 2u;
    const uint32_t ch = (h + 1u) / 2u;
    f->owned_planes[0].assign(static_cast<size_t>(w) * h, 16u);
    f->owned_planes[1].assign(static_cast<size_t>(cw_bytes) * ch, 128u);
    f->plane[0] = f->owned_planes[0].data();
    f->plane[1] = f->owned_planes[1].data();
    f->plane[2] = nullptr;
    f->stride[0] = static_cast<int>(w);
    f->stride[1] = static_cast<int>(cw_bytes);
    f->stride[2] = 0;
    return f;
}

Host1xFrameQueue::Host1xFrameQueue() {
    InitPrioInheritMutex(&mtx_);
}

Host1xFrameQueue::~Host1xFrameQueue() {
    Clear();
    pthread_mutex_destroy(&mtx_);
}

void Host1xFrameQueue::Open(uint32_t ch_id) {
    pthread_mutex_lock(&mtx_);
    devices_[ch_id] = FrameDevice{};
    pthread_mutex_unlock(&mtx_);
}

void Host1xFrameQueue::Close(uint32_t ch_id) {
    pthread_mutex_lock(&mtx_);
    devices_.erase(ch_id);
    pthread_mutex_unlock(&mtx_);
}

bool Host1xFrameQueue::IsOpen(uint32_t ch_id) const {
    pthread_mutex_lock(&mtx_);
    const bool open = (devices_.find(ch_id) != devices_.end());
    pthread_mutex_unlock(&mtx_);
    return open;
}

uint32_t Host1xFrameQueue::VicFindNvdecChannelFromOffset(uint64_t search_offset) const {
    pthread_mutex_lock(&mtx_);
    for (const auto& [ch_id, dev] : devices_) {
        for (const auto& [offset, frame] : dev.presentation_order) {
            if (offset == search_offset) {
                pthread_mutex_unlock(&mtx_);
                return ch_id;
            }
        }
        if (dev.decode_order.find(search_offset) != dev.decode_order.end()) {
            pthread_mutex_unlock(&mtx_);
            return ch_id;
        }
    }
    // Fallback: if there is exactly one active NVDEC device with queued frames (e.g., B-frame
    // presentation reordering where initial offset differs), bind to that active channel.
    uint32_t fallback_id = 0u;
    size_t active_nonempty = 0u;
    for (const auto& [ch_id, dev] : devices_) {
        if (!dev.presentation_order.empty() || !dev.decode_order.empty()) {
            fallback_id = ch_id;
            ++active_nonempty;
        }
    }
    pthread_mutex_unlock(&mtx_);
    return (active_nonempty == 1u) ? fallback_id : 0u;
}

void Host1xFrameQueue::PushPresentOrder(uint32_t ch_id, uint64_t offset,
                                        std::shared_ptr<Host1xFrame> frame) {
    if (!frame) return;
    pthread_mutex_lock(&mtx_);
    auto it = devices_.find(ch_id);
    if (it != devices_.end()) {
        if (it->second.presentation_order.size() >= kMaxPresentQueue) {
            it->second.presentation_order.pop_front();
        }
        it->second.presentation_order.emplace_back(offset, std::move(frame));
    }
    pthread_mutex_unlock(&mtx_);
}

void Host1xFrameQueue::PushDecodeOrder(uint32_t ch_id, uint64_t offset,
                                       std::shared_ptr<Host1xFrame> frame) {
    if (!frame) return;
    pthread_mutex_lock(&mtx_);
    auto it = devices_.find(ch_id);
    if (it != devices_.end()) {
        it->second.decode_order[offset] = std::move(frame);
        while (it->second.decode_order.size() > kMaxDecodeMap) {
            it->second.decode_order.erase(it->second.decode_order.begin());
        }
    }
    pthread_mutex_unlock(&mtx_);
}

std::shared_ptr<Host1xFrame> Host1xFrameQueue::GetFrame(uint32_t ch_id, uint64_t offset) {
    if (ch_id == 0u) return {};
    pthread_mutex_lock(&mtx_);
    auto it = devices_.find(ch_id);
    if (it == devices_.end()) {
        pthread_mutex_unlock(&mtx_);
        return {};
    }
    std::shared_ptr<Host1xFrame> out;
    if (!it->second.presentation_order.empty()) {
        out = std::move(it->second.presentation_order.front().second);
        it->second.presentation_order.pop_front();
    } else if (!it->second.decode_order.empty()) {
        auto dit = it->second.decode_order.find(offset);
        if (dit != it->second.decode_order.end()) {
            out = std::move(dit->second);
            it->second.decode_order.erase(dit);
        }
    }
    pthread_mutex_unlock(&mtx_);
    return out;
}

void Host1xFrameQueue::Clear() {
    pthread_mutex_lock(&mtx_);
    devices_.clear();
    pthread_mutex_unlock(&mtx_);
}

// ---------------------------------------------------------------------------
// Host1xCdmaParser
// ---------------------------------------------------------------------------

void Host1xCdmaParser::Reset(Host1xClassId initial_class) noexcept {
    thi_regs_.fill(0u);
    current_class_ = initial_class;
    count_ = 0u;
    method_offset_ = 0u;
    mask_ = 0u;
    incrementing_ = false;
    ctrl_syncpt_value_ = 0u;
}

void Host1xCdmaParser::ProcessWords(const uint32_t* words, size_t word_count, const Sink& sink) {
    if (words == nullptr || word_count == 0u) return;
    for (size_t i = 0; i < word_count; ++i) {
        const uint32_t raw = words[i];
        if (mask_ != 0u) {
            const uint32_t lsb = static_cast<uint32_t>(std::countr_zero(mask_));
            mask_ &= ~(1u << lsb);
            ExecuteCommand(method_offset_ + lsb, raw, sink);
            continue;
        }
        if (count_ != 0u) {
            --count_;
            ExecuteCommand(method_offset_, raw, sink);
            if (incrementing_) {
                ++method_offset_;
            }
            continue;
        }

        const auto mode = static_cast<Host1xSubmissionMode>((raw >> 28) & 0xFu);
        const uint32_t offset = (raw >> 16) & 0xFFFu;
        const uint32_t value = raw & 0xFFFFu;

        switch (mode) {
        case Host1xSubmissionMode::SetClass:
            mask_ = value & 0x3Fu;
            method_offset_ = offset;
            current_class_ = static_cast<Host1xClassId>((value >> 6) & 0x3FFu);
            break;
        case Host1xSubmissionMode::Incrementing:
            count_ = value;
            method_offset_ = offset;
            incrementing_ = true;
            break;
        case Host1xSubmissionMode::NonIncrementing:
            count_ = value;
            method_offset_ = offset;
            incrementing_ = false;
            break;
        case Host1xSubmissionMode::Mask:
            mask_ = value;
            method_offset_ = offset;
            break;
        case Host1xSubmissionMode::Immediate: {
            const uint32_t data = value & 0xFFFu;
            method_offset_ = offset;
            ExecuteCommand(method_offset_, data, sink);
            break;
        }
        default:
            platform::Log("host1x: unimplemented CDMA submission mode=%u at word %zu (raw=0x%08x)",
                          static_cast<unsigned>(mode), i, raw);
            break;
        }
    }
}

void Host1xCdmaParser::ExecuteCommand(uint32_t method, uint32_t arg, const Sink& sink) {
    if (current_class_ == Host1xClassId::Control) {
        switch (static_cast<Host1xControlMethod>(method)) {
        case Host1xControlMethod::LoadSyncptPayload32:
            ctrl_syncpt_value_ = arg;
            break;
        case Host1xControlMethod::WaitSyncpt32:
            if (sink.on_wait_syncpt != nullptr) {
                sink.on_wait_syncpt(arg & 0xFFu, ctrl_syncpt_value_, sink.ctx);
            }
            break;
        case Host1xControlMethod::WaitSyncpt: {
            uint32_t sp_id = arg & 0xFFu;
            uint32_t thresh = ctrl_syncpt_value_;
            if ((arg >> 24) != 0u) {
                sp_id = (arg >> 24) & 0xFFu;
                thresh = arg & 0xFFFFFFu;
            }
            if (sink.on_wait_syncpt != nullptr) {
                sink.on_wait_syncpt(sp_id, thresh, sink.ctx);
            }
            break;
        }
        default:
            break;
        }
        return;
    }

    if (method < kNumThiRegs) {
        thi_regs_[method] = arg;
    }

    switch (static_cast<Host1xThiMethod>(method)) {
    case Host1xThiMethod::IncSyncpt: {
        const uint32_t syncpt_id = arg & 0xFFu;
        const uint32_t cond = (arg >> 8) & 0xFFu;
        if (sink.on_inc_syncpt != nullptr) {
            sink.on_inc_syncpt(syncpt_id, cond, sink.ctx);
        }
        break;
    }
    case Host1xThiMethod::SetMethod1: {
        const uint32_t dev_method = thi_regs_[static_cast<size_t>(Host1xThiMethod::SetMethod0)];
        if (sink.on_device_method != nullptr) {
            sink.on_device_method(dev_method, arg, sink.ctx);
        }
        break;
    }
    default:
        break;
    }
}

} // namespace mariachii::video
