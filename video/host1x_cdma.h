// CDMA definitions adapted for Mariachii on 2026-12-22 from PS5_Lichii e1965a8.
// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// Earlier yuzu contributions are GPL-2.0-or-later. See NOTICE.md.

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <list>
#include <map>
#include <memory>
#include <pthread.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mariachii::video {

// Portable, UB-free bitfield extraction helpers (zero external dependencies).
inline constexpr uint64_t ExtractBits(uint64_t raw, unsigned pos, unsigned bits) noexcept {
    if (bits == 0u || pos >= 64u) return 0ull;
    if (bits >= 64u) return raw >> pos;
    return (raw >> pos) & ((uint64_t{1} << bits) - 1ull);
}

inline constexpr int64_t ExtractSBits(uint64_t raw, unsigned pos, unsigned bits) noexcept {
    if (bits == 0u || pos >= 64u) return 0ll;
    const uint64_t mask = (bits >= 64u) ? ~uint64_t{0} : ((uint64_t{1} << bits) - 1ull);
    uint64_t v = (raw >> pos) & mask;
    const uint64_t sign_bit = uint64_t{1} << (bits - 1u);
    if ((v & sign_bit) != 0ull) {
        v |= ~mask;
    }
    return static_cast<int64_t>(v);
}

inline constexpr uint32_t AlignUpU32(uint32_t v, uint32_t align) noexcept {
    return (align > 1u) ? ((v + align - 1u) & ~(align - 1u)) : v;
}

inline void InitPrioInheritMutex(pthread_mutex_t* mtx) noexcept {
    pthread_mutexattr_t attr{};
    pthread_mutexattr_init(&attr);
    pthread_mutexattr_setprotocol(&attr, PTHREAD_PRIO_INHERIT);
    if (pthread_mutex_init(mtx, &attr) != 0) {
        pthread_mutex_init(mtx, nullptr);
    }
    pthread_mutexattr_destroy(&attr);
}

enum class Host1xChannelKind : uint32_t {
    NvDec = 0,
    Vic = 1,
};

enum class Host1xSubmissionMode : uint32_t {
    SetClass = 0,
    Incrementing = 1,
    NonIncrementing = 2,
    Mask = 3,
    Immediate = 4,
    Restart = 5,
    Gather = 6,
};

enum class Host1xClassId : uint32_t {
    NoClass = 0x00,
    Control = 0x01,
    VideoEncodeMpeg = 0x20,
    VideoEncodeNvEnc = 0x21,
    VideoStreamingVi = 0x30,
    VideoStreamingIsp = 0x32,
    VideoStreamingIspB = 0x34,
    VideoStreamingViI2c = 0x36,
    GraphicsVic = 0x5D,
    Graphics3D = 0x60,
    GraphicsGpu = 0x61,
    NvJpg = 0xC0,
    Tsec = 0xE0,
    TsecB = 0xE1,
    NvDec = 0xF0,
};

// Host1x THI (Tegra Host Interface) register word indices (byte_offset / 4).
enum class Host1xThiMethod : uint32_t {
    IncSyncpt = 0x00,
    SetMethod0 = 0x10,
    SetMethod1 = 0x11,
};

// Host1x Control class (0x01) method indices.
enum class Host1xControlMethod : uint32_t {
    WaitSyncpt = 0x08,
    LoadSyncptPayload32 = 0x4E,
    WaitSyncpt32 = 0x50,
};

// Helper to pack a 32-bit Host1x CDMA command header word.
inline constexpr uint32_t MakeHost1xHeader(Host1xSubmissionMode mode, uint32_t method_offset,
                                           uint32_t value) noexcept {
    return ((static_cast<uint32_t>(mode) & 0xFu) << 28) |
           ((method_offset & 0xFFFu) << 16) |
           (value & 0xFFFFu);
}

struct Host1xCallbacks {
    using IncSyncptFn = void (*)(uint32_t syncpt_id, uint32_t delta, void* user);
    using GuestWriteFn = void (*)(uint64_t dst_cpu_va, size_t bytes_written, void* user);
    using WaitSyncptFn = void (*)(uint32_t syncpt_id, uint32_t threshold, void* user);

    IncSyncptFn on_inc_syncpt = nullptr;
    GuestWriteFn on_guest_write = nullptr;
    WaitSyncptFn on_wait_syncpt = nullptr; // Optional; Host1xEngine falls back to internal syncpt wait if null
    void* user = nullptr;
};

// Thread-safe 32-bit Host1x IOVA mapper with deferred unmap retention.
// Allocates 4 KiB-aligned IOVAs in [0x10000000, 0xF0000000).
// UnmapBuffer ONLY decrements pin_count and queues for deferred eviction (never erases immediately,
// because guest movie players reuse cached 32-bit pin addresses across hundreds of submits after
// UnmapBuffer). FreeNvMapHandle actually reclaims the IOVA range and coalesces free intervals.
class Host1xIovaTable {
public:
    static constexpr uint32_t kIovaBase = 0x10000000u;
    static constexpr uint32_t kIovaEnd = 0xF0000000u;
    static constexpr uint32_t kPageSize = 0x1000u;

    Host1xIovaTable();
    ~Host1xIovaTable();

    Host1xIovaTable(const Host1xIovaTable&) = delete;
    Host1xIovaTable& operator=(const Host1xIovaTable&) = delete;

    uint32_t MapBuffer(uint32_t nvmap_handle, uint64_t cpu_va, uint64_t size);
    void UnmapBuffer(uint32_t nvmap_handle);
    void FreeNvMapHandle(uint32_t nvmap_handle);

    bool TranslateIova(uint32_t iova, uint64_t* out_cpu_va, uint64_t* out_avail) const;

    bool ReadGuest(const uint8_t* fastmem_base, uint64_t iova, void* dst, size_t len) const;
    bool WriteGuest(uint8_t* fastmem_base, uint64_t iova, const void* src, size_t len,
                    Host1xCallbacks::GuestWriteFn on_guest_write = nullptr,
                    void* user = nullptr) const;

    void Reset();

    size_t MappedCount() const;
    size_t DeferredCount() const;

private:
    struct Entry {
        uint32_t nvmap_handle = 0;
        uint32_t iova = 0;
        uint64_t cpu_va = 0;
        uint32_t size = 0;
        int32_t pin_count = 0;
        bool in_deferred_queue = false;
        std::list<uint32_t>::iterator deferred_it{};
    };

    struct FreeRange {
        uint32_t base = 0;
        uint32_t size = 0;
    };

    uint32_t AllocIovaLocked(uint32_t aligned_size);
    void FreeIovaLocked(uint32_t base, uint32_t aligned_size);
    void EvictHandleLocked(uint32_t nvmap_handle);

    mutable pthread_mutex_t mtx_{};
    std::unordered_map<uint32_t, Entry> by_handle_;
    std::map<uint32_t, uint32_t> iova_to_handle_;
    std::list<uint32_t> deferred_unmap_queue_;
    std::vector<FreeRange> free_ranges_;
};

enum class Host1xFrameFormat : uint8_t {
    Yuv420p = 0,
    Nv12 = 1,
    OtherAvFrame = 2,
};

// Decoded video frame passed from NVDEC to VIC via Host1xFrameQueue.
// Wraps an owned AVFrame* on FFmpeg builds or software plane buffers for host tests.
struct Host1xFrame {
    uint32_t width = 0;
    uint32_t height = 0;
    Host1xFrameFormat format = Host1xFrameFormat::Yuv420p;
    int av_pix_fmt = -1; // AVPixelFormat when av_frame != nullptr
    int colorspace = 0;  // 0=unspecified, 1=BT709, 5/6=BT601, 9/10=BT2020
    bool full_range = false;
    bool interlaced = false;

    const uint8_t* plane[3]{};
    int stride[3]{};

    void* av_frame = nullptr;
    std::vector<uint8_t> owned_planes[3];

    Host1xFrame() = default;
    ~Host1xFrame();

    Host1xFrame(const Host1xFrame&) = delete;
    Host1xFrame& operator=(const Host1xFrame&) = delete;

    // Convenience helper to allocate a software YUV420P or NV12 frame (host tests / synthetic frames).
    static std::shared_ptr<Host1xFrame> CreateSoftwareYuv420p(uint32_t w, uint32_t h,
                                                              bool full_range = false,
                                                              int colorspace = 1);
    static std::shared_ptr<Host1xFrame> CreateSoftwareNv12(uint32_t w, uint32_t h,
                                                           bool full_range = false,
                                                           int colorspace = 1);
};

// Thread-safe presentation/decode-order frame queue shared between NVDEC and VIC channels.
class Host1xFrameQueue {
public:
    static constexpr size_t kMaxPresentQueue = 100u;
    static constexpr size_t kMaxDecodeMap = 200u;

    Host1xFrameQueue();
    ~Host1xFrameQueue();

    Host1xFrameQueue(const Host1xFrameQueue&) = delete;
    Host1xFrameQueue& operator=(const Host1xFrameQueue&) = delete;

    void Open(uint32_t ch_id);
    void Close(uint32_t ch_id);
    bool IsOpen(uint32_t ch_id) const;

    // Searches all open NVDEC devices for a frame tagged with `search_offset`; returns 0 if not found.
    uint32_t VicFindNvdecChannelFromOffset(uint64_t search_offset) const;

    void PushPresentOrder(uint32_t ch_id, uint64_t offset, std::shared_ptr<Host1xFrame> frame);
    void PushDecodeOrder(uint32_t ch_id, uint64_t offset, std::shared_ptr<Host1xFrame> frame);

    std::shared_ptr<Host1xFrame> GetFrame(uint32_t ch_id, uint64_t offset);
    void Clear();

private:
    struct FrameDevice {
        std::deque<std::pair<uint64_t, std::shared_ptr<Host1xFrame>>> presentation_order;
        std::unordered_map<uint64_t, std::shared_ptr<Host1xFrame>> decode_order;
    };

    mutable pthread_mutex_t mtx_{};
    std::unordered_map<uint32_t, FrameDevice> devices_;
};

// Stateful Host1x CDMA command stream parser.
// Parses SetClass, Incrementing, NonIncrementing, Mask, and Immediate opcodes, routing
// Control syncpt waits, THI IncSyncpt, and THI SetMethod0/SetMethod1 to callbacks.
class Host1xCdmaParser {
public:
    struct Sink {
        void (*on_device_method)(uint32_t method, uint32_t arg, void* ctx) = nullptr;
        void (*on_inc_syncpt)(uint32_t syncpt_id, uint32_t cond, void* ctx) = nullptr;
        void (*on_wait_syncpt)(uint32_t syncpt_id, uint32_t threshold, void* ctx) = nullptr;
        void* ctx = nullptr;
    };

    explicit Host1xCdmaParser(Host1xClassId initial_class = Host1xClassId::NoClass) noexcept
        : current_class_(initial_class) {}

    void Reset(Host1xClassId initial_class = Host1xClassId::NoClass) noexcept;
    void ProcessWords(const uint32_t* words, size_t word_count, const Sink& sink);

    Host1xClassId CurrentClass() const noexcept { return current_class_; }

private:
    void ExecuteCommand(uint32_t method, uint32_t arg, const Sink& sink);

    static constexpr size_t kNumThiRegs = 0x20u;
    std::array<uint32_t, kNumThiRegs> thi_regs_{};
    Host1xClassId current_class_ = Host1xClassId::NoClass;
    uint32_t count_ = 0;
    uint32_t method_offset_ = 0;
    uint32_t mask_ = 0;
    bool incrementing_ = false;
    uint32_t ctrl_syncpt_value_ = 0;
};

} // namespace mariachii::video
