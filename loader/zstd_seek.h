// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <pthread.h>
#include <string>
#include <unordered_map>
#include <vector>

namespace mariachii::loader {

// Seekable checkpoint index (.zidx) for large non-seekable codec=1 zstd members.
//
// Instead of writing 5-20+ GiB of fully uncompressed shards to SSD (which triggers
// PS5 OrbisOS's per-app ~1-2 GiB burst / ~2 MB/s write throttle and bloats storage),
// ZstdSeekIndex scans the zstd stream once in RAM at full Zen 2 decode speed and
// persists compact block-boundary checkpoints (26 KiB entropy tables + windowSize
// history) every ~4-64 MiB. That reduces SSD writes by 4x-25x (capped at <= 256 MiB
// per archive to stay inside PS5's fast write burst) while supporting bit-exact
// concurrent random-access ReadRange() with LRU stream cursors and an in-RAM
// bounded checkpoint LRU cache.
class ZstdSeekIndex {
public:
    static constexpr uint64_t kMaxIndexableWindow = 16ull * 1024ull * 1024ull;
    static constexpr uint64_t kMinIndexableSize = 24ull * 1024ull * 1024ull;

    struct DirEntry {
        uint64_t decomp_off = 0;
        uint64_t comp_off = 0;
        uint64_t payload_off = 0;
        uint32_t window_len = 0;
        uint32_t is_frame_start = 0;
        uint32_t comp_window_len = 0; // 0 => raw uncompressed window; >0 => zstd-compressed window bytes
        uint32_t reserved = 0;
    };

    ZstdSeekIndex();
    ~ZstdSeekIndex();

    ZstdSeekIndex(const ZstdSeekIndex&) = delete;
    ZstdSeekIndex& operator=(const ZstdSeekIndex&) = delete;

    // Probes the first zstd frame header of an extent to check whether it is eligible
    // for compact checkpoint indexing (single- or multi-frame zstd with windowSize <= 16 MiB).
    static bool ProbeIndexable(int nup_fd, uint64_t extent_offset, uint64_t extent_size,
                               uint64_t raw_size, uint64_t* out_window_size = nullptr);

    // Opens an existing valid .zidx file from disk in O(1) (<1 ms).
    bool OpenExisting(const char* zidx_path, int nup_fd, uint64_t extent_offset,
                      uint64_t extent_size, uint64_t raw_size);

    // Builds a new .zidx checkpoint file in a single streaming pass over the compressed
    // extent, atomically renames it into place, and opens it for serving reads.
    // `stride_override` == 0 selects an adaptive stride targeting <= 256 MiB index size.
    bool BuildAndOpen(const char* zidx_path, const char* member_name,
                      int nup_fd, uint64_t extent_offset, uint64_t extent_size,
                      uint64_t raw_size, std::atomic<uint64_t>* shared_done_bytes = nullptr,
                      uint64_t stride_override = 0);

    void Close();

    bool IsOpen() const { return zidx_fd_ >= 0 && !entries_.empty(); }
    uint64_t RawSize() const { return raw_size_; }
    uint64_t WindowSize() const { return window_size_; }
    size_t CheckpointCount() const { return entries_.size(); }
    uint64_t CheckpointCacheHits() const { return cp_cache_hits_.load(std::memory_order_relaxed); }
    uint64_t CheckpointCacheMisses() const { return cp_cache_misses_.load(std::memory_order_relaxed); }
    static size_t SharedCacheBytes();
    static constexpr size_t SharedCacheCapBytes() { return kSharedCheckpointCacheBytes; }

    // Thread-safe random-access range read with an 8-cursor LRU stream pool.
    size_t ReadRange(uint64_t offset, uint8_t* dst, size_t size) const;

private:
    struct Cursor;
    static constexpr size_t kNumCursors = 8u;
    static constexpr size_t kSharedCheckpointCacheBytes = 64ull * 1024ull * 1024ull;

    size_t ReadWithCursor(Cursor& c, uint64_t offset, uint8_t* dst, size_t take) const;
    bool SeekCursorToCheckpoint(Cursor& c, size_t cp_idx) const;
    bool AdvanceCursorTo(Cursor& c, uint64_t target_end, uint64_t copy_start,
                         uint8_t* dst, size_t copy_len, size_t& copied_out) const;

    uint64_t instance_id_ = 0;
    int nup_fd_ = -1;
    int zidx_fd_ = -1;
    uint64_t extent_offset_ = 0;
    uint64_t extent_size_ = 0;
    uint64_t raw_size_ = 0;
    uint64_t window_size_ = 0;
    uint64_t stride_est_ = 0;
    std::vector<DirEntry> entries_;

    mutable pthread_mutex_t pool_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    mutable pthread_cond_t pool_cv_ = PTHREAD_COND_INITIALIZER;
    mutable uint64_t lru_clock_ = 0;
    mutable std::unique_ptr<Cursor> cursors_[kNumCursors];

    mutable std::atomic<uint64_t> cp_cache_hits_{0};
    mutable std::atomic<uint64_t> cp_cache_misses_{0};
};

} // namespace mariachii::loader
