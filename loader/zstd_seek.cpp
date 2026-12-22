// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "loader/zstd_seek.h"

#include "platform/ps5/clock.h"
#include "platform/ps5/log.h"

#ifndef ZSTD_STATIC_LINKING_ONLY
#define ZSTD_STATIC_LINKING_ONLY
#endif
#include "zstd.h"
#include "zstd_decompress_internal.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <list>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace mariachii::loader {

namespace {

static_assert(ZSTD_VERSION_NUMBER == 10508,
              "loader/zstd_seek.cpp must compile against pinned zstd 1.5.8 headers");

constexpr uint8_t kZidxMagic[8] = {'Z', 'I', 'D', 'X', 2u, 0u, 0u, 0u};
constexpr size_t kZstdBlockMax = 128u * 1024u;
constexpr size_t kCursorInBufSize = 512u * 1024u;
constexpr size_t kSharedCpCacheBytes = 64ull * 1024ull * 1024ull;

inline size_t ComputeRingCap(size_t ring_win) {
    if (ring_win >= 2u * 1024u * 1024u) {
        return ring_win + 2u * kZstdBlockMax;
    }
    return ring_win + std::max<size_t>(ring_win, 2u * 1024u * 1024u) + kZstdBlockMax;
}

std::atomic<uint64_t> g_next_zidx_instance_id{1ull};

struct CpCacheKey {
    uint64_t owner_id = 0;
    size_t cp_idx = 0;
    bool operator==(const CpCacheKey& o) const {
        return owner_id == o.owner_id && cp_idx == o.cp_idx;
    }
};

struct CpCacheKeyHash {
    size_t operator()(const CpCacheKey& k) const noexcept {
        uint64_t h = k.owner_id * 0x9E3779B97F4A7C15ull;
        h ^= static_cast<uint64_t>(k.cp_idx) + 0x517CC1B727220A95ull + (h << 6) + (h >> 2);
        return static_cast<size_t>(h);
    }
};

void InitPiMutex(pthread_mutex_t* mtx);

struct SharedCpCache {
    struct Entry {
        CpCacheKey key{};
        std::shared_ptr<const std::vector<uint8_t>> data;
    };

    pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
    std::list<Entry> lru;
    std::unordered_map<CpCacheKey, std::list<Entry>::iterator, CpCacheKeyHash> map;
    size_t bytes = 0;

    SharedCpCache() { InitPiMutex(&mtx); }
    ~SharedCpCache() { pthread_mutex_destroy(&mtx); }

    std::shared_ptr<const std::vector<uint8_t>> Lookup(uint64_t owner_id, size_t cp_idx) {
        pthread_mutex_lock(&mtx);
        auto it = map.find({owner_id, cp_idx});
        std::shared_ptr<const std::vector<uint8_t>> out;
        if (it != map.end()) {
            lru.splice(lru.begin(), lru, it->second);
            out = it->second->data;
        }
        pthread_mutex_unlock(&mtx);
        return out;
    }

    std::shared_ptr<const std::vector<uint8_t>> Insert(
        uint64_t owner_id, size_t cp_idx, const std::shared_ptr<const std::vector<uint8_t>>& loaded) {
        const size_t sz = loaded->size();
        std::shared_ptr<const std::vector<uint8_t>> out = loaded;
        pthread_mutex_lock(&mtx);
        const CpCacheKey key{owner_id, cp_idx};
        auto it = map.find(key);
        if (it != map.end()) {
            lru.splice(lru.begin(), lru, it->second);
            out = it->second->data;
        } else {
            while (bytes + sz > kSharedCpCacheBytes && !lru.empty()) {
                bytes -= lru.back().data->size();
                map.erase(lru.back().key);
                lru.pop_back();
            }
            lru.push_front({key, loaded});
            map[key] = lru.begin();
            bytes += sz;
        }
        pthread_mutex_unlock(&mtx);
        return out;
    }

    void PurgeOwner(uint64_t owner_id) {
        if (owner_id == 0ull) return;
        pthread_mutex_lock(&mtx);
        for (auto it = lru.begin(); it != lru.end();) {
            if (it->key.owner_id == owner_id) {
                bytes -= it->data->size();
                map.erase(it->key);
                it = lru.erase(it);
            } else {
                ++it;
            }
        }
        pthread_mutex_unlock(&mtx);
    }

    size_t Bytes() {
        pthread_mutex_lock(&mtx);
        const size_t b = bytes;
        pthread_mutex_unlock(&mtx);
        return b;
    }
};

SharedCpCache& GetSharedCpCache() {
    static SharedCpCache s_cache;
    return s_cache;
}

struct ZidxFileHeader {
    uint8_t magic[8];
    uint64_t raw_size;
    uint64_t extent_size;
    uint64_t window_size;
    uint64_t dir_offset;
    uint32_t checkpoint_count;
    uint32_t zstd_ver;
    uint32_t entropy_bytes;
    uint32_t flags;
    uint64_t reserved;
};
static_assert(sizeof(ZidxFileHeader) == 64u);

struct ZidxEntropyState {
    ZSTD_FrameHeader fParams;
    uint64_t frame_decoded_size;
    uint64_t frame_processed_csize;
    uint32_t litEntropy;
    uint32_t fseEntropy;
    ZSTD_seqSymbol LLTable[SEQSYMBOL_TABLE_SIZE(LLFSELog)];
    ZSTD_seqSymbol OFTable[SEQSYMBOL_TABLE_SIZE(OffFSELog)];
    ZSTD_seqSymbol MLTable[SEQSYMBOL_TABLE_SIZE(MLFSELog)];
    HUF_DTable hufTable[HUF_DTABLE_SIZE(ZSTD_HUFFDTABLE_CAPACITY_LOG)];
    uint32_t rep[ZSTD_REP_NUM];
};

void InitPiMutex(pthread_mutex_t* mtx) {
    pthread_mutexattr_t attr{};
    pthread_mutexattr_init(&attr);
#ifdef PTHREAD_PRIO_INHERIT
    pthread_mutexattr_setprotocol(&attr, PTHREAD_PRIO_INHERIT);
#endif
    pthread_mutex_init(mtx, &attr);
    pthread_mutexattr_destroy(&attr);
}

size_t PreadExact(int fd, uint64_t offset, uint8_t* dst, size_t size) {
    size_t got = 0;
    while (got < size) {
        const ssize_t r = ::pread(fd, dst + got, size - got, static_cast<off_t>(offset + got));
        if (r > 0) got += static_cast<size_t>(r);
        else if (r < 0 && errno == EINTR) continue;
        else break;
    }
    return got;
}

bool WriteExact(int fd, const void* src, size_t size, int* out_errno = nullptr) {
    const auto* p = static_cast<const uint8_t*>(src);
    size_t wr = 0;
    while (wr < size) {
        const ssize_t w = ::write(fd, p + wr, size - wr);
        if (w > 0) wr += static_cast<size_t>(w);
        else if (w < 0 && errno == EINTR) continue;
        else {
            if (out_errno) *out_errno = errno;
            return false;
        }
    }
    return true;
}

bool PwriteExact(int fd, uint64_t offset, const void* src, size_t size, int* out_errno = nullptr) {
    const auto* p = static_cast<const uint8_t*>(src);
    size_t wr = 0;
    while (wr < size) {
        const ssize_t w = ::pwrite(fd, p + wr, size - wr, static_cast<off_t>(offset + wr));
        if (w > 0) wr += static_cast<size_t>(w);
        else if (w < 0 && errno == EINTR) continue;
        else {
            if (out_errno) *out_errno = errno;
            return false;
        }
    }
    return true;
}

void CaptureEntropy(const ZSTD_DCtx* dctx, ZidxEntropyState& out) {
    out.fParams = dctx->fParams;
    out.frame_decoded_size = dctx->decodedSize;
    out.frame_processed_csize = dctx->processedCSize;
    out.litEntropy = dctx->litEntropy;
    out.fseEntropy = dctx->fseEntropy;
    std::memcpy(out.LLTable, dctx->entropy.LLTable, sizeof(out.LLTable));
    std::memcpy(out.OFTable, dctx->entropy.OFTable, sizeof(out.OFTable));
    std::memcpy(out.MLTable, dctx->entropy.MLTable, sizeof(out.MLTable));
    std::memcpy(out.hufTable, dctx->entropy.hufTable, sizeof(out.hufTable));
    std::memcpy(out.rep, dctx->entropy.rep, sizeof(out.rep));
}

void RestoreEntropy(ZSTD_DCtx* dctx, const ZidxEntropyState& st) {
    dctx->format = ZSTD_f_zstd1;
    dctx->fParams = st.fParams;
    dctx->decodedSize = st.frame_decoded_size;
    dctx->processedCSize = st.frame_processed_csize;
    dctx->litEntropy = st.litEntropy;
    dctx->fseEntropy = st.fseEntropy;
    dctx->validateChecksum = 0u;
    dctx->forceIgnoreChecksum = ZSTD_d_ignoreChecksum;
    dctx->isFrameDecompression = 1;
    std::memcpy(dctx->entropy.LLTable, st.LLTable, sizeof(st.LLTable));
    std::memcpy(dctx->entropy.OFTable, st.OFTable, sizeof(st.OFTable));
    std::memcpy(dctx->entropy.MLTable, st.MLTable, sizeof(st.MLTable));
    std::memcpy(dctx->entropy.hufTable, st.hufTable, sizeof(st.hufTable));
    std::memcpy(dctx->entropy.rep, st.rep, sizeof(st.rep));
    dctx->LLTptr = dctx->entropy.LLTable;
    dctx->MLTptr = dctx->entropy.MLTable;
    dctx->OFTptr = dctx->entropy.OFTable;
    dctx->HUFptr = dctx->entropy.hufTable;
    dctx->stage = ZSTDds_decodeBlockHeader;
    dctx->expected = ZSTD_blockHeaderSize;
}

void ResetWindowContiguous(ZSTD_DCtx* dctx, uint8_t* ring, size_t valid_len) {
    if (valid_len > 0u) {
        dctx->prefixStart = ring;
        dctx->virtualStart = ring;
        dctx->dictEnd = ring;
        dctx->previousDstEnd = ring + valid_len;
    } else {
        dctx->prefixStart = nullptr;
        dctx->virtualStart = nullptr;
        dctx->dictEnd = nullptr;
        dctx->previousDstEnd = nullptr;
    }
}

// Pipelined 4 x 4 MiB reader ring for BuildAndOpen so pread overlaps 100% with zstd decode.
struct BuildInRing {
    static constexpr size_t kSlots = 4u;
    static constexpr size_t kChunk = 4u * 1024u * 1024u;

    std::vector<uint8_t> slab;
    size_t lens[kSlots]{};
    pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t not_empty = PTHREAD_COND_INITIALIZER;
    pthread_cond_t not_full = PTHREAD_COND_INITIALIZER;
    size_t head = 0, tail = 0, count = 0;
    bool eof = false, aborted = false;

    BuildInRing() : slab(kSlots * kChunk) {
        InitPiMutex(&mtx);
        pthread_cond_init(&not_empty, nullptr);
        pthread_cond_init(&not_full, nullptr);
    }
    ~BuildInRing() {
        pthread_cond_destroy(&not_full);
        pthread_cond_destroy(&not_empty);
        pthread_mutex_destroy(&mtx);
    }
    uint8_t* SlotPtr(size_t i) { return slab.data() + i * kChunk; }

    bool AcquireWrite(size_t& out_slot) {
        pthread_mutex_lock(&mtx);
        while (count == kSlots && !aborted) pthread_cond_wait(&not_full, &mtx);
        if (aborted) { pthread_mutex_unlock(&mtx); return false; }
        out_slot = tail;
        pthread_mutex_unlock(&mtx);
        return true;
    }
    void CommitWrite(size_t len) {
        pthread_mutex_lock(&mtx);
        lens[tail] = len;
        tail = (tail + 1u) % kSlots;
        ++count;
        pthread_cond_signal(&not_empty);
        pthread_mutex_unlock(&mtx);
    }
    void FinishWrite() {
        pthread_mutex_lock(&mtx);
        eof = true;
        pthread_cond_broadcast(&not_empty);
        pthread_mutex_unlock(&mtx);
    }
    bool AcquireRead(size_t& out_slot, size_t& out_len) {
        pthread_mutex_lock(&mtx);
        while (count == 0u && !eof && !aborted) pthread_cond_wait(&not_empty, &mtx);
        if (aborted || count == 0u) { pthread_mutex_unlock(&mtx); return false; }
        out_slot = head;
        out_len = lens[head];
        pthread_mutex_unlock(&mtx);
        return true;
    }
    void ReleaseRead() {
        pthread_mutex_lock(&mtx);
        head = (head + 1u) % kSlots;
        --count;
        pthread_cond_signal(&not_full);
        pthread_mutex_unlock(&mtx);
    }
    void Abort() {
        pthread_mutex_lock(&mtx);
        aborted = true;
        pthread_cond_broadcast(&not_empty);
        pthread_cond_broadcast(&not_full);
        pthread_mutex_unlock(&mtx);
    }
};

// Async checkpoint writer ring (4 slots) so infrequent 2 MiB checkpoint writes never stall decode.
struct CpWriteRing {
    static constexpr size_t kSlots = 4u;

    struct Item {
        size_t entry_idx = 0;
        uint32_t win_len = 0;
        std::vector<uint8_t> bytes;
    };

    Item items[kSlots];
    pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t not_empty = PTHREAD_COND_INITIALIZER;
    pthread_cond_t not_full = PTHREAD_COND_INITIALIZER;
    size_t head = 0, tail = 0, count = 0;
    bool eof = false, aborted = false;

    explicit CpWriteRing(size_t reserve_bytes) {
        InitPiMutex(&mtx);
        pthread_cond_init(&not_empty, nullptr);
        pthread_cond_init(&not_full, nullptr);
        for (auto& it : items) it.bytes.reserve(reserve_bytes);
    }
    ~CpWriteRing() {
        pthread_cond_destroy(&not_full);
        pthread_cond_destroy(&not_empty);
        pthread_mutex_destroy(&mtx);
    }
    bool AcquireWrite(size_t& out_slot) {
        pthread_mutex_lock(&mtx);
        while (count == kSlots && !aborted) pthread_cond_wait(&not_full, &mtx);
        if (aborted) { pthread_mutex_unlock(&mtx); return false; }
        out_slot = tail;
        pthread_mutex_unlock(&mtx);
        return true;
    }
    void CommitWrite() {
        pthread_mutex_lock(&mtx);
        tail = (tail + 1u) % kSlots;
        ++count;
        pthread_cond_signal(&not_empty);
        pthread_mutex_unlock(&mtx);
    }
    void FinishWrite() {
        pthread_mutex_lock(&mtx);
        eof = true;
        pthread_cond_broadcast(&not_empty);
        pthread_mutex_unlock(&mtx);
    }
    bool AcquireRead(size_t& out_slot) {
        pthread_mutex_lock(&mtx);
        while (count == 0u && !eof && !aborted) pthread_cond_wait(&not_empty, &mtx);
        if (aborted || count == 0u) { pthread_mutex_unlock(&mtx); return false; }
        out_slot = head;
        pthread_mutex_unlock(&mtx);
        return true;
    }
    void ReleaseRead() {
        pthread_mutex_lock(&mtx);
        head = (head + 1u) % kSlots;
        --count;
        pthread_cond_signal(&not_full);
        pthread_mutex_unlock(&mtx);
    }
    void Abort() {
        pthread_mutex_lock(&mtx);
        aborted = true;
        pthread_cond_broadcast(&not_empty);
        pthread_cond_broadcast(&not_full);
        pthread_mutex_unlock(&mtx);
    }
};

// Stream adapter pulling exact byte counts from BuildInRing with zero per-block syscalls.
struct RingByteSource {
    BuildInRing* ring = nullptr;
    size_t cur_slot = 0;
    size_t cur_len = 0;
    size_t cur_pos = 0;
    bool have_slot = false;
    uint64_t total_consumed = 0;
    std::vector<uint8_t> stitch;

    ~RingByteSource() {
        if (have_slot && ring) {
            ring->ReleaseRead();
            have_slot = false;
        }
    }

    bool Refill() {
        if (have_slot) {
            ring->ReleaseRead();
            have_slot = false;
            cur_pos = 0;
            cur_len = 0;
        }
        if (!ring->AcquireRead(cur_slot, cur_len)) return false;
        have_slot = true;
        cur_pos = 0;
        return true;
    }

    // Returns pointer to `need` contiguous input bytes (valid until next Consume/Skip).
    const uint8_t* Consume(size_t need) {
        if (need == 0u) return nullptr;
        if (!have_slot && !Refill()) return nullptr;
        if (cur_len - cur_pos >= need) {
            const uint8_t* ptr = ring->SlotPtr(cur_slot) + cur_pos;
            cur_pos += need;
            total_consumed += need;
            return ptr;
        }
        stitch.resize(need);
        size_t got = 0;
        while (got < need) {
            if (!have_slot || cur_pos == cur_len) {
                if (!Refill()) return nullptr;
            }
            const size_t take = std::min<size_t>(need - got, cur_len - cur_pos);
            std::memcpy(stitch.data() + got, ring->SlotPtr(cur_slot) + cur_pos, take);
            cur_pos += take;
            got += take;
        }
        total_consumed += need;
        return stitch.data();
    }

    bool Skip(uint64_t need) {
        uint64_t rem = need;
        while (rem > 0u) {
            if (!have_slot || cur_pos == cur_len) {
                if (!Refill()) return false;
            }
            const size_t take = static_cast<size_t>(std::min<uint64_t>(rem, cur_len - cur_pos));
            cur_pos += take;
            rem -= take;
        }
        total_consumed += need;
        return true;
    }
};

} // namespace

struct ZstdSeekIndex::Cursor {
    ZSTD_DCtx* dctx = nullptr;
    ZSTD_DCtx* cp_dctx = nullptr;
    std::vector<uint8_t> ring;
    std::vector<uint8_t> in_buf;
    std::vector<uint8_t> cp_buf;
    size_t ring_cap = 0;
    size_t buf_pos = 0;       // valid bytes in ring[0 .. buf_pos)
    uint64_t decomp_off = 0;  // uncompressed offset corresponding to ring[buf_pos]
    uint64_t comp_off = 0;    // compressed offset relative to extent_offset_
    uint64_t in_file_off = 0; // compressed offset of in_buf[0]
    size_t in_valid = 0;
    bool valid = false;
    bool in_use = false;
    uint64_t last_used = 0;

    ~Cursor() {
        if (dctx) {
            ZSTD_freeDCtx(dctx);
            dctx = nullptr;
        }
        if (cp_dctx) {
            ZSTD_freeDCtx(cp_dctx);
            cp_dctx = nullptr;
        }
    }

    uint64_t WindowStart() const {
        return (decomp_off >= buf_pos) ? (decomp_off - buf_pos) : 0ull;
    }

    const uint8_t* ReadCompBytes(int fd, uint64_t extent_base, uint64_t extent_sz,
                                 size_t need, std::vector<uint8_t>& stitch) {
        if (need == 0u) return nullptr;
        if (comp_off > extent_sz || need > extent_sz - comp_off) return nullptr;
        if (in_valid > 0u && comp_off >= in_file_off &&
            comp_off + need <= in_file_off + in_valid) {
            const uint8_t* p = in_buf.data() + static_cast<size_t>(comp_off - in_file_off);
            comp_off += need;
            return p;
        }
        if (need <= in_buf.size()) {
            const size_t to_read = static_cast<size_t>(
                std::min<uint64_t>(in_buf.size(), extent_sz - comp_off));
            if (PreadExact(fd, extent_base + comp_off, in_buf.data(), to_read) != to_read) {
                in_valid = 0u;
                return nullptr;
            }
            in_file_off = comp_off;
            in_valid = to_read;
            comp_off += need;
            return in_buf.data();
        }
        stitch.resize(need);
        if (PreadExact(fd, extent_base + comp_off, stitch.data(), need) != need) return nullptr;
        comp_off += need;
        return stitch.data();
    }
};

ZstdSeekIndex::ZstdSeekIndex()
    : instance_id_(g_next_zidx_instance_id.fetch_add(1ull, std::memory_order_relaxed)) {
    InitPiMutex(&pool_mtx_);
    pthread_cond_init(&pool_cv_, nullptr);
}

ZstdSeekIndex::~ZstdSeekIndex() {
    Close();
    pthread_cond_destroy(&pool_cv_);
    pthread_mutex_destroy(&pool_mtx_);
}

size_t ZstdSeekIndex::SharedCacheBytes() {
    return GetSharedCpCache().Bytes();
}

void ZstdSeekIndex::Close() {
    pthread_mutex_lock(&pool_mtx_);
    for (auto& c : cursors_) c.reset();
    pthread_mutex_unlock(&pool_mtx_);
    GetSharedCpCache().PurgeOwner(instance_id_);
    cp_cache_hits_.store(0u, std::memory_order_relaxed);
    cp_cache_misses_.store(0u, std::memory_order_relaxed);
    if (zidx_fd_ >= 0) {
        ::close(zidx_fd_);
        zidx_fd_ = -1;
    }
    nup_fd_ = -1;
    extent_offset_ = 0;
    extent_size_ = 0;
    raw_size_ = 0;
    window_size_ = 0;
    stride_est_ = 0;
    entries_.clear();
}

bool ZstdSeekIndex::ProbeIndexable(int nup_fd, uint64_t extent_offset, uint64_t extent_size,
                                   uint64_t raw_size, uint64_t* out_window_size) {
    if (out_window_size) *out_window_size = 0;
    if (nup_fd < 0 || raw_size < kMinIndexableSize || extent_size < 18u) return false;
    uint8_t head[ZSTD_FRAMEHEADERSIZE_MAX]{};
    const size_t take = static_cast<size_t>(std::min<uint64_t>(sizeof(head), extent_size));
    if (PreadExact(nup_fd, extent_offset, head, take) != take) return false;
    ZSTD_FrameHeader fh{};
    const size_t rc = ZSTD_getFrameHeader(&fh, head, take);
    if (rc != 0u || fh.frameType != ZSTD_frame || fh.dictID != 0u) return false;
    if (fh.windowSize == 0u || fh.windowSize > kMaxIndexableWindow) return false;
    if (raw_size < fh.windowSize * 2ull) return false;
    if (out_window_size) *out_window_size = fh.windowSize;
    return true;
}

bool ZstdSeekIndex::OpenExisting(const char* zidx_path, int nup_fd, uint64_t extent_offset,
                                 uint64_t extent_size, uint64_t raw_size) {
    Close();
    if (!zidx_path || !zidx_path[0] || nup_fd < 0) return false;
    const int fd = ::open(zidx_path, O_RDONLY);
    if (fd < 0) return false;

    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(ZidxFileHeader))) {
        ::close(fd);
        return false;
    }
    const uint64_t fsz = static_cast<uint64_t>(st.st_size);
    ZidxFileHeader hdr{};
    if (PreadExact(fd, 0, reinterpret_cast<uint8_t*>(&hdr), sizeof(hdr)) != sizeof(hdr)) {
        ::close(fd);
        return false;
    }
    if (std::memcmp(hdr.magic, kZidxMagic, sizeof(kZidxMagic)) != 0 ||
        hdr.raw_size != raw_size || hdr.extent_size != extent_size ||
        hdr.zstd_ver != ZSTD_VERSION_NUMBER ||
        hdr.entropy_bytes != sizeof(ZidxEntropyState) ||
        hdr.window_size == 0u || hdr.window_size > kMaxIndexableWindow ||
        hdr.checkpoint_count == 0u || hdr.checkpoint_count > 65536u ||
        hdr.dir_offset < sizeof(ZidxFileHeader) || hdr.dir_offset > fsz) {
        ::close(fd);
        return false;
    }
    const uint64_t dir_bytes = static_cast<uint64_t>(hdr.checkpoint_count) * sizeof(DirEntry);
    if (dir_bytes > fsz - hdr.dir_offset) {
        ::close(fd);
        return false;
    }
    std::vector<DirEntry> entries(hdr.checkpoint_count);
    if (PreadExact(fd, hdr.dir_offset, reinterpret_cast<uint8_t*>(entries.data()),
                   static_cast<size_t>(dir_bytes)) != static_cast<size_t>(dir_bytes)) {
        ::close(fd);
        return false;
    }
    if (entries[0].decomp_off != 0u || entries[0].comp_off != 0u) {
        ::close(fd);
        return false;
    }
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        if (i > 0u && e.decomp_off <= entries[i - 1u].decomp_off) {
            ::close(fd);
            return false;
        }
        if (e.decomp_off >= raw_size || e.comp_off >= extent_size) {
            ::close(fd);
            return false;
        }
        if (!e.is_frame_start) {
            if (e.comp_window_len > 0u && e.comp_window_len >= e.window_len) {
                ::close(fd);
                return false;
            }
            const uint64_t stored_win = (e.comp_window_len > 0u) ? e.comp_window_len : e.window_len;
            const uint64_t plen = sizeof(ZidxEntropyState) + stored_win;
            if (e.window_len > hdr.window_size || e.payload_off < sizeof(ZidxFileHeader) ||
                e.payload_off > hdr.dir_offset || plen > hdr.dir_offset - e.payload_off) {
                ::close(fd);
                return false;
            }
        }
    }

    nup_fd_ = nup_fd;
    zidx_fd_ = fd;
    extent_offset_ = extent_offset;
    extent_size_ = extent_size;
    raw_size_ = raw_size;
    window_size_ = hdr.window_size;
    entries_ = std::move(entries);
    stride_est_ = (entries_.size() > 1u) ? (raw_size_ / entries_.size()) : raw_size_;
    return true;
}

bool ZstdSeekIndex::BuildAndOpen(const char* zidx_path, const char* member_name,
                                 int nup_fd, uint64_t extent_offset, uint64_t extent_size,
                                 uint64_t raw_size, std::atomic<uint64_t>* shared_done_bytes,
                                 uint64_t stride_override) {
    Close();
    if (!zidx_path || !zidx_path[0]) return false;

    uint64_t max_window = 0;
    if (!ProbeIndexable(nup_fd, extent_offset, extent_size, raw_size, &max_window)) {
        return false;
    }

    // Choose adaptive stride targeting <= 256 MiB index size per archive (keeps total writes
    // for even 6-15 GiB multi-archive titles well under PS5's ~1.5 GiB write burst ceiling!).
    // With Zstd-L1 compressed checkpoint windows (~2-4x smaller on disk), round stride to 1 MiB
    // and allow 2 MiB stride for <= 1 MiB windows.
    uint64_t stride = stride_override;
    if (stride == 0u) {
        constexpr uint64_t kTargetIndexBytes = 256ull * 1024ull * 1024ull;
        const uint64_t kMinStride = (max_window <= (1ull << 20))
                                        ? (2ull * 1024ull * 1024ull)
                                        : (4ull * 1024ull * 1024ull);
        constexpr uint64_t kMaxStride = 64ull * 1024ull * 1024ull;
        const uint64_t est_cp_bytes =
            sizeof(ZidxEntropyState) + std::max<uint64_t>(max_window / 2ull, 64ull * 1024ull);
        const uint64_t max_cps = std::max<uint64_t>(1ull, kTargetIndexBytes / est_cp_bytes);
        uint64_t computed = (raw_size + max_cps - 1ull) / max_cps;
        computed = (computed + (1ull << 20) - 1ull) & ~((1ull << 20) - 1ull);
        const uint64_t min_win_stride = (raw_size <= 512ull * 1024ull * 1024ull)
                                            ? max_window
                                            : (max_window * 2ull);
        stride = std::clamp<uint64_t>(computed, std::max<uint64_t>(kMinStride, min_win_stride), kMaxStride);
    }

    const uint64_t t0 = platform::NowNs();
    const char* name = (member_name && member_name[0]) ? member_name : "zstd";
    std::string part_path = std::string(zidx_path) + ".part";
    const int wfd = ::open(part_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0666);
    if (wfd < 0) {
        platform::Log("nup: FAIL | zidx open(%s) errno=%d", part_path.c_str(), errno);
        return false;
    }

    ZidxFileHeader zero_hdr{};
    int write_errno = 0;
    if (!WriteExact(wfd, &zero_hdr, sizeof(zero_hdr), &write_errno)) {
        ::close(wfd);
        ::unlink(part_path.c_str());
        return false;
    }
    uint64_t cur_file_pos = sizeof(ZidxFileHeader);

    ZSTD_DCtx* dctx = ZSTD_createDCtx();
    if (!dctx) {
        ::close(wfd);
        ::unlink(part_path.c_str());
        return false;
    }
    ZSTD_DCtx_setParameter(dctx, ZSTD_d_windowLogMax, 30);
    ZSTD_decompressBegin(dctx);

    BuildInRing in_ring;
    CpWriteRing cp_ring(sizeof(ZidxEntropyState) + static_cast<size_t>(max_window));
    std::atomic<bool> io_failed{false};
    std::atomic<int> w_err{0};

    struct ReaderArgs {
        int nup_fd;
        uint64_t extent_offset;
        uint64_t extent_size;
        BuildInRing* in_ring;
        CpWriteRing* cp_ring;
        std::atomic<bool>* failed;
    } rargs{nup_fd, extent_offset, extent_size, &in_ring, &cp_ring, &io_failed};

    auto reader_fn = [](void* arg) -> void* {
        auto* a = static_cast<ReaderArgs*>(arg);
        uint64_t done = 0;
        while (done < a->extent_size && !a->failed->load(std::memory_order_relaxed)) {
            size_t slot = 0;
            if (!a->in_ring->AcquireWrite(slot)) break;
            const size_t take = static_cast<size_t>(
                std::min<uint64_t>(BuildInRing::kChunk, a->extent_size - done));
            if (PreadExact(a->nup_fd, a->extent_offset + done, a->in_ring->SlotPtr(slot), take) != take) {
                a->failed->store(true, std::memory_order_release);
                a->in_ring->Abort();
                a->cp_ring->Abort();
                return nullptr;
            }
#if defined(POSIX_FADV_DONTNEED) && defined(MARIACHII_HOST_BUILD)
            (void)::posix_fadvise(a->nup_fd, static_cast<off_t>(a->extent_offset + done),
                                  static_cast<off_t>(take), POSIX_FADV_DONTNEED);
#endif
            done += take;
            a->in_ring->CommitWrite(take);
        }
        a->in_ring->FinishWrite();
        return nullptr;
    };

    struct CpMeta {
        size_t entry_idx = 0;
        uint64_t payload_off = 0;
        uint32_t comp_window_len = 0;
    };
    struct WriterArgs {
        int wfd;
        BuildInRing* in_ring;
        CpWriteRing* cp_ring;
        std::atomic<bool>* failed;
        std::atomic<int>* w_err;
        uint64_t file_pos;
        std::vector<CpMeta> metas;
    } wargs{wfd, &in_ring, &cp_ring, &io_failed, &w_err, cur_file_pos, {}};

    auto writer_fn = [](void* arg) -> void* {
        auto* a = static_cast<WriterArgs*>(arg);
        ZSTD_CCtx* cp_cctx = ZSTD_createCCtx();
        std::vector<uint8_t> comp_buf;
        size_t slot = 0;
        while (a->cp_ring->AcquireRead(slot)) {
            int err = 0;
            const auto& item = a->cp_ring->items[slot];
            const size_t entry_idx = item.entry_idx;
            const uint32_t win_len = item.win_len;
            const uint64_t payload_off = a->file_pos;
            uint32_t comp_win_len = 0u;
            bool wok = true;
            if (!item.bytes.empty()) {
                bool wrote_comp = false;
                if (cp_cctx != nullptr && win_len > 0u &&
                    item.bytes.size() == sizeof(ZidxEntropyState) + win_len) {
                    const size_t bound = ZSTD_compressBound(win_len);
                    if (comp_buf.size() < bound) comp_buf.resize(bound);
                    const size_t csz = ZSTD_compressCCtx(
                        cp_cctx, comp_buf.data(), comp_buf.size(),
                        item.bytes.data() + sizeof(ZidxEntropyState), win_len, 1);
                    if (!ZSTD_isError(csz) && csz > 0u && csz < win_len) {
                        wok = WriteExact(a->wfd, item.bytes.data(), sizeof(ZidxEntropyState), &err) &&
                              WriteExact(a->wfd, comp_buf.data(), csz, &err);
                        if (wok) {
                            comp_win_len = static_cast<uint32_t>(csz);
                            a->file_pos += sizeof(ZidxEntropyState) + csz;
                            wrote_comp = true;
                        }
                    }
                }
                if (!wrote_comp && wok) {
                    wok = WriteExact(a->wfd, item.bytes.data(), item.bytes.size(), &err);
                    if (wok) {
                        a->file_pos += item.bytes.size();
                    }
                }
            }
            a->cp_ring->ReleaseRead();
            if (!wok) {
                a->w_err->store(err, std::memory_order_relaxed);
                a->failed->store(true, std::memory_order_release);
                a->cp_ring->Abort();
                a->in_ring->Abort();
                if (cp_cctx) ZSTD_freeCCtx(cp_cctx);
                return nullptr;
            }
            a->metas.push_back({entry_idx, payload_off, comp_win_len});
        }
        if (cp_cctx) ZSTD_freeCCtx(cp_cctx);
        return nullptr;
    };

    pthread_t rtid{}, wtid{};
    const bool r_ok = (pthread_create(&rtid, nullptr, reader_fn, &rargs) == 0);
    const bool w_ok = r_ok && (pthread_create(&wtid, nullptr, writer_fn, &wargs) == 0);
    if (!r_ok || !w_ok) {
        io_failed.store(true, std::memory_order_release);
        in_ring.Abort();
        cp_ring.Abort();
        if (r_ok) pthread_join(rtid, nullptr);
        if (w_ok) pthread_join(wtid, nullptr);
        ZSTD_freeDCtx(dctx);
        ::close(wfd);
        ::unlink(part_path.c_str());
        return false;
    }

    platform::Log("nup: zidx build start %s (%.1f MiB, win=%.2f MiB, stride=%.1f MiB)",
                  name, static_cast<double>(raw_size) / (1024.0 * 1024.0),
                  static_cast<double>(max_window) / (1024.0 * 1024.0),
                  static_cast<double>(stride) / (1024.0 * 1024.0));

    size_t ring_win = static_cast<size_t>(std::max<uint64_t>(max_window, kZstdBlockMax));
    size_t ring_cap = ComputeRingCap(ring_win);
    std::vector<uint8_t> ring(ring_cap);
    size_t buf_pos = 0;
    uint64_t decomp_off = 0;
    uint64_t last_cp_decomp = 0;
    uint64_t reported_decomp = 0;
    bool ok = true;

    std::vector<DirEntry> entries;
    entries.reserve(static_cast<size_t>(raw_size / stride) + 4u);
    entries.push_back({0ull, 0ull, 0ull, 0u, 1u, 0u, 0u});

    {
        RingByteSource src{};
        src.ring = &in_ring;

        while (ok && !io_failed.load(std::memory_order_acquire)) {
            size_t need = ZSTD_nextSrcSizeToDecompress(dctx);
            if (need == 0u) {
                if (src.total_consumed >= extent_size) break;
                // Multi-frame zstd: begin next concatenated frame!
                if (decomp_off > last_cp_decomp && decomp_off - last_cp_decomp >= stride / 2u &&
                    decomp_off < raw_size) {
                    entries.push_back({decomp_off, src.total_consumed, 0ull, 0u, 1u, 0u, 0u});
                    last_cp_decomp = decomp_off;
                }
                ZSTD_decompressBegin(dctx);
                buf_pos = 0;
                need = ZSTD_nextSrcSizeToDecompress(dctx);
                if (need == 0u) {
                    ok = false;
                    break;
                }
            }

            // Capture mid-frame checkpoint at clean block header boundaries every `stride` bytes.
            if (dctx->stage == ZSTDds_decodeBlockHeader &&
                decomp_off >= last_cp_decomp + stride && decomp_off < raw_size) {
                const uint64_t fw = dctx->fParams.windowSize;
                if (fw > max_window) {
                    if (fw > kMaxIndexableWindow) {
                        ok = false;
                        break;
                    }
                    max_window = fw;
                    ring_win = static_cast<size_t>(max_window);
                }
                const uint32_t win_len = static_cast<uint32_t>(
                    std::min<uint64_t>(buf_pos, std::min<uint64_t>(fw, raw_size)));
                size_t wslot = 0;
                if (!cp_ring.AcquireWrite(wslot)) {
                    ok = false;
                    break;
                }
                auto& item = cp_ring.items[wslot];
                item.entry_idx = entries.size();
                item.win_len = win_len;
                auto& pkt = item.bytes;
                pkt.resize(sizeof(ZidxEntropyState) + win_len);
                ZidxEntropyState est{};
                CaptureEntropy(dctx, est);
                std::memcpy(pkt.data(), &est, sizeof(est));
                if (win_len > 0u) {
                    std::memcpy(pkt.data() + sizeof(est), ring.data() + (buf_pos - win_len), win_len);
                }
                entries.push_back({decomp_off, src.total_consumed, 0ull, win_len, 0u, 0u, 0u});
                last_cp_decomp = decomp_off;
                cp_ring.CommitWrite();
            }

            if (dctx->stage == ZSTDds_skipFrame) {
                if (!src.Skip(need)) {
                    ok = false;
                    break;
                }
                const size_t rc = ZSTD_decompressContinue(dctx, nullptr, 0u, nullptr, need);
                if (ZSTD_isError(rc)) {
                    ok = false;
                    break;
                }
                continue;
            }

            const uint8_t* in_ptr = src.Consume(need);
            if (!in_ptr) {
                ok = false;
                break;
            }

            // Ensure room for a full 128 KiB output block before decoding block payload.
            if (dctx->stage == ZSTDds_decompressBlock || dctx->stage == ZSTDds_decompressLastBlock) {
                const uint64_t fw = dctx->fParams.windowSize;
                if (fw > max_window) {
                    if (fw > kMaxIndexableWindow) {
                        ok = false;
                        break;
                    }
                    max_window = fw;
                    ring_win = static_cast<size_t>(max_window);
                    const size_t need_cap = ComputeRingCap(ring_win);
                    if (need_cap > ring_cap) {
                        const size_t keep = std::min<size_t>(buf_pos, ring_win);
                        std::vector<uint8_t> grown(need_cap);
                        if (keep > 0u) std::memcpy(grown.data(), ring.data() + (buf_pos - keep), keep);
                        ring.swap(grown);
                        ring_cap = need_cap;
                        buf_pos = keep;
                        ResetWindowContiguous(dctx, ring.data(), buf_pos);
                    }
                }
                if (buf_pos + kZstdBlockMax > ring_cap) {
                    const size_t keep = std::min<size_t>(buf_pos, ring_win);
                    if (keep > 0u) {
                        std::memmove(ring.data(), ring.data() + (buf_pos - keep), keep);
                    }
                    buf_pos = keep;
                    ResetWindowContiguous(dctx, ring.data(), buf_pos);
                }
            }

            const size_t out_cap = (buf_pos < ring_cap) ? std::min<size_t>(kZstdBlockMax, ring_cap - buf_pos) : 0u;
            const size_t produced = ZSTD_decompressContinue(dctx, ring.data() + buf_pos, out_cap, in_ptr, need);
            if (ZSTD_isError(produced)) {
                platform::Log("nup: zidx decode err on %s at comp=%llu dec=%llu: %s",
                              name, static_cast<unsigned long long>(src.total_consumed),
                              static_cast<unsigned long long>(decomp_off), ZSTD_getErrorName(produced));
                ok = false;
                break;
            }
            if (produced > 0u) {
                buf_pos += produced;
                decomp_off += produced;
                if (shared_done_bytes && decomp_off - reported_decomp >= (2ull << 20)) {
                    shared_done_bytes->fetch_add(decomp_off - reported_decomp, std::memory_order_relaxed);
                    reported_decomp = decomp_off;
                }
            }
        }
        if (ok && src.total_consumed != extent_size) {
            ok = false;
        }
    }

    if (shared_done_bytes && ok && decomp_off > reported_decomp) {
        shared_done_bytes->fetch_add(decomp_off - reported_decomp, std::memory_order_relaxed);
    }

    if (!ok || io_failed.load(std::memory_order_acquire) || decomp_off != raw_size) {
        io_failed.store(true, std::memory_order_release);
        in_ring.Abort();
        cp_ring.Abort();
    } else {
        cp_ring.FinishWrite();
    }

    pthread_join(rtid, nullptr);
    pthread_join(wtid, nullptr);
    ZSTD_freeDCtx(dctx);

    if (!ok || io_failed.load(std::memory_order_acquire) || decomp_off != raw_size) {
        ::close(wfd);
        ::unlink(part_path.c_str());
        platform::Log("nup: FAIL | zidx build %s got=%llu exp=%llu errno=%d",
                      name, static_cast<unsigned long long>(decomp_off),
                      static_cast<unsigned long long>(raw_size), w_err.load(std::memory_order_relaxed));
        return false;
    }

    // Patch writer-recorded offsets & compressed lengths into directory entries.
    for (const auto& m : wargs.metas) {
        if (m.entry_idx < entries.size()) {
            entries[m.entry_idx].payload_off = m.payload_off;
            entries[m.entry_idx].comp_window_len = m.comp_window_len;
        }
    }
    cur_file_pos = wargs.file_pos;

    // Append directory table + commit final header at offset 0.
    const uint64_t dir_off = cur_file_pos;
    const size_t dir_bytes = entries.size() * sizeof(DirEntry);
    ZidxFileHeader hdr{};
    std::memcpy(hdr.magic, kZidxMagic, sizeof(kZidxMagic));
    hdr.raw_size = raw_size;
    hdr.extent_size = extent_size;
    hdr.window_size = max_window;
    hdr.dir_offset = dir_off;
    hdr.checkpoint_count = static_cast<uint32_t>(entries.size());
    hdr.zstd_ver = ZSTD_VERSION_NUMBER;
    hdr.entropy_bytes = static_cast<uint32_t>(sizeof(ZidxEntropyState));
    hdr.flags = 1u;
    hdr.reserved = 0ull;

    const bool commit_ok =
        WriteExact(wfd, entries.data(), dir_bytes, &write_errno) &&
        PwriteExact(wfd, 0ull, &hdr, sizeof(hdr), &write_errno);
    ::close(wfd);
    if (!commit_ok || ::rename(part_path.c_str(), zidx_path) != 0) {
        ::unlink(part_path.c_str());
        platform::Log("nup: FAIL | zidx commit %s errno=%d", name, write_errno ? write_errno : errno);
        return false;
    }

    const double ms = static_cast<double>(platform::NowNs() - t0) / 1e6;
    const double raw_mib = static_cast<double>(raw_size) / (1024.0 * 1024.0);
    const double idx_mib = static_cast<double>(dir_off + dir_bytes) / (1024.0 * 1024.0);
    platform::Log("nup: zidx ready %s (%.1f MiB -> %.1f MiB index, %zu cps, %.1fx smaller) in %.1f ms (%.1f MiB/s)",
                  name, raw_mib, idx_mib, entries.size(),
                  (idx_mib > 0.01) ? (raw_mib / idx_mib) : 0.0,
                  ms, (ms > 0.1) ? (raw_mib / (ms / 1000.0)) : 0.0);

    return OpenExisting(zidx_path, nup_fd, extent_offset, extent_size, raw_size);
}

bool ZstdSeekIndex::SeekCursorToCheckpoint(Cursor& c, size_t cp_idx) const {
    if (cp_idx >= entries_.size()) return false;
    const DirEntry& e = entries_[cp_idx];

    if (!c.dctx) {
        c.dctx = ZSTD_createDCtx();
        if (!c.dctx) return false;
        ZSTD_DCtx_setParameter(c.dctx, ZSTD_d_windowLogMax, 30);
    }
    const size_t min_win = static_cast<size_t>(std::max<uint64_t>(window_size_, kZstdBlockMax));
    const size_t want_cap = ComputeRingCap(min_win);
    if (c.ring.size() < want_cap) {
        c.ring.resize(want_cap);
        c.ring_cap = want_cap;
    }
    if (c.in_buf.size() < kCursorInBufSize) {
        c.in_buf.resize(kCursorInBufSize);
    }

    ZSTD_decompressBegin(c.dctx);
    c.dctx->validateChecksum = 0u;
    c.dctx->forceIgnoreChecksum = ZSTD_d_ignoreChecksum;
    c.comp_off = e.comp_off;
    c.decomp_off = e.decomp_off;
    c.buf_pos = 0u;
    c.valid = false;

    if (!e.is_frame_start) {
        const uint32_t stored_win_len = (e.comp_window_len > 0u) ? e.comp_window_len : e.window_len;
        const size_t plen = sizeof(ZidxEntropyState) + stored_win_len;
        const uint8_t* cp_ptr = nullptr;
        std::shared_ptr<const std::vector<uint8_t>> cp_data;
        if (plen <= kSharedCpCacheBytes) {
            cp_data = GetSharedCpCache().Lookup(instance_id_, cp_idx);
            if (cp_data) {
                cp_cache_hits_.fetch_add(1u, std::memory_order_relaxed);
            } else {
                cp_cache_misses_.fetch_add(1u, std::memory_order_relaxed);
                auto loaded = std::make_shared<std::vector<uint8_t>>(plen);
                if (PreadExact(zidx_fd_, e.payload_off, loaded->data(), plen) != plen) {
                    return false;
                }
                cp_data = GetSharedCpCache().Insert(instance_id_, cp_idx, loaded);
            }
            cp_ptr = cp_data->data();
        } else {
            cp_cache_misses_.fetch_add(1u, std::memory_order_relaxed);
            if (c.cp_buf.size() < plen) c.cp_buf.resize(plen);
            if (PreadExact(zidx_fd_, e.payload_off, c.cp_buf.data(), plen) != plen) {
                return false;
            }
            cp_ptr = c.cp_buf.data();
        }
        ZidxEntropyState est{};
        std::memcpy(&est, cp_ptr, sizeof(est));
        RestoreEntropy(c.dctx, est);
        if (e.window_len > 0u) {
            if (e.comp_window_len > 0u) {
                if (!c.cp_dctx) {
                    c.cp_dctx = ZSTD_createDCtx();
                    if (!c.cp_dctx) return false;
                }
                const size_t dres = ZSTD_decompressDCtx(
                    c.cp_dctx, c.ring.data(), e.window_len,
                    cp_ptr + sizeof(est), e.comp_window_len);
                if (ZSTD_isError(dres) || dres != e.window_len) {
                    return false;
                }
            } else {
                std::memcpy(c.ring.data(), cp_ptr + sizeof(est), e.window_len);
            }
            c.buf_pos = e.window_len;
        }
        ResetWindowContiguous(c.dctx, c.ring.data(), c.buf_pos);
    }

    c.valid = true;
    return true;
}

bool ZstdSeekIndex::AdvanceCursorTo(Cursor& c, uint64_t target_end, uint64_t copy_start,
                                    uint8_t* dst, size_t copy_len, size_t& copied_out) const {
    const size_t keep_win = static_cast<size_t>(std::max<uint64_t>(window_size_, kZstdBlockMax));
    std::vector<uint8_t> stitch;

    // First copy any overlap already sitting inside c.ring before advancing.
    if (copied_out < copy_len && c.valid) {
        const uint64_t req_pos = copy_start + copied_out;
        const uint64_t ws = c.WindowStart();
        if (req_pos >= ws && req_pos < c.decomp_off) {
            const size_t avail = static_cast<size_t>(std::min<uint64_t>(copy_len - copied_out, c.decomp_off - req_pos));
            std::memcpy(dst + copied_out, c.ring.data() + static_cast<size_t>(req_pos - ws), avail);
            copied_out += avail;
        }
    }

    while (c.decomp_off < target_end) {
        size_t need = ZSTD_nextSrcSizeToDecompress(c.dctx);
        if (need == 0u) {
            if (c.comp_off >= extent_size_) break;
            ZSTD_decompressBegin(c.dctx);
            c.dctx->validateChecksum = 0u;
            c.dctx->forceIgnoreChecksum = ZSTD_d_ignoreChecksum;
            c.buf_pos = 0u;
            need = ZSTD_nextSrcSizeToDecompress(c.dctx);
            if (need == 0u) {
                c.valid = false;
                return false;
            }
        }

        if (c.dctx->stage == ZSTDds_skipFrame) {
            if (c.comp_off + need > extent_size_) {
                c.valid = false;
                return false;
            }
            c.comp_off += need;
            if (ZSTD_isError(ZSTD_decompressContinue(c.dctx, nullptr, 0u, nullptr, need))) {
                c.valid = false;
                return false;
            }
            continue;
        }

        const uint8_t* in_ptr = c.ReadCompBytes(nup_fd_, extent_offset_, extent_size_, need, stitch);
        if (!in_ptr) {
            c.valid = false;
            return false;
        }

        if ((c.dctx->stage == ZSTDds_decompressBlock || c.dctx->stage == ZSTDds_decompressLastBlock) &&
            c.buf_pos + kZstdBlockMax > c.ring_cap) {
            const size_t keep = std::min<size_t>(c.buf_pos, keep_win);
            if (keep > 0u) {
                std::memmove(c.ring.data(), c.ring.data() + (c.buf_pos - keep), keep);
            }
            c.buf_pos = keep;
            ResetWindowContiguous(c.dctx, c.ring.data(), c.buf_pos);
        }

        const size_t out_cap = (c.buf_pos < c.ring_cap)
                                   ? std::min<size_t>(kZstdBlockMax, c.ring_cap - c.buf_pos)
                                   : 0u;
        const uint64_t blk_start = c.decomp_off;
        const size_t produced = ZSTD_decompressContinue(c.dctx, c.ring.data() + c.buf_pos, out_cap, in_ptr, need);
        if (ZSTD_isError(produced)) {
            c.valid = false;
            return false;
        }
        if (produced > 0u) {
            const uint8_t* blk_ptr = c.ring.data() + c.buf_pos;
            c.buf_pos += produced;
            c.decomp_off += produced;

            if (copied_out < copy_len) {
                const uint64_t req_pos = copy_start + copied_out;
                if (req_pos >= blk_start && req_pos < c.decomp_off) {
                    const size_t off_in_blk = static_cast<size_t>(req_pos - blk_start);
                    const size_t avail = std::min<size_t>(copy_len - copied_out, produced - off_in_blk);
                    std::memcpy(dst + copied_out, blk_ptr + off_in_blk, avail);
                    copied_out += avail;
                }
            }
        }
    }

    return copied_out == copy_len;
}

size_t ZstdSeekIndex::ReadWithCursor(Cursor& c, uint64_t offset, uint8_t* dst, size_t take) const {
    const uint64_t target_end = offset + take;

    // 1. Instant hit inside the cursor's live trailing window (0 I/O, 0 decode).
    if (c.valid && offset >= c.WindowStart() && target_end <= c.decomp_off) {
        std::memcpy(dst, c.ring.data() + static_cast<size_t>(offset - c.WindowStart()), take);
        return take;
    }

    // 2. Find nearest checkpoint <= offset.
    auto it = std::upper_bound(entries_.begin(), entries_.end(), offset,
                               [](uint64_t off, const DirEntry& e) { return off < e.decomp_off; });
    const size_t cp_idx = (it == entries_.begin()) ? 0u : static_cast<size_t>((it - entries_.begin()) - 1);
    const uint64_t cp_off = entries_[cp_idx].decomp_off;

    // 3. Keep current cursor if it can serve forward (or partial window overlap + forward)
    //    closer than re-seeking to cp_off!
    const bool can_continue =
        c.valid &&
        ((offset >= c.WindowStart() && offset <= c.decomp_off) ||
         (c.decomp_off <= offset && (offset - c.decomp_off) <= (offset - cp_off)));

    if (!can_continue) {
        if (!SeekCursorToCheckpoint(c, cp_idx)) return 0u;
    }

    size_t copied = 0u;
    if (!AdvanceCursorTo(c, target_end, offset, dst, take, copied)) {
        return 0u;
    }
    return copied;
}

size_t ZstdSeekIndex::ReadRange(uint64_t offset, uint8_t* dst, size_t size) const {
    if (!IsOpen() || !dst || size == 0u || offset >= raw_size_) return 0u;
    const size_t take = static_cast<size_t>(std::min<uint64_t>(size, raw_size_ - offset));
    const uint64_t target_end = offset + take;

    // Claim the best available cursor from the 4-cursor LRU pool.
    size_t chosen = kNumCursors;
    pthread_mutex_lock(&pool_mtx_);
    for (;;) {
        // Priority 1: Free cursor already containing [offset, target_end) in RAM window.
        for (size_t i = 0; i < kNumCursors; ++i) {
            if (cursors_[i] && !cursors_[i]->in_use && cursors_[i]->valid &&
                offset >= cursors_[i]->WindowStart() && target_end <= cursors_[i]->decomp_off) {
                chosen = i;
                break;
            }
        }
        // Priority 2: Free cursor with smallest forward distance <= stride_est_.
        if (chosen == kNumCursors) {
            uint64_t best_dist = stride_est_ + 1ull;
            for (size_t i = 0; i < kNumCursors; ++i) {
                if (!cursors_[i] || cursors_[i]->in_use || !cursors_[i]->valid) continue;
                if (offset >= cursors_[i]->WindowStart() && offset <= cursors_[i]->decomp_off) {
                    chosen = i;
                    best_dist = 0ull;
                    break;
                }
                if (cursors_[i]->decomp_off <= offset) {
                    const uint64_t d = offset - cursors_[i]->decomp_off;
                    if (d < best_dist) {
                        best_dist = d;
                        chosen = i;
                    }
                }
            }
        }
        // Priority 3: Unallocated slot or LRU free cursor.
        if (chosen == kNumCursors) {
            uint64_t oldest = UINT64_MAX;
            for (size_t i = 0; i < kNumCursors; ++i) {
                if (!cursors_[i]) {
                    cursors_[i] = std::make_unique<Cursor>();
                    chosen = i;
                    break;
                }
                if (!cursors_[i]->in_use && cursors_[i]->last_used < oldest) {
                    oldest = cursors_[i]->last_used;
                    chosen = i;
                }
            }
        }
        if (chosen < kNumCursors) {
            cursors_[chosen]->in_use = true;
            break;
        }
        pthread_cond_wait(&pool_cv_, &pool_mtx_);
    }
    Cursor* c = cursors_[chosen].get();
    pthread_mutex_unlock(&pool_mtx_);

    const size_t got = ReadWithCursor(*c, offset, dst, take);

    pthread_mutex_lock(&pool_mtx_);
    c->last_used = ++lru_clock_;
    c->in_use = false;
    pthread_cond_signal(&pool_cv_);
    pthread_mutex_unlock(&pool_mtx_);
    return got;
}

} // namespace mariachii::loader
