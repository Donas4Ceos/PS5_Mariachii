// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>

namespace mariachii::shader {

// Append-only until shutdown. Readers use logical offsets, including payloads
// spanning multiple chunks. The caller serializes staging and index updates.
template<size_t ChunkBytes = 1u << 20, size_t ChunkCount = 32>
class PendingRecords {
    static_assert(ChunkBytes && ChunkCount && ChunkBytes <= SIZE_MAX / ChunkCount);
    static constexpr size_t limit = ChunkBytes * ChunkCount;
    std::array<std::unique_ptr<uint8_t[]>, ChunkCount> chunks_{};
    size_t used_ = 0;

    void CopyIn(const uint8_t* src, size_t count) {
        while (count) {
            const size_t start = used_ % ChunkBytes;
            const size_t n = std::min(count, ChunkBytes - start);
            std::memcpy(chunks_[used_ / ChunkBytes].get() + start, src, n);
            used_ += n;
            src += n;
            count -= n;
        }
    }

public:
    size_t size() const { return used_; }
    bool empty() const { return !used_; }
    bool Append(const void* header, size_t header_size, const uint8_t* data, size_t count) {
        if (!header || !data || !header_size || !count || header_size > limit - used_ ||
            count > limit - used_ - header_size) return false;
        // No logical bytes become visible on allocation failure.
        const size_t last = (used_ + header_size + count - 1) / ChunkBytes;
        for (size_t i = used_ / ChunkBytes; i <= last; ++i) {
            if (!chunks_[i]) chunks_[i].reset(new (std::nothrow) uint8_t[ChunkBytes]);
            if (!chunks_[i]) return false;
        }
        CopyIn(static_cast<const uint8_t*>(header), header_size);
        CopyIn(data, count);
        return true;
    }
    bool Read(size_t offset, uint8_t* dst, size_t count) const {
        if (!dst || offset > used_ || count > used_ - offset) return false;
        while (count) {
            const size_t start = offset % ChunkBytes;
            const size_t n = std::min(count, ChunkBytes - start);
            std::memcpy(dst, chunks_[offset / ChunkBytes].get() + start, n);
            offset += n;
            dst += n;
            count -= n;
        }
        return true;
    }
    template<class Writer>
    bool WriteTo(Writer write) const {
        for (size_t off = 0; off < used_; off += ChunkBytes) {
            if (!write(chunks_[off / ChunkBytes].get(), std::min(ChunkBytes, used_ - off), off))
                return false;
        }
        return true;
    }
    void Clear() {
        for (auto& chunk : chunks_) chunk.reset();
        used_ = 0;
    }
};

} // namespace mariachii::shader
