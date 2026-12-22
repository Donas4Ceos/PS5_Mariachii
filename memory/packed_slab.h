// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>

namespace mariachii::memory {

// One writer owns the free list. Published entries and their bytes stay immutable
// until the packer observes retirement. Readers never inspect allocator counters.
class PackedSlab {
public:
    static constexpr uint32_t kBytes = 2u << 20;
    static constexpr uint32_t kMaxPayload = 56u << 10;
    static constexpr uint32_t kChunk = 1024;
    static constexpr uint32_t kMetadata = 8u << 10;
    static constexpr uint32_t kCapacity = (kBytes - kMetadata) / kChunk;

    void Init(uint8_t* base) {
        *this = {};
        base_ = base;
        links_ = ::new (base) Table;
        for (uint16_t i = 0; i < kCapacity; ++i)
            links_->entries[i] = {static_cast<uint16_t>(i + 1), kFree};
        links_->entries[kCapacity - 1].next = kEnd;
        free_ = kCapacity;
    }

    uint8_t* Base() const { return base_; }
    uint32_t FreeBytes() const { return free_ * kChunk; }
    uint32_t PayloadBytes() const { return payload_; }
    uint32_t Fragmented() const { return fragmented_; }
    bool Empty() const { return free_ == kCapacity; }

    uint8_t* Store(const uint8_t* src, uint32_t size) {
        if (!src || !size || size > kMaxPayload || size > FreeBytes()) return nullptr;
        const auto n = Chunks(size);
        Chain chain;
        auto next = head_;
        bool linear = true;
        for (uint32_t i = 0; i < n; ++i) {
            if (next >= kCapacity || links_->entries[next].owner != kFree) return nullptr;
            chain[i] = next;
            linear &= next == head_ + i;
            next = links_->entries[next].next;
        }
        const auto first = head_;
        head_ = next;
        free_ -= n;
        payload_ += size;
        links_->entries[first].owner = static_cast<uint16_t>(size);
        for (uint32_t i = 1; i < n; ++i)
            links_->entries[chain[i]].owner = kMember | first;
        if (linear) {
            links_->entries[first].next = kLinear;
            std::memcpy(Address(first), src, size);
        } else {
            ++fragmented_;
            links_->entries[chain[n - 1]].next = kEnd;
            CopyRuns<true>(chain, n, size, src, nullptr);
        }
        return Address(first);
    }

    // The caller already owns a decompressor and its scratch. A null result
    // preserves the original packed slot for the regular error path.
    const uint8_t* Read(const uint8_t* ptr, uint32_t size, uint8_t* scratch, size_t capacity) const {
        uint16_t first;
        if (!Find(ptr, size, first)) return nullptr;
        if (links_->entries[first].next == kLinear)
            return Linear(first, Chunks(size)) ? ptr : nullptr;
        Chain chain;
        const auto n = Chunks(size);
        if (!scratch || size > capacity || !Trace(first, n, chain)) return nullptr;
        CopyRuns<false>(chain, n, size, nullptr, scratch);
        return scratch;
    }

    bool Release(const uint8_t* ptr, uint32_t size) {
        uint16_t first;
        if (!Find(ptr, size, first)) return false;
        const auto n = Chunks(size);
        Chain chain;
        if (links_->entries[first].next == kLinear) {
            if (!Linear(first, n)) return false;
            for (uint32_t i = 0; i < n; ++i) chain[i] = static_cast<uint16_t>(first + i);
        } else {
            if (!Trace(first, n, chain)) return false;
            --fragmented_;
        }
        for (uint32_t i = n; i-- != 0;) {
            links_->entries[chain[i]] = {head_, kFree};
            head_ = chain[i];
        }
        free_ += n;
        payload_ -= size;
        return true;
    }

private:
    // The head stores the exact length. Continuations identify their head so
    // a malformed chain cannot return another unit's payload or free its space.
    static constexpr uint16_t kMember = 0xf000, kFree = 0xffff;
    static constexpr uint16_t kLinear = 0xfffe, kEnd = 0xffff;
    static_assert(kCapacity < 0xfff && kMaxPayload < kMember);
    struct Entry { uint16_t next, owner; };
    struct Table { Entry entries[kCapacity]; };
    static_assert(sizeof(Table) <= kMetadata);
    using Chain = uint16_t[kMaxPayload / kChunk];
    static uint32_t Chunks(uint32_t size) { return (size + kChunk - 1) / kChunk; }
    uint8_t* Address(uint16_t i) const { return base_ + kMetadata + i * kChunk; }
    bool Find(const uint8_t* ptr, uint32_t size, uint16_t& first) const {
        if (!base_ || !ptr || !size || size > kMaxPayload) return false;
        const auto offset = reinterpret_cast<uintptr_t>(ptr) - reinterpret_cast<uintptr_t>(Address(0));
        if (offset >= kCapacity * kChunk || offset % kChunk) return false;
        first = static_cast<uint16_t>(offset / kChunk);
        return links_->entries[first].owner == size;
    }
    bool Linear(uint16_t first, uint32_t n) const {
        if (first + n > kCapacity) return false;
        for (uint32_t i = 1; i < n; ++i)
            if (links_->entries[first + i].owner != (kMember | first)) return false;
        return true;
    }
    bool Trace(uint16_t first, uint32_t n, Chain& chain) const {
        chain[0] = first;
        for (uint32_t i = 1; i < n; ++i) {
            const auto next = links_->entries[chain[i - 1]].next;
            if (next >= kCapacity || links_->entries[next].owner != (kMember | first)) return false;
            chain[i] = next;
        }
        return links_->entries[chain[n - 1]].next == kEnd;
    }
    template <bool store>
    void CopyRuns(const Chain& chain, uint32_t n, uint32_t size,
                  const uint8_t* src, uint8_t* dst) const {
        for (uint32_t i = 0; i < n;) {
            const uint32_t begin = i++;
            while (i < n && chain[i] == chain[begin] + i - begin) ++i;
            const auto offset = begin * kChunk;
            const auto bytes = (i == n ? size : i * kChunk) - offset;
            auto* p = Address(chain[begin]);
            if constexpr (store) std::memcpy(p, src + offset, bytes);
            else std::memcpy(dst + offset, p, bytes);
        }
    }
    uint8_t* base_ = nullptr;
    Table* links_ = nullptr;
    uint16_t head_ = 0;
    uint32_t free_ = 0, payload_ = 0, fragmented_ = 0;
};

} // namespace mariachii::memory
