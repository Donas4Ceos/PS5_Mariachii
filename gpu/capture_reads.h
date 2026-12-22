// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace mariachii::gpu {

// One bit per 4 KiB guest CPU page. Created only for a requested capture.
// Concurrent descriptor workers can observe aliases of the same page.
class CaptureReads {
public:
    CaptureReads() : words_(kFastmemBytes / 4096 / 64) {}

    void Observe(uint64_t cpu, uint32_t bytes = 16) {
        if (cpu < 0x100000 || cpu >= kFastmemBytes || !bytes || bytes > kFastmemBytes - cpu) return;
        const uint64_t last = (cpu + bytes - 1) >> 12;
        for (uint64_t p = cpu >> 12; p <= last; ++p) {
            auto* bits = &words_[p >> 6];
            const uint64_t bit = uint64_t{1} << (p & 63);
            if (!(__atomic_load_n(bits, __ATOMIC_RELAXED) & bit))
                __atomic_fetch_or(bits, bit, __ATOMIC_RELAXED);
        }
    }

    // Only the serial uploader records failed images. A retry can expose a
    // larger view of the same address before the guest resumes.
    void MissingTexture(uint64_t va, uint64_t bytes) {
        if (!va || !bytes) return;
        auto& extent = missing_[va];
        if (extent < bytes) extent = bytes;
    }
    const auto& MissingTextures() const { return missing_; }

    // Called only after the worker join. Page identities include the full
    // fastmem address, irrespective of guest GPU virtual address aliases.
    template<class Visitor>
    void Visit(Visitor visit) const {
        for (std::size_t i = 0; i < words_.size(); ++i) {
            for (uint64_t v = words_[i]; v; v &= v - 1)
                visit((uint64_t(i) * 64 + __builtin_ctzll(v)) << 12);
        }
    }

private:
    static constexpr uint64_t kFastmemBytes = 1ull << 38;
    std::vector<uint64_t> words_;
    std::unordered_map<uint64_t, uint64_t> missing_;
};

} // namespace mariachii::gpu
