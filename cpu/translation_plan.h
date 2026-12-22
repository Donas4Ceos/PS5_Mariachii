// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <string>

namespace mariachii::cpu {

// Ordered hints for the normal translator. Only offsets are stored on disk.
// Neither guest instructions nor native code are ever accepted from the file.
class TranslationPlan {
public:
    struct Text {
        uint64_t va;
        size_t bytes;
    };
    static constexpr size_t kMaxRanges = 64;
    static constexpr size_t kMaxEntries = 262144;
    static constexpr size_t kDecodeBytes = 256 * sizeof(uint32_t);

    // The caller supplies immutable executable segments from the loader, before
    // any guest runs. Exclude the tail where the decoder could cross a segment.
    bool Init(const uint8_t* memory, uint64_t base, uint64_t size, const Text* text, size_t n) {
        if (!memory || !text || !n || n > kMaxRanges || !size || size > UINT32_MAX ||
            base > UINT64_MAX - size || observed_) return false;
        num_ranges_ = 0;
        base_ = base;
        size_ = size;
        uint64_t stamp = Mix(kSeed, size);
        for (size_t i = 0; i < n; ++i) {
            const auto& t = text[i];
            if (!t.bytes) continue;
            if (t.va < base || t.va >= base + size || (t.va & 3u) ||
                t.bytes > base + size - t.va) return false;
            stamp = Mix(Mix(stamp, t.va - base), t.bytes);
            stamp = Digest(stamp, memory + t.va, t.bytes);
            if (t.bytes >= kDecodeBytes) ranges_[num_ranges_++] = t;
        }
        if (!num_ranges_) return false;
        identity_ = stamp;
        observed_.reset(new (std::nothrow) uint32_t[kMaxEntries]);
        return observed_ != nullptr;
    }

    bool Eligible(uint64_t pc) const {
        if ((pc & 3u) || pc < base_ || pc - base_ >= size_) return false;
        for (size_t i = 0; i < num_ranges_; ++i) {
            const auto& t = ranges_[i];
            if (pc >= t.va && pc - t.va <= t.bytes - kDecodeBytes) return true;
        }
        return false;
    }

    void Note(uint64_t pc) {
        if (observed_ && count_ < kMaxEntries && Eligible(pc))
            observed_[count_++] = static_cast<uint32_t>(pc - base_);
    }

    size_t Size() const { return prior_count_; }
    size_t Recorded() const { return count_; }
    uint64_t Pc(size_t i) const { return base_ + prior_[i]; }

    bool Load(const char* path) {
        if (!observed_ || !path || prior_count_) return false;
        FILE* file = std::fopen(path, "rb");
        if (!file) return false;
        Header h{};
        bool ok = std::fread(&h, sizeof(h), 1, file) == 1 &&
                  h.format == kFormat && h.identity == identity_ &&
                  h.entries && h.entries <= kMaxEntries;
        if (ok) {
            prior_.reset(new (std::nothrow) uint32_t[h.entries]);
            ok = prior_ && std::fread(prior_.get(), sizeof(uint32_t), h.entries, file) == h.entries &&
                 std::fgetc(file) == EOF && !std::ferror(file) &&
                 h.check == Digest(identity_, prior_.get(), h.entries * sizeof(uint32_t));
        }
        std::fclose(file);
        for (size_t i = 0; ok && i < h.entries; ++i) ok = Eligible(Pc(i));
        if (!ok) { prior_.reset(); return false; }
        prior_count_ = h.entries;
        prior_check_ = h.check;
        return true;
    }

    // Called after execution and presentation have stopped. An interrupted
    // session never replaces a longer, previously validated plan.
    bool Save(const char* path) const {
        if (!path || !observed_ || !count_ || count_ < prior_count_) return false;
        const size_t bytes = count_ * sizeof(uint32_t);
        const uint64_t check = Digest(identity_, observed_.get(), bytes);
        if (count_ == prior_count_ && check == prior_check_) return true;
        const Header h{kFormat, static_cast<uint32_t>(count_), identity_, check};
        const std::string tmp = std::string(path) + ".tmp";
        FILE* file = std::fopen(tmp.c_str(), "wb");
        if (!file) return false;
        const bool ok = std::fwrite(&h, sizeof(h), 1, file) == 1 &&
                        std::fwrite(observed_.get(), 1, bytes, file) == bytes;
        if (std::fclose(file) || !ok || std::rename(tmp.c_str(), path)) {
            std::remove(tmp.c_str());
            return false;
        }
        return true;
    }

private:
    struct Header {
        uint32_t format, entries;
        uint64_t identity, check;
    };
    static constexpr uint32_t kFormat = 0x31504a4du;
    static constexpr uint64_t kSeed = 14695981039346656037ull;
    // Non-cryptographic change detector. Even matching records must pass every
    // range check and are retranslated against the currently loaded program.
    static uint64_t Mix(uint64_t h, uint64_t v) { return (h ^ v) * 1099511628211ull; }
    static uint64_t Digest(uint64_t hash, const void* src, size_t bytes) {
        const auto* p = static_cast<const uint8_t*>(src);
        uint64_t a = hash, b = kSeed;
        while (bytes >= 16u) {
            uint64_t words[2];
            std::memcpy(words, p, sizeof(words));
            a = Mix(a, words[0]);
            b = Mix(b, words[1]);
            p += 16u;
            bytes -= 16u;
        }
        hash = Mix(a, b);
        for (size_t i = 0; i < bytes; ++i) hash = Mix(hash, p[i]);
        return hash;
    }

    Text ranges_[kMaxRanges]{};
    uint64_t base_{}, size_{}, identity_{}, prior_check_{};
    size_t num_ranges_{}, count_{}, prior_count_{};
    std::unique_ptr<uint32_t[]> observed_, prior_;
};

} // namespace mariachii::cpu
