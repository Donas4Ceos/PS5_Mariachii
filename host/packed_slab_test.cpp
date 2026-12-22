// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "memory/packed_slab.h"

#include <zstd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace {
using mariachii::memory::PackedSlab;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::abort(); } } while (0)

using Buffer = std::array<uint8_t, PackedSlab::kMaxPayload>;

void Fragmented() {
    std::vector<uint8_t> arena(PackedSlab::kBytes);
    PackedSlab slab;
    slab.Init(arena.data());
    Buffer scratch{};
    std::array<uint8_t, 65536> page{}, restored{};
    std::mt19937 rng(973);
    for (size_t i = 0; i < 47531; ++i) page[i] = static_cast<uint8_t>(rng());
    const auto n = ZSTD_compress(scratch.data(), scratch.size(), page.data(), page.size(), 1);
    CHECK(!ZSTD_isError(n) && n <= scratch.size());
    CHECK(!slab.Store(nullptr, 1) && !slab.Store(scratch.data(), 0));
    CHECK(!slab.Store(scratch.data(), scratch.size() + 1));

    // Fill the entire slab then create isolated holes. No run contains two chunks.
    std::vector<uint8_t*> tiny;
    for (unsigned i = 0; i < PackedSlab::kCapacity; ++i) {
        tiny.push_back(slab.Store(page.data(), 1));
        CHECK(tiny.back());
    }
    CHECK(!slab.FreeBytes() && !slab.Store(page.data(), 1));
    for (size_t i = 0; i < tiny.size(); i += 2) CHECK(slab.Release(tiny[i], 1));
    auto* packed = slab.Store(scratch.data(), n);
    CHECK(packed && slab.Fragmented() == 1);
    CHECK(!slab.Read(packed, n - 1, scratch.data(), scratch.size()));
    CHECK(!slab.Read(packed, n, scratch.data(), n - 1));
    CHECK(!slab.Read(packed + 1, n, scratch.data(), scratch.size()));
    CHECK(!slab.Read(arena.data(), n, scratch.data(), scratch.size()));
    CHECK(!slab.Release(packed, n - 1));

    // Inject an invalid link, a cycle and a link into a different live allocation.
    const auto idx = (packed - tiny.front()) / PackedSlab::kChunk;
    auto* link = arena.data() + 4 * idx;
    uint16_t original;
    std::memcpy(&original, link, sizeof(original));
    const uint16_t invalid[] = {0xfff0, 0xfffe, static_cast<uint16_t>(idx), 1};
    for (auto v : invalid) {
        std::memcpy(link, &v, sizeof(v));
        CHECK(!slab.Read(packed, n, scratch.data(), scratch.size()));
        CHECK(!slab.Release(packed, n));
    }
    std::memcpy(link, &original, sizeof(original));
    std::fill(scratch.begin(), scratch.end(), 0);
    CHECK(slab.Read(packed, n, scratch.data(), scratch.size()) == scratch.data());
    CHECK(ZSTD_decompress(restored.data(), restored.size(), scratch.data(), n) == page.size());
    CHECK(page == restored);

    // Readers own this immutable slot. The single writer churns its neighbors.
    std::atomic<unsigned> ready{};
    std::thread readers[4];
    for (auto& thread : readers) {
        thread = std::thread([&] {
            Buffer local{};
            ++ready;
            while (ready.load() != 5) std::this_thread::yield();
            for (unsigned i = 0; i < 256; ++i) {
                CHECK(slab.Read(packed, n, local.data(), local.size()) == local.data());
                CHECK(local == scratch);
            }
        });
    }
    while (ready.load() != 4) std::this_thread::yield();
    ++ready;
    for (unsigned i = 1; i < tiny.size(); i += 2) {
        CHECK(slab.Release(tiny[i], 1));
        auto* temp = slab.Store(page.data(), 7 * PackedSlab::kChunk - i);
        CHECK(temp && slab.Release(temp, 7 * PackedSlab::kChunk - i));
    }
    for (auto& thread : readers) thread.join();
    CHECK(slab.Release(packed, n));
    CHECK(!slab.Release(packed, n));
    CHECK(slab.Empty() && !slab.Fragmented() && !slab.PayloadBytes());
}

void Churn() {
    std::vector<uint8_t> arena(PackedSlab::kBytes);
    PackedSlab slab;
    slab.Init(arena.data());
    std::mt19937 rng(17003);
    Buffer scratch{}, source{};
    for (auto& byte : source) byte = static_cast<uint8_t>(rng());
    auto* largest = slab.Store(source.data(), source.size());
    CHECK(largest && slab.Read(largest, source.size(), nullptr, 0) == largest);
    CHECK(slab.Release(largest, source.size()));
    struct Allocation { uint8_t* ptr; uint32_t size; uint8_t tag; };
    std::vector<Allocation> live;
    uint32_t payload = 0;
    auto retire = [&] {
        const size_t i = rng() % live.size();
        const auto [ptr, size, tag] = live[i];
        source[0] = tag;
        auto* got = slab.Read(ptr, size, scratch.data(), scratch.size());
        CHECK(got && std::equal(got, got + size, source.data()));
        CHECK(slab.Release(ptr, size));
        payload -= size;
        live[i] = live.back();
        live.pop_back();
    };
    for (unsigned i = 0; i < 8192; ++i) {
        const auto n = static_cast<uint32_t>(1 + rng() % source.size());
        while (slab.FreeBytes() < n) retire();
        source[0] = static_cast<uint8_t>(i);
        auto* ptr = slab.Store(source.data(), n);
        CHECK(ptr);
        live.push_back({ptr, n, source[0]});
        payload += n;
        CHECK(slab.PayloadBytes() == payload);
        const uint32_t used = PackedSlab::kBytes - PackedSlab::kMetadata - slab.FreeBytes();
        CHECK(used >= payload && used - payload < live.size() * PackedSlab::kChunk);
    }
    while (!live.empty()) retire();
    CHECK(slab.Empty() && !slab.Fragmented() && !slab.PayloadBytes());
}
} // namespace

int main() {
    Fragmented();
    Churn();
}
