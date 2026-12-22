// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: MIT
#include "gpu/geometry_residency.h"

#include <array>
#include <cstdio>
#include <memory>
#include <thread>

using namespace mariachii::gpu;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed at %d\n", __LINE__); return 1; } } while (0)

int main() {
    constexpr uint32_t n = 256, stride = 512;
    constexpr uint64_t revision = 7;
    auto p = std::make_unique<GeometryPlan>();
    auto slots = std::make_unique<GeometryResidency::Slot[]>(GeometryResidency::kSlots);
    auto last = std::make_unique<std::atomic<uint32_t>[]>(GeometryResidency::kSlots);
    std::vector<uint8_t> guest(n * stride), ring(n * stride);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t base = i * stride;
        auto& root = p->table[i];
        root.cpu_va = base;
        root.sz = stride;
        root.host_off = UINT64_MAX;
        p->roots.push_back(i);
        auto& e = slots[GeometryResidency::Hash(base)];
        e = {base, stride, base, 0, 0, 0, 0, 0, 0, 0, 12u, 100u};
    }
    GeometryResidency resident;
    auto begin = [&](uint32_t frame, bool tracking = true) {
        resident.Begin({p.get(), slots.get(), last.get(), guest.data(), ring.data(), frame, tracking}, revision);
    };
    auto clean = [](uint64_t, uint64_t) { return false; };
    auto accept = [](uint64_t rev, auto fn) {
        if (rev != revision) return false;
        fn();
        return true;
    };
    begin(101);
    resident.Assist(accept, clean);
    CHECK(resident.Accept(revision) == n && resident.Accept(revision + 1) == 0);
    CHECK(!p->table[1].copied && last[GeometryResidency::Hash(stride)] == 0);
    // A completed writeback invalidates a provisional hit even if none of
    // the sampled words changed. Dirty ranges must be re-read by the owner.
    guest[stride + 40] = 55;
    auto changed = [&](uint64_t addr, uint64_t size) { return addr <= stride && addr + size > stride; };
    resident.Probe(resident.Accept(revision + 1), n, changed);
    CHECK(resident.Publish() == n - 1);
    CHECK(!p->table[1].copied && p->table[2].host_off == 2 * stride);
    CHECK(last[GeometryResidency::Hash(stride)] == 0 && last[GeometryResidency::Hash(2 * stride)] == 101);

    begin(105);
    CHECK(resident.Lookup(p->table[1], clean) == GeometryResidency::kMiss);
    ring[stride + 40] = 55;
    CHECK(resident.Lookup(p->table[1], clean) == GeometryResidency::Hash(stride));
    p->table[1].sz = 128;
    CHECK(resident.Lookup(p->table[1], clean) == GeometryResidency::kMiss);
    p->table[1].sz = stride;
    begin(101, false);
    guest[stride + 41] = 23;
    CHECK(resident.Lookup(p->table[1], clean) == GeometryResidency::kMiss);
    guest[stride + 41] = 0;

    // Stop after the first bounded unit. The renderer owns the remaining
    // ranges only after the producer join.
    begin(102);
    std::thread helper([&] {
        resident.Assist([&](uint64_t rev, auto fn) {
            resident.stop.store(true);
            return accept(rev, fn);
        }, clean);
    });
    helper.join();
    const auto done = resident.Accept(revision);
    CHECK(done > 0 && done < n);
    guest[(n - 1) * stride + 8] = 4;
    std::array<std::thread, 4> workers;
    for (unsigned i = 0; i < workers.size(); ++i) workers[i] = std::thread([&, i] {
        resident.Probe(done + (n - done) * i / 4, done + (n - done) * (i + 1) / 4, clean);
    });
    for (auto& w : workers) w.join();
    for (uint32_t i = 0; i < n; ++i) CHECK((resident.matches[i] == GeometryResidency::kMiss) == (i == n - 1));
    begin(103);
    resident.Assist([](auto, auto) { return false; }, clean);
    CHECK(resident.Accept(revision) == 0);
    return 0;
}
