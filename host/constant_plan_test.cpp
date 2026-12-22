// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: MIT
#include "gpu/constant_plan.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>

namespace {
using namespace mariachii::gpu;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed at %d\n", __LINE__); std::abort(); } } while (0)

struct Shader {
    uint32_t cbuf_need_mask[3]{1, 2, 0};
    uint32_t cbuf_need_sizes[3][18]{};
};

void Bind(DrawFrameArenas& arenas, DrawResources& dr, uint32_t owner_draw) {
    std::memset(static_cast<void*>(&dr), 0, sizeof(dr));
    DrawCbufBlock* blk = arenas.AllocCbufBlock(2u, owner_draw);
    blk->guest_mask[0] = 1u;
    blk->guest_mask[1] = 2u;
    blk->guest_mask[2] = 0u;
    blk->valid_mask[0] = blk->valid_mask[1] = blk->valid_mask[2] = 0u;
    blk->present_mask[0] = 1u;
    blk->present_mask[1] = 2u;
    blk->present_mask[2] = 0u;
    blk->stage_off[0] = 0u;
    blk->stage_off[1] = 1u;
    blk->stage_off[2] = 2u;
    auto* e = blk->Entries();
    e[0] = {0x180000ull, 0ull, 1024u, 0u, 0u, 0u, 0u};
    e[1] = {0x180000ull, 0ull, 1024u, 1u, 1u, 0u, 0u};
    dr.cbufs = blk;
}
} // namespace

int main() {
    Shader shader;
    shader.cbuf_need_sizes[0][0] = 1;
    shader.cbuf_need_sizes[1][1] = 257;
    auto plan = std::make_unique<ConstantPlan>();
    DrawFrameArenas arenas;
    arenas.Reserve();
    DrawResources dr[3];
    auto translate = [](uint64_t va, uint32_t bytes) { return bytes <= 256 ? va : 0ull; };
    for (uint32_t round = 0; round < 3; ++round) {
        arenas.Reset();
        plan->Begin();
        for (uint32_t i = 0; i < 3; ++i) {
            Bind(arenas, dr[i], i);
            plan->Append(i, dr[i], 1, &shader, translate);
        }
        CHECK(plan->unique == 2 && plan->count == 6);
        // A later inline overwrite made the first binding immutable on its own.
        dr[0].cbufs->valid_mask[0] = 1u;
        dr[0].cbufs->Entry(0, 0).host_va = 0x1000ull;
        uint8_t bytes[768]{};
        const uint64_t base = 0x12000000u + 4096 * round;
        size_t size = 0;
        auto allocate = [&](uint32_t n, void** ptr, uint64_t* va) {
            CHECK(size + n <= sizeof(bytes));
            *ptr = bytes + size;
            *va = base + size;
            size += n;
            return true;
        };
        auto copy = [&](const ConstantPlan::Slot& slot, uint8_t* dst) {
            CHECK(slot.cpu == (slot.bytes == 256 ? 0x180000u : 0u));
            std::memset(dst, round + 1, slot.bytes);
        };
        CHECK(!plan->Apply(1, 2, dr[1], allocate, copy));
        CHECK(!plan->Apply(3, 1, dr[1], allocate, copy));
        CHECK(size == 0);
        for (uint32_t i = 0; i < 3; ++i) CHECK(plan->Apply(i, 1, dr[i], allocate, copy));
        CHECK(size == sizeof(bytes));
        for (auto b : bytes) CHECK(b == round + 1);
        CHECK(dr[0].CbufGpuVa(0, 0) == 0x1000ull);
        CHECK(dr[0].CbufGpuVa(1, 1) == base && dr[1].CbufGpuVa(1, 1) == base);
        CHECK(dr[1].CbufGpuVa(0, 0) == base + 512 && dr[2].CbufGpuVa(0, 0) == base + 512);
        CHECK(dr[1].CbufSize(0, 0) == 256 && dr[1].CbufSize(1, 1) == 512);
    }
    // Shared DrawCbufBlock: Append plans once for owner_draw, Apply resolves owner once,
    // and non-owner sharing draws observe the resolved block without double allocation.
    {
        arenas.Reset();
        plan->Begin();
        Bind(arenas, dr[0], 0u);
        dr[1] = dr[0]; // shares dr[0].cbufs (owner_draw == 0)
        plan->Append(0u, dr[0], 1, &shader, translate);
        plan->Append(1u, dr[1], 1, &shader, translate);
        CHECK(plan->unique == 2 && plan->count == 2);
        uint8_t bytes[768]{};
        size_t size = 0;
        auto allocate = [&](uint32_t n, void** ptr, uint64_t* va) {
            CHECK(size + n <= sizeof(bytes));
            *ptr = bytes + size;
            *va = 0x20000000ull + size;
            size += n;
            return true;
        };
        auto copy = [&](const ConstantPlan::Slot& slot, uint8_t* dst) {
            std::memset(dst, 0x5A, slot.bytes);
        };
        CHECK(plan->Apply(0u, 1, dr[0], allocate, copy));
        CHECK(plan->Apply(1u, 1, dr[1], allocate, copy));
        CHECK(size == sizeof(bytes));
        CHECK(dr[1].CbufGpuVa(0, 0) == 0x20000000ull && dr[1].CbufGpuVa(1, 1) == 0x20000000ull + 256);
    }
    // Neither a failed reservation nor an unfinished peer should block fallback.
    arenas.Reset();
    plan->epoch = UINT32_MAX;
    plan->Begin();
    Bind(arenas, dr[0], 0u);
    Bind(arenas, dr[1], 1u);
    plan->Append(0, dr[0], 1, &shader, translate);
    plan->Append(1, dr[1], 1, &shader, translate);
    auto fail = [](uint32_t, void**, uint64_t*) { return false; };
    auto forbidden = [](const auto&, uint8_t*) { std::abort(); };
    CHECK(!plan->Apply(0, 1, dr[0], fail, forbidden));
    auto blocked = [&](uint32_t, void**, uint64_t*) {
        std::thread reader([&] { CHECK(!plan->Apply(1, 1, dr[1], fail, forbidden)); });
        reader.join();
        return false;
    };
    CHECK(!plan->Apply(0, 1, dr[0], blocked, forbidden));
    CHECK(!dr[0].CbufValidMask(0) && !dr[1].CbufValidMask(0));
    Bind(arenas, dr[2], 2u);
    plan->count = ConstantPlan::kReferences - 1;
    plan->Append(2, dr[2], 1, &shader, translate);
    CHECK(!plan->Apply(2, 1, dr[2], fail, forbidden));
    CHECK(plan->count == ConstantPlan::kReferences - 1);
    std::puts("constant planning, inline preservation and bounded fallback passed");
}
