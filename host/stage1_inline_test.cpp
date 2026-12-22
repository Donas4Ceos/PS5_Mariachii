// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// Exercise inline constant ownership and render-target selection without a renderer.
#include "gpu/parallel_recorder.h"
#include "gpu/stage1_front.h"
#include "gpu/tegra_regs.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <thread>

namespace {
using namespace mariachii::gpu;
constexpr uint32_t base = 0x120000;
constexpr uint64_t ring_base = 0x40000000;
std::array<uint8_t, 128 * 1024> guest{};
std::array<uint8_t, 128 * 1024> ring{};
size_t cursor = 0;

void check(bool ok, int line) {
    if (!ok) {
        std::fprintf(stderr, "stage1 inline check failed at line %d\n", line);
        std::exit(1);
    }
}
#define CHECK(expr) check((expr), __LINE__)

constexpr uint32_t packet(uint32_t method, uint32_t count, uint32_t mode = 1) {
    return (mode << 29) | (count << 16) | method;
}

uint32_t snapshot(const DrawResources& draw, uint32_t stage, uint32_t slot, uint32_t offset) {
    CHECK(draw.CbufValidMask(stage) & (1u << slot));
    CHECK(offset + 4 <= draw.CbufSize(stage, slot));
    const uint64_t start = draw.CbufGpuVa(stage, slot) - ring_base;
    CHECK(start < ring.size() && start + offset + 4 <= ring.size());
    uint32_t word;
    std::memcpy(&word, ring.data() + start + offset, 4);
    return word;
}
} // namespace

// The isolated test links Stage 1 against a CPU bump buffer.
namespace mariachii::gpu {
bool DeviceBumpBuffer::EnsureSparseRangeCommitted(size_t, size_t) { return true; }
void DeviceBumpBuffer::LogOverflow(size_t, size_t, size_t, bool) const {}
void DeviceBumpBuffer::Shutdown() {}
} // namespace mariachii::gpu

int main() {
    DeviceBumpBuffer ubo;
    ubo.InitHostMock(ring.data(), ring_base, ring.size());
    (void)cursor;
    auto fe = std::make_unique<Stage1FrontEnd>();
    fe->Init(&ubo, 256);
    fe->SetGpuVaMapper([](uint64_t address, void*) -> uint8_t* {
        return address >= base && address - base < guest.size() ? guest.data() + address - base : nullptr;
    }, nullptr);
    uint32_t le[6]{};
    Mme64Interpreter::EncodeInsn(le, true, 0, 1, 28, 24, 0x8e4, 5, 1);
    Mme64Interpreter::EncodeInsn(le + 3, false, 0, 24, 24, 24, 0, 0, 0);
    const uint32_t macro[] = {le[2], le[1], le[0], le[5], le[4], le[3]};
    std::array<uint32_t, 256> positions;
    positions.fill(UINT32_MAX);
    positions[0] = 0;
    fe->RestoreGraphicsMacros(macro, 6, positions.data(), positions.size());
    auto send = [&](std::initializer_list<uint32_t> words) {
        fe->ProcessPushbuffer(words.begin(), words.size());
    };
    auto draw = [&]() {
        send({packet(0x35e, 1), 3, packet(0x586, 1), 4, packet(0x585, 1), 0});
    };
    fe->BeginFrame();
    for (uint32_t path = 0; path < 8; ++path) {
        const uint32_t address = base + 256 * path;
        const uint32_t before = 0x4567, after = 0x1234;
        std::memcpy(guest.data() + address - base + 20, &before, 4);
        send({packet(0x8e0, 4), 256, 0, address, 20, packet(0x904, 1), 1, packet(0x924, 1), 0x21});
        const size_t index = fe->Draws().size();
        draw();
        draw();
        const auto& list = fe->DrawResourcesList();
        CHECK(list.size() == index + 2);
        CHECK(!(list[index].CbufValidMask(0) & 1u));
        CHECK(list[index].cbufs != nullptr && list[index].cbufs == list[index + 1].cbufs);
        CHECK(list[index].state != nullptr && list[index].state == list[index + 1].state);
        switch (path) {
        case 0: send({packet(0x8e3, 2), 20, after}); break;
        case 1: send({packet(0x8e4, 2), after, 42}); break;
        case 2: send({packet(0x8e4, 2, 3), after, 42}); break;
        case 3: send({packet(0x8e4, after, 4)}); break;
        case 4: send({packet(0x8e3, 3, 5), 20, after, 42}); break;
        case 5: send({packet(0xe00, 1, 5), after}); break;
        case 6: send({packet(0xe00, after, 4), packet(0x8e3, 1), 24}); break;
        case 7: send({packet(0xe00, 1, 5), after, packet(0x8e3, 1), 24}); break;
        }
        draw();
        CHECK(list.size() == index + 3);
        for (size_t i = index; i < index + 3; ++i) {
            const uint32_t expected = i < index + 2 ? before : after;
            CHECK(snapshot(list[i], 0, 0, 20) == expected);
            CHECK(snapshot(list[i], 1, 2, 20) == expected);
        }
    }
    // A different binding can span a writer already seen earlier this frame.
    const uint32_t writer = base + 0x4000;
    send({packet(0x8e0, 4), 256, 0, writer, 20, packet(0x8e4, 1), 101});
    send({packet(0x8e0, 4), 512, 0, writer - 256, 20, packet(0x904, 1), 1, packet(0x924, 1), 0x21});
    const size_t first = fe->Draws().size();
    draw();
    const auto& list = fe->DrawResourcesList();
    CHECK(list.size() == first + 1 && !(list[first].CbufValidMask(0) & 1u));
    for (uint32_t value : {102u, 103u}) {
        send({packet(0x8e0, 4), 256, 0, writer, 20, packet(0x8e4, 1), value});
        draw();
    }
    CHECK(list.size() == first + 3);
    for (uint32_t i = 0; i < 3; ++i) {
        CHECK(snapshot(list[first + i], 0, 0, 276) == 101 + i);
        CHECK(snapshot(list[first + i], 1, 2, 276) == 101 + i);
    }
    // An immediate reader can also straddle the writer's first page.
    const uint32_t other = base + 0x10000;
    send({packet(0x8e0, 4), 512, 0, other - 256, 276, packet(0x8e4, 1), 501,
          packet(0x904, 1), 1, packet(0x924, 1), 0x21});
    const size_t other_first = fe->Draws().size();
    draw();
    send({packet(0x8e0, 4), 256, 0, other, 20, packet(0x8e4, 1), 502});
    draw();
    CHECK(list.size() == other_first + 2);
    CHECK(snapshot(list[other_first], 0, 0, 276) == 501);
    CHECK(snapshot(list[other_first + 1], 0, 0, 276) == 502);
    CHECK(snapshot(list[other_first], 1, 2, 276) == 501);
    CHECK(snapshot(list[other_first + 1], 1, 2, 276) == 502);
    fe->EndFrame();

    // Check the pass selected by the register write, before the first draw
    // refreshes its state from the full render-target register file.
    fe->BeginFrame();
    constexpr uint32_t color0 = 0x510000, color3 = 0x520000, depth = 0x530000;
    send({packet(0x200, 5), 0, color0, 640, 360, 0xd5,
          packet(0x230, 9), 0, color3, 128, 64, 0xd0, 0, 4, 1024, 2,
          packet(0x270, 5), 0, 0x540000, 32, 16, 0,
          packet(0x48a, 3), 320, 180, 1, packet(0x3f8, 2), 0, depth});
    auto check_pass = [&](uint32_t count, uint64_t a, uint64_t b, uint64_t c, uint32_t srgb) {
        CHECK(!fe->Passes().empty());
        const auto& pass = fe->Passes().back();
        CHECK(pass.rt_count == count && pass.rt_va == a && pass.rt_srgb_mask == srgb);
        CHECK(pass.rt_vas[0] == a && pass.rt_vas[1] == b && pass.rt_vas[2] == c);
        CHECK(pass.zeta_va == depth);
    };
    check_pass(1, color0, 0, 0, 0);
    draw();
    send({packet(0x487, 0x31, 4)}); // Single target mapped to slot 3.
    check_pass(1, color3, 0, 0, 1);
    CHECK(fe->Passes().back().width == 128 && fe->Passes().back().height == 64);
    CHECK(fe->Passes().back().rt_depth == 4 && fe->Passes().back().rt_base_layer == 2);
    CHECK(fe->Passes().back().rt_layer_stride == 4096);
    draw();
    send({packet(0x234, 0, 4)}); // An address with a disabled format is inactive.
    check_pass(1, 0, 0, 0, 0);
    draw();
    send({packet(0x234, 1, 3), 0xd0, packet(0x487, 1), 3 | (7 << 7) | (3 << 10)});
    check_pass(3, color0, 0, color3, 4);
    CHECK(fe->Passes().back().width == 640 && fe->Passes().back().height == 360);
    draw();
    send({packet(0x487, 0x10, 4)}); // Nonzero control with zero color outputs.
    check_pass(1, 0, 0, 0, 0);
    draw();
    CHECK(fe->Passes().back().width == 320 && fe->Passes().back().height == 180);
    fe->EndFrame();
    // The active draw remains mutable. Previous packets stay in the same
    // storage across arena exchange, including the last full batch.
    fe->BeginFrame();
    struct PrefixProbe {
        Stage1FrontEnd::DrawPrefix seen{};
        uint32_t calls = 0;
    } probe;
    fe->SetDrawPrefixCallback([](Stage1FrontEnd::DrawPrefix prefix, void* user) {
        auto& p = *static_cast<PrefixProbe*>(user);
        CHECK(prefix.count == (++p.calls * Stage1FrontEnd::kBatchDraws));
        CHECK(prefix.draws[prefix.count - 1u].vertex_count == 3u);
        CHECK(prefix.passes && prefix.draws[prefix.count - 1].pass_index < prefix.pass_count);
        if (p.seen.count) {
            CHECK(prefix.passes == p.seen.passes);
            CHECK(prefix.draws == p.seen.draws);
            CHECK(prefix.resources == p.seen.resources);
        }
        p.seen = prefix;
    }, &probe);
    for (uint32_t i = 0; i < 2 * Stage1FrontEnd::kBatchDraws; ++i) draw();
    CHECK(probe.calls == 1);
    draw();
    CHECK(probe.calls == 2);
    fe->EndFrame();
    Stage1FrontEnd::FrameArena sealed;
    fe->ExchangeFrame(sealed);
    fe->BeginFrame();
    draw();
    CHECK(probe.seen.draws == sealed.draws.data());
    CHECK(probe.seen.passes == sealed.passes.data());
    CHECK(probe.seen.resources == sealed.resources.data());
    CHECK(fe->Draws().data() != sealed.draws.data());
    CHECK(sealed.draws.size() == probe.seen.count + 1u);
    fe->SetDrawPrefixCallback(nullptr, nullptr);
    fe->EndFrame();
    // Read a report range into the macro FIFO, then write its first four
    // words to guest constants. Exercise split spans and an input crossing
    // the occupancy filter's 256-byte boundary.
    std::array<uint32_t, 15> fifo{};
    for (unsigned i = 0; i < 5; ++i) {
        uint32_t bits[3];
        Mme64Interpreter::EncodeInsn(bits, i == 3, 0, 1, 28, 24, i ? 0x8e4 : 0x158, 5, 1);
        for (int k = 0; k < 3; ++k) fifo[3 * i + k] = bits[2 - k];
    }
    fe->RestoreGraphicsMacros(fifo.data(), fifo.size(), positions.data(), positions.size());
    struct Reports {
        uint32_t count = 0;
        ReleasePoint point = ReleasePoint::Completion;
        bool long_report = false;
    } reports;
    fe->SetSemaphoreCallback([](uint64_t, uint32_t, bool large, ReleasePoint point, void* user) {
        auto& r = *static_cast<Reports*>(user);
        r = {r.count + 1u, point, large};
    }, &reports);
    constexpr uint32_t src = base + 0x80fc, output = base + 0x10000;
    auto expect = [&](uint32_t size, uint32_t b, uint32_t c) {
        send({packet(0x154, 2), 0, src, packet(0x8e0, 4), 256, 0, output, 0,
              packet(0xe00, 1, 5), size, packet(0x8e3, 1), 0});
        uint32_t actual[4]{};
        std::memcpy(actual, guest.data() + output - base, 16);
        CHECK(actual[0] == 81 && actual[1] == b && actual[2] == c && actual[3] == 84);
    };
    constexpr uint32_t raw[] = {81, 82, 83, 84};
    std::memcpy(guest.data() + src - base, raw, sizeof(raw));
    fe->BeginFrame();
    {
        const uint32_t va = base + 0x8200;
        send({packet(4, 4), 0, va, 1, 0x01100002u});
        CHECK(reports.count == 1 && reports.point == ReleasePoint::InputsConsumed && !reports.long_report);
        send({packet(4, 4), 0, va, 2, 0x00100002u});
        CHECK(reports.count == 2 && reports.point == ReleasePoint::InputsConsumed && reports.long_report);
        send({packet(4, 4), 0, va, 3, 0x01000002u});
        CHECK(reports.count == 3 && reports.point == ReleasePoint::Completion && !reports.long_report);
        send({packet(0x6c0, 4), 0, va, 4, 0x1000f014u});
        CHECK(reports.count == 4 && reports.point == ReleasePoint::Completion);
        SemaphoreOrder order;
        CHECK(!order.Defer(ReleasePoint::InputsConsumed, va, false));
        CHECK(order.Defer(ReleasePoint::Completion, va, true));
        CHECK(order.Defer(ReleasePoint::InputsConsumed, va + 0x100c, false));
        CHECK(!order.Defer(ReleasePoint::InputsConsumed, va + 16, false));
        CHECK(order.Defer(ReleasePoint::InputsConsumed, va - 4, true));
        CHECK(order.Defer(ReleasePoint::InputsConsumed, va - 4, false));
        CHECK(order.Defer(ReleasePoint::Completion, 0x1ffcu, true));
        CHECK(order.Defer(ReleasePoint::InputsConsumed, 0x3008u, false));
    }
    expect(4, 82, 83);
    send({packet(0x6c0, 4), 0, src + 4, 123, 1u << 28});
    expect(4, 123, 83);
    fe->SetGpuVaSpanMapper([](uint64_t address, uint64_t* length, void*) -> uint8_t* {
        *length = 3;
        return address >= base && address - base + 3 < guest.size() ? guest.data() + address - base : nullptr;
    }, nullptr);
    send({packet(0x6c0, 4), 0, src + 4, 37, 2u | (21u << 23)});
    expect(4, 0, 0);
    expect(65, 0, 0);
    fe->EndFrame();
    fe->BeginFrame();
    expect(4, 123, 83);
    expect(65, 82, 83);
    fe->EndFrame();

    // DeferredPage 1-KiB bitmask isolation: an inline write to another 1-KiB chunk in the
    // same 64-KiB page must not force an earlier deferred draw to snapshot, whereas an
    // overlapping write to the same 1-KiB chunk must snapshot the pre-write value.
    fe->BeginFrame();
    const uint32_t def_va = base + 0x14000;
    const uint32_t sibling_va = base + 0x16000; // same 64 KiB page, distinct 1 KiB chunk
    const uint32_t v_init = 0xCAFE0001u, v_sib = 0xBEEF0002u, v_over = 0xDEAD0003u;
    std::memcpy(guest.data() + def_va - base + 16, &v_init, 4);
    std::memcpy(guest.data() + sibling_va - base + 16, &v_init, 4);
    send({packet(0x8e0, 4), 256, 0, def_va, 16, packet(0x904, 1), 1, packet(0x924, 1), 0x21});
    draw();
    CHECK(fe->DrawResourcesList().size() == 1 && !(fe->DrawResourcesList()[0].CbufValidMask(0) & 1u));
    // Write to sibling 1 KiB chunk in same 64 KiB page: draw 0 must remain deferred.
    send({packet(0x8e0, 4), 256, 0, sibling_va, 16, packet(0x8e4, 1), v_sib});
    CHECK(!(fe->DrawResourcesList()[0].CbufValidMask(0) & 1u));
    // Now overwrite def_va itself: draw 0 must snapshot v_init, and draw 1 gets v_over.
    send({packet(0x8e0, 4), 256, 0, def_va, 16, packet(0x8e4, 1), v_over});
    draw();
    CHECK(fe->DrawResourcesList().size() == 2);
    CHECK(snapshot(fe->DrawResourcesList()[0], 0, 0, 16) == v_init);
    CHECK(snapshot(fe->DrawResourcesList()[1], 0, 0, 16) == v_over);
    fe->EndFrame();

    // Multi-channel 3D state isolation: a secondary 3D channel initializing its own
    // constant buffers, render target, TIC pool, and subchannel classes must not clobber
    // the primary rendering channel, and I2M writes must mark cbufs inline across re-binds.
    fe->BeginFrame();
    const uint32_t ch1_cb = base + 0x18000;
    const uint32_t ch2_cb = base + 0x18400;
    const uint32_t ch1_val = 0x11223344u, ch2_val = 0xFFFFFFFFu;
    std::memcpy(guest.data() + ch1_cb - base + 0x20, &ch1_val, 4);
    std::memcpy(guest.data() + ch2_cb - base + 0x20, &ch2_val, 4);
    fe->SelectChannel(25);
    send({packet(0x000, 1), 0xC797u,
          packet(0x200, 5), 0, 0x610000u, 640, 360, 0xd5,
          packet(0x55d, 2), 0, 0x710000u,
          packet(0x8e0, 4), 256, 0, ch1_cb, 0,
          packet(0x924, 1), 0x21});
    // Secondary 3D channel binds its own FS cb[2], RT0, TIC pool, and DMA on subch 0.
    fe->SelectChannel(40);
    send({packet(0x000, 1), 0xC7B5u,
          packet(0x200, 5), 0, 0x620000u, 320, 180, 0xd5,
          packet(0x55d, 2), 0, 0x720000u,
          packet(0x8e0, 4), 256, 0, ch2_cb, 0,
          packet(0x924, 1), 0x21});
    // Switch back to primary channel 25 and draw: must retain ch1_cb, RT 0x610000, TIC 0x710000.
    fe->SelectChannel(25);
    draw();
    CHECK(fe->DrawResourcesList().size() == 1);
    CHECK(fe->DrawResourcesList()[0].GuestCbufVa(1, 2) == ch1_cb);
    CHECK(fe->DrawResourcesList()[0].tic_pool_va == 0x710000ull);
    CHECK(!fe->Passes().empty() && fe->Passes().back().rt_va == 0x610000ull);
    // I2M upload to ch1_cb before re-binding FS cb[2] must keep ch1_cb inline (snapshotted on draw).
    const uint32_t i2m_val = 0x55667788u;
    send({packet(0x060, 5), 4, 1, 0, ch1_cb + 0x20, 4,
          packet(0x06c, 1), 1,
          packet(0x06d, 1, 3), i2m_val,
          packet(0x8e0, 4), 256, 0, ch1_cb, 0,
          packet(0x924, 1), 0x21});
    draw();
    CHECK(fe->DrawResourcesList().size() == 2);
    CHECK(snapshot(fe->DrawResourcesList()[1], 1, 2, 0x20) == i2m_val);
    fe->EndFrame();

    // Pitch-linear Maxwell3D RT decoding (tile_mode bit 12), MaxwellDMA CopyBlockLinearToPitch
    // GPU copy emission + layered SW fallback, and Fermi2D src/dst layer + pitch-linear capture.
    fe->BeginFrame();
    fe->SelectChannel(0);
    send({packet(0x000, 1), 0xC797u});
    // RT0: pitch-linear RGBA16F (0xCA, 8 Bpp), regs_[0x202] = 128 byte pitch, height = 184 -> width = 16 px.
    constexpr uint32_t lin_rt = base + 0x1A000;
    send({packet(0x200, 6), 0, lin_rt, 128, 184, 0xCAu, (1u << 12),
          packet(0x487, 1), 1u});
    draw();
    CHECK(!fe->Passes().empty());
    {
        const auto& lp = fe->Passes().back();
        CHECK(lp.rt_va == lin_rt);
        CHECK(lp.width == 16u && lp.height == 184u);
        CHECK(lp.rt_linear_mask == 1u && lp.rt_linear_pitch == 128u);
    }
    // MaxwellDMA CopyBlockLinearToPitch on subchannel 4 (0xC7B5) with depth=3, layer=2, pitch_out=128.
    constexpr uint32_t dma_src = base + 0x1000;
    constexpr uint32_t dma_dst = base + 0x6000;
    // Populate 2-slice CPU block-linear source (16x8, 4 Bpp -> 512 B/slice) with distinct slice bytes.
    std::memset(guest.data() + (dma_src - base), 0x11, 512);
    std::memset(guest.data() + (dma_src - base) + 512, 0x77, 512);
    std::memset(guest.data() + (dma_dst - base), 0x00, 512);
    auto packet_sc = [](uint32_t method, uint32_t count, uint32_t subch, uint32_t mode = 1) {
        return (mode << 29) | (count << 16) | ((subch & 7u) << 13) | method;
    };
    send({packet_sc(0x000, 1, 4), 0xC7B5u,
          packet_sc(0x100, 8, 4), 0, dma_src, 0, dma_dst, 0, 128, 64, 8,
          packet_sc(0x1CA, 6, 4), 0, 64, 8, 2, 1, 0, // block=0(bh=1), sw=64B, sh=8, depth=2, layer=1, origin=(0,0)
          packet_sc(0x0C0, 1, 4), 0x302u});          // xfer=2, dst_pitch=1, multi_line=1
    CHECK(!fe->GpuCopies().empty());
    {
        const auto& gp = fe->GpuCopies().back();
        CHECK(gp.kind == GpuCopyKind::DmaImageToBuffer);
        CHECK(gp.dst_linear == 1u && gp.dst_pitch == 128u);
        CHECK(gp.src_layer == 1u && gp.src_va == dma_src && gp.dst_va == dma_dst);
        CHECK(gp.src_w == 64u && gp.src_h == 8u && gp.sx0 == 0 && gp.sx1 == 64 && gp.sy1 == 8 && gp.bpp == 1u);
        // SW fallback for CPU-resident source must have read slice 1 (0x77), leaving row padding [64..127] zero.
        for (uint32_t y = 0; y < 8u; ++y) {
            for (uint32_t x = 0; x < 64u; ++x) CHECK(guest[(dma_dst - base) + y * 128u + x] == 0x77u);
            for (uint32_t x = 64u; x < 128u; ++x) CHECK(guest[(dma_dst - base) + y * 128u + x] == 0x00u);
        }
    }
    // Fermi2D pitch-linear blit from 2D-array slice 2 on subchannel 3 (0x902D).
    const size_t copies_before_f2d = fe->GpuCopies().size();
    send({packet_sc(0x000, 1, 3), 0x902Du,
          packet_sc(0x080, 10, 3), 0xCAu, 1u, 0u, 1u, 0u, 128u, 10u, 4u, 0u, dma_dst,
          packet_sc(0x08C, 10, 3), 0xCAu, 0u, 0u, 3u, 2u, 0u, 10u, 4u, 0u, dma_src,
          packet_sc(0x223, 1, 3), 0u,
          packet_sc(0x22C, 12, 3), 0u, 0u, 10u, 4u, 0u, 1u, 0u, 1u, 0u, 0u, 0u, 0u});
    CHECK(fe->GpuCopies().size() == copies_before_f2d + 1u);
    {
        const auto& gp = fe->GpuCopies().back();
        CHECK(gp.kind == GpuCopyKind::Fermi2DBlit);
        CHECK(gp.dst_linear == 1u && gp.dst_pitch == 128u);
        CHECK(gp.src_layer == 2u && gp.dst_layer == 0u);
        CHECK(gp.src_rt_fmt == 0xCAu && gp.dst_rt_fmt == 0xCAu);
        CHECK(gp.sx0 == 0 && gp.sx1 == 10 && gp.sy0 == 0 && gp.sy1 == 4);
    }
    fe->EndFrame();

    // Switch 1 Maxwell3D (0xB197) MME32 interpreter + falcon[4] + Maxwell shader VA + QMD v01.07
    {
        fe->BeginFrame();
        fe->SelectChannel(55);
        // Bind Maxwell3D (0xB197) on subch 0 and MaxwellCompute (0xB1C0) on subch 1.
        auto m32_addimm = [](uint32_t rop, bool exit, uint32_t dst, uint32_t sa, int32_t imm) {
            return 1u | (rop << 4) | (exit ? (1u << 7) : 0u) | (dst << 8) | (sa << 11) |
                   ((static_cast<uint32_t>(imm) & 0x3FFFFu) << 14);
        };
        auto m32_alu = [](uint32_t rop, bool exit, uint32_t dst, uint32_t sa, uint32_t sb, uint32_t alu) {
            return 0u | (rop << 4) | (exit ? (1u << 7) : 0u) | (dst << 8) | (sa << 11) | (sb << 14) | (alu << 17);
        };
        auto m32_read = [](uint32_t rop, bool exit, uint32_t dst, uint32_t sa, int32_t imm) {
            return 5u | (rop << 4) | (exit ? (1u << 7) : 0u) | (dst << 8) | (sa << 11) |
                   ((static_cast<uint32_t>(imm) & 0x3FFFFu) << 14);
        };
        auto m32_br = [](bool nz, bool annul, uint32_t sa, int32_t rel_words) {
            return 7u | (nz ? (1u << 4) : 0u) | (annul ? (1u << 5) : 0u) | (sa << 11) |
                   ((static_cast<uint32_t>(rel_words) & 0x3FFFFu) << 14);
        };
        // Macro slot 0 at word 0:
        //   0: R2 = Read(0xD00) [shadow_scratch[0] set by falcon[4]]
        //   1: R3 = FetchParam (params[1])
        //   2: R2 = R2 + R3 (Add)
        //   3: SetMethod(0x35E | (0 << 12)), Send(R2)  [MoveAndSetMethod -> then MoveAndSend]
        //   4: Branch if R1 != 0 to +2 (skip word 6 via delay slot 5)
        //   5 (delay): R4 = R1 + 10
        //   6 (skipped): R4 = 0xDEAD
        //   7 (exit): SetMethod(0xD01), Move -> R5
        //   8 (exit delay): MoveAndSend(R4) -> writes regs_[0xD01] = params[0] + 10!
        const uint32_t mme_prog[] = {
            m32_read(1, false, 2, 0, 0xD00),          // 0: R2 = regs_[0xD00] (1)
            m32_addimm(0, false, 3, 0, 0),            // 1: IgnoreAndFetch -> R3 = params[1] (5)
            m32_alu(1, false, 2, 2, 3, 0),            // 2: R2 = R2 + R3 (6)
            m32_addimm(2, false, 0, 0, 0x35E),        // 3: MoveAndSetMethod(0x35E, inc=0)
            m32_alu(4, false, 0, 2, 0, 0),            // 4: MoveAndSend(R2) -> regs_[0x35E] = 6
            m32_br(true, false, 1, 3),                // 5: if (R1 != 0) branch to 5+3=8 (exec delay 6)
            m32_addimm(1, false, 4, 1, 10),           // 6 (delay): R4 = R1 + 10 (17)
            m32_addimm(1, false, 4, 0, 0x777),        // 7 (skipped)
            m32_addimm(2, true, 0, 0, 0xD01),         // 8 (exit): SetMethod(0xD01)
            m32_alu(4, false, 0, 4, 0, 0),            // 9 (exit delay): Send(R4 = 17) -> regs_[0xD01] = 17
        };
        send({packet(0x000, 1), 0xB197u,
              packet(0x8C4, 1), 0u, // falcon[4] -> shadow_scratch[0] = 1
              packet(0x045, 1), 0u, // instruction_ptr = 0 (1x words in Maxwell3D!)
              packet(0x046, 10, 3), // non-increasing upload of 10 MME32 words
              mme_prog[0], mme_prog[1], mme_prog[2], mme_prog[3], mme_prog[4],
              mme_prog[5], mme_prog[6], mme_prog[7], mme_prog[8], mme_prog[9],
              packet(0x047, 1), 0u, // bind slot 0
              packet(0x048, 1), 0u, // start word 0
              packet(0xE00, 2, 5), 7u, 5u, // call slot 0 with params={7, 5}
              // Program region + Maxwell3D pipeline offsets (VS=0x100, FS=0x200)
              packet(0x582, 2), 0u, 0x200000u,
              packet(0x810, 2), 1u, 0x100u, // VertexB enabled, offset=0x100
              packet(0x850, 2), 1u, 0x200u, // Fragment enabled, offset=0x200
              packet(0x586, 1), 4u,         // DrawBegin(Triangles) -> emits 6 vertices from macro!
              packet(0x585, 1), 0u});
        CHECK(fe->Draws().size() == 1u);
        CHECK(fe->Draws()[0].vertex_count == 6u);
        CHECK(fe->Draws()[0].vs_gpu_va == 0x200100ull);
        CHECK(fe->Draws()[0].fs_gpu_va == 0x200200ull);
        CHECK(fe->DrawResourcesList()[0].is_maxwell_sass);
        // Verify regs_[0xD01] == 17 via a Read-back macro at slot 1 (word 10)
        const uint32_t mme_readback[] = {
            m32_read(1, false, 2, 0, 0xD01),    // 10: R2 = regs_[0xD01] (17)
            m32_addimm(2, true, 0, 0, 0x35E),   // 11 (exit): SetMethod(0x35E)
            m32_alu(4, false, 0, 2, 0, 0),      // 12 (exit delay): Send(17) -> regs_[0x35E] = 17
        };
        send({packet(0x045, 1), 10u,
              packet(0x046, 3, 3), mme_readback[0], mme_readback[1], mme_readback[2],
              packet(0x047, 1), 1u,
              packet(0x048, 1), 10u,
              packet(0xE02, 1, 5), 0u,
              packet(0x586, 1), 4u,
              packet(0x585, 1), 0u});
        CHECK(fe->Draws().size() == 2u);
        CHECK(fe->Draws()[1].vertex_count == 17u);

        // MaxwellCompute (0xB1C0) QMD v01.07 launch on subchannel 1
        constexpr uint32_t qmd_va = base + 0x1C000u;
        uint32_t qmd[64]{};
        qmd[8] = 0x400u;                   // program_start offset
        qmd[12] = 4u;                      // grid_x = 4
        qmd[13] = (3u << 16) | 2u;         // grid_y = 2, grid_z = 3
        qmd[17] = 0x4000u;                 // shared_alloc
        qmd[18] = (32u << 16);             // block_x = 32
        qmd[19] = (1u << 16) | 2u;         // block_y = 2, block_z = 1
        qmd[20] = 0x1u;                    // cbuf 0 enabled
        qmd[29] = base + 0x18000u;         // cb0 addr_lo
        qmd[30] = (256u << 15);            // cb0 size=256, addr_hi=0
        std::memcpy(guest.data() + (qmd_va - base), qmd, sizeof(qmd));
        send({packet_sc(0x000, 1, 1), 0xB1C0u,
              packet_sc(0x582, 2, 1), 0u, 0x300000u, // code_loc
              packet_sc(0x982, 1, 1), 2u,            // tex_cb_index
              packet_sc(0x0AD, 1, 1), qmd_va >> 8,   // launch_desc_loc
              packet_sc(0x0AF, 1, 1), 0u});          // launch (value=0 still fires on Maxwell!)
        CHECK(fe->Computes().size() == 1u);
        CHECK(fe->Computes()[0].is_maxwell_sass);
        CHECK(fe->Computes()[0].code_va == 0x300400ull);
        CHECK(fe->Computes()[0].grid[0] == 4u && fe->Computes()[0].grid[1] == 2u && fe->Computes()[0].grid[2] == 3u);
        CHECK(fe->Computes()[0].block[0] == 32u && fe->Computes()[0].block[1] == 2u && fe->Computes()[0].block[2] == 1u);
        CHECK(fe->Computes()[0].guest_cbuf_va[0] == base + 0x18000u && fe->Computes()[0].cbuf_size[0] == 256u);
        qmd[12] = 0;
        std::memcpy(guest.data() + (qmd_va - base), qmd, sizeof(qmd));
        send({packet_sc(0x0AF, 1, 1), 0u});
        CHECK(fe->Computes().size() == 1u);
        qmd[12] = 7;
        qmd[20] = 0;
        std::memcpy(guest.data() + (qmd_va - base), qmd, sizeof(qmd));
        send({packet_sc(0x0AF, 1, 1), 0u});
        CHECK(fe->Computes().size() == 2u);
        CHECK(fe->Computes()[1].grid[0] == 7u);
        CHECK(fe->Computes()[1].guest_cbuf_va[0] == 0u && fe->Computes()[1].cbuf_size[0] == 0u);
        fe->EndFrame();
    }

    // A readiness hint is consumed exactly once. The pause must preserve
    // an incomplete packet whose payload continues in the next entry.
    {
        fe->BeginFrame();
        fe->SetSubmissionStamp({40, 7, 8, 1});
        std::array<uint32_t, 64> words{}, lengths{};
        lengths.fill(1);
        for (size_t i = 0; i < words.size(); i += 2) {
            words[i] = packet(0x35e, 1);
            words[i + 1] = 3;
        }
        words[30] = 0;
        words[31] = packet(0x35e, 2);
        words[32] = 3;
        words[33] = 4;
        struct Pause {
            Stage1FrontEnd* fe;
            uint32_t seen = 0;
        } pause{fe.get()};
        std::atomic<bool> ready{true};
        Stage1FrontEnd::Progress progress{ready, [](void* p) {
            auto& s = *static_cast<Pause*>(p);
            CHECK(s.fe->CurrentSubmission().seq == 40u);
            CHECK(s.fe->Stats().submits == 32u);
            ++s.seen;
        }, &pause};
        fe->ProcessSubmissionEntries(words.data(), words.size(), lengths.data(), nullptr,
                                     0, lengths.size(), &progress);
        CHECK(!ready.load() && pause.seen == 1u && fe->Stats().submits == 64u);
        CHECK(fe->CurrentSubmission().seq == 40u);
        fe->EndFrame();
    }

    // Channel 40 parks twice, and queues a second submit while blocked. Neither
    // the waking channel nor a later submit may take ownership of its releases.
    {
        fe->BeginFrame();
        struct Trace {
            Stage1FrontEnd* front;
            uint32_t count = 0;
        } trace{fe.get()};
        fe->SetSemaphoreExCallback([](uint64_t, uint32_t value, bool, ReleasePoint,
                                      uint8_t, int32_t channel, void* ctx) {
            auto& t = *static_cast<Trace*>(ctx);
            const auto s = t.front->CurrentSubmission();
            if (channel == 40) {
                CHECK(value == 10u + t.count);
                CHECK(s.syncpt == 2 && s.seq == (value < 12 ? 41u : 42u));
                CHECK(s.before == (value < 12 ? 9u : 11u) && s.after == (value < 12 ? 11u : 12u));
                ++t.count;
            } else {
                CHECK(channel == 25 && s.syncpt == 1 && s.seq == 43);
            }
        }, &trace);
        constexpr uint32_t wake = base + 0x1d000, report = wake + 64;
        fe->SelectChannel(40);
        fe->SetSubmissionStamp({41, 9, 11, 2});
        send({packet(4, 4), 0, wake, 1, 1, packet(4, 4), 0, report, 10, 0x01000002u,
              packet(4, 4), 0, wake, 2, 1, packet(4, 4), 0, report, 11, 0x01000002u});
        CHECK(fe->CurrentChannelParked());
        fe->SetSubmissionStamp({42, 11, 12, 2});
        send({packet(4, 4), 0, report, 12, 0x01000002u});
        CHECK(trace.count == 0);
        fe->SelectChannel(25);
        fe->SetSubmissionStamp({43, 0, 2, 1});
        send({packet(4, 4), 0, wake, 1, 0x01000002u});
        CHECK(trace.count == 1 && fe->HasParkedChannels() && fe->CurrentSubmission().seq == 43);
        send({packet(4, 4), 0, wake, 2, 0x01000002u});
        CHECK(trace.count == 3 && !fe->HasParkedChannels() && fe->CurrentSubmission().seq == 43);
        fe->SetSemaphoreExCallback(nullptr, nullptr);
        fe->EndFrame();
    }
    // A later rebind must not change an earlier, already published draw.
    fe->SelectChannel(48);
    fe->BeginFrame();
    constexpr uint32_t changes = 2 * Stage1FrontEnd::kBatchDraws + 1;
    for (uint32_t i = 0; i < changes; ++i) {
        const uint32_t addr = base + 0x1000 + (i % 32) * 1024;
        send({packet(0x8e0, 4), 256, 0, addr, 0, packet(0x904, 1), 0x11,
              packet(0x924, 1), 0x71, packet(0x8e0, 4), 512, 0, addr + 256, 0,
              packet(0x904, 1), 0x81, packet(0x924, 1), 0x21});
        draw();
    }
    CHECK(list.size() == changes);
    for (uint32_t i = 0; i < changes; ++i) {
        const auto* blk = list[i].cbufs;
        CHECK(blk && blk->owner_draw == i && blk->count == 4);
        CHECK(blk->stage_off[0] == 0 && blk->stage_off[1] == 2 && blk->stage_off[2] == 4);
        const uint32_t addr = base + 0x1000 + (i % 32) * 1024;
        CHECK(blk->Entry(0, 1).guest_va == addr && blk->Entry(0, 1).size == 256);
        CHECK(blk->Entry(0, 8).guest_va == addr + 256 && blk->Entry(0, 8).size == 512);
        CHECK(blk->Entry(1, 2).guest_va == addr + 256 && blk->Entry(1, 2).slot == 2);
        CHECK(blk->Entry(1, 7).guest_va == addr && blk->Entry(1, 7).stage == 1);
    }
    fe->EndFrame();
    // Both an immediate with a continuation and an increment-once packet
    // must deliver two ordered FIFO words, including at entry boundaries.
    {
        auto parser = std::make_unique<Stage1FrontEnd>();
        parser->Init(&ubo, 256);
        parser->SetGpuVaMapper([](uint64_t address, void*) -> uint8_t* {
            return address >= base && address - base < guest.size() ? guest.data() + address - base : nullptr;
        }, nullptr);
        std::array<uint32_t, 6> pair{};
        for (unsigned i = 0; i < 2; ++i) {
            uint32_t bits[3]{};
            Mme64Interpreter::EncodeInsn(bits, i == 0, 0, 1, 28, 24, 0x8e4, 5, 1);
            for (unsigned k = 0; k < 3; ++k) pair[3 * i + k] = bits[2 - k];
        }
        parser->RestoreGraphicsMacros(pair.data(), pair.size(), positions.data(), positions.size());
        const uint32_t address = base + 0x17000;
        const uint32_t setup[] = {packet(0x8e0, 4), 256, 0, address, 0};
        const uint32_t words[] = {packet(0xe00, 17, 4), packet(0xe01, 22, 4),
                                  packet(0xe00, 2, 5), 35, 46, packet(0x8e3, 1), 0};
        for (uint32_t split = 1; split <= 7; ++split) {
            parser->BeginFrame();
            std::memset(guest.data() + address - base, 0, 16);
            parser->ProcessPushbuffer(setup, 5);
            const uint32_t lengths[] = {split, 7u - split};
            parser->ProcessSubmissionEntries(words, 7, lengths, nullptr, 0, split == 7 ? 1 : 2);
            parser->EndFrame();
            CHECK(parser->Stats().macro_calls == 2);
            uint32_t result[4]{};
            std::memcpy(result, guest.data() + address - base, 16);
            CHECK(result[0] == 17 && result[1] == 22 && result[2] == 35 && result[3] == 46);
        }
        // Split a run at every packet boundary and payload word. The last
        // call of each shape has a continuation and must use both words.
        const uint32_t run[] = {
            packet(0xe00, 1, 4), packet(0xe00, 2, 4), packet(0xe00, 3, 4), packet(0xe01, 4, 4),
            packet(0xe00, 1, 5), 5, packet(0xe00, 1, 5), 6, packet(0xe00, 1, 5), 7,
            packet(0xe01, 8, 4), packet(0xe00, 2, 5), 9, 10, packet(0xe00, 2, 5), 11, 12,
            packet(0x8e3, 1), 0};
        constexpr uint32_t wanted[] = {1, 0, 2, 0, 3, 4, 5, 0, 6, 0, 7, 8, 9, 10, 11, 12};
        constexpr uint32_t n = std::size(run);
        for (uint32_t split = 1; split <= n; ++split) {
            parser->BeginFrame();
            std::memset(guest.data() + address - base, 0xff, sizeof(wanted));
            parser->ProcessPushbuffer(setup, std::size(setup));
            const uint32_t lengths[] = {split, n - split};
            parser->ProcessSubmissionEntries(run, n, lengths, nullptr, 0, split == n ? 1 : 2);
            parser->EndFrame();
            CHECK(parser->Stats().macro_calls == 8);
            CHECK(std::memcmp(guest.data() + address - base, wanted, sizeof(wanted)) == 0);
        }
    }
    // Reused DrawResources slots across frames must never retain stale vb_limit_bytes
    // when Stage1 emits a non-indirect draw (has_vb_limits = false). Otherwise a later
    // indexed VB-limit fill that flips has_vb_limits = true leaves stale stream limits
    // active and rejects GPU-written XFB/compute VB aliasing.
    {
        fe->BeginFrame();
        draw();
        CHECK(fe->DrawResourcesList().size() == 1u);
        auto& prev_dr = const_cast<DrawResources&>(fe->DrawResourcesList()[0]);
        prev_dr.has_vb_limits = true;
        for (uint32_t s = 0; s < kMaxVbStreams; ++s) prev_dr.vb_limit_bytes[s] = 8920u + s * 16u;
        fe->EndFrame();

        fe->BeginFrame();
        draw();
        CHECK(fe->DrawResourcesList().size() == 1u);
        const auto& cur_dr = fe->DrawResourcesList()[0];
        CHECK(!cur_dr.has_vb_limits);
        for (uint32_t s = 0; s < kMaxVbStreams; ++s) {
            CHECK(cur_dr.vb_limit_bytes[s] == 0u);
        }
        fe->EndFrame();
    }
    // 2D-array DMA CopyPitchToBlockLinear & CopyBlockLinearToBlockLinear must honor
    // dst_layer / src_layer offsets instead of clobbering layer 0.
    {
        std::vector<uint8_t> guest(128u * 1024u, 0u);
        constexpr uint64_t base = 0x2000000ull;
        constexpr uint64_t src_pitch_va = base + 0x1000ull;
        constexpr uint64_t dst_arr_va = base + 0x4000ull;
        constexpr uint64_t dst_arr2_va = base + 0x8000ull;
        // 16x8, 4 bpp -> 1 GOB (64x8 = 512 bytes per layer), 4 array layers = 2048 bytes.
        constexpr uint32_t w = 16u, h = 8u, bpp = 4u, layer_bytes = 512u;
        for (uint32_t i = 0; i < w * h * bpp; ++i) {
            guest[0x1000u + i] = static_cast<uint8_t>(0x30u + (i & 0x3Fu));
        }
        std::memset(guest.data() + 0x4000u, 0xAA, 4u * layer_bytes);
        std::memset(guest.data() + 0x8000u, 0x55, 4u * layer_bytes);

        auto parser = std::make_unique<Stage1FrontEnd>();
        parser->Init(nullptr, 256);
        parser->SetGpuVaMapper([](uint64_t gva, void* u) -> uint8_t* {
            auto* mem = static_cast<std::vector<uint8_t>*>(u);
            if (gva < base || gva >= base + mem->size()) return nullptr;
            return mem->data() + (gva - base);
        }, &guest);

        auto dma_w = [](uint32_t method, uint32_t count) -> uint32_t {
            return (1u << 29) | (count << 16) | (4u << 13) | (method & 0x1FFFu);
        };
        const uint32_t pb_p2bl[] = {
            dma_w(0x100u, 2u), static_cast<uint32_t>(src_pitch_va >> 32), static_cast<uint32_t>(src_pitch_va),
            dma_w(0x102u, 2u), static_cast<uint32_t>(dst_arr_va >> 32), static_cast<uint32_t>(dst_arr_va),
            dma_w(0x104u, 4u), w * bpp, w * bpp, w * bpp, h,
            dma_w(0x1C3u, 6u), 0u, w * bpp, h, 4u /*dst_depth*/, 2u /*dst_layer*/, 0u /*dx,dy*/,
            dma_w(0xC0u, 1u), (1u << 9) | (1u << 7) | 1u /*multi_line | src_pitch | dst_bl*/,
        };
        parser->BeginFrame();
        parser->ProcessPushbuffer(pb_p2bl, std::size(pb_p2bl));
        parser->EndFrame();

        // Layer 0 and layer 1 must remain untouched (0xAA), layer 2 must be written (not all 0xAA).
        for (uint32_t i = 0; i < 2u * layer_bytes; ++i) {
            CHECK(guest[0x4000u + i] == 0xAAu);
        }
        bool layer2_changed = false;
        for (uint32_t i = 0; i < layer_bytes; ++i) {
            if (guest[0x4000u + 2u * layer_bytes + i] != 0xAAu) { layer2_changed = true; break; }
        }
        CHECK(layer2_changed);
        for (uint32_t i = 0; i < layer_bytes; ++i) {
            CHECK(guest[0x4000u + 3u * layer_bytes + i] == 0xAAu);
        }

        // Now CopyBlockLinearToBlockLinear from dst_arr_va layer 2 -> dst_arr2_va layer 3.
        const uint32_t pb_bl2bl[] = {
            dma_w(0x100u, 2u), static_cast<uint32_t>(dst_arr_va >> 32), static_cast<uint32_t>(dst_arr_va),
            dma_w(0x102u, 2u), static_cast<uint32_t>(dst_arr2_va >> 32), static_cast<uint32_t>(dst_arr2_va),
            dma_w(0x106u, 2u), w * bpp, h,
            dma_w(0x1CAu, 6u), 0u, w * bpp, h, 4u /*src_depth*/, 2u /*src_layer*/, 0u,
            dma_w(0x1C3u, 6u), 0u, w * bpp, h, 4u /*dst_depth*/, 3u /*dst_layer*/, 0u,
            dma_w(0xC0u, 1u), (1u << 9) | 1u /*multi_line | src_bl | dst_bl*/,
        };
        parser->BeginFrame();
        parser->ProcessPushbuffer(pb_bl2bl, std::size(pb_bl2bl));
        parser->EndFrame();

        for (uint32_t i = 0; i < 3u * layer_bytes; ++i) {
            CHECK(guest[0x8000u + i] == 0x55u);
        }
        CHECK(std::memcmp(guest.data() + 0x8000u + 3u * layer_bytes,
                          guest.data() + 0x4000u + 2u * layer_bytes, layer_bytes) == 0);
    }

    // 5-stage tessellation capture (stages 2=TCS & 3=TES, tess_params 0x0C8, patch_vertices 0x373,
    // TCS cbuf bind 0x90C & TES cbuf bind 0x914, inline overwrite isolation, and clean disable).
    {
        fe->BeginFrame();
        fe->SelectChannel(0);
        send({packet(0x000, 1), 0xC797u}); // Ampere 3D class

        // Non-tess draw must keep dr.tess == nullptr (zero fast-path overhead).
        send({packet(0x810, 7), 1u, 0u, 0u, 0u, 0u, 0u, 0x200000u,
              packet(0x850, 7), 1u, 0u, 0u, 0u, 0u, 0u, 0x210000u});
        draw();
        CHECK(fe->DrawResourcesList().size() == 1u);
        CHECK(fe->DrawResourcesList()[0].tess == nullptr);

        // Enable TCS (stage 2 = 0x820) and TES (stage 3 = 0x830), set tess_params & patch_vertices,
        // and bind TCS cb[1] via 0x90C + TES cb[2] via 0x914.
        constexpr uint32_t tcs_cb = base + 0x1C000u;
        constexpr uint32_t tes_cb = base + 0x1C400u;
        constexpr uint32_t tcs_v0 = 0xAA112233u, tcs_v1 = 0xAA445566u;
        constexpr uint32_t tes_v0 = 0xBB778899u, tes_v1 = 0xBBCCDDEEu;
        constexpr uint32_t tess_params = (2u << 8) | (1u << 4) | 2u; // Quads, FracOdd, TrianglesCW
        constexpr uint32_t patch_verts = 4u;
        std::memcpy(guest.data() + (tcs_cb - base) + 16u, &tcs_v0, 4u);
        std::memcpy(guest.data() + (tes_cb - base) + 24u, &tes_v0, 4u);
        send({packet(0x820, 7), 1u, 0u, 0u, 0u, 0u, 0x1u, 0x00220000u, // TCS = 0x100220000
              packet(0x830, 7), 1u, 0u, 0u, 0u, 0u, 0x1u, 0x00230000u, // TES = 0x100230000
              packet(mariachii::gpu::tegra::kM3dTessParams, 1), tess_params,
              packet(mariachii::gpu::tegra::kM3dPatchVertices, 1), patch_verts,
              packet(0x8e0, 4), 256u, 0u, tcs_cb, 0u,
              packet(0x90c, 1), (1u << 4) | 1u, // Bind TCS cb[1]
              packet(0x8e0, 4), 256u, 0u, tes_cb, 0u,
              packet(0x914, 1), (2u << 4) | 1u}); // Bind TES cb[2]
        draw();

        // Inline-overwrite TCS cb[1] and TES cb[2] before a second tess draw.
        send({packet(0x8e0, 4), 256u, 0u, tcs_cb, 16u, packet(0x8e4, 1), tcs_v1,
              packet(0x8e0, 4), 256u, 0u, tes_cb, 24u, packet(0x8e4, 1), tes_v1});
        draw();

        // Disable TCS (stage 2) -> next draw must have dr.tess == nullptr.
        send({packet(0x820, 1), 0u});
        draw();

        const auto& dl = fe->DrawResourcesList();
        CHECK(dl.size() == 4u);
        CHECK(dl[0].tess == nullptr);
        CHECK(dl[1].tess != nullptr);
        CHECK(dl[2].tess != nullptr);
        CHECK(dl[3].tess == nullptr);

        CHECK(dl[1].tess->tcs_gpu_va == 0x100220000ull);
        CHECK(dl[1].tess->tes_gpu_va == 0x100230000ull);
        CHECK(dl[1].tess->tess_params == tess_params);
        CHECK(dl[1].tess->patch_vertices == patch_verts);
        CHECK(dl[1].GuestCbufVa(3u, 1u) == tcs_cb);
        CHECK(dl[1].GuestCbufVa(4u, 2u) == tes_cb);
        CHECK(snapshot(dl[1], 3u, 1u, 16u) == tcs_v0);
        CHECK(snapshot(dl[1], 4u, 2u, 24u) == tes_v0);
        CHECK(snapshot(dl[2], 3u, 1u, 16u) == tcs_v1);
        CHECK(snapshot(dl[2], 4u, 2u, 24u) == tes_v1);
        fe->EndFrame();
    }

    // Mid-pass GPU copy / compute / inline-write pass boundary split (same RT without rewriting RT regs).
    // Regression guard: ForcePassBoundary() must split the pass so post-copy draws run AFTER the copy,
    // while a trailing end-of-frame copy must NOT create a spurious empty trailing pass.
    {
        fe->BeginFrame();
        fe->SelectChannel(0);
        constexpr uint32_t rt_va = base + 0x10000u;
        constexpr uint32_t grab_va = base + 0x14000u;
        send({packet(0x000, 1), 0xC797u,
              packet(0x200, 6), 0u, rt_va, 64u, 64u, 0xD5u, 0u,
              packet(0x487, 1), 1u,
              packet(0x810, 7), 1u, 0u, 0u, 0u, 0u, 0u, 0x200000u,
              packet(0x850, 7), 1u, 0u, 0u, 0u, 0u, 0u, 0x210000u});
        draw(); // PASS[0] draw 0 (before Fermi2D copy)

        // Mid-pass Fermi2DBlit(rt_va -> grab_va) on subchannel 3 WITHOUT rewriting RT0 registers!
        send({packet_sc(0x000, 1, 3), 0x902Du,
              packet_sc(0x080, 10, 3), 0xD5u, 0u, 0u, 1u, 0u, 256u, 64u, 64u, 0u, grab_va,
              packet_sc(0x08C, 10, 3), 0xD5u, 0u, 0u, 1u, 0u, 256u, 64u, 64u, 0u, rt_va,
              packet_sc(0x223, 1, 3), 0u,
              packet_sc(0x22C, 12, 3), 0u, 0u, 64u, 64u, 0u, 1u, 0u, 1u, 0u, 0u, 0u, 0u});
        draw(); // Must split into PASS[1] so Fermi2DBlit (bp=1) runs strictly between draw 0 and draw 1!

        // Trailing end-of-frame Fermi2DBlit with no following draw must NOT spawn an empty PASS[2].
        send({packet_sc(0x22C, 12, 3), 0u, 0u, 64u, 64u, 0u, 1u, 0u, 1u, 0u, 0u, 0u, 0u});
        fe->EndFrame();

        CHECK(fe->Passes().size() == 2u);
        CHECK(fe->Passes()[0].draw_count == 1u);
        CHECK(fe->Passes()[1].draw_count == 1u);
        CHECK(!fe->Passes()[1].clear_on_load);
        CHECK(fe->GpuCopies().size() == 2u);
        CHECK(fe->GpuCopies()[0].kind == GpuCopyKind::Fermi2DBlit);
        CHECK(fe->GpuCopies()[0].before_pass_index == 1u);
        CHECK(fe->GpuCopies()[1].before_pass_index == 2u);
    }

    // Ampere host-channel 0x17..0x1B (SEM_ADDR_LO..SEM_EXECUTE):
    // - RELEASE 32-bit (WFI_DIS -> InputsConsumed, WFI_EN -> Completion, WFI 0x1E + WFI_DIS -> Completion)
    // - RELEASE 64-bit (short 8B & timestamp 16B)
    // - Stale pull_sem_addr_ (0x04/0x05) is NOT clobbered by 0x17..0x1B
    // - REDUCTION (IADD, INC wrap, signed/unsigned IMIN, 64-bit IADD)
    // - ACQ_EQ, ACQ_STRICT_GEQ, ACQ_CIRC_GEQ (wraparound), ACQ_AND, ACQ_NOR + mid-packet pause
    // - Legacy Maxwell3D (0xB197) 0x1B still uses pull_sem_addr_ + value
    {
        auto parser = std::make_unique<Stage1FrontEnd>();
        parser->Init(&ubo, 256);
        parser->SetGpuVaMapper([](uint64_t address, void*) -> uint8_t* {
            return address >= base && address - base < guest.size() ? guest.data() + address - base : nullptr;
        }, nullptr);
        auto psend = [&](std::initializer_list<uint32_t> words) {
            parser->ProcessPushbuffer(words.begin(), words.size());
        };
        auto packet_sc = [](uint32_t method, uint32_t count, uint32_t subch, uint32_t mode = 1) {
            return (mode << 29) | (count << 16) | ((subch & 7u) << 13) | method;
        };
        auto read_u32 = [&](uint32_t va) -> uint32_t {
            uint32_t v = 0;
            std::memcpy(&v, guest.data() + (va - base), 4);
            return v;
        };
        auto read_u64 = [&](uint32_t va) -> uint64_t {
            uint64_t v = 0;
            std::memcpy(&v, guest.data() + (va - base), 8);
            return v;
        };
        auto write_u32 = [&](uint32_t va, uint32_t v) {
            std::memcpy(guest.data() + (va - base), &v, 4);
        };
        auto write_u64 = [&](uint32_t va, uint64_t v) {
            std::memcpy(guest.data() + (va - base), &v, 8);
        };

        constexpr uint32_t pull_va = base + 0x1D000u;
        constexpr uint32_t amp_va  = base + 0x1D040u;
        constexpr uint32_t amp64_va = base + 0x1D080u;
        constexpr uint32_t red_va  = base + 0x1D0C0u;
        constexpr uint32_t acq_va  = base + 0x1D100u;
        constexpr uint32_t post_va = base + 0x1D140u;
        std::memset(guest.data() + (pull_va - base), 0, 0x200u);

        // 1) ReleasePoint tagging & pull_sem_addr_ isolation
        struct CbRec {
            uint64_t addr = 0;
            uint32_t payload = 0;
            bool long_rep = false;
            ReleasePoint point = ReleasePoint::Completion;
            uint32_t count = 0;
        } rec{};
        parser->SetSemaphoreCallback([](uint64_t a, uint32_t p, bool lr, ReleasePoint pt, void* u) {
            auto& r = *static_cast<CbRec*>(u);
            r.addr = a;
            r.payload = p;
            r.long_rep = lr;
            r.point = pt;
            ++r.count;
            if (a >= base && a - base + (lr ? 16u : 4u) <= guest.size()) {
                if (lr) {
                    const uint64_t rep[2] = {static_cast<uint64_t>(p), 0x1122334455667788ull};
                    std::memcpy(guest.data() + (a - base), rep, 16);
                } else {
                    std::memcpy(guest.data() + (a - base), &p, 4);
                }
            }
        }, &rec);

        parser->BeginFrame();
        parser->SelectChannel(10);
        psend({packet(0x000, 1), 0xC797u,
               // Prime legacy pull_sem_addr_ to pull_va (must NOT be clobbered by 0x17..0x1B!)
               packet(0x004, 3), 0u, pull_va, 0xAAAA1111u,
               // Ampere SEM_EXECUTE RELEASE with bit 20 = 0 (RELEASE_WFI_DIS -> InputsConsumed)
               packet(0x017, 5), amp_va, 0u, 0x12345678u, 0u, 1u});
        CHECK(rec.count == 1u && rec.addr == amp_va && rec.payload == 0x12345678u);
        CHECK(!rec.long_rep && rec.point == ReleasePoint::InputsConsumed);
        CHECK(read_u32(pull_va) == 0u); // stale pull_sem_addr_ untouched!

        // Ampere SEM_EXECUTE RELEASE with bit 20 = 1 (RELEASE_WFI_EN -> Completion) + bit 25 (timestamp)
        psend({packet(0x019, 1), 0x22334455u,
               packet(0x01B, 1), 1u | (1u << 20) | (1u << 25)});
        CHECK(rec.count == 2u && rec.addr == amp_va && rec.payload == 0x22334455u);
        CHECK(rec.long_rep && rec.point == ReleasePoint::Completion);

        // Preceding WFI (0x1E) upgrades subsequent 0x1B(bit 20 = 0) to Completion
        psend({packet(0x01E, 1), 0u,
               packet(0x019, 1), 0x33445566u,
               packet(0x01B, 1), 1u});
        CHECK(rec.count == 3u && rec.payload == 0x33445566u && rec.point == ReleasePoint::Completion);

        // Legacy SEMAPHORED (0x07) still targets intact pull_sem_addr_ == pull_va
        psend({packet(0x007, 1), 0x01000002u});
        CHECK(rec.count == 4u && rec.addr == pull_va && rec.payload == 0xAAAA1111u);
        CHECK(read_u32(pull_va) == 0xAAAA1111u);

        // 2) 64-bit payload release (short 8B and timestamp 16B)
        psend({packet(0x017, 5), amp64_va, 0u, 0x89ABCDEFu, 0x01234567u, 1u | (1u << 24)});
        CHECK(read_u64(amp64_va) == 0x0123456789ABCDEFull);
        CHECK(rec.point == ReleasePoint::InputsConsumed);
        psend({packet(0x019, 3), 0xFEDCBA98u, 0x76543210u, 1u | (1u << 20) | (1u << 24) | (1u << 25)});
        CHECK(read_u64(amp64_va) == 0x76543210FEDCBA98ull);
        CHECK(read_u64(amp64_va + 8u) == 0x1122334455667788ull);

        // 3) Ampere SEM_EXECUTE REDUCTION (op=6): host ops 5=IADD, 6=INC, 0=IMIN (bit31: 0=signed, 1=unsigned)
        write_u32(red_va, 10u);
        psend({packet(0x017, 5), red_va, 0u, 7u, 0u, 6u | (5u << 27) | (1u << 31)}); // IADD: 10 + 7 = 17
        CHECK(read_u32(red_va) == 17u);
        psend({packet(0x019, 3), 18u, 0u, 6u | (6u << 27) | (1u << 31)}); // INC(limit=18): 17 -> 18
        CHECK(read_u32(red_va) == 18u);
        psend({packet(0x019, 3), 18u, 0u, 6u | (6u << 27) | (1u << 31)}); // INC(limit=18): 18 >= 18 -> 0
        CHECK(read_u32(red_va) == 0u);
        // Signed vs Unsigned IMIN(0xFFFFFFFF, 1)
        psend({packet(0x019, 3), 0xFFFFFFFFu, 0u, 1u}); // seed red_va = 0xFFFFFFFF (-1 signed)
        psend({packet(0x019, 3), 1u, 0u, 6u | (0u << 27) | (0u << 31)}); // signed IMIN(-1, 1) = -1 (0xFFFFFFFF)
        CHECK(read_u32(red_va) == 0xFFFFFFFFu);
        psend({packet(0x019, 3), 1u, 0u, 6u | (0u << 27) | (1u << 31)}); // unsigned IMIN(0xFFFFFFFF, 1) = 1
        CHECK(read_u32(red_va) == 1u);
        // 64-bit IADD reduction
        write_u64(amp64_va, 0x00000000FFFFFFFEull);
        psend({packet(0x017, 5), amp64_va, 0u, 0xFFFFFFFEu, 0u, 1u | (1u << 24)});
        psend({packet(0x019, 3), 5u, 0u, 6u | (1u << 24) | (5u << 27) | (1u << 31)});
        CHECK(read_u64(amp64_va) == 0x0000000100000003ull);

        // 4) Ampere SEM_EXECUTE acquires: ACQ_EQ (0), ACQ_CIRC_GEQ (3), ACQ_AND (4), ACQ_NOR (5) + mid-packet pause
        write_u32(acq_va, 0u);
        write_u32(post_va, 0u);
        parser->SelectChannel(11);
        // Increasing packet with ACQ_EQ(5) at word 4 followed immediately by another method write!
        psend({packet(0x017, 5), acq_va, 0u, 5u, 0u, 0u,
               packet(0x017, 5), post_va, 0u, 0x777u, 0u, 1u});
        CHECK(parser->CurrentChannelParked());
        CHECK(read_u32(post_va) == 0u);
        // Producer channel 10 releases acq_va = 5 -> wakes channel 11!
        parser->SelectChannel(10);
        psend({packet(0x017, 5), acq_va, 0u, 5u, 0u, 1u});
        CHECK(!parser->HasParkedChannels());
        CHECK(read_u32(post_va) == 0x777u);

        // ACQ_CIRC_GEQ wraparound: seed acq_va = 0xFFFFFFFE, wait for 0x00000002 -> int32(0xFFFFFFFE - 2) = -4 < 0 (parks!)
        parser->SelectChannel(10);
        psend({packet(0x017, 5), acq_va, 0u, 0xFFFFFFFEu, 0u, 1u});
        parser->SelectChannel(11);
        // Also test mid-packet mode==3 pause on 0x1B: word 0 is ACQ_CIRC_GEQ (parks!), word 1 is RELEASE!
        psend({packet(0x017, 4), acq_va, 0u, 2u, 0u,
               packet(0x01B, 2, 3), 3u /*ACQ_CIRC_GEQ*/, 1u /*RELEASE*/});
        CHECK(parser->CurrentChannelParked());
        CHECK(read_u32(acq_va) == 0xFFFFFFFEu);
        // Advance acq_va to 3 (wrapped past 0 -> int32(3 - 2) = +1 >= 0 -> wakes & runs word 1 RELEASE=2!)
        parser->SelectChannel(10);
        psend({packet(0x017, 5), acq_va, 0u, 3u, 0u, 1u});
        CHECK(!parser->HasParkedChannels());
        CHECK(read_u32(acq_va) == 2u);

        // ACQ_NOR (op=5): waits until (cur & mask) == 0
        parser->SelectChannel(10);
        psend({packet(0x017, 5), acq_va, 0u, 0x0Fu, 0u, 1u});
        parser->SelectChannel(11);
        psend({packet(0x017, 5), acq_va, 0u, 0x04u, 0u, 5u, // (0x0F & 0x04) != 0 -> parks!
               packet(0x017, 5), post_va, 0u, 0x888u, 0u, 1u});
        CHECK(parser->CurrentChannelParked());
        CHECK(read_u32(post_va) == 0x777u);
        parser->SelectChannel(10);
        psend({packet(0x017, 5), acq_va, 0u, 0x0Bu, 0u, 1u}); // bit 2 cleared -> (0x0B & 0x04) == 0 -> wakes!
        CHECK(!parser->HasParkedChannels());
        CHECK(read_u32(post_va) == 0x888u);

        // 5) Legacy Maxwell3D (0xB197) 0x1B must preserve legacy SemaphoreRelease(pull_sem_addr_, value)
        parser->SelectChannel(12);
        psend({packet(0x000, 1), 0xB197u,
               packet(0x004, 2), 0u, pull_va,
               packet(0x01B, 1), 0x55AA55AAu});
        CHECK(read_u32(pull_va) == 0x55AA55AAu);

        // 6) 0x6C3 SET_REPORT_SEMAPHORE_D REDUCTION_ENABLE (bit 3) on both 3D (subch 0) and Compute (subch 1)
        constexpr uint32_t red3d_va = base + 0x1D0C4u;
        parser->SelectChannel(10);
        write_u32(red3d_va, 20u);
        // 3D: RED_ADD (op=0, bits 11:9=0), bit 3=1, bit 28=1 (one-word); upper junk bits above bit 24 masked off!
        psend({packet(0x6C0, 4), 0xFE000000u /*hi bits >24 must be masked*/, red3d_va, 5u,
               (1u << 28) | (1u << 3) | (0u << 9)});
        CHECK(read_u32(red3d_va) == 25u);
        // 3D: RED_INC (op=3, bits 11:9=3) -> 25 < 26 -> 26, then 26 >= 26 -> 0
        psend({packet(0x6C0, 4), 0u, red3d_va, 26u, (1u << 28) | (1u << 3) | (3u << 9)});
        CHECK(read_u32(red3d_va) == 26u);
        psend({packet(0x6C0, 4), 0u, red3d_va, 26u, (1u << 28) | (1u << 3) | (3u << 9)});
        CHECK(read_u32(red3d_va) == 0u);
        // Compute (subch 1): RED_ADD (op=0) + RED_INC (op=3)
        psend({packet_sc(0x000, 1, 1), 0xC7C0u,
               packet_sc(0x6C0, 4, 1), 0u, red3d_va, 9u, (1u << 28) | (1u << 3) | (0u << 9)});
        CHECK(read_u32(red3d_va) == 9u);
        psend({packet_sc(0x6C0, 4, 1), 0u, red3d_va, 10u, (1u << 28) | (1u << 3) | (3u << 9)});
        CHECK(read_u32(red3d_va) == 10u);

        // 7) DMA_COPY 0xC0 semaphore reduction (bit 19=1, bits 17:14=host op, bit 18=0 signed / 1 unsigned)
        psend({packet_sc(0x000, 1, 4), 0xC7B5u,
               packet_sc(0x090, 3, 4), 0u, red3d_va, 6u,
               // sem_type=1 (bits 4:3=1), reduction_enable (bit 19=1), IADD (5 << 14), unsigned (1 << 18)
               packet_sc(0x0C0, 1, 4), (1u << 3) | (1u << 19) | (5u << 14) | (1u << 18)});
        CHECK(read_u32(red3d_va) == 16u);
        // DMA INC (6 << 14) wrapping at limit 16 -> 0
        psend({packet_sc(0x092, 1, 4), 16u,
               packet_sc(0x0C0, 1, 4), (1u << 3) | (1u << 19) | (6u << 14) | (1u << 18)});
        CHECK(read_u32(red3d_va) == 0u);
        // DMA signed IMIN(0xFFFFFFFF, 2) -> 0xFFFFFFFF (bit 18 = 0 SIGNED)
        psend({packet_sc(0x092, 1, 4), 0xFFFFFFFFu,
               packet_sc(0x0C0, 1, 4), (1u << 3)}); // plain release = 0xFFFFFFFF
        psend({packet_sc(0x092, 1, 4), 2u,
               packet_sc(0x0C0, 1, 4), (1u << 3) | (1u << 19) | (0u << 14) | (0u << 18)});
        CHECK(read_u32(red3d_va) == 0xFFFFFFFFu);

        parser->EndFrame();

        // 8) EndFrame() must preserve rem_words_ across offscreen flush boundaries!
        parser->BeginFrame();
        parser->SelectChannel(10);
        // Send header + 1st word of a 2-word increasing packet for 0x35D (vertex_first) & 0x35E (vertex_count=9)
        psend({packet(0x35D, 2), 0u});
        parser->EndFrame(); // offscreen flush mid-packet!
        parser->BeginFrame();
        // Send the 2nd payload word (9u) followed by DrawBegin/DrawEnd; must emit vertex_count == 9!
        psend({9u, packet(0x586, 1), 4u, packet(0x585, 1), 0u});
        CHECK(parser->Draws().size() == 1u);
        CHECK(parser->Draws()[0].vertex_count == 9u);
        parser->EndFrame();

        // 9) subch0_m3d must NOT hijack 0xC7C0 compute bound on subchannel 0!
        constexpr uint32_t red_c0_va = base + 0x1D0C8u;
        parser->BeginFrame();
        parser->SelectChannel(13);
        write_u32(red_c0_va, 40u);
        constexpr uint32_t qmd0_va = base + 0x1D200u;
        uint32_t qmd0[64]{};
        qmd0[12] = 2u;                  // grid_x = 2
        qmd0[13] = 3u;                  // grid_y = 3
        qmd0[14] = 1u;                  // grid_z = 1
        qmd0[18] = (64u << 16);         // block_x = 64
        qmd0[19] = (1u << 16) | 1u;     // block_y = 1, block_z = 1
        qmd0[48] = 0x00400000u;         // SM86 program_address_lo
        qmd0[49] = 0u;                  // SM86 program_address_hi
        std::memcpy(guest.data() + (qmd0_va - base), qmd0, sizeof(qmd0));
        // Bind Ampere Compute (0xC7C0) on subchannel 0, launch QMD via 0xAD/0xAF, and fire compute 0x6C3 ADD!
        psend({packet(0x000, 1), 0xC7C0u,
               packet(0x0AD, 1), qmd0_va >> 8,
               packet(0x0AF, 1), 2u,
               packet(0x6C0, 4), 0u, red_c0_va, 7u, (1u << 28) | (1u << 3) | (0u << 9)});
        CHECK(parser->Draws().empty());
        CHECK(parser->Computes().size() == 1u);
        CHECK(parser->Computes()[0].grid[0] == 2u && parser->Computes()[0].grid[1] == 3u);
        CHECK(parser->Computes()[0].code_va == 0x400000ull);
        CHECK(read_u32(red_c0_va) == 47u);
        parser->EndFrame();
    }

    // MSAA 0x574 logical RT dimensions & Fermi2DBlit sample-space rect shift (Msaa4x2, Msaa2x2, Msaa1x1).
    {
        auto parser = std::make_unique<Stage1FrontEnd>();
        parser->Init(&ubo, 256);
        parser->SetGpuVaMapper([](uint64_t address, void*) -> uint8_t* {
            return address >= base && address - base < guest.size() ? guest.data() + address - base : nullptr;
        }, nullptr);
        auto psend = [&](std::initializer_list<uint32_t> words) {
            parser->ProcessPushbuffer(words.begin(), words.size());
        };
        auto packet_sc = [](uint32_t method, uint32_t count, uint32_t subch, uint32_t mode = 1) {
            return (mode << 29) | (count << 16) | ((subch & 7u) << 13) | method;
        };
        auto fbits = [](float f) -> uint32_t {
            uint32_t u = 0;
            std::memcpy(&u, &f, 4);
            return u;
        };
        auto pdraw = [&]() {
            psend({packet(0x35e, 1), 3u, packet(0x586, 1), 4u, packet(0x585, 1), 0u});
        };

        constexpr uint32_t rt_msaa8 = base + 0x10000u;
        constexpr uint32_t rt_msaa4 = base + 0x14000u;
        constexpr uint32_t dst_lin  = base + 0x18000u;

        // 1) Msaa4x2 (0x574 = 3, 8x MSAA: log2_x=2, log2_y=1): 7680x2160 RT + 1920x1080 viewport -> 1920x1080 logical.
        parser->BeginFrame();
        parser->SelectChannel(0);
        psend({packet(0x000, 1), 0xC797u,
               packet(0x280, 5), fbits(960.0f), fbits(540.0f), fbits(1.0f), fbits(960.0f), fbits(540.0f),
               packet(0x574, 1), 3u, // Msaa4x2
               packet(0x200, 6), 0u, rt_msaa8, 7680u, 2160u, 0xD5u, 0u,
               packet(0x487, 1), 1u});
        pdraw();
        CHECK(!parser->Passes().empty());
        CHECK(parser->Passes().back().width == 1920u && parser->Passes().back().height == 1080u);
        // Fermi2DBlit sample-space rect (0,0)-(7680,2160) -> logical (0,0)-(1920,1080).
        psend({packet_sc(0x000, 1, 3), 0x902Du,
               packet_sc(0x080, 10, 3), 0xD5u, 1u, 0u, 1u, 0u, 1920u * 4u, 1920u, 1080u, 0u, dst_lin,
               packet_sc(0x08C, 10, 3), 0xD5u, 0u, 0u, 1u, 0u, 0u, 7680u, 2160u, 0u, rt_msaa8,
               packet_sc(0x223, 1, 3), 0u,
               packet_sc(0x22C, 12, 3), 0u, 0u, 1920u, 1080u, 0u, 4u, 0u, 2u, 0u, 0u, 0u, 0u});
        CHECK(parser->GpuCopies().size() == 1u);
        {
            const auto& gp = parser->GpuCopies().back();
            CHECK(gp.kind == GpuCopyKind::Fermi2DBlit);
            CHECK(gp.src_w == 1920u && gp.src_h == 1080u);
            CHECK(gp.sx0 == 0 && gp.sy0 == 0 && gp.sx1 == 1920 && gp.sy1 == 1080);
            CHECK(gp.dst_w == 1920u && gp.dst_h == 1080u && gp.dx1 == 1920 && gp.dy1 == 1080);
        }

        // 2) Msaa2x2 (0x574 = 2, 4x MSAA: log2_x=1, log2_y=1): 3840x2160 RT -> 1920x1080 logical.
        psend({packet(0x574, 1), 2u, // Msaa2x2
               packet(0x200, 6), 0u, rt_msaa4, 3840u, 2160u, 0xD5u, 0u,
               packet(0x487, 1), 1u});
        pdraw();
        CHECK(parser->Passes().back().width == 1920u && parser->Passes().back().height == 1080u);
        psend({packet_sc(0x08C, 10, 3), 0xD5u, 0u, 0u, 1u, 0u, 0u, 3840u, 2160u, 0u, rt_msaa4,
               packet_sc(0x22C, 12, 3), 0u, 0u, 1920u, 1080u, 0u, 2u, 0u, 2u, 0u, 0u, 0u, 0u});
        CHECK(parser->GpuCopies().size() == 2u);
        {
            const auto& gp = parser->GpuCopies().back();
            CHECK(gp.src_w == 1920u && gp.src_h == 1080u);
            CHECK(gp.sx0 == 0 && gp.sy0 == 0 && gp.sx1 == 1920 && gp.sy1 == 1080);
        }

        // 3) Msaa1x1 (0x574 = 0, 1x MSAA): dimensions and blit rect stay unchanged (also clears prior MSAA entry).
        psend({packet(0x574, 1), 0u, // Msaa1x1
               packet(0x200, 6), 0u, rt_msaa8, 1920u, 1080u, 0xD5u, 0u,
               packet(0x487, 1), 1u});
        pdraw();
        CHECK(parser->Passes().back().width == 1920u && parser->Passes().back().height == 1080u);
        psend({packet_sc(0x08C, 10, 3), 0xD5u, 0u, 0u, 1u, 0u, 0u, 1920u, 1080u, 0u, rt_msaa8,
               packet_sc(0x22C, 12, 3), 0u, 0u, 1920u, 1080u, 0u, 1u, 0u, 1u, 0u, 0u, 0u, 0u});
        CHECK(parser->GpuCopies().size() == 3u);
        {
            const auto& gp = parser->GpuCopies().back();
            CHECK(gp.src_w == 1920u && gp.src_h == 1080u);
            CHECK(gp.sx0 == 0 && gp.sy0 == 0 && gp.sx1 == 1920 && gp.sy1 == 1080);
        }
        parser->EndFrame();
    }

    // In-frame VB/IB overlap pre-snapshot: Draw 0 sees pattern A via vb_presnap_data even after
    // inline I2M (0x6C/0x6D) overwrites the same GVA with pattern B before Draw 1.
    {
        auto parser = std::make_unique<Stage1FrontEnd>();
        parser->Init(&ubo, 256);
        parser->SetGpuVaMapper([](uint64_t address, void*) -> uint8_t* {
            return address >= base && address - base < guest.size() ? guest.data() + address - base : nullptr;
        }, nullptr);
        auto psend = [&](std::initializer_list<uint32_t> words) {
            parser->ProcessPushbuffer(words.begin(), words.size());
        };

        constexpr uint32_t vb_va = base + 0x1E000u;
        constexpr uint32_t kWords = 16u;
        constexpr uint32_t kBytes = kWords * 4u;
        constexpr uint32_t kPatA = 0xA1B2C3D4u;
        constexpr uint32_t kPatB = 0x55667788u;
        for (uint32_t i = 0; i < kWords; ++i) {
            std::memcpy(guest.data() + (vb_va - base) + i * 4u, &kPatA, 4u);
        }

        parser->BeginFrame();
        parser->SelectChannel(0);
        psend({packet(0x000, 1), 0xC797u,
               packet(0x200, 6), 0u, base + 0x10000u, 64u, 64u, 0xD5u, 0u,
               packet(0x487, 1), 1u,
               packet(0x700, 4), (1u << 12) | 16u, 0u, vb_va, 0u,
               packet(0x35e, 1), 4u, packet(0x586, 1), 4u, packet(0x585, 1), 0u}); // Draw 0 (pattern A)

        // Inline linear I2M overwrite of vb_va with pattern B (64 bytes).
        psend({packet(0x060, 5), kBytes, 1u, 0u, vb_va, kBytes,
               packet(0x06c, 1), 1u,
               packet(0x06d, kWords, 3),
               kPatB, kPatB, kPatB, kPatB, kPatB, kPatB, kPatB, kPatB,
               kPatB, kPatB, kPatB, kPatB, kPatB, kPatB, kPatB, kPatB,
               packet(0x35e, 1), 4u, packet(0x586, 1), 4u, packet(0x585, 1), 0u}); // Draw 1 (pattern B)
        parser->EndFrame();

        Stage1FrontEnd::FrameArena sealed;
        parser->ExchangeFrame(sealed);
        CHECK(sealed.resources.size() == 2u);
        const auto& dr0 = sealed.resources[0];
        const auto& dr1 = sealed.resources[1];
        CHECK(dr0.vb_snap != nullptr);
        CHECK((dr0.vb_snap->vb_mask & 1u) != 0u);
        CHECK(dr0.vb_snap->vb_len[0] == kBytes);
        CHECK(dr0.vb_snap->vb_off[0] + kBytes <= sealed.arenas.vb_presnap_data.size());
        for (uint32_t i = 0; i < kWords; ++i) {
            uint32_t snap_w = 0u, guest_w = 0u;
            std::memcpy(&snap_w, sealed.arenas.vb_presnap_data.data() + dr0.vb_snap->vb_off[0] + i * 4u, 4u);
            std::memcpy(&guest_w, guest.data() + (vb_va - base) + i * 4u, 4u);
            CHECK(snap_w == kPatA);
            CHECK(guest_w == kPatB);
        }
        CHECK(dr1.vb_snap == nullptr);
    }

    // SnapshotUnsnapshottedVbRanges() (CPU scratch VB overwrite before InputsConsumed / syncpt advance)
    // and ViewportScaleOffsetEnable (0x64B) propagation + >2048 compute dispatch cap.
    {
        auto parser = std::make_unique<Stage1FrontEnd>();
        parser->Init(&ubo, 256);
        parser->SetGpuVaMapper([](uint64_t address, void*) -> uint8_t* {
            return address >= base && address - base < guest.size() ? guest.data() + address - base : nullptr;
        }, nullptr);
        auto psend = [&](std::initializer_list<uint32_t> words) {
            parser->ProcessPushbuffer(words.begin(), words.size());
        };

        constexpr uint32_t scratch_vb = base + 0x1E800u;
        constexpr uint32_t kWords = 16u;
        constexpr uint32_t kBytes = kWords * 4u;
        constexpr uint32_t kCpuA = 0x11223344u;
        constexpr uint32_t kCpuB = 0x99AABBCCu;
        for (uint32_t i = 0; i < kWords; ++i) {
            std::memcpy(guest.data() + (scratch_vb - base) + i * 4u, &kCpuA, 4u);
        }

        parser->BeginFrame();
        parser->SelectChannel(0);
        psend({packet(0x000, 1), 0xC797u,
               packet(0x200, 6), 0u, base + 0x10000u, 64u, 64u, 0xD5u, 0u,
               packet(0x487, 1), 1u,
               packet(0x700, 4), (1u << 12) | 16u, 0u, scratch_vb, 0u,
               packet(0x64B, 1), 0u, // ViewportScaleOffsetEnable = 0
               packet(0x35e, 1), 4u, packet(0x586, 1), 4u, packet(0x585, 1), 0u}); // Draw 0 (kCpuA, vp_off)

        // Simulate InputsConsumed immediate semaphore release: snapshot before CPU overwrites scratch VB!
        parser->SnapshotUnsnapshottedVbRanges();
        // Second call with no new draws must be a no-op (no double-snapshotting).
        const size_t presnap_sz_after_first = parser->DrawResourcesList().size();
        parser->SnapshotUnsnapshottedVbRanges();
        CHECK(parser->DrawResourcesList().size() == presnap_sz_after_first);

        // Guest CPU overwrites scratch_vb directly in guest RAM (no GPU I2M command!).
        for (uint32_t i = 0; i < kWords; ++i) {
            std::memcpy(guest.data() + (scratch_vb - base) + i * 4u, &kCpuB, 4u);
        }
        psend({packet(0x64B, 1), 1u, // ViewportScaleOffsetEnable = 1
               packet(0x35e, 1), 4u, packet(0x586, 1), 4u, packet(0x585, 1), 0u}); // Draw 1 (kCpuB, vp_on)
        parser->EndFrame();

        Stage1FrontEnd::FrameArena sealed;
        parser->ExchangeFrame(sealed);
        CHECK(sealed.resources.size() == 2u);
        const auto& dr0 = sealed.resources[0];
        const auto& dr1 = sealed.resources[1];
        CHECK(dr0.State().vp_transform_enabled == 0u);
        CHECK(dr1.State().vp_transform_enabled == 1u);
        CHECK(dr0.vb_snap != nullptr);
        CHECK((dr0.vb_snap->vb_mask & 1u) != 0u);
        CHECK(dr0.vb_snap->vb_len[0] == kBytes);
        for (uint32_t i = 0; i < kWords; ++i) {
            uint32_t snap_w = 0u, guest_w = 0u;
            std::memcpy(&snap_w, sealed.arenas.vb_presnap_data.data() + dr0.vb_snap->vb_off[0] + i * 4u, 4u);
            std::memcpy(&guest_w, guest.data() + (scratch_vb - base) + i * 4u, 4u);
            CHECK(snap_w == kCpuA);
            CHECK(guest_w == kCpuB);
        }
        CHECK(dr1.vb_snap == nullptr);
    }

    // Intra-frame TIC/TSC pool snapshotting: overwriting ring slot 0x100 after flush or 0x4CE
    // invalidate must preserve the earlier draw's descriptor while letting the later draw see the new one.
    {
        struct PoolMock {
            std::vector<uint8_t> tic = std::vector<uint8_t>(0x10000u, 0u); // 2048 entries * 32B
            std::vector<uint8_t> tsc = std::vector<uint8_t>(0x10000u, 0u);
            enum : uint64_t { kTicVa = 0x800000u, kTscVa = 0x820000u };
        } pm;
        auto parser = std::make_unique<Stage1FrontEnd>();
        parser->Init(&ubo, 256);
        parser->SetGpuVaMapper([](uint64_t address, void* u) -> uint8_t* {
            auto* m = static_cast<PoolMock*>(u);
            if (address >= PoolMock::kTicVa && address - PoolMock::kTicVa < m->tic.size()) {
                return m->tic.data() + (address - PoolMock::kTicVa);
            }
            if (address >= PoolMock::kTscVa && address - PoolMock::kTscVa < m->tsc.size()) {
                return m->tsc.data() + (address - PoolMock::kTscVa);
            }
            return address >= base && address - base < guest.size() ? guest.data() + address - base : nullptr;
        }, &pm);
        parser->SetGpuVaSpanMapper([](uint64_t address, uint64_t* out_c, void* u) -> uint8_t* {
            auto* m = static_cast<PoolMock*>(u);
            if (address >= PoolMock::kTicVa && address - PoolMock::kTicVa < m->tic.size()) {
                const size_t off = static_cast<size_t>(address - PoolMock::kTicVa);
                if (out_c) *out_c = m->tic.size() - off;
                return m->tic.data() + off;
            }
            if (address >= PoolMock::kTscVa && address - PoolMock::kTscVa < m->tsc.size()) {
                const size_t off = static_cast<size_t>(address - PoolMock::kTscVa);
                if (out_c) *out_c = m->tsc.size() - off;
                return m->tsc.data() + off;
            }
            if (address >= base && address - base < guest.size()) {
                const size_t off = static_cast<size_t>(address - base);
                if (out_c) *out_c = guest.size() - off;
                return guest.data() + off;
            }
            if (out_c) *out_c = 0ull;
            return nullptr;
        }, &pm);
        constexpr uint32_t kSlot = 0x100u;
        uint32_t tic_a[8]{0x11110008u, 0x00100000u, 0x00200001u, 0x00000000u, 0x0000007Fu, 0x0000007Fu, 0, 0};
        uint32_t tic_b[8]{0x22220008u, 0x00300000u, 0x00200002u, 0x00000000u, 0x000000FFu, 0x000000FFu, 0, 0};
        uint32_t tsc_a[8]{0xAAAA0001u, 0x00000011u, 0, 0, 0, 0, 0, 0};
        uint32_t tsc_b[8]{0xBBBB0002u, 0x00000022u, 0, 0, 0, 0, 0, 0};
        std::memcpy(pm.tic.data() + kSlot * 32u, tic_a, 32u);
        std::memcpy(pm.tsc.data() + kSlot * 32u, tsc_a, 32u);

        auto psend = [&](std::initializer_list<uint32_t> words) {
            parser->ProcessPushbuffer(words.begin(), words.size());
        };
        parser->BeginFrame();
        parser->SelectChannel(0);
        psend({packet(0x000, 1), 0xC797u,
               packet(0x200, 6), 0u, base + 0x10000u, 128u, 128u, 0xD5u, 0u,
               packet(0x487, 1), 1u,
               packet(0x557, 3), 0u, static_cast<uint32_t>(PoolMock::kTscVa), 0x3FFu,
               packet(0x55D, 3), 0u, static_cast<uint32_t>(PoolMock::kTicVa), 0x3FFu,
               packet(0x35e, 1), 4u, packet(0x586, 1), 4u, packet(0x585, 1), 0u}); // Draw 0 (Tex A)
        parser->FlushDeferredCbufsNow();
        // Second draw with unchanged pool must deduplicate to the same snapshot id.
        psend({packet(0x35e, 1), 4u, packet(0x586, 1), 4u, packet(0x585, 1), 0u}); // Draw 1 (Tex A, dedup)
        parser->SnapshotUnsnapshottedVbRanges();
        // CPU overwrites slot 0x100 with Tex B / Sampler B after InputsConsumed release.
        std::memcpy(pm.tic.data() + kSlot * 32u, tic_b, 32u);
        std::memcpy(pm.tsc.data() + kSlot * 32u, tsc_b, 32u);
        psend({packet(0x35e, 1), 4u, packet(0x586, 1), 4u, packet(0x585, 1), 0u}); // Draw 2 (Tex B)
        // Mid-batch 0x4CD (TIC header) / 0x4CC (TSC) invalidate must snapshot Tex B before CPU overwrites again.
        psend({packet(0x4CD, 1), 1u, packet(0x4CC, 1), 1u});
        std::memcpy(pm.tic.data() + kSlot * 32u, tic_a, 32u);
        std::memcpy(pm.tsc.data() + kSlot * 32u, tsc_a, 32u);
        psend({packet(0x35e, 1), 4u, packet(0x586, 1), 4u, packet(0x585, 1), 0u}); // Draw 3 (Tex A again)
        parser->EndFrame();

        Stage1FrontEnd::FrameArena sealed;
        parser->ExchangeFrame(sealed);
        CHECK(sealed.resources.size() == 4u);
        const uint16_t s0 = sealed.tic_tsc_snaps.DrawTicSnapId(0u);
        const uint16_t s1 = sealed.tic_tsc_snaps.DrawTicSnapId(1u);
        const uint16_t s2 = sealed.tic_tsc_snaps.DrawTicSnapId(2u);
        const uint16_t s3 = sealed.tic_tsc_snaps.DrawTicSnapId(3u);
        CHECK(s0 != 0u && s1 == s0 && s2 != 0u && s2 != s0 && s3 == s0);
        const uint8_t* p0 = sealed.tic_tsc_snaps.LookupEntry(false, s0, PoolMock::kTicVa, kSlot);
        const uint8_t* p2 = sealed.tic_tsc_snaps.LookupEntry(false, s2, PoolMock::kTicVa, kSlot);
        const uint8_t* p3 = sealed.tic_tsc_snaps.LookupEntry(false, s3, PoolMock::kTicVa, kSlot);
        CHECK(p0 != nullptr && std::memcmp(p0, tic_a, 32u) == 0);
        CHECK(p2 != nullptr && std::memcmp(p2, tic_b, 32u) == 0);
        CHECK(p3 != nullptr && std::memcmp(p3, tic_a, 32u) == 0);

        const uint16_t ts0 = sealed.tic_tsc_snaps.DrawTscSnapId(0u);
        const uint16_t ts2 = sealed.tic_tsc_snaps.DrawTscSnapId(2u);
        CHECK(ts0 != 0u && ts2 != 0u && ts2 != ts0);
        const uint8_t* tp0 = sealed.tic_tsc_snaps.LookupEntry(true, ts0, PoolMock::kTscVa, kSlot);
        const uint8_t* tp2 = sealed.tic_tsc_snaps.LookupEntry(true, ts2, PoolMock::kTscVa, kSlot);
        CHECK(tp0 != nullptr && std::memcmp(tp0, tsc_a, 32u) == 0);
        CHECK(tp2 != nullptr && std::memcmp(tp2, tsc_b, 32u) == 0);
    }
    // Verify kMaxPassesPerFrame >= 2048 and 1100 distinct passes record without truncation.
    {
        static_assert(ParallelRecorder::kMaxPassesPerFrame >= 2048u);
        fe->BeginFrame();
        fe->SelectChannel(0);
        for (uint32_t p = 0; p < 1100u; ++p) {
            const uint32_t rt_va = base + 0x10000u + (p % 64u) * 0x1000u + ((p / 64u) * 0x100u);
            send({packet(0x200, 5), 0u, rt_va, 64u, 64u, 0xD5u,
                  packet(0x487, 1), 1u,
                  packet(0x35e, 1), 3u, packet(0x586, 1), 4u, packet(0x585, 1), 0u});
        }
        fe->EndFrame();
        CHECK(fe->Passes().size() == 1100u);
        CHECK(fe->Passes().back().pass_index == 1099u);
    }
    // Verify MME64 auto-incrementing writes across 0x154..0x158 mark uses_dma_fifo + impure.
    {
        Mme64Jit jit;
        CHECK(jit.Init());
        Mme64Interpreter interp;
        std::array<uint32_t, 256> pos;
        pos.fill(UINT32_MAX);
        pos[0] = 0u;
        auto compile_inc = [&](uint32_t m0, uint32_t inc0, bool* out_impure) -> bool {
            uint32_t le[6]{};
            const uint32_t imm = (m0 & 0xFFFu) | ((inc0 & 0xFu) << 12);
            Mme64Interpreter::EncodeInsn(le, true, 0, 1, 28, 24, imm, 5, 1);
            Mme64Interpreter::EncodeInsn(le + 3, false, 0, 24, 24, 24, 0, 0, 0);
            const uint32_t words[6] = {le[2], le[1], le[0], le[5], le[4], le[3]};
            interp.LoadSharedMacroBank(words, 6, pos.data(), pos.size());
            bool imp = false;
            jit.Reset();
            (void)jit.CompileSlot(0u, interp.SharedCode(), interp.SharedCodeSize(),
                                  interp.SlotStartPc(0u), &imp);
            if (out_impure) *out_impure = imp;
            return jit.SlotUsesDmaFifo(0u);
        };
        for (uint32_t m = 0x154u; m <= 0x158u; ++m) {
            bool imp = false;
            CHECK(compile_inc(m, 1u, &imp));
            CHECK(imp);
            CHECK(jit.GetFastSlot(0u).fn == nullptr);
        }
        bool imp_plain = false;
        CHECK(!compile_inc(0x154u, 0u, &imp_plain));
        CHECK(!imp_plain);
    }

    // Verify MME64 indirect-count draw fixes:
    //  - multi-word QueueMacroWords p4_gva/p5_gva capture across [start, end)
    //  - Mode 5 p_gva/from_rem propagation to QueueMacroWords
    //  - fresh Mode 3/5 entry inside GPU-written SSBO (IsInsideGpuWrittenSsbo)
    //  - pending_fifo_indirect_count_gva_ preservation across both TryFastM3dAction and WriteMethod
    {
        auto psc = [](uint32_t method, uint32_t count, uint32_t subch, uint32_t mode) {
            return (mode << 29) | ((count & 0x1FFFu) << 16) | ((subch & 7u) << 13) | (method & 0xFFFu);
        };
        auto ic_fe = std::make_unique<Stage1FrontEnd>();
        DeviceBumpBuffer ic_ubo;
        ic_ubo.InitHostMock(ring.data(), ring_base, ring.size());
        ic_fe->Init(&ic_ubo, 256u);
        ic_fe->SetGpuVaMapper([](uint64_t address, void*) -> uint8_t* {
            return address >= base && address - base < guest.size() ? guest.data() + address - base : nullptr;
        }, nullptr);
        std::array<uint32_t, 256> pos;
        pos.fill(UINT32_MAX);
        pos[0] = 0u;
        pos[1] = 9u;
        // Macro 0 (MultiDrawIndexedIndirectCount): consume p0..p3, LOOP(p4) -> emit 0x5F8=p5, 0x585=0.
        // Macro 1 (single DrawElementsIndirect): emit 0x586=p0, 0x5F8=p1, 0x585=0 (ignores p4=0).
        uint32_t le[39]{};
        Mme64Interpreter::EncodeInsn(le +  0, false,  0,  1, 28, 24, 0u,      0, 0); // p0 (start)
        Mme64Interpreter::EncodeInsn(le +  3, false,  0,  2, 28, 24, 0u,      0, 0); // p1 (end)
        Mme64Interpreter::EncodeInsn(le +  6, false,  0,  3, 28, 24, 0u,      0, 0); // p2 (topo)
        Mme64Interpreter::EncodeInsn(le +  9, false,  0,  4, 28, 24, 0u,      0, 0); // p3 (pad)
        Mme64Interpreter::EncodeInsn(le + 12, false, 23, 24, 28, 24, 3u,      0, 0); // LOOP(p4, +3)
        Mme64Interpreter::EncodeInsn(le + 15, false,  0,  1, 28, 24, 0x05F8u, 5, 1); // 0x5F8 = p5
        Mme64Interpreter::EncodeInsn(le + 18, false,  0, 24, 24, 24, 0x0585u, 5, 1); // 0x585 = 0
        Mme64Interpreter::EncodeInsn(le + 21, true,   0, 24, 24, 24, 0u,      0, 0); // END
        Mme64Interpreter::EncodeInsn(le + 24, false,  0, 24, 24, 24, 0u,      0, 0); // delay NOP
        // Macro 1 at insn 9: single DrawElementsIndirect (must NEVER be misclassified as kind=5!)
        Mme64Interpreter::EncodeInsn(le + 27, false,  0,  1, 28, 24, 0x0586u, 5, 1); // 0x586 = p0 (topo)
        Mme64Interpreter::EncodeInsn(le + 30, false,  0,  2, 28, 24, 0x05F8u, 5, 1); // 0x5F8 = p1 (idxCnt)
        Mme64Interpreter::EncodeInsn(le + 33, true,   0, 24, 24, 24, 0x0585u, 5, 1); // 0x585 = 0
        Mme64Interpreter::EncodeInsn(le + 36, false,  0, 24, 24, 24, 0u,      0, 0); // delay NOP
        uint32_t bank[39]{};
        for (uint32_t k = 0; k < 13u; ++k) {
            bank[k * 3 + 0] = le[k * 3 + 2];
            bank[k * 3 + 1] = le[k * 3 + 1];
            bank[k * 3 + 2] = le[k * 3 + 0];
        }
        ic_fe->RestoreGraphicsMacros(bank, 39u, pos.data(), pos.size());

        // Mark [base + 0x10000, base + 0x11000) as GPU-written SSBO.
        const uint64_t gw_lo = base + 0x10000u;
        const uint64_t gw_hi = base + 0x11000u;
        uint64_t bloom[512]{};
        const std::pair<uint64_t, uint64_t> gw_ranges[1] = {{gw_lo, gw_hi}};
        ic_fe->SetGpuWrittenFilter(bloom, true, gw_lo, gw_hi, gw_ranges, 1u);
        ic_fe->BeginFrame();
        ic_fe->SelectChannel(0);
        const uint32_t init_rt[] = {
            psc(0x000, 1, 0, 1), 0xC797u,
            psc(0x200, 5, 0, 1), 0u, base + 0x14000u, 128u, 128u, 0xD5u,
            psc(0x487, 1, 0, 1), 1u,
        };
        ic_fe->ProcessPushbuffer(init_rt, std::size(init_rt), base + 0x100u);

        // Case 1: Fresh Mode 5 entry directly inside GPU-written SSBO (all 6 params in one packet).
        const uint32_t m5_words[] = {
            psc(0xE00, 6, 0, 5), 0u, 8u, 4u, 0u, 2u, 3u,
        };
        ic_fe->ProcessPushbuffer(m5_words, std::size(m5_words), gw_lo, psc(0x35E, 1, 0, 1));
        CHECK(ic_fe->DrawResourcesList().size() == 1u);
        CHECK(ic_fe->DrawResourcesList()[0].indirect_gpu_va == gw_lo + 4u + 20u);
        CHECK(ic_fe->DrawResourcesList()[0].indirect_count_gpu_va == gw_lo + 4u + 16u);
        CHECK(ic_fe->DrawResourcesList()[0].indirect_max_draws == 8u);
        CHECK(ic_fe->DrawResourcesList()[0].indirect_stride == 20u);

        // Case 2: Mode 5 split after p0 -> rem_mode_=3, rem_method_=0xE01 -> QueueMacroWords captures p4/p5.
        const uint32_t m5_split_a[] = {psc(0xE00, 6, 0, 5), 0u};
        const uint32_t m5_split_b[] = {6u, 4u, 0u, 1u, 2u};
        const uint32_t flush_macro[] = {psc(0x35E, 1, 0, 1), 0u};
        ic_fe->ProcessPushbuffer(m5_split_a, std::size(m5_split_a), base + 0x200u);
        ic_fe->ProcessPushbuffer(m5_split_b, std::size(m5_split_b), gw_lo + 0x100u, psc(0x35E, 1, 0, 1));
        ic_fe->ProcessPushbuffer(flush_macro, std::size(flush_macro), base + 0x220u);
        CHECK(ic_fe->DrawResourcesList().size() == 2u);
        CHECK(ic_fe->DrawResourcesList()[1].indirect_count_gpu_va == gw_lo + 0x100u + 12u);
        CHECK(ic_fe->DrawResourcesList()[1].indirect_gpu_va == gw_lo + 0x100u + 16u);
        CHECK(ic_fe->DrawResourcesList()[1].indirect_max_draws == 6u);

        // Case 3: Fresh Mode 3 entry directly inside GPU-written SSBO.
        const uint32_t m3_words[] = {
            psc(0xE00, 6, 0, 3), 1u, 5u, 4u, 0u, 2u, 3u,
        };
        ic_fe->ProcessPushbuffer(m3_words, std::size(m3_words), gw_lo + 0x200u, psc(0x35E, 1, 0, 1));
        CHECK(ic_fe->DrawResourcesList().size() == 3u);
        CHECK(ic_fe->DrawResourcesList()[2].indirect_count_gpu_va == gw_lo + 0x200u + 4u + 16u);
        CHECK(ic_fe->DrawResourcesList()[2].indirect_gpu_va == gw_lo + 0x200u + 4u + 20u + 20u);
        CHECK(ic_fe->DrawResourcesList()[2].indirect_max_draws == 4u);

        // Case 4: pending_fifo_indirect_count_gva_ preserved across TryFastM3dAction AND WriteMethod (0x09D).
        const uint32_t fifo_cnt_va = static_cast<uint32_t>(gw_lo + 0x300u);
        const uint32_t fifo_arg_va = static_cast<uint32_t>(gw_lo + 0x340u);
        const uint32_t fifo_fast[] = {
            psc(0x154, 2, 0, 1), 0u, fifo_cnt_va,
            psc(0x158, 1, 0, 1), 1u, // sets pending_fifo_indirect_count_gva_
            psc(0x154, 2, 0, 1), 0u, fifo_arg_va,
            psc(0x158, 1, 0, 1), 4u, // sets pending_fifo_indirect_gva_
            psc(0x09D, 1, 0, 1), 0u, // TryFastM3dAction -> AmpereDrawVertexCount
        };
        ic_fe->ProcessPushbuffer(fifo_fast, std::size(fifo_fast), base + 0x300u);
        CHECK(ic_fe->DrawResourcesList().size() == 4u);
        CHECK(ic_fe->DrawResourcesList()[3].indirect_gpu_va == fifo_arg_va);
        CHECK(ic_fe->DrawResourcesList()[3].indirect_count_gpu_va == fifo_cnt_va);

        // Force WriteMethod path via PASSTHROUGH (0x049 = 2).
        const uint32_t fifo_slow[] = {
            psc(0x049, 1, 0, 1), 2u,
            psc(0x154, 2, 0, 1), 0u, fifo_cnt_va,
            psc(0x158, 1, 0, 1), 1u,
            psc(0x154, 2, 0, 1), 0u, fifo_arg_va,
            psc(0x158, 1, 0, 1), 4u,
            psc(0x09D, 1, 0, 1), 0u, // WriteMethod -> AmpereDrawVertexCount
            psc(0x049, 1, 0, 1), 1u,
        };
        ic_fe->ProcessPushbuffer(fifo_slow, std::size(fifo_slow), base + 0x400u);
        CHECK(ic_fe->DrawResourcesList().size() == 5u);
        CHECK(ic_fe->DrawResourcesList()[4].indirect_gpu_va == fifo_arg_va);
        CHECK(ic_fe->DrawResourcesList()[4].indirect_count_gpu_va == fifo_cnt_va);

        // Case 5: Single DrawElementsIndirect (p0=topology inline, p1..p5 from GW SSBO) must NOT be
        // misclassified as MultiDrawIndexedIndirectCount even though p4/p5 lie in the GW segment.
        const uint32_t dei_hdr[] = {psc(0xE02, 6, 0, 5), 4u};
        const uint32_t dei_args[] = {1200u, 1u, 0u, 0u, 0u};
        ic_fe->ProcessPushbuffer(dei_hdr, std::size(dei_hdr), base + 0x500u);
        ic_fe->ProcessPushbuffer(dei_args, std::size(dei_args), gw_lo + 0x400u, psc(0x35E, 1, 0, 1));
        ic_fe->ProcessPushbuffer(flush_macro, std::size(flush_macro), base + 0x520u);
        CHECK(ic_fe->DrawResourcesList().size() == 6u);
        CHECK(ic_fe->DrawResourcesList()[5].indirect_gpu_va == gw_lo + 0x400u);
        CHECK(ic_fe->DrawResourcesList()[5].indirect_count_gpu_va == 0ull);
        ic_fe->EndFrame();
    }

    // Verify Maxwell DMA !remap bpp_shift in CopyPitchToBlockLinear + CopyBlockLinearToBlockLinear
    // (including 2D-array dlayer=1 stride alignment) and sparse 4096x4096x3 BC3 mip-0 budget.
    {
        auto dma_fe = std::make_unique<Stage1FrontEnd>();
        dma_fe->Init(&ubo, 256u);
        dma_fe->SetGpuVaMapper([](uint64_t address, void*) -> uint8_t* {
            return address >= base && address - base < guest.size() ? guest.data() + address - base : nullptr;
        }, nullptr);
        dma_fe->BeginFrame();
        dma_fe->SelectChannel(0);
        constexpr uint32_t p_src = base + 0x2000u;
        constexpr uint32_t bl_a  = base + 0x4000u;
        constexpr uint32_t bl_b  = base + 0x8000u;
        std::memset(guest.data() + (p_src - base), 0x00, 1024u);
        std::memset(guest.data() + (bl_a - base), 0x00, 8192u);
        std::memset(guest.data() + (bl_b - base), 0x00, 8192u);
        // 64B x 8 rows linear pattern with distinct byte values per (x,y).
        for (uint32_t y = 0; y < 8u; ++y) {
            for (uint32_t x = 0; x < 64u; ++x) {
                guest[(p_src - base) + y * 64u + x] = static_cast<uint8_t>((y * 17u + x) & 0xFFu);
            }
        }
        auto psc = [](uint32_t method, uint32_t count, uint32_t subch) {
            return (1u << 29) | ((count & 0x1FFFu) << 16) | ((subch & 7u) << 13) | (method & 0xFFFu);
        };
        // CopyPitchToBlockLinear (!remap) into layer 1 of a 2-layer 64Bx8 block-linear surface (bh=1).
        const uint32_t p2bl[] = {
            psc(0x000, 1, 4), 0xC7B5u,
            psc(0x100, 8, 4), 0u, p_src, 0u, bl_a, 64u, 0u, 64u, 8u,
            psc(0x1C3, 6, 4), 0u, 64u, 8u, 2u, 1u, 0u, // bh=1, w=64B, h=8, depth=2, layer=1, origin=(0,0)
            psc(0x0C0, 1, 4), (1u << 7) | (1u << 9) | 2u, // src_pitch=1, dst_bl=0, multi_line=1, non-pipelined
        };
        dma_fe->ProcessPushbuffer(p2bl, std::size(p2bl));
        // Layer 0 must stay zero; layer 1 (offset 512) must hold the swizzled data.
        for (uint32_t i = 0; i < 512u; ++i) CHECK(guest[(bl_a - base) + i] == 0u);
        // CopyBlockLinearToBlockLinear (!remap) subrect [16..48) x [0..8) from bl_a layer 1 -> bl_b layer 1.
        const uint32_t bl2bl[] = {
            psc(0x100, 4, 4), 0u, bl_a, 0u, bl_b,
            psc(0x106, 2, 4), 32u, 8u, // 32B wide, 8 rows
            psc(0x1C3, 6, 4), 0u, 64u, 8u, 2u, 1u, 16u, // dst origin x=16B, layer=1
            psc(0x1CA, 6, 4), 0u, 64u, 8u, 2u, 1u, 16u, // src origin x=16B, layer=1
            psc(0x0C0, 1, 4), (1u << 9) | 2u,           // src_bl=0, dst_bl=0, multi_line=1, non-pipelined
        };
        dma_fe->ProcessPushbuffer(bl2bl, std::size(bl2bl));
        CHECK(!dma_fe->GpuCopies().empty());
        // With !remap bpp_shift=4 (min ctz of 64,64,32,16,16,addr=4), bpp must be 16 and widths shifted by 4.
        const auto& gp = dma_fe->GpuCopies().back();
        CHECK(gp.kind == GpuCopyKind::DmaImageCopy);
        CHECK(gp.bpp == 16u && gp.src_w == 4u && gp.dst_w == 4u && gp.sx0 == 1 && gp.sx1 == 3);
        uint8_t unswiz[512]{};
        DeswizzleBlockLinear(unswiz, guest.data() + (bl_b - base) + 512u, 64u, 8u, 1u, 1u, false);
        for (uint32_t y = 0; y < 8u; ++y) {
            for (uint32_t x = 0; x < 64u; ++x) {
                const uint8_t want = (x >= 16u && x < 48u) ? static_cast<uint8_t>((y * 17u + x) & 0xFFu) : 0u;
                CHECK(unswiz[y * 64u + x] == want);
            }
        }
        dma_fe->EndFrame();

        // Sparse 4096x4096x3 BC3 mip-0 layout sanity check (fits 64 MiB/layer & 32 MiB mip-0 budget).
        TegraMipLevelInfo mips[16]{};
        size_t layer_stride = 0u;
        ComputeTegraMipLayout(4096u, 4096u, 1u, 4u, 4u, 16u, 16u, 1u, 0u, 13u, false, mips, &layer_stride);
        uint64_t logical_layer_bytes = 0ull;
        for (uint32_t m = 0; m < 13u; ++m) {
            const uint32_t bx = (mips[m].width + 3u) / 4u;
            const uint32_t by = (mips[m].height + 3u) / 4u;
            logical_layer_bytes += static_cast<uint64_t>(bx) * by * 16u;
        }
        CHECK(mips[0].src_bytes <= (32ull * 1024 * 1024));
        CHECK(logical_layer_bytes <= (64ull * 1024 * 1024));
        CHECK(logical_layer_bytes * 3ull <= (256ull * 1024 * 1024));
    }
    // Regression test: SnapshotUnsnapshottedVbRanges must NOT truncate unbounded indexed VBs
    // at the 256 KiB overlap estimate when (base_vertex + max_idx + 1) * stride > 262,144 B,
    // and must respect dr.ib_first when computing exact bounds from the index buffer.
    {
        std::vector<uint8_t> big_guest(0x100000u, 0u); // 1 MiB guest RAM
        constexpr uint64_t kBigBase = 0x4000000ull;
        constexpr uint64_t kVbVa = kBigBase + 0x00000ull; // stride=40, base_vertex=8000, max_idx=5 -> need 8006*40 = 320,240 B (> 262,144!)
        constexpr uint64_t kIbVa = kBigBase + 0x80000ull;
        // Write sentinel floats at vertex 8005 (offset 8005 * 40 = 320,200, well past 0x40000 = 262,144).
        const uint32_t v8005_tag = 0x5A5A8005u;
        std::memcpy(big_guest.data() + 8005u * 40u, &v8005_tag, 4u);
        // Put ib_first = 4; indices [0..3] are 0, indices [4..6] are {1, 3, 5}.
        const uint16_t ib_words[7] = {0u, 0u, 0u, 0u, 1u, 3u, 5u};
        std::memcpy(big_guest.data() + 0x80000u, ib_words, sizeof(ib_words));

        auto s1 = std::make_unique<Stage1FrontEnd>();
        s1->Init(nullptr, 256u);
        s1->SetGpuVaMapper([](uint64_t addr, void* u) -> uint8_t* {
            auto* g = static_cast<std::vector<uint8_t>*>(u);
            return (addr >= kBigBase && addr - kBigBase < g->size()) ? (g->data() + (addr - kBigBase)) : nullptr;
        }, &big_guest);
        s1->BeginFrame();
        s1->SelectChannel(0);
        const uint32_t pb_big[] = {
            packet(0x000, 1), 0xC797u,
            packet(0x200, 6), 0u, static_cast<uint32_t>(kBigBase + 0x90000u), 128u, 128u, 0xD5u, 0u,
            packet(0x487, 1), 1u,
            // Stream 0: stride=40, enable=1 (bit 12), addr=kVbVa (no explicit VB limit!)
            packet(0x700, 4), (1u << 12) | 40u, static_cast<uint32_t>(kVbVa >> 32), static_cast<uint32_t>(kVbVa), 0u,
            // Index buffer: kIbVa, limit=0 (implicit), format=U16(1), base_vertex=8000, first=4, count=3
            packet(0x5F2, 6), static_cast<uint32_t>(kIbVa >> 32), static_cast<uint32_t>(kIbVa), 0u, 0u, 1u, 4u,
            packet(0x5F8, 1), 3u,
            packet(0x50D, 1), 8000u, // SetBaseVertex
            packet(0x586, 1), 4u,    // DrawBegin(triangles)
            packet(0x585, 1), 0u,    // DrawEnd
        };
        s1->ProcessPushbuffer(pb_big, std::size(pb_big));
        s1->SnapshotUnsnapshottedVbRanges();
        // Overwrite guest vertex 8005 after snapshot to verify snapshot preserved original bytes past 0x40000.
        std::memset(big_guest.data() + 8005u * 40u, 0xEE, 40u);
        s1->EndFrame();

        Stage1FrontEnd::FrameArena sealed;
        s1->ExchangeFrame(sealed);
        CHECK(sealed.resources.size() == 1u);
        const auto& dr0 = sealed.resources[0];
        CHECK(dr0.vb_snap != nullptr);
        CHECK((dr0.vb_snap->vb_mask & 1u) != 0u);
        CHECK(dr0.vb_snap->vb_len[0] == 8006u * 40u); // Exact grown bound > 262,144 B!
        uint32_t snap_tag = 0u;
        std::memcpy(&snap_tag, sealed.arenas.vb_presnap_data.data() + dr0.vb_snap->vb_off[0] + 8005u * 40u, 4u);
        CHECK(snap_tag == v8005_tag);
    }
    // Regression test: IsInsideGpuWrittenSsbo bloom fast-path + exact containment accuracy
    // (must match folded 512-word GwBloomInsert bits with zero false negatives and zero false positives).
    {
        auto bfe = std::make_unique<Stage1FrontEnd>();
        bfe->Init(nullptr, 256u);
        constexpr uint64_t kGwA0 = 0x8120001000ull;
        constexpr uint64_t kGwA1 = 0x8120025000ull; // spans 3 64 KiB pages
        constexpr uint64_t kGwB0 = 0x8140040200ull;
        constexpr uint64_t kGwB1 = 0x8140040400ull;
        const std::pair<uint64_t, uint64_t> gw_ranges[2] = {{kGwA0, kGwA1}, {kGwB0, kGwB1}};
        uint64_t bloom[512]{};
        auto insert_pg = [&](uint64_t pg) {
            const uint32_t h1 = static_cast<uint32_t>(((pg >> 16) ^ (pg >> 28)) & 32767u);
            const uint32_t h2 = static_cast<uint32_t>(((pg >> 12) * 2654435761ull) >> 17) & 32767u;
            bloom[h1 >> 6] |= (1ull << (h1 & 63u));
            bloom[h2 >> 6] |= (1ull << (h2 & 63u));
        };
        for (const auto& r : gw_ranges) {
            for (uint64_t pg = r.first & ~0xFFFFull; pg < r.second; pg += 0x10000ull) insert_pg(pg);
        }
        bfe->SetGpuWrittenFilter(bloom, false, kGwA0, kGwB1, gw_ranges, 2u);
        // Exact hits inside each page of kGwA and kGwB
        CHECK(bfe->IsGpuWrittenRange(kGwA0, 16u));
        CHECK(bfe->IsGpuWrittenRange(0x8120010000ull, 64u));
        CHECK(bfe->IsGpuWrittenRange(kGwA1 - 16u, 16u));
        CHECK(bfe->IsGpuWrittenRange(kGwB0, 512u));
        // Misses: non-GW 64 KiB page (bloom fast-path), outside range on same 64 KiB page, and partial overhang
        CHECK(!bfe->IsGpuWrittenRange(0x8130000000ull, 16u));
        CHECK(!bfe->IsGpuWrittenRange(kGwB0 - 16u, 16u));
        CHECK(!bfe->IsGpuWrittenRange(kGwB1, 16u));
        CHECK(!bfe->IsGpuWrittenRange(kGwB0, 513u));
        // bloom_all=true fallback
        uint64_t zero_bloom[512]{};
        bfe->SetGpuWrittenFilter(zero_bloom, true, kGwA0, kGwB1, gw_ranges, 2u);
        CHECK(bfe->IsGpuWrittenRange(kGwB0, 256u));
        CHECK(!bfe->IsGpuWrittenRange(0x8130000000ull, 16u));
    }
    // Regression test: multi-word indirect compute macro (QueueMacroWord + QueueMacroWords,
    // including across SwitchChannel) MUST preserve param0_gva (+0x00), never param1_gva (+0x04),
    // and large single-entry GPFIFO submissions MUST preempt mid-entry on Progress::pending.
    {
        auto cfe = std::make_unique<Stage1FrontEnd>();
        cfe->Init(&ubo, 256u);
        cfe->SetGpuVaMapper([](uint64_t address, void*) -> uint8_t* {
            return address >= base && address - base < guest.size() ? guest.data() + address - base : nullptr;
        }, nullptr);
        constexpr uint64_t kIndBase = base + 0x9000ull;
        const std::pair<uint64_t, uint64_t> gw[1] = {{kIndBase, kIndBase + 0x1000ull}};
        uint64_t bloom[512]{};
        cfe->SetGpuWrittenFilter(bloom, true, kIndBase, kIndBase + 0x1000ull, gw, 1u);

        auto pkt_sc = [](uint32_t subch, uint32_t method, uint32_t count, uint32_t mode = 1u) -> uint32_t {
            return (mode << 29) | (count << 16) | (subch << 13) | method;
        };
        // Upload Ampere compute macro slot 0 via subchannel 1 (0xC7C0):
        //   insn 0: write param0 (alu_src=28) -> method 0xD4 (inline QMD word 12)
        //   insn 1 (end_next=true): write 0 -> method 0x107 (inline QMD last word -> launch)
        //   insn 2 (delay slot): nop
        uint32_t c_le[9]{};
        Mme64Interpreter::EncodeInsn(c_le + 0, false, 0, 1, 28, 24, 0x0D4, 5, 1);
        Mme64Interpreter::EncodeInsn(c_le + 3, true,  0, 1, 24, 24, 0x107, 5, 1);
        Mme64Interpreter::EncodeInsn(c_le + 6, false, 0, 24, 24, 24, 0, 0, 0);
        const uint32_t setup[] = {
            pkt_sc(1u, 0x000u, 1u, 1u), 0x0000C7C0u,
            pkt_sc(1u, 0x045u, 1u, 1u), 0u, // LoadMmeInstructionRamPointer
            pkt_sc(1u, 0x046u, 9u, 3u),
                c_le[2], c_le[1], c_le[0],
                c_le[5], c_le[4], c_le[3],
                c_le[8], c_le[7], c_le[6],
            pkt_sc(1u, 0x047u, 1u, 1u), 0u, // LoadMmeStartAddressRamPointer
            pkt_sc(1u, 0x048u, 1u, 1u), 0u, // LoadMmeStartAddressRam (slot 0 -> word 0)
            // Populate valid Ampere inline QMD fields: block=(64,1,1), code_va=base+0x1000
            pkt_sc(1u, 0x0C8u + 18u, 1u, 1u), (64u << 16),
            pkt_sc(1u, 0x0C8u + 19u, 1u, 1u), (1u << 16) | 1u,
            pkt_sc(1u, 0x0C8u + 48u, 1u, 1u), base + 0x1000u,
            pkt_sc(1u, 0x0C8u + 49u, 1u, 1u), 0u,
            pkt_sc(1u, 0x0A7u, 1u, 1u), (1u << 24), // QMD ctrl: immediate launch
        };
        cfe->BeginFrame();
        cfe->SelectChannel(0);
        cfe->ProcessPushbuffer(setup, sizeof(setup) / sizeof(setup[0]));

        // Case A: Split indirect compute dispatch (word 0 via mode=1 on 0xE00 at kIndBase+0x00,
        //         words 1..2 via mode=3 NonIncr on 0xE01 at kIndBase+0x04..0x08).
        const uint32_t ind_a0[] = {pkt_sc(1u, 0xE00u, 1u, 1u), 545u};
        const uint32_t ind_a1[] = {pkt_sc(1u, 0xE01u, 2u, 3u), 1u, 1u};
        const uint32_t flush_w[] = {pkt_sc(1u, 0x0A7u, 1u, 1u), (1u << 24)};
        cfe->ProcessPushbuffer(ind_a0, 2u, kIndBase - 4ull, ind_a1[0]);
        cfe->ProcessPushbuffer(ind_a1, 3u, kIndBase, flush_w[0]);
        cfe->ProcessPushbuffer(flush_w, 2u, 0ull, 0u);
        CHECK(cfe->Computes().size() == 1u);
        CHECK(cfe->Computes()[0].indirect_gpu_va == kIndBase);

        // Case B: Same split indirect compute dispatch interrupted by SwitchChannel(1) -> SwitchChannel(0).
        const uint64_t kIndB = kIndBase + 0x100ull;
        const uint32_t ind_b0[] = {pkt_sc(1u, 0xE00u, 1u, 1u), 623u};
        const uint32_t ind_b1[] = {pkt_sc(1u, 0xE01u, 2u, 3u), 1u, 1u};
        cfe->ProcessPushbuffer(ind_b0, 2u, kIndB - 4ull, ind_b1[0]);
        cfe->SelectChannel(1);
        cfe->SelectChannel(0);
        cfe->ProcessPushbuffer(ind_b1, 3u, kIndB, flush_w[0]);
        cfe->ProcessPushbuffer(flush_w, 2u, 0ull, 0u);
        CHECK(cfe->Computes().size() == 2u);
        CHECK(cfe->Computes()[1].indirect_gpu_va == kIndB);

        // Case C: Single large 5000-word GPFIFO entry MUST service Progress::pending mid-entry.
        std::vector<uint32_t> big_entry(5000u, 0u);
        const uint32_t big_len = static_cast<uint32_t>(big_entry.size());
        std::atomic<bool> pending{true};
        uint32_t service_hits = 0u;
        Stage1FrontEnd::Progress prog{
            pending,
            [](void* u) { ++(*static_cast<uint32_t*>(u)); },
            &service_hits,
        };
        cfe->ProcessSubmissionEntries(big_entry.data(), big_entry.size(), &big_len, nullptr, 0u, 1u, &prog);
        CHECK(service_hits == 1u);
        CHECK(!pending.load(std::memory_order_relaxed));
        cfe->EndFrame();
    }
    // Stage 3 (13-Core Contracts 02/03): 3-slice UBO isolation + lock-free SPSC cbuf hint queue.
    {
        static_assert(DeviceBumpBuffer::kMaxSlots == 3u, "3-slice UBO ring required for Stage 1 overlap");
        CHECK(DeviceBumpBuffer::SliceBytes(288ull << 20) == (96ull << 20));
        const size_t slice = DeviceBumpBuffer::SliceBytes(ring.size());
        CHECK(slice >= 4096u && (slice & 255u) == 0u && slice * 3u <= ring.size());

        auto s3 = std::make_unique<Stage1FrontEnd>();
        s3->Init(&ubo, 256u);
        s3->SetGpuVaMapper([](uint64_t address, void*) -> uint8_t* {
            return address >= base && address - base < guest.size() ? guest.data() + address - base : nullptr;
        }, nullptr);

        // Verify all 3 UBO slices occupy strictly disjoint ranges and writing slice (s+1)%3
        // never clobbers slice s or (s+2)%3.
        uint64_t snap_offs[3]{};
        for (uint32_t s = 0u; s < 3u; ++s) {
            const uint32_t addr = base + 0x5000u + s * 256u;
            const uint32_t before = 0xBEEF0000u | s;
            const uint32_t marker = 0xCAFE0000u | s;
            std::memcpy(guest.data() + addr - base + 16, &before, 4);
            s3->BeginFrame(s);
            const uint32_t seq[] = {
                packet(0x8e0, 4), 256, 0, addr, 16,
                packet(0x904, 1), 1,
                packet(0x35e, 1), 3,
                packet(0x586, 1), 4,
                packet(0x585, 1), 0,
                packet(0x8e4, 1), marker,
                packet(0x35e, 1), 3,
                packet(0x586, 1), 4,
                packet(0x585, 1), 0,
            };
            s3->ProcessPushbuffer(seq, sizeof(seq) / sizeof(seq[0]));
            CHECK(s3->DrawResourcesList().size() == 2u);
            const auto& dr = s3->DrawResourcesList()[1];
            CHECK((dr.CbufValidMask(0) & 1u) != 0u);
            const uint64_t off = dr.CbufGpuVa(0, 0) - ring_base;
            CHECK(off >= static_cast<uint64_t>(s) * slice && off + 256u <= static_cast<uint64_t>(s + 1u) * slice);
            snap_offs[s] = off;
            s3->EndFrame();
        }
        // Every earlier slice's bytes must remain intact after all 3 slices have been written.
        for (uint32_t s = 0u; s < 3u; ++s) {
            uint32_t word = 0u;
            std::memcpy(&word, ring.data() + snap_offs[s] + 16, 4);
            CHECK(word == (0xCAFE0000u | s));
        }

        // Concurrent SPSC EnqueueShaderCbufHints (c11 producer) -> DrainShaderCbufHints (c12 consumer).
        constexpr uint32_t kTotalHints = 320u;
        std::atomic<bool> prod_done{false};
        std::thread producer([&]() {
            uint32_t mask[3] = {1u, 0u, 0u};
            uint32_t sizes[3][18]{};
            sizes[0][0] = 256u;
            for (uint32_t i = 1u; i <= kTotalHints; ++i) {
                while (!s3->EnqueueShaderCbufHints(0x70000000ull + i * 0x100ull,
                                                   0x80000000ull + i * 0x100ull,
                                                   mask, sizes, 0ull)) {
                    std::this_thread::yield();
                }
            }
            prod_done.store(true, std::memory_order_release);
        });
        uint32_t total_drained = 0u;
        while (!prod_done.load(std::memory_order_acquire)) {
            total_drained += s3->DrainShaderCbufHints();
            std::this_thread::yield();
        }
        producer.join();
        total_drained += s3->DrainShaderCbufHints();
        CHECK(total_drained == kTotalHints);
        // Verify BeginFrame() automatically drains any queued hints on the Stage 1 thread.
        uint32_t mask[3] = {1u, 0u, 0u};
        uint32_t sizes[3][18]{};
        sizes[0][0] = 256u;
        CHECK(s3->EnqueueShaderCbufHints(0x71000000ull, 0x81000000ull, mask, sizes, 0ull));
        s3->BeginFrame(0u);
        CHECK(s3->DrainShaderCbufHints() == 0u);
        s3->EndFrame();
    }
    std::puts("Stage 1 inline constants and render-target transitions passed");
}
