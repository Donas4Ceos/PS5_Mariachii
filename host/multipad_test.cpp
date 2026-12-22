// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/debug_server.h"
#include "kernel/ipc_hle.h"
#include "loader/nup_archive.h"
#include "platform/ps5/pad_state.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

extern "C" {
void mariachii_host_reset_mock_pads(void);
void mariachii_host_set_mock_pad(uint32_t slot, int32_t user_id, int32_t port_type,
                                 const void* sample120, bool enabled);
}

using namespace mariachii;

namespace {

platform::PadSample MakePad(uint32_t buttons, uint8_t lx, uint8_t ly, uint8_t rx, uint8_t ry,
                            bool connected = true) {
    platform::PadSample s = platform::NeutralPadSample();
    s.buttons = buttons;
    s.left_x = lx;
    s.left_y = ly;
    s.right_x = rx;
    s.right_y = ry;
    s.connected = connected ? 1 : 0;
    return s;
}

uint32_t ReadU32(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}

uint64_t ReadU64(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, 8);
    return v;
}

int32_t ReadI32(const uint8_t* p) {
    int32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}

// Builds a standard non-domain CMIF request in `tls`.
void BuildCmifReq(uint32_t* tls, uint32_t cmd_id, const uint32_t* args, uint32_t arg_cnt,
                  uint64_t send_buf_va = 0, uint64_t send_buf_sz = 0) {
    std::memset(tls, 0, 256);
    const bool has_a = (send_buf_va != 0 && send_buf_sz != 0);
    tls[0] = 4u | (has_a ? (1u << 20) : 0u); // type=4 (Request), num_a=1 if send buffer
    uint32_t w = 2;
    if (has_a) {
        tls[w++] = static_cast<uint32_t>(send_buf_sz & 0xFFFFFFFFu);
        tls[w++] = static_cast<uint32_t>(send_buf_va & 0xFFFFFFFFu);
        tls[w++] = (static_cast<uint32_t>((send_buf_sz >> 32) & 0xFu) << 24) |
                   (static_cast<uint32_t>((send_buf_va >> 32) & 0xFu) << 28) |
                   (static_cast<uint32_t>((send_buf_va >> 36) & 0x7u) << 2);
    }
    const uint32_t raw_start = w;
    while ((w & 3u) != 0) ++w;
    tls[w++] = 0x49434653u; // SFCI
    tls[w++] = 0u;
    tls[w++] = cmd_id;
    tls[w++] = 0u;
    for (uint32_t i = 0; i < arg_cnt; ++i) tls[w++] = args[i];
    tls[1] = ((w - raw_start) + 4u) & 0x3FFu;
}

// Builds a domain CMIF request in `tls` targeting `dom_obj_id`, optionally with 1 input object ID.
void BuildDomainReq(uint32_t* tls, uint32_t dom_obj_id, uint32_t cmd_id,
                    const uint32_t* args, uint32_t arg_cnt,
                    uint32_t in_obj_id = 0u,
                    uint64_t send_buf_va = 0, uint64_t send_buf_sz = 0,
                    uint64_t recv_buf_va = 0, uint64_t recv_buf_sz = 0) {
    std::memset(tls, 0, 256);
    const bool has_a = (send_buf_va != 0 && send_buf_sz != 0);
    const bool has_b = (recv_buf_va != 0 && recv_buf_sz != 0);
    tls[0] = 4u | (has_a ? (1u << 20) : 0u) | (has_b ? (1u << 24) : 0u);
    uint32_t w = 2;
    if (has_a) {
        tls[w++] = static_cast<uint32_t>(send_buf_sz & 0xFFFFFFFFu);
        tls[w++] = static_cast<uint32_t>(send_buf_va & 0xFFFFFFFFu);
        tls[w++] = (static_cast<uint32_t>((send_buf_sz >> 32) & 0xFu) << 24) |
                   (static_cast<uint32_t>((send_buf_va >> 32) & 0xFu) << 28) |
                   (static_cast<uint32_t>((send_buf_va >> 36) & 0x7u) << 2);
    }
    if (has_b) {
        tls[w++] = static_cast<uint32_t>(recv_buf_sz & 0xFFFFFFFFu);
        tls[w++] = static_cast<uint32_t>(recv_buf_va & 0xFFFFFFFFu);
        tls[w++] = (static_cast<uint32_t>((recv_buf_sz >> 32) & 0xFu) << 24) |
                   (static_cast<uint32_t>((recv_buf_va >> 32) & 0xFu) << 28) |
                   (static_cast<uint32_t>((recv_buf_va >> 36) & 0x7u) << 2);
    }
    const uint32_t raw_start = w;
    while ((w & 3u) != 0) ++w;
    const uint32_t data_bytes = 16u + arg_cnt * 4u;
    const uint32_t num_in_objs = (in_obj_id != 0u) ? 1u : 0u;
    tls[w++] = 1u | (num_in_objs << 8) | (data_bytes << 16);
    tls[w++] = dom_obj_id;
    tls[w++] = 0u;
    tls[w++] = 0u;
    tls[w++] = 0x49434653u; // SFCI
    tls[w++] = 0u;
    tls[w++] = cmd_id;
    tls[w++] = 0u;
    for (uint32_t i = 0; i < arg_cnt; ++i) tls[w++] = args[i];
    if (in_obj_id != 0u) tls[w++] = in_obj_id;
    tls[1] = ((w - raw_start) + 4u) & 0x3FFu;
}

uint32_t ReadSfcoWord(const uint32_t* tls, uint32_t offset_from_sfco) {
    for (uint32_t w = 2; w < 48; ++w) {
        if (tls[w] == 0x4F434653u) return tls[w + offset_from_sfco]; // SFCO
    }
    return 0xDEADBEEFu;
}

uint32_t ReadMoveHandle(const uint32_t* tls) {
    if (((tls[1] >> 31) & 1u) == 0u) return 0u;
    const uint32_t sh = tls[2];
    const uint32_t ncopy = (sh >> 1) & 0xFu;
    const uint32_t nmove = (sh >> 5) & 0xFu;
    if (nmove == 0u) return 0u;
    return tls[3u + ncopy];
}

uint32_t ReadCopyHandle(const uint32_t* tls) {
    if (((tls[1] >> 31) & 1u) == 0u) return 0u;
    const uint32_t sh = tls[2];
    const uint32_t ncopy = (sh >> 1) & 0xFu;
    if (ncopy == 0u) return 0u;
    return tls[3u];
}

int TestMultiPadSetEightControllers() {
    mariachii_host_reset_mock_pads();

    // 4 standard PS5 logged-in users + 4 auxiliary/special port controllers = 8 total.
    for (uint32_t i = 0; i < 4; ++i) {
        auto s = MakePad(1u << (12 + i), static_cast<uint8_t>(128 + (i + 1) * 20), 128, 128, 128, true);
        mariachii_host_set_mock_pad(i, static_cast<int32_t>(10 + i), platform::kPadPortStandard, &s, true);
    }
    for (uint32_t i = 0; i < 4; ++i) {
        auto s = MakePad(1u << (4 + i), 128, static_cast<uint8_t>(128 - (i + 1) * 20), 128, 128, true);
        mariachii_host_set_mock_pad(4 + i, static_cast<int32_t>(10 + i), platform::kPadPortSpecial, &s, true);
    }

    platform::MultiPadSet pads;
    pads.Init();
    if (pads.OpenCount() != 8u) {
        std::fprintf(stderr, "FAIL: expected 8 open pads, got %u\n", pads.OpenCount());
        return 1;
    }
    if (pads.Slot(0).user_id != 10) {
        std::fprintf(stderr, "FAIL: initial user 10 not pinned to P1 (got %d)\n", pads.Slot(0).user_id);
        return 1;
    }

    platform::PadSample out[platform::kMaxControllers];
    bool conn[platform::kMaxControllers];
    uint32_t chg = 0u;
    const uint32_t mask = pads.ReadAll(out, conn, &chg);
    if (mask != 0xFFu || pads.ConnectedCount() != 8u) {
        std::fprintf(stderr, "FAIL: expected conn_mask=0xFF, got 0x%x (cnt=%u)\n", mask, pads.ConnectedCount());
        return 1;
    }
    for (uint32_t i = 0; i < 4; ++i) {
        if (out[i].buttons != (1u << (12 + i))) {
            std::fprintf(stderr, "FAIL: P%u buttons mismatch 0x%x\n", i + 1, out[i].buttons);
            return 1;
        }
    }
    // Intercepted bit (0x80000000) keeps pad connected while neutralizing inputs.
    auto intercepted = MakePad(0x80004000u, 255, 0, 255, 0, true);
    mariachii_host_set_mock_pad(1, 11, platform::kPadPortStandard, &intercepted, true);
    pads.ReadAll(out, conn, &chg);
    if (!conn[1] || out[1].buttons != 0u || out[1].left_x != 128) {
        std::fprintf(stderr, "FAIL: intercepted pad should remain connected with neutral inputs\n");
        return 1;
    }

    // Disconnect P2 and verify state transitions cleanly without disturbing P1 or P3..P8.
    auto disc = MakePad(0u, 128, 128, 128, 128, false);
    mariachii_host_set_mock_pad(1, 11, platform::kPadPortStandard, &disc, true);
    const uint32_t mask2 = pads.ReadAll(out, conn, &chg);
    if (mask2 != 0xFDu || (chg & (1u << 1)) == 0u) {
        std::fprintf(stderr, "FAIL: disconnect P2 expected mask=0xFD chg&2, got mask=0x%x chg=0x%x\n", mask2, chg);
        return 1;
    }

    pads.Shutdown();
    mariachii_host_reset_mock_pads();
    std::printf("PASS: TestMultiPadSetEightControllers\n");
    return 0;
}

int TestIpcHleEightPlayerHidAndControllerSupport() {
    mariachii_host_reset_mock_pads();
    // Start with 1 controller connected (Player 1)
    auto p1 = MakePad(0x00002000u /*Circle -> A*/, 200, 128, 128, 128, true);
    mariachii_host_set_mock_pad(0, 100, platform::kPadPortStandard, &p1, true);

    std::vector<uint8_t> guest_ram(0x100000, 0); // 1 MiB guest fastmem slice
    constexpr uint64_t kHidVa = 0x10000;
    constexpr uint64_t kTlsVa = 0x80000;
    constexpr uint64_t kBufVa = 0x90000;

    auto ipc = std::make_unique<kernel::IpcHle>();
    ipc->Init(guest_ram.data(), nullptr, nullptr, nullptr, nullptr);
    gpu::DebugControlState dbg{};
    ipc->SetDebugState(&dbg);

    std::vector<uint32_t> signaled_events;
    ipc->SetEventSignaler(
        [](void* ctx, uint32_t h) { static_cast<std::vector<uint32_t>*>(ctx)->push_back(h); },
        &signaled_events);

    ipc->PopulateSharedMemory(kernel::IpcHle::kHidShmemHandle, kHidVa, kernel::IpcHle::kHidShmemSize);

    std::memcpy(guest_ram.data() + kBufVa, "sm:", 4);
    uint32_t sm_h = 0u;
    if (ipc->ConnectToNamedPort(&sm_h, kBufVa) != 0 || sm_h == 0u) {
        std::fprintf(stderr, "FAIL: ConnectToNamedPort(sm:) failed\n");
        return 1;
    }
    auto open_service = [&](const char* name) -> uint32_t {
        uint32_t* tls = reinterpret_cast<uint32_t*>(guest_ram.data() + kTlsVa);
        uint32_t args[2]{};
        std::memcpy(args, name, std::min<size_t>(std::strlen(name), 8));
        BuildCmifReq(tls, 1u /*GetService*/, args, 2);
        ipc->SendSyncRequest(sm_h, kTlsVa);
        return ReadMoveHandle(tls);
    };

    const uint32_t hid_h = open_service("hid");
    const uint32_t am_h = open_service("appletOE");
    if (hid_h == 0 || am_h == 0) {
        std::fprintf(stderr, "FAIL: failed to open hid/appletOE handles\n");
        return 1;
    }

    // 1) Verify GetPlayerLedPattern (cmd=108) for all 8 players + Handheld
    constexpr uint32_t kExpectedLeds[8] = {0x1u, 0x3u, 0x7u, 0xFu, 0x9u, 0x5u, 0xDu, 0x6u};
    uint32_t* tls = reinterpret_cast<uint32_t*>(guest_ram.data() + kTlsVa);
    for (uint32_t nid = 0; nid < 8u; ++nid) {
        BuildCmifReq(tls, 108u, &nid, 1);
        ipc->SendSyncRequest(hid_h, kTlsVa);
        const uint32_t led = ReadSfcoWord(tls, 4);
        if (led != kExpectedLeds[nid]) {
            std::fprintf(stderr, "FAIL: LED pattern for P%u expected 0x%x, got 0x%x\n",
                         nid + 1, kExpectedLeds[nid], led);
            return 1;
        }
    }
    uint32_t hh_id = 0x20u;
    BuildCmifReq(tls, 108u, &hh_id, 1);
    ipc->SendSyncRequest(hid_h, kTlsVa);
    if (ReadSfcoWord(tls, 4) != 0u) {
        std::fprintf(stderr, "FAIL: LED pattern for Handheld expected 0\n");
        return 1;
    }

    // 2) Acquire style update event handle for Player 2 (nid=1)
    uint32_t nid_p2 = 1u;
    BuildCmifReq(tls, 106u, &nid_p2, 1);
    ipc->SendSyncRequest(hid_h, kTlsVa);
    const uint32_t p2_style_ev = ReadCopyHandle(tls);
    if (p2_style_ev == 0u) {
        std::fprintf(stderr, "FAIL: AcquireNpadStyleSetUpdateEventHandle(P2) returned 0\n");
        return 1;
    }

    // Verify P1 active and P2..P8 disconnected initially
    auto read_npad_style = [&](uint32_t idx) -> uint32_t {
        return ReadU32(guest_ram.data() + kHidVa + 0x9A00u + idx * 0x5000u);
    };
    auto read_npad_fullkey = [&](uint32_t idx, uint64_t* out_btn, int32_t* out_lx) {
        const uint8_t* lifo = guest_ram.data() + kHidVa + 0x9A00u + idx * 0x5000u + 0x28u;
        const int64_t tail = static_cast<int64_t>(ReadU64(lifo + 0x10u));
        const uint8_t* ent = lifo + 0x20u + static_cast<size_t>(tail) * 0x30u;
        *out_btn = ReadU64(ent + 0x10u);
        *out_lx = ReadI32(ent + 0x18u);
    };
    if (read_npad_style(0) != 1u || read_npad_style(1) != 0u) {
        std::fprintf(stderr, "FAIL: initial styles P1=%u P2=%u\n", read_npad_style(0), read_npad_style(1));
        return 1;
    }

    // 3) Hot-plug Controllers 2..8 (3 more standard users + 4 special pads) with distinct inputs!
    const uint32_t ds_btns[8] = {
        0x00002000u, // Circle -> A
        0x00004000u, // Cross  -> B
        0x00001000u, // Tri    -> X
        0x00008000u, // Square -> Y
        0x00000400u, // L1     -> L
        0x00000800u, // R1     -> R
        0x00000010u, // Up     -> Up
        0x00000040u, // Down   -> Down
    };
    for (uint32_t i = 1; i < 4; ++i) {
        auto s = MakePad(ds_btns[i], static_cast<uint8_t>(128 + (i + 1) * 15), 128, 128, 128, true);
        mariachii_host_set_mock_pad(i, static_cast<int32_t>(100 + i), platform::kPadPortStandard, &s, true);
    }
    for (uint32_t i = 0; i < 4; ++i) {
        auto s = MakePad(ds_btns[4 + i], static_cast<uint8_t>(128 - (i + 1) * 15), 128, 128, 128, true);
        mariachii_host_set_mock_pad(4 + i, static_cast<int32_t>(100 + i), platform::kPadPortSpecial, &s, true);
    }

    // Force refresh past 500ms interval by re-initializing pads via SetSupportedNpadIdType + InitDualSense path,
    // or wait >500ms? Better: sleep 510ms once to test the real 500ms hot-plug timer end-to-end!
    signaled_events.clear();
    struct timespec req {0, 520'000'000L};
    nanosleep(&req, nullptr);
    ipc->TickVsync();

    for (uint32_t p = 0; p < 8u; ++p) {
        if (read_npad_style(p) != 1u) {
            std::fprintf(stderr, "FAIL: P%u expected style=1 after 8-pad hot-plug, got %u\n", p + 1, read_npad_style(p));
            return 1;
        }
        uint64_t btn = 0;
        int32_t lx = 0;
        read_npad_fullkey(p, &btn, &lx);
        if (btn == 0ull || lx == 0) {
            std::fprintf(stderr, "FAIL: P%u expected live btn/lx, got btn=0x%llx lx=%d\n",
                         p + 1, static_cast<unsigned long long>(btn), lx);
            return 1;
        }
        // Check adjacent players have distinct buttons (no cross-bleed!)
        if (p > 0) {
            uint64_t prev_btn = 0;
            int32_t prev_lx = 0;
            read_npad_fullkey(p - 1, &prev_btn, &prev_lx);
            if (btn == prev_btn) {
                std::fprintf(stderr, "FAIL: P%u buttons collided with P%u (0x%llx)\n",
                             p + 1, p, static_cast<unsigned long long>(btn));
                return 1;
            }
        }
    }
    bool p2_ev_fired = false;
    for (uint32_t ev : signaled_events) {
        if (ev == p2_style_ev) p2_ev_fired = true;
    }
    if (!p2_ev_fired) {
        std::fprintf(stderr, "FAIL: P2 style update event (0x%x) did not fire on hot-plug\n", p2_style_ev);
        return 1;
    }
    // Check live debug snapshot populated all 8 pads
    for (uint32_t p = 0; p < 8u; ++p) {
        if (!dbg.live_pads[p].connected || dbg.live_pads[p].npad_style != 1u) {
            std::fprintf(stderr, "FAIL: live_pads[%u] not populated\n", p);
            return 1;
        }
    }

    // 4) Test ControllerSupport applet (0x0C) with 8 players connected, then with 2 players, then Cancel!
    // Convert appletOE to domain
    BuildCmifReq(tls, 0u, nullptr, 0);
    tls[0] = 5u; // Control: ConvertCurrentObjectToDomain
    ipc->SendSyncRequest(am_h, kTlsVa);
    // OpenApplicationProxy (cmd=0) -> AmProxy
    BuildDomainReq(tls, 1u, 0u, nullptr, 0);
    ipc->SendSyncRequest(am_h, kTlsVa);
    const uint32_t am_proxy = ReadSfcoWord(tls, 4);
    // GetLibraryAppletCreator (cmd=11) -> AmLibraryAppletCreator
    BuildDomainReq(tls, am_proxy, 11u, nullptr, 0);
    ipc->SendSyncRequest(am_h, kTlsVa);
    const uint32_t creator = ReadSfcoWord(tls, 4);

    auto run_ctrl_support = [&](int8_t min_p, int8_t max_p, bool single,
                                uint8_t* out_cnt, uint32_t* out_sel, uint32_t* out_res) -> bool {
        uint32_t create_args[2] = {0x0Cu /*ControllerSupport*/, 0u};
        BuildDomainReq(tls, creator, 0u, create_args, 2);
        ipc->SendSyncRequest(am_h, kTlsVa);
        const uint32_t applet = ReadSfcoWord(tls, 4);
        if (applet == 0u) return false;

        // CreateStorage(0x430) for ControllerSupportArgNew
        uint32_t sz_args[2] = {0x430u, 0u};
        BuildDomainReq(tls, creator, 10u, sz_args, 2);
        ipc->SendSyncRequest(am_h, kTlsVa);
        const uint32_t st_obj = ReadSfcoWord(tls, 4);
        // Open storage -> accessor
        BuildDomainReq(tls, st_obj, 0u, nullptr, 0);
        ipc->SendSyncRequest(am_h, kTlsVa);
        const uint32_t st_acc = ReadSfcoWord(tls, 4);
        // Write header bytes to guest_ram[kBufVa] and Write(offset=0)
        std::memset(guest_ram.data() + kBufVa, 0, 0x430u);
        guest_ram[kBufVa + 0] = static_cast<uint8_t>(min_p);
        guest_ram[kBufVa + 1] = static_cast<uint8_t>(max_p);
        guest_ram[kBufVa + 5] = single ? 1u : 0u;
        uint32_t wr_args[2] = {0u, 0u};
        BuildDomainReq(tls, st_acc, 10u, wr_args, 2, 0u, kBufVa, 0x430u);
        ipc->SendSyncRequest(am_h, kTlsVa);
        // PushInData(st_obj)
        BuildDomainReq(tls, applet, 100u, nullptr, 0, st_obj);
        ipc->SendSyncRequest(am_h, kTlsVa);
        // Start()
        BuildDomainReq(tls, applet, 10u, nullptr, 0);
        ipc->SendSyncRequest(am_h, kTlsVa);
        // PopOutData() -> out_st
        BuildDomainReq(tls, applet, 101u, nullptr, 0);
        ipc->SendSyncRequest(am_h, kTlsVa);
        const uint32_t out_st = ReadSfcoWord(tls, 4);
        // Open out_st -> accessor -> Read(offset=0, 12B)
        BuildDomainReq(tls, out_st, 0u, nullptr, 0);
        ipc->SendSyncRequest(am_h, kTlsVa);
        const uint32_t out_acc = ReadSfcoWord(tls, 4);
        std::memset(guest_ram.data() + kBufVa, 0xAA, 16);
        uint32_t rd_args[2] = {0u, 0u};
        BuildDomainReq(tls, out_acc, 11u, rd_args, 2, 0u, 0u, 0u, kBufVa, 12u);
        ipc->SendSyncRequest(am_h, kTlsVa);

        *out_cnt = guest_ram[kBufVa + 0];
        *out_sel = ReadU32(guest_ram.data() + kBufVa + 4);
        *out_res = ReadU32(guest_ram.data() + kBufVa + 8);
        return true;
    };

    uint8_t cnt = 0;
    uint32_t sel = 99, res = 99;
    // 8 players connected, ask for 1..8 -> 8 players, Success
    if (!run_ctrl_support(1, 8, false, &cnt, &sel, &res) || cnt != 8u || sel != 0u || res != 0u) {
        std::fprintf(stderr, "FAIL: ControllerSupport 8P got cnt=%u sel=%u res=%u\n", cnt, sel, res);
        return 1;
    }
    // 8 players connected, ask for max=4 -> clamped to 4, Success
    if (!run_ctrl_support(2, 4, false, &cnt, &sel, &res) || cnt != 4u || res != 0u) {
        std::fprintf(stderr, "FAIL: ControllerSupport max=4 got cnt=%u res=%u\n", cnt, res);
        return 1;
    }
    // 8 players connected, single_mode=true -> 1 player, Success
    if (!run_ctrl_support(1, 4, true, &cnt, &sel, &res) || cnt != 1u || res != 0u) {
        std::fprintf(stderr, "FAIL: ControllerSupport single got cnt=%u res=%u\n", cnt, res);
        return 1;
    }

    // Restrict game to SetSupportedNpadIdType({No1, No2}) -> only P1 & P2 active in HID shmem!
    uint32_t two_ids[2] = {0u, 1u};
    std::memcpy(guest_ram.data() + kBufVa, two_ids, sizeof(two_ids));
    BuildCmifReq(tls, 102u, nullptr, 0, kBufVa, sizeof(two_ids));
    ipc->SendSyncRequest(hid_h, kTlsVa);
    if (read_npad_style(0) != 1u || read_npad_style(1) != 1u || read_npad_style(2) != 0u) {
        std::fprintf(stderr, "FAIL: SetSupportedNpadIdType({P1,P2}) styles=(%u,%u,%u)\n",
                     read_npad_style(0), read_npad_style(1), read_npad_style(2));
        return 1;
    }

    // Disconnect P2..P8 so only P1 remains, then ask ControllerSupport for min=2, max=4 -> Cancel (2)!
    for (uint32_t i = 1; i < 8u; ++i) {
        auto d = MakePad(0u, 128, 128, 128, 128, false);
        mariachii_host_set_mock_pad(i, static_cast<int32_t>(100 + (i & 3u)),
                                    (i < 4u) ? platform::kPadPortStandard : platform::kPadPortSpecial, &d, true);
    }
    ipc->TickVsync();
    if (!run_ctrl_support(2, 4, false, &cnt, &sel, &res) || cnt != 1u || res != 2u) {
        std::fprintf(stderr, "FAIL: ControllerSupport insufficient players got cnt=%u res=%u\n", cnt, res);
        return 1;
    }

    ipc->Shutdown();
    mariachii_host_reset_mock_pads();
    std::printf("PASS: TestIpcHleEightPlayerHidAndControllerSupport\n");
    return 0;
}

} // namespace

int RunMultiPadSelfTest() {
    if (TestMultiPadSetEightControllers() != 0) return 1;
    if (TestIpcHleEightPlayerHidAndControllerSupport() != 0) return 1;
    return 0;
}

// Exercise the same IPC transport and response readers without a guest package or account.
int RunLocalContentSelfTest() {
    constexpr uint32_t unsupported = (1u << 9) | 11u;
    constexpr uint32_t no_purchase = (400u << 9) | 164u;
    constexpr uint32_t tls_va = 0x1000;
    std::vector<uint8_t> ram(0x10000);
    auto* tls = reinterpret_cast<uint32_t*>(ram.data() + tls_va);
    auto ipc = std::make_unique<kernel::IpcHle>();
    ipc->Init(ram.data(), nullptr, nullptr, nullptr, nullptr);
    uint32_t sm = 0;
    std::memcpy(ram.data() + 0x2000, "sm:", 4);
    bool ok = ipc->ConnectToNamedPort(&sm, 0x2000) == 0 && sm != 0;
    auto request = [&](uint32_t handle, uint32_t object, uint32_t cmd, uint32_t result,
                       uint32_t offset = 0) {
        const uint32_t args[] = {offset, 1};
        if (object) BuildDomainReq(tls, object, cmd, args, 2);
        else BuildCmifReq(tls, cmd, args, 2);
        if (ipc->SendSyncRequest(handle, tls_va) || ReadSfcoWord(tls, 2) != result) {
            std::fprintf(stderr, "Unexpected local content reply for object %u command %u\n", object, cmd);
            ok = false;
        }
        if (result && (ReadCopyHandle(tls) || ReadMoveHandle(tls) || (object && tls[4]))) ok = false;
    };
    for (uint32_t root : {0u, 1u}) {
        uint32_t name[2]{};
        std::memcpy(name, "aoc:u", 5);
        BuildCmifReq(tls, 1, name, 2);
        ok &= !ipc->SendSyncRequest(sm, tls_va) && ReadSfcoWord(tls, 2) == 0;
        const uint32_t manager = ReadMoveHandle(tls);
        ok &= manager != 0;
        if (root) {
            BuildCmifReq(tls, 0, nullptr, 0);
            tls[0] = 5;
            ok &= !ipc->SendSyncRequest(manager, tls_va) && ReadSfcoWord(tls, 4) == root;
        }
        for (uint32_t cmd : {2u, 3u}) {
            request(manager, root, cmd, 0);
            ok &= ReadSfcoWord(tls, 4) == 0 && !ReadCopyHandle(tls);
        }
        request(manager, root, 3u, 0x280u, 1u);
        ipc->SetProgramId(0x0100000000020001ull);
        request(manager, root, 5u, 0);
        ok &= ReadSfcoWord(tls, 4) == 0x21000u && ReadSfcoWord(tls, 5) == 0x01000000u;
        request(manager, root, 50u, 0);
        ok &= !ReadCopyHandle(tls) && !ReadMoveHandle(tls);
        for (uint32_t cmd : {7u, 11u, 12u, 110u, 999u}) request(manager, root, cmd, unsupported);
        for (uint32_t create : {100u, 101u}) {
            request(manager, root, create, 0);
            const uint32_t child = root ? ReadSfcoWord(tls, 4) : 0;
            const uint32_t session = root ? manager : ReadMoveHandle(tls);
            ok &= root ? (tls[4] == 1 && child > 1) : session != 0;
            request(session, child, 0, 0);
            request(session, child, 1, 0);
            request(session, child, 2, 0);
            ok &= ReadCopyHandle(tls) != 0;
            for (uint32_t cmd : {3u, 4u}) request(session, child, cmd, no_purchase);
            for (uint32_t cmd : {5u, 7u, 100u, 999u}) request(session, child, cmd, unsupported);
        }
        if (root) request(manager, 999999u, 2, 0xE401);
        std::memset(tls, 0, 256);
        tls[0] = 16u + 7u;
        ok &= !ipc->SendSyncRequest(manager, tls_va) && tls[2] == unsupported;
    }

    // Verify local addon data storages bundled inside the active NUP archive
    // can be enumerated, prepared, and mounted while non-existent indices remain unsupported.
    {
        constexpr uint64_t kProgTid = 0x0400000000020001ull;
        constexpr uint64_t kAddonTid = 0x0100000000021003ull;
        struct DirRec {
            std::string name;
            std::vector<uint32_t> kids;
        };
        struct FileRec {
            std::string name;
            std::string data;
        };
        struct PkgRec {
            uint64_t tid;
            uint32_t rdir, edir, rfdir, ver;
            uint8_t kind, flags;
        };
        std::vector<DirRec> dirs = {
            {"", {}}, {"exefs", {}}, {"romfs", {}},
            {"", {}}, {"romfs", {}},
        };
        std::vector<FileRec> files = {
            {"main", "NSO0"},
            {"main.npdm", "META"},
            {"addon.bin", "ADDON_DATA_OK"},
        };
        const uint32_t dc = static_cast<uint32_t>(dirs.size());
        dirs[0].kids = {1u, 2u};
        dirs[1].kids = {dc + 0u, dc + 1u};
        dirs[3].kids = {4u};
        dirs[4].kids = {dc + 2u};
        const std::vector<PkgRec> pkgs = {
            {kProgTid, 0u, 1u, 2u, 0u, loader::NupArchive::kPkgBase, 0u},
            {kAddonTid, 3u, UINT32_MAX, 4u, 0u, loader::NupArchive::kPkgAddon, 0u},
        };
        std::string pool;
        auto add_str = [&](const std::string& s) -> std::pair<uint32_t, uint32_t> {
            const uint32_t o = static_cast<uint32_t>(pool.size());
            pool.append(s);
            return {o, static_cast<uint32_t>(s.size())};
        };
        std::vector<std::pair<uint32_t, uint32_t>> dnames, fnames;
        for (const auto& d : dirs) dnames.push_back(add_str(d.name));
        for (const auto& f : files) fnames.push_back(add_str(f.name));
        std::vector<uint32_t> kids_flat;
        std::vector<std::pair<uint32_t, uint32_t>> dir_kid_spans;
        for (const auto& d : dirs) {
            dir_kid_spans.push_back({static_cast<uint32_t>(kids_flat.size()), static_cast<uint32_t>(d.kids.size())});
            kids_flat.insert(kids_flat.end(), d.kids.begin(), d.kids.end());
        }
        auto align16 = [](uint64_t v) { return (v + 15ull) & ~15ull; };
        const uint64_t toc_off = 0x80ull;
        const uint64_t fixed_sz = 0x30ull + pkgs.size() * 0x40ull + dirs.size() * 0x18ull + files.size() * 0x50ull;
        const uint64_t pool_off = fixed_sz + kids_flat.size() * 4ull;
        const uint64_t toc_size = pool_off + pool.size();
        const uint64_t blob_off = align16(toc_off + toc_size);
        std::vector<uint64_t> foffs;
        uint64_t cur = blob_off;
        for (const auto& f : files) {
            foffs.push_back(cur);
            cur = align16(cur + f.data.size());
        }
        std::vector<uint8_t> img(static_cast<size_t>(cur), 0u);
        std::memcpy(img.data(), "NUP\x01", 4);
        const uint16_t hsz = 0x80u, hver = 1u;
        const uint32_t pcnt = static_cast<uint32_t>(pkgs.size());
        std::memcpy(img.data() + 0x04, &hsz, 2);
        std::memcpy(img.data() + 0x06, &hver, 2);
        std::memcpy(img.data() + 0x08, &toc_off, 8);
        std::memcpy(img.data() + 0x10, &toc_size, 8);
        std::memcpy(img.data() + 0x38, &blob_off, 8);
        std::memcpy(img.data() + 0x40, &cur, 8);
        std::memcpy(img.data() + 0x48, &pcnt, 4);
        uint8_t* t = img.data() + toc_off;
        const uint32_t tmagic = 0x01434F54u;
        const uint64_t dcnt64 = dirs.size(), fcnt64 = files.size(), psz64 = pool.size();
        std::memcpy(t + 0x00, &tmagic, 4);
        std::memcpy(t + 0x04, &pcnt, 4);
        std::memcpy(t + 0x08, &dcnt64, 8);
        std::memcpy(t + 0x10, &fcnt64, 8);
        std::memcpy(t + 0x18, &pool_off, 8);
        std::memcpy(t + 0x20, &psz64, 8);
        size_t pos = 0x30u;
        for (const auto& p : pkgs) {
            std::memcpy(t + pos + 0x00, &p.tid, 8);
            std::memcpy(t + pos + 0x08, &p.rdir, 4);
            std::memcpy(t + pos + 0x0C, &p.edir, 4);
            std::memcpy(t + pos + 0x10, &p.rfdir, 4);
            std::memcpy(t + pos + 0x14, &p.ver, 4);
            t[pos + 0x18] = p.kind;
            t[pos + 0x19] = p.flags;
            pos += 0x40u;
        }
        for (size_t i = 0; i < dirs.size(); ++i) {
            std::memcpy(t + pos + 0x00, &dnames[i].first, 4);
            std::memcpy(t + pos + 0x04, &dnames[i].second, 4);
            std::memcpy(t + pos + 0x08, &dir_kid_spans[i].first, 4);
            std::memcpy(t + pos + 0x0C, &dir_kid_spans[i].second, 4);
            pos += 0x18u;
        }
        for (size_t i = 0; i < files.size(); ++i) {
            const uint64_t sz = files[i].data.size();
            std::memcpy(t + pos + 0x00, &fnames[i].first, 4);
            std::memcpy(t + pos + 0x04, &fnames[i].second, 4);
            std::memcpy(t + pos + 0x08, &sz, 8);
            std::memcpy(t + pos + 0x10, &foffs[i], 8);
            std::memcpy(t + pos + 0x18, &sz, 8);
            t[pos + 0x40] = 0u;
            pos += 0x50u;
            std::memcpy(img.data() + foffs[i], files[i].data.data(), files[i].data.size());
        }
        std::memcpy(t + pos, kids_flat.data(), kids_flat.size() * 4u);
        std::memcpy(t + pool_off, pool.data(), pool.size());

        const std::string tmp_nup = "/tmp/mariachii_aoc_test_" + std::to_string(::getpid()) + ".nup";
        FILE* fp = std::fopen(tmp_nup.c_str(), "wb");
        ok &= (fp != nullptr);
        if (fp) {
            std::fwrite(img.data(), 1, img.size(), fp);
            std::fclose(fp);
        }
        loader::NupArchive nup;
        ok &= nup.Open(tmp_nup.c_str());
        if (nup.IsOpen()) {
            ipc->SetProgramId(kProgTid);
            ipc->MountNupArchive(&nup);
            uint32_t name[2]{};
            std::memcpy(name, "aoc:u", 5);
            BuildCmifReq(tls, 1, name, 2);
            ok &= !ipc->SendSyncRequest(sm, tls_va) && ReadSfcoWord(tls, 2) == 0;
            const uint32_t aoc = ReadMoveHandle(tls);
            ok &= (aoc != 0);
            BuildCmifReq(tls, 0, nullptr, 0);
            tls[0] = 5;
            ok &= !ipc->SendSyncRequest(aoc, tls_va) && ReadSfcoWord(tls, 4) == 1u;
            request(aoc, 1u, 2u, 0u);
            ok &= (ReadSfcoWord(tls, 4) == 1u);
            constexpr uint32_t list_dst = 0x3000;
            std::memset(ram.data() + list_dst, 0, 16);
            const uint32_t list_args[] = {0u, 4u};
            BuildDomainReq(tls, 1u, 3u, list_args, 2u, 0u, 0, 0, list_dst, 16);
            ok &= !ipc->SendSyncRequest(aoc, tls_va) && ReadSfcoWord(tls, 2) == 0 &&
                  ReadSfcoWord(tls, 4) == 1u && ReadU32(ram.data() + list_dst) == 3u;
            request(aoc, 1u, 5u, 0u);
            ok &= (ReadSfcoWord(tls, 4) == 0x21000u && ReadSfcoWord(tls, 5) == 0x01000000u);
            request(aoc, 1u, 7u, 0u, 3u);
            request(aoc, 1u, 7u, unsupported, 9u);
            request(aoc, 1u, 11u, 0u, 0x21003u);
            request(aoc, 1u, 12u, 0u, 0x21003u);
            request(aoc, 1u, 110u, unsupported);
            ipc->MountNupArchive(nullptr);
            nup.Close();
        }
        ::unlink(tmp_nup.c_str());
    }
    ipc->Shutdown();
    if (!ok) std::fprintf(stderr, "FAIL: local inventory and purchase event state\n");
    return ok ? 0 : 1;
}

// Exercise the guest IPC interface, including the distinction between the
// system setting and the application's negotiated launch language.
int RunGameLanguageSelfTest() {
    constexpr uint32_t tls_va = 0x1000, dest = 0x100000;
    std::vector<uint8_t> ram(dest + 0x1000);
    auto* tls = reinterpret_cast<uint32_t*>(ram.data() + tls_va);
    auto ipc = std::make_unique<kernel::IpcHle>();
    ipc->Init(ram.data(), nullptr, nullptr, nullptr, nullptr);
    bool ok = true;
    auto check = [&](bool passed, const char* name) {
        if (!passed) std::fprintf(stderr, "Game language test failed: %s\n", name);
        ok &= passed;
    };
    auto send = [&](uint32_t handle) {
        check(ipc->SendSyncRequest(handle, tls_va) == 0 && ReadSfcoWord(tls, 2) == 0, "IPC reply");
        return ReadSfcoWord(tls, 4);
    };
    uint32_t sm = 0;
    std::memcpy(ram.data() + 0x2000, "sm:", 4);
    check(!ipc->ConnectToNamedPort(&sm, 0x2000) && sm, "service manager");
    auto open = [&](const char* name) {
        uint32_t args[2]{};
        std::memcpy(args, name, std::strlen(name));
        BuildCmifReq(tls, 1, args, 2);
        send(sm);
        return ReadMoveHandle(tls);
    };
    const auto settings = open("set"), sys = open("set:sys"), app = open("appletOE");
    auto domain = [&](uint32_t handle) {
        BuildCmifReq(tls, 0, nullptr, 0);
        tls[0] = 5;
        return send(handle);
    };
    const auto root = domain(app);
    BuildDomainReq(tls, root, 0, nullptr, 0);
    const auto proxy = send(app);
    BuildDomainReq(tls, proxy, 20, nullptr, 0);
    const auto functions = send(app);
    check(root && proxy && functions, "application functions");
    auto matches = [&](uint32_t handle, const char* expected) {
        const uint32_t words[] = {send(handle), ReadSfcoWord(tls, 5)};
        char code[8]{};
        std::memcpy(code, expected, std::strlen(expected));
        check(std::memcmp(words, code, sizeof(code)) == 0, expected);
    };
    auto desired = [&](uint32_t mask, const char* expected) {
        ipc->SetSupportedLanguages(mask);
        BuildDomainReq(tls, functions, 21, nullptr, 0);
        matches(app, expected);
    };

    desired(0, "en-US");
    constexpr const char* codes[] = {
        "en-US", "en-GB", "ja", "fr", "de", "es-419", "es", "it", "nl",
        "fr-CA", "pt", "ru", "ko", "zh-Hant", "zh-Hans", "pt-BR", "pl", "th",
    };
    for (unsigned slot = 0; slot < std::size(codes); ++slot) {
        ipc->SetSystemLanguage(slot);
        desired(0, codes[slot]);
        desired(1u | (1u << slot), codes[slot]);
        desired(1u, "en-US");
        BuildCmifReq(tls, 0, nullptr, 0);
        matches(settings, codes[slot]);
        std::memset(tls, 0, 256);
        tls[0] = 16;
        check(!ipc->SendSyncRequest(settings, tls_va) && tls[2] == 0 &&
              std::strncmp(reinterpret_cast<const char*>(tls + 3), codes[slot], 8) == 0, "TIPC language");
    }
    ipc->SetSystemLanguage(9);
    const uint32_t attempted_change[] = {'j' | ('a' << 8), 0};
    BuildCmifReq(tls, 0, attempted_change, 2);
    check(!ipc->SendSyncRequest(sys, tls_va) && ReadSfcoWord(tls, 2) != 0, "system setter unavailable");
    desired(1u | (1u << 3), "fr");
    desired(1u | (1u << 1), "en-US");
    desired((1u << 1) | (1u << 4), "en-GB");
    desired((1u << 2) | (1u << 4), "ja");
    desired(1u << 31, "fr-CA");
    ipc->SetSystemLanguage(6);
    desired(1u | (1u << 5), "es-419");
    ipc->SetSystemLanguage(10);
    desired(1u | (1u << 15), "pt-BR");
    ipc->SetSystemLanguage(999);
    desired(0, "en-US");

    // IDs for settings conversion are not application-mask bit indices.
    for (uint32_t cmd : {3u, 6u}) {
        BuildCmifReq(tls, cmd, nullptr, 0);
        check(send(settings) == (cmd == 3 ? 15u : 18u), "available count");
    }
    const uint32_t id = 13;
    BuildCmifReq(tls, 2, &id, 1);
    matches(settings, "fr-CA");
    const auto set_root = domain(settings);
    std::memset(ram.data() + dest, 0xff, 256);
    BuildDomainReq(tls, set_root, 5, nullptr, 0, 0, 0, 0, dest, 256);
    check(send(settings) == 18 && !std::memcmp(ram.data() + dest, "ja\0", 3) &&
          !std::memcmp(ram.data() + dest + 17 * 8, "pt-BR\0", 6) && ram[dest + 18 * 8] == 0xff,
          "modern language list in receive buffer");
    std::memset(ram.data() + dest, 0xff, 32);
    BuildDomainReq(tls, set_root, 1, nullptr, 0);
    const uint32_t c = 2 + tls[1];
    tls[1] |= 3u << 10;
    tls[c] = dest;
    tls[c + 1] = 19u << 16;
    check(send(settings) == 2 && !std::memcmp(ram.data() + dest + 8, "en-US\0", 6) &&
          ram[dest + 16] == 0xff, "legacy list does not write partial codes");
    ipc->Shutdown();
    return ok ? 0 : 1;
}

// Adapted from the PR #17 storage tests. Use real CMIF requests, the HID ticker
// and a mock physical pad, without a fake dialog or timing-dependent sleeps.
int RunKeyboardSelfTest() {
#define KB_CHECK(x) do { if (!(x)) { std::fprintf(stderr, "keyboard:%d: %s\n", __LINE__, #x); return 1; } } while (0)
    using Buffer = std::vector<uint8_t>;
    using Keyboard = ui::JardinKeyboard;
    constexpr uint64_t tls_va = 0x80000, buf_va = 0x90000, hid_va = 0x10000;
    Buffer ram(0x100000);
    auto* tls = reinterpret_cast<uint32_t*>(ram.data() + tls_va);
    mariachii_host_reset_mock_pads();
    auto pad = MakePad(0, 128, 128, 128, 128);
    auto send = [&] { mariachii_host_set_mock_pad(0, 100, platform::kPadPortStandard, &pad, true); };
    send();
    auto ipc = std::make_unique<kernel::IpcHle>();
    ipc->Init(ram.data(), nullptr, nullptr, nullptr, nullptr);
    std::vector<uint32_t> signals;
    ipc->SetEventSignaler([](void* c, uint32_t h) { static_cast<std::vector<uint32_t>*>(c)->push_back(h); },
                          &signals);
    ipc->SetEventClearer([](void* c, uint32_t h) { std::erase(*static_cast<std::vector<uint32_t>*>(c), h); });
    auto signaled = [&](uint32_t h) { return std::find(signals.begin(), signals.end(), h) != signals.end(); };
    ipc->PopulateSharedMemory(kernel::IpcHle::kHidShmemHandle, hid_va, kernel::IpcHle::kHidShmemSize);
    std::memcpy(ram.data() + buf_va, "sm:", 4);
    uint32_t sm = 0;
    KB_CHECK(!ipc->ConnectToNamedPort(&sm, buf_va));
    uint32_t name[2];
    std::memcpy(name, "appletOE", 8);
    BuildCmifReq(tls, 1, name, 2);
    ipc->SendSyncRequest(sm, tls_va);
    const auto am = ReadMoveHandle(tls);
    BuildCmifReq(tls, 0, nullptr, 0);
    tls[0] = 5;
    ipc->SendSyncRequest(am, tls_va);
    auto call = [&](uint32_t obj, uint32_t cmd, const uint32_t* args = nullptr, uint32_t n = 0, uint32_t in = 0) {
        BuildDomainReq(tls, obj, cmd, args, n, in);
        ipc->SendSyncRequest(am, tls_va);
        return ReadSfcoWord(tls, 4);
    };
    const auto creator = call(call(1, 0), 11);
    auto result = [&] { return ReadSfcoWord(tls, 2); };
    const uint32_t zero[]{0u, 0u};
    auto storage = [&](const Buffer& data) {
        const uint32_t size[]{static_cast<uint32_t>(data.size()), 0u};
        const auto obj = call(creator, 10, size, 2);
        const auto acc = call(obj, 0);
        std::memcpy(ram.data() + buf_va, data.data(), data.size());
        BuildDomainReq(tls, acc, 10, zero, 2, 0, buf_va, data.size());
        ipc->SendSyncRequest(am, tls_va);
        return obj;
    };
    auto pop = [&](uint32_t app, uint32_t cmd) {
        const auto obj = call(app, cmd);
        if (result() != 0) return Buffer{};
        const auto acc = call(obj, 0);
        const auto size = call(acc, 0);
        if (size > 4096) return Buffer{};
        BuildDomainReq(tls, acc, 11, zero, 2, 0, 0, 0, buf_va, size);
        ipc->SendSyncRequest(am, tls_va);
        return Buffer(ram.begin() + buf_va, ram.begin() + buf_va + size);
    };
    auto start = [&](uint32_t mode, Buffer config, Buffer work = {}) {
        const uint32_t args[]{0x11u, mode};
        const auto app = call(creator, 0, args, 2);
        call(app, 100, nullptr, 0, storage(Buffer(0x20)));
        call(app, 100, nullptr, 0, storage(config));
        if (!work.empty()) call(app, 100, nullptr, 0, storage(work));
        call(app, 10);
        ipc->TickVsync();
        return app;
    };
    auto put = [](Buffer& data, size_t off, uint32_t v) { std::memcpy(data.data() + off, &v, 4); };
    auto full = [&](bool nx2, bool check, bool no_cancel = false) {
        Buffer config(nx2 ? 0x530 : 0x4c8), work(64);
        put(config, 0x20, 1);
        std::memcpy(config.data() + 0x24, u"Name", 8);
        put(config, 0x3ac, 12);
        put(config, 0x3b0, 2);
        put(config, nx2 ? 0x3bc : 0x3c0, 16);
        put(config, nx2 ? 0x3c0 : 0x3c4, 2);
        config[nx2 ? 0x3aa : 0x3bd] = nx2;
        config[nx2 ? 0x48d : 0x3d0] = check;
        config[nx2 ? 0x48e : 0x4b5] = no_cancel;
        std::memcpy(work.data() + 16, u"Ñu", 4);
        return start(0, config, work);
    };
    auto hold = [&](uint32_t b, uint8_t rx = 128) {
        pad.buttons = b;
        pad.right_x = rx;
        send();
        ipc->TickVsync();
    };
    auto key = [&](uint32_t b) { hold(b); hold(0); };
    auto guest_buttons = [&] {
        const auto* lifo = ram.data() + hid_va + 0x9a00 + 0x28;
        return ReadU64(lifo + 0x30 + ReadU64(lifo + 0x10) * 0x30);
    };
    Keyboard view;
    auto visible = [&] { return ipc->Keyboard().Snapshot(view); };
    auto push = [&](uint32_t app, Buffer b) { call(app, 103, nullptr, 0, storage(b)); };
    constexpr uint32_t cross = 0x4000, circle = 0x2000, square = 0x8000, done = 0x200, shift = 0x100;
    uint32_t app = full(true, true, true);
    KB_CHECK(visible() && view.maximum == 12 && view.minimum == 2 && view.hint == u"Name" && view.text == u"Ñu");
    key(cross);
    key(square);
    key(done);
    KB_CHECK(visible() && view.text == u"Ñ" && pop(app, 104).empty());
    key(circle);
    key(done);
    auto check = pop(app, 104);
    KB_CHECK(check.size() >= 12 && ReadU64(check.data()) == 4 && !std::memcmp(check.data() + 8, "Ñq", 4));
    Buffer verdict(0x7d8);
    verdict[0] = 1;
    std::memcpy(verdict.data() + 4, "Try again", 9);
    push(app, verdict);
    KB_CHECK(visible() && view.prompt == Keyboard::Prompt::Error && view.message == u"Try again");
    hold(0);
    key(circle);
    key(done);
    KB_CHECK(!pop(app, 104).empty());
    verdict[0] = 2;
    std::memcpy(verdict.data() + 4, "Use this?", 9);
    push(app, verdict);
    KB_CHECK(visible() && view.prompt == Keyboard::Prompt::Confirm && view.message == u"Use this?");
    KB_CHECK(!call(app, 1) && pop(app, 101).empty() && result() == 0x480);
    hold(0);
    key(cross);
    KB_CHECK(visible() && view.text == u"Ñq" && view.prompt == Keyboard::Prompt::Editing);
    key(done);
    KB_CHECK(!pop(app, 104).empty());
    push(app, verdict);
    hold(0);
    key(circle);
    auto out = pop(app, 101);
    KB_CHECK(out.size() == 0x7d8 && !ReadU32(out.data()) && !std::memcmp(out.data() + 4, "Ñq", 4));
    KB_CHECK(pop(app, 101).empty() && result() == 0x480 && !visible());
    for (const auto exit_cmd : {20u, 25u}) {
        app = full(true, true);
        key(done);
        KB_CHECK(!pop(app, 104).empty());
        call(app, 30);
        KB_CHECK(!call(app, 1));
        call(app, exit_cmd);
        call(app, exit_cmd);
        push(app, Buffer(0x7d8));
        out = pop(app, 101);
        KB_CHECK(out.size() == 0x7d8 && ReadU32(out.data()) == 1 && ReadU32(out.data() + 4) == 0);
        KB_CHECK(pop(app, 101).empty() && !visible());
    }
    app = full(false, false);
    key(done);
    out = pop(app, 101);
    KB_CHECK(out.size() == 0x7d8 && !ReadU32(out.data()) && !std::memcmp(out.data() + 4, u"Ñu", 6));
    app = full(true, false);
    key(cross);
    out = pop(app, 101);
    KB_CHECK(out.size() == 0x7d8 && ReadU32(out.data()) == 1);
    app = full(true, true);
    key(done);
    KB_CHECK(!pop(app, 104).empty());
    push(app, Buffer(0x7d8));
    KB_CHECK(call(app, 1) && pop(app, 101).size() == 0x7d8);
    // Match gameplay A and B after swapping the face buttons, including
    // confirmation and input suppression until the selecting button is up.
    ipc->SetUiRuntimeConfig(ui::PadMap::Default(false), 10, 0, nullptr);
    app = full(true, true);
    KB_CHECK(visible() && view.Source(Keyboard::Shortcut::Select) == 0 &&
             view.Source(Keyboard::Shortcut::Back) == 1);
    key(cross);
    KB_CHECK(visible() && view.text == u"Ñuq");
    key(done);
    KB_CHECK(!pop(app, 104).empty());
    push(app, verdict);
    hold(0);
    key(circle);
    KB_CHECK(visible() && view.prompt == Keyboard::Prompt::Editing && view.text == u"Ñuq");
    key(done);
    KB_CHECK(!pop(app, 104).empty());
    push(app, verdict);
    hold(0);
    hold(cross);
    KB_CHECK(!visible() && guest_buttons() == 0);
    hold(cross);
    KB_CHECK(guest_buttons() == 0);
    hold(0);
    hold(cross);
    KB_CHECK(guest_buttons() == 1);
    hold(0);
    out = pop(app, 101);
    KB_CHECK(out.size() == 0x7d8 && !ReadU32(out.data()) && !std::memcmp(out.data() + 4, "Ñuq", 5));
    // Both actions moved off their original buttons. Cancel must stay
    // captured until release, just like confirmation.
    ui::PadMap custom;
    custom.Assign(2, 1); // Square selects.
    custom.Assign(3, 0); // Triangle cancels.
    constexpr uint32_t triangle = 0x1000;
    ipc->SetUiRuntimeConfig(custom, 10, 0, nullptr);
    app = full(true, false);
    key(square);
    KB_CHECK(visible() && view.text == u"Ñuq");
    hold(triangle);
    KB_CHECK(!visible() && guest_buttons() == 0);
    hold(triangle);
    KB_CHECK(guest_buttons() == 0);
    hold(0);
    hold(triangle);
    KB_CHECK(guest_buttons() == 2);
    hold(0);
    out = pop(app, 101);
    KB_CHECK(out.size() == 0x7d8 && ReadU32(out.data()) == 1);
    ipc->SetUiRuntimeConfig({}, 10, 0, nullptr);
    for (const bool modern : {false, true}) {
        app = start(modern ? 3 : 1, Buffer(8));
        call(app, 106);
        const auto event = ReadCopyHandle(tls);
        KB_CHECK(event && !signaled(event) && !visible() && !call(app, 1));
        if (modern) {
            push(app, {13, 0, 0, 0, 1});
            push(app, {14, 0, 0, 0, 1});
        }
        const size_t len = modern ? 0x4e8 : 0x4a0;
        const size_t appear = 4 + (modern ? 0x18 : 0x20);
        Buffer calc(4 + len);
        put(calc, 0, 10);
        put(calc, 8, len);
        put(calc, 12, 1 | 4 | 0x20);
        put(calc, appear + 0x20, 2);
        calc[4 + (modern ? 0x484 : 0x45c)] = modern;
        push(app, Buffer(calc.begin(), calc.end() - 1));
        KB_CHECK(!visible());
        push(app, calc);
        KB_CHECK(visible() && view.maximum == 2 && signaled(event));
        while (!pop(app, 104).empty()) {}
        KB_CHECK(!signaled(event));
        hold(0);
        key(shift);
        key(shift);
        hold(circle);
        KB_CHECK(guest_buttons() == 0 && visible() && view.text == u"Q" && view.shift == Keyboard::Shift::Locked);
        hold(0);
        key(circle);
        key(circle);
        KB_CHECK(visible() && view.text == u"QQ" && signaled(event));
        const size_t end = 8 + (modern ? 0x7d4 : 0x3ec);
        for (unsigned n = 1; n <= 2; ++n) {
            out = pop(app, 104);
            KB_CHECK(out.size() == end + 16 + modern && ReadU32(out.data()) == 3);
            KB_CHECK(ReadU32(out.data() + 4) == (modern ? 15 : 2) && ReadU32(out.data() + end) == n);
            KB_CHECK(ReadU32(out.data() + end + 12) == n && signaled(event) == (n == 1));
        }
        KB_CHECK(pop(app, 104).empty());
        hold(0, 0);
        hold(0);
        out = pop(app, 104);
        KB_CHECK(out.size() == end + 8 + modern && ReadU32(out.data() + 4) == (modern ? 16 : 3));
        KB_CHECK(ReadU32(out.data() + end + 4) == 1);
        key(square);
        KB_CHECK(pop(app, 104).size() == end + 16 + modern);
        hold(done);
        KB_CHECK(!visible() && guest_buttons() == 0 && !call(app, 1));
        hold(done);
        KB_CHECK(guest_buttons() == 0);
        hold(0);
        hold(circle);
        KB_CHECK(guest_buttons() == 1);
        hold(0);
        out = pop(app, 104);
        KB_CHECK(out.size() == end + 4 && ReadU32(out.data() + 4) == (modern ? 9 : 5));
        KB_CHECK(ReadU32(out.data() + end) == 1 && out[8] == 'Q');
        while (!pop(app, 104).empty()) {}
        put(calc, 12, 4);
        put(calc, appear + 0x20, 24);
        push(app, calc);
        KB_CHECK(visible() && view.maximum == 24);
        while (!pop(app, 104).empty()) {}
        hold(0);
        key(cross);
        out = pop(app, 104);
        KB_CHECK(out.size() == 8 && ReadU32(out.data() + 4) == 6 && !visible() && !call(app, 1));
        push(app, {4, 0, 0, 0});
        KB_CHECK(call(app, 1) && pop(app, 101).empty() && !signaled(event));
    }
    ipc->Shutdown();
    mariachii_host_reset_mock_pads();
    std::puts("PASS: keyboard full-screen, validation, cancellation, live UTF-8/UTF-16 and HID isolation");
    return 0;
#undef KB_CHECK
}
