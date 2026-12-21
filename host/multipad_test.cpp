#include "gpu/debug_server.h"
#include "kernel/ipc_hle.h"
#include "platform/ps5/pad_state.h"

#include <cstdio>
#include <cstring>
#include <memory>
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

// The keyboard answers from its own thread, so the applet's state is polled.
bool TestSoftwareKeyboard(kernel::IpcHle& ipc, uint32_t* tls, uint64_t tls_va, std::vector<uint8_t>& ram,
                          uint64_t buf_va, uint32_t am_h, uint32_t creator) {
    static int asked = 0;
    static std::u16string seen_title, seen_text;
    static bool cancel = false;
    platform::host_keyboard = [](platform::KeyboardRequest& r) {
        ++asked;
        seen_title = r.title;
        if (asked != 2 && asked != 3) seen_text = r.text;
        if (cancel) return platform::KeyboardResult::Cancelled;
        r.text = asked == 1 ? u"" : u"\u00d1u"; // shorter than the minimum first
        return platform::KeyboardResult::Accepted;
    };
    auto call = [&](uint32_t obj, uint32_t cmd, const uint32_t* args = nullptr, uint32_t n = 0, uint32_t in = 0) {
        BuildDomainReq(tls, obj, cmd, args, n, in);
        ipc.SendSyncRequest(am_h, tls_va);
        return ReadSfcoWord(tls, 4);
    };
    auto storage = [&](const std::vector<uint8_t>& data) {
        const uint32_t size[2] = {static_cast<uint32_t>(data.size()), 0u}, zero[2] = {0u, 0u};
        const uint32_t obj = call(creator, 10u, size, 2);
        const uint32_t acc = call(obj, 0u);
        std::memcpy(ram.data() + buf_va, data.data(), data.size());
        BuildDomainReq(tls, acc, 10u, zero, 2, 0u, buf_va, data.size());
        ipc.SendSyncRequest(am_h, tls_va);
        return obj;
    };
    auto read = [&](uint32_t obj) {
        const uint32_t zero[2] = {0u, 0u};
        const uint32_t acc = call(obj, 0u);
        BuildDomainReq(tls, acc, 11u, zero, 2, 0u, 0u, 0u, buf_va, 0x7D8u);
        ipc.SendSyncRequest(am_h, tls_va);
        return std::vector<uint8_t>(ram.begin() + static_cast<long>(buf_va), ram.begin() + static_cast<long>(buf_va) + 0x7D8);
    };
    auto start = [&](bool nx2, bool utf8, bool check) {
        std::vector<uint8_t> config(nx2 ? 0x530u : 0x4C8u), work(64);
        auto put = [&](size_t ofs, uint32_t v) { std::memcpy(config.data() + ofs, &v, 4); };
        std::memcpy(config.data() + 0x24, u"Name", 8);
        put(0x3AC, 8u);
        put(0x3B0, 1u);
        put(nx2 ? 0x3BC : 0x3C0, 16u);
        put(nx2 ? 0x3C0 : 0x3C4, 2u);
        config[nx2 ? 0x3AA : 0x3BD] = utf8;
        config[nx2 ? 0x48D : 0x3D0] = check;
        std::memcpy(work.data() + 16, u"ab", 4);
        const uint32_t args[2] = {0x11u, 0u};
        const uint32_t applet = call(creator, 0u, args, 2);
        for (const auto& data : {std::vector<uint8_t>(0x20), config, work}) {
            call(applet, 100u, nullptr, 0, storage(data));
        }
        call(applet, 10u);
        return applet;
    };
    auto wait = [&](uint32_t applet) {
        for (int i = 0; i < 2000; ++i) {
            if (call(applet, 1u) == 1u) return true;
            usleep(1000);
        }
        return false;
    };
    auto result = [](uint32_t* t) { return ReadSfcoWord(t, 2); };

    // Switch 2 layout, UTF-8, text checked by the title: refused once, then taken.
    uint32_t applet = start(true, true, true);
    for (const uint8_t verdict : {uint8_t{1}, uint8_t{0}}) {
        uint32_t obj = 0;
        for (int i = 0; i < 2000 && obj == 0u; ++i) {
            const uint32_t got = call(applet, 104u);
            if (result(tls) == 0u) obj = got;
            else usleep(1000);
        }
        if (obj == 0u) return false;
        const auto text = read(obj);
        if (ReadU64(text.data()) != 4u || std::memcmp(text.data() + 8, "\xC3\x91u", 4) != 0) return false;
        call(applet, 101u);
        if (result(tls) != 0x480u) return false; // no answer before the check passes
        std::vector<uint8_t> reply(0x7D8);
        reply[0] = verdict;
        call(applet, 103u, nullptr, 0, storage(reply));
    }
    if (!wait(applet) || asked != 3 || seen_title != u"Name" || seen_text != u"ab") return false;
    seen_text.clear();
    auto out = read(call(applet, 101u));
    if (ReadU32(out.data()) != 0u || std::memcmp(out.data() + 4, "\xC3\x91u", 4) != 0) return false;

    // Older layout, UTF-16, unchecked.
    applet = start(false, false, false);
    if (!wait(applet) || seen_text != u"ab") return false;
    out = read(call(applet, 101u));
    if (ReadU32(out.data()) != 0u || std::memcmp(out.data() + 4, u"\u00d1u", 6) != 0) return false;

    cancel = true;
    applet = start(true, false, true);
    if (!wait(applet)) return false;
    out = read(call(applet, 101u));
    platform::host_keyboard = nullptr;
    return ReadU32(out.data()) == 1u && ReadU32(out.data() + 4) == 0u;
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

    if (!TestSoftwareKeyboard(*ipc, tls, kTlsVa, guest_ram, kBufVa, am_h, creator)) {
        std::fprintf(stderr, "FAIL: software keyboard\n");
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
    auto request = [&](uint32_t handle, uint32_t object, uint32_t cmd, uint32_t result) {
        const uint32_t args[] = {0, 1};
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
        for (uint32_t cmd : {7u, 11u, 12u, 50u, 110u, 999u}) request(manager, root, cmd, unsupported);
        for (uint32_t create : {100u, 101u}) {
            request(manager, root, create, 0);
            const uint32_t child = root ? ReadSfcoWord(tls, 4) : 0;
            const uint32_t session = root ? manager : ReadMoveHandle(tls);
            ok &= root ? (tls[4] == 1 && child > 1) : session != 0;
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
    ipc->Shutdown();
    if (!ok) std::fprintf(stderr, "FAIL: local inventory and purchase event state\n");
    return ok ? 0 : 1;
}
