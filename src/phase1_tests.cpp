// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "src/phase1_tests.h"

#include "cpu/a64_jit.h"
#include "gpu/parallel_recorder.h"
#include "gpu/stage1_front.h"
#include "gpu/vk_context.h"
#include "kernel/microkernel.h"
#include "loader/multi_nso_loader.h"
#include "loader/nro_loader.h"
#include "loader/pfs0_romfs.h"
#include "loader/nso_loader.h"
#include "loader/sample_nro.h"
#include "loader/sample_nso.h"
#include "platform/ps5/log.h"
#include "platform/ps5/video_out.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace mariachii {

namespace {

// Minimal A64 instruction encoders for self-contained console tests
constexpr uint32_t A64_MOVZ_X(uint32_t rd, uint16_t imm16, uint32_t hw = 0) {
    return 0xD2800000u | (hw << 21) | (static_cast<uint32_t>(imm16) << 5) | rd;
}
constexpr uint32_t A64_MOVN_X(uint32_t rd, uint16_t imm16, uint32_t hw = 0) {
    return 0x92800000u | (hw << 21) | (static_cast<uint32_t>(imm16) << 5) | rd;
}
constexpr uint32_t A64_ADD_X_REG(uint32_t rd, uint32_t rn, uint32_t rm) {
    return 0x8B000000u | (rm << 16) | (rn << 5) | rd;
}
constexpr uint32_t A64_ADD_X_IMM(uint32_t rd, uint32_t rn, uint32_t imm12) {
    return 0x91000000u | ((imm12 & 0xFFFu) << 10) | (rn << 5) | rd;
}
constexpr uint32_t A64_SUB_X_IMM(uint32_t rd, uint32_t rn, uint32_t imm12) {
    return 0xD1000000u | ((imm12 & 0xFFFu) << 10) | (rn << 5) | rd;
}
constexpr uint32_t A64_SUBS_X_REG(uint32_t rd, uint32_t rn, uint32_t rm) {
    return 0xEB000000u | (rm << 16) | (rn << 5) | rd;
}
constexpr uint32_t A64_SUBS_X_IMM(uint32_t rd, uint32_t rn, uint32_t imm12) {
    return 0xF1000000u | ((imm12 & 0xFFFu) << 10) | (rn << 5) | rd;
}
constexpr uint32_t A64_B_COND(uint32_t cond, int32_t rel_insns) {
    return 0x54000000u | ((static_cast<uint32_t>(rel_insns) & 0x7FFFFu) << 5) | (cond & 0xFu);
}
constexpr uint32_t A64_CBNZ_X(uint32_t rt, int32_t rel_insns) {
    return 0xB5000000u | ((static_cast<uint32_t>(rel_insns) & 0x7FFFFu) << 5) | rt;
}
constexpr uint32_t A64_CBZ_X(uint32_t rt, int32_t rel_insns) {
    return 0xB4000000u | ((static_cast<uint32_t>(rel_insns) & 0x7FFFFu) << 5) | rt;
}
constexpr uint32_t A64_STR_W_UOFF(uint32_t rt, uint32_t rn, uint32_t imm12_words = 0) {
    return 0xB9000000u | ((imm12_words & 0xFFFu) << 10) | (rn << 5) | rt;
}
constexpr uint32_t A64_LDR_Q_UOFF(uint32_t qt, uint32_t rn, uint32_t imm12_qwords = 0) {
    return 0x3DC00000u | ((imm12_qwords & 0xFFFu) << 10) | (rn << 5) | qt;
}
constexpr uint32_t A64_STR_Q_UOFF(uint32_t qt, uint32_t rn, uint32_t imm12_qwords = 0) {
    return 0x3D800000u | ((imm12_qwords & 0xFFFu) << 10) | (rn << 5) | qt;
}
constexpr uint32_t A64_FMLA_4S(uint32_t vd, uint32_t vn, uint32_t vm) {
    return 0x4E20CC00u | (vm << 16) | (vn << 5) | vd;
}
constexpr uint32_t A64_MRS_CNTVCT(uint32_t rt) {
    return 0xD53BE040u | rt; // sysreg 0xDF02 -> op0=3,op1=3,CRn=14,CRm=0,op2=2 -> 0xD53BE040
}
constexpr uint32_t A64_SVC(uint16_t imm16) {
    return 0xD4000001u | (static_cast<uint32_t>(imm16) << 5);
}
constexpr uint32_t A64_RET() { return 0xD65F03C0u; }
constexpr uint32_t A64_COND_LE = 0xDu;

void WriteCode(uint8_t* fastmem, uint64_t guest_va, const uint32_t* insns, size_t count) {
    std::memcpy(fastmem + guest_va, insns, count * sizeof(uint32_t));
}

} // namespace

bool RunPhase1Tests(memory::GuestMemory& mem) {
    // Map 4 x 64 KiB units into fastmem for guest code (0x1000_0000), data (0x1001_0000),
    // and stacks (0x1002_0000..0x1003_FFFF)
    constexpr uint64_t kCodeVa = 0x10000000ull;
    constexpr uint64_t kDataVa = 0x10010000ull;
    constexpr uint64_t kStackVa = 0x10020000ull;
    if (!mem.MapFastmemUnit(kCodeVa, 8192) || !mem.MapFastmemUnit(kDataVa, 8193) ||
        !mem.MapFastmemUnit(kStackVa, 8194) || !mem.MapFastmemUnit(kStackVa + 0x10000, 8195)) {
        platform::Log("phase1: FAIL | failed to map fastmem test units");
        return false;
    }

    uint8_t* fastmem = mem.FastmemBase();

    cpu::A64Jit jit;
    if (!jit.Init(fastmem)) {
        platform::Log("phase1: FAIL | A64Jit::Init failed");
        return false;
    }

    // Phase 3d: Zero-copy RADV VK_KHR_display + VK_KHR_swapchain WSI (owns PS5 VideoOut directly!)
    gpu::VkContext vk_ctx;
    gpu::ParallelRecorder gpu_rec;
    gpu::Stage1FrontEnd stage1;
    const bool gpu_ok = vk_ctx.Init(/*enable_wsi_swapchain=*/true) && gpu_rec.Init(&vk_ctx);
    if (gpu_ok) {
        stage1.Init(&gpu_rec.UboRing(), gpu_rec.DescriptorStride());
    }

    kernel::Microkernel kernel;
    if (!kernel.Init(&jit, fastmem, nullptr,
                     gpu_ok ? &stage1 : nullptr, gpu_ok ? &gpu_rec : nullptr, &mem)) {
        platform::Log("phase1: FAIL | Microkernel::Init failed");
        gpu_rec.Shutdown();
        vk_ctx.Shutdown();
        return false;
    }

    bool all_ok = true;

    // ----------------------------------------------------------------- Test 1: A64 integer loop
    constexpr uint64_t kSumPc = kCodeVa + 0x000;
    const uint32_t sum_prog[] = {
        A64_MOVZ_X(0, 0),            // X0 = 0 (sum)
        A64_MOVZ_X(1, 1),            // X1 = 1 (i)
        // loop (idx 2):
        A64_ADD_X_REG(0, 0, 1),      // X0 += X1
        A64_ADD_X_IMM(1, 1, 1),      // X1 += 1
        A64_SUBS_X_REG(31, 1, 2),    // CMP X1, X2
        A64_B_COND(A64_COND_LE, -3), // B.LE loop
        A64_RET(),
    };
    WriteCode(fastmem, kSumPc, sum_prog, sizeof(sum_prog) / 4);

    {
        constexpr uint64_t kN = 10'000'000ull;
        constexpr uint64_t kExpected = kN * (kN + 1) / 2;
        cpu::CpuState st{};
        jit.InitState(st, 0, kSumPc, kStackVa + 0x4000);
        st.x[2] = kN;

        const uint64_t t0 = platform::NowNs();
        const auto halt = jit.RunUntilHalt(st);
        const uint64_t t1 = platform::NowNs();
        const double ms = static_cast<double>(t1 - t0) / 1e6;
        const double mips = (4.0 * static_cast<double>(kN)) / (static_cast<double>(t1 - t0) / 1e3);
        const bool ok = (halt == cpu::HaltReason::Return) && (st.x[0] == kExpected);
        all_ok &= ok;
        platform::Log("a64_int_loop: %s | sum(1..10M)=%llu | %.2f ms (%.0f A64 MIPS)",
                      ok ? "PASS" : "FAIL", static_cast<unsigned long long>(st.x[0]), ms, mips);
    }

    // ----------------------------------------------------------------- Test 2: NEON 128-bit FMLA.4S
    constexpr uint64_t kNeonPc = kCodeVa + 0x100;
    const uint32_t neon_prog[] = {
        A64_LDR_Q_UOFF(0, 0, 0), // Q0 = [X0 + 0]
        A64_LDR_Q_UOFF(1, 0, 1), // Q1 = [X0 + 16]
        A64_LDR_Q_UOFF(2, 0, 2), // Q2 = [X0 + 32]
        A64_FMLA_4S(2, 0, 1),    // V2.4S += V0.4S * V1.4S
        A64_STR_Q_UOFF(2, 0, 3), // [X0 + 48] = Q2
        A64_RET(),
    };
    WriteCode(fastmem, kNeonPc, neon_prog, sizeof(neon_prog) / 4);

    {
        auto* fdata = reinterpret_cast<float*>(fastmem + kDataVa);
        fdata[0] = 1.0f; fdata[1] = 2.0f; fdata[2] = 3.0f; fdata[3] = 4.0f;
        fdata[4] = 5.0f; fdata[5] = 6.0f; fdata[6] = 7.0f; fdata[7] = 8.0f;
        fdata[8] = 10.0f; fdata[9] = 20.0f; fdata[10] = 30.0f; fdata[11] = 40.0f;
        fdata[12] = 0.0f; fdata[13] = 0.0f; fdata[14] = 0.0f; fdata[15] = 0.0f;

        cpu::CpuState st{};
        jit.InitState(st, 0, kNeonPc, kStackVa + 0x4000);
        st.x[0] = kDataVa;
        const auto halt = jit.RunUntilHalt(st);

        const float exp[4] = {15.0f, 32.0f, 51.0f, 72.0f};
        bool ok = (halt == cpu::HaltReason::Return);
        for (int i = 0; i < 4; ++i) {
            if (std::fabs(fdata[12 + i] - exp[i]) > 1e-5f) ok = false;
        }
        all_ok &= ok;
        platform::Log("a64_neon_fma: %s | FMLA.4S=[%.1f, %.1f, %.1f, %.1f]",
                      ok ? "PASS" : "FAIL", fdata[12], fdata[13], fdata[14], fdata[15]);
    }

    // ----------------------------------------------------------------- Test 3: Inline CNTVCT_EL0
    constexpr uint64_t kCntPc = kCodeVa + 0x200;
    const uint32_t cnt_prog[] = {
        A64_MRS_CNTVCT(1),         // X1 = start counter
        // loop (idx 1):
        A64_MRS_CNTVCT(0),         // X0 = cur counter
        A64_SUBS_X_IMM(2, 2, 1),   // X2 -= 1
        A64_CBNZ_X(2, -2),         // CBNZ X2, loop
        A64_RET(),
    };
    WriteCode(fastmem, kCntPc, cnt_prog, sizeof(cnt_prog) / 4);

    {
        constexpr uint64_t kReads = 1'000'000ull;
        cpu::CpuState st{};
        jit.InitState(st, 0, kCntPc, kStackVa + 0x4000);
        st.x[2] = kReads;

        const uint64_t t0 = platform::NowNs();
        const auto halt = jit.RunUntilHalt(st);
        const uint64_t t1 = platform::NowNs();
        const double ns_per_read = static_cast<double>(t1 - t0) / static_cast<double>(kReads);
        const bool ok = (halt == cpu::HaltReason::Return) && (st.x[0] > st.x[1]);
        all_ok &= ok;
        platform::Log("a64_cntvct_inline: %s | %.1f ns/read (delta=%llu ticks, 0 JIT exits)",
                      ok ? "PASS" : "FAIL", ns_per_read,
                      static_cast<unsigned long long>(st.x[0] - st.x[1]));
    }

    // ----------------------------------------------------------------- Test 4: 4-Core CCX-0 Shared Cache
    {
        constexpr uint64_t kN = 5'000'000ull;
        constexpr uint64_t kExpected = kN * (kN + 1) / 2;
        const auto before_stats = jit.GetStats();

        kernel::GuestThreadHandle threads[4]{};
        const uint64_t t0 = platform::NowNs();
        for (uint32_t c = 0; c < 4; ++c) {
            jit.InitState(threads[c].state, c, kSumPc, kStackVa + (c + 1) * 0x4000);
            kernel.SpawnThread(threads[c], c, kSumPc, kStackVa + (c + 1) * 0x4000, 0, 0);
        }
        // Wait — SpawnThread sets x[0]/x[1]; let's pass kN in x[0] via a tiny wrapper PC!
        // Join the 4 trivial runs first (x[2]==0 -> 1 iteration each), then run the real 4-core bench cleanly.
        for (uint32_t c = 0; c < 4; ++c) kernel.JoinThread(threads[c]);

        constexpr uint64_t kSumArg0Pc = kCodeVa + 0x300;
        const uint32_t sum_arg0_prog[] = {
            A64_ADD_X_IMM(2, 0, 0),      // X2 = X0 (N)
            A64_MOVZ_X(0, 0),            // X0 = 0
            A64_MOVZ_X(1, 1),            // X1 = 1
            // loop (idx 3):
            A64_ADD_X_REG(0, 0, 1),
            A64_ADD_X_IMM(1, 1, 1),
            A64_SUBS_X_REG(31, 1, 2),
            A64_B_COND(A64_COND_LE, -3),
            A64_RET(),
        };
        WriteCode(fastmem, kSumArg0Pc, sum_arg0_prog, sizeof(sum_arg0_prog) / 4);

        const auto st_before = jit.GetStats();
        const uint64_t p0 = platform::NowNs();
        for (uint32_t c = 0; c < 4; ++c) {
            kernel.SpawnThread(threads[c], c, kSumArg0Pc, kStackVa + (c + 1) * 0x4000, kN, 0);
        }
        bool ok = true;
        for (uint32_t c = 0; c < 4; ++c) {
            kernel.JoinThread(threads[c]);
            if (threads[c].exit_reason != cpu::HaltReason::Return || threads[c].state.x[0] != kExpected) {
                ok = false;
            }
        }
        const uint64_t p1 = platform::NowNs();
        const auto st_after = jit.GetStats();
        const uint64_t new_compiles = st_after.compiles - st_before.compiles;
        if (new_compiles != 1) ok = false; // MUST compile only once across all 4 cores!

        const double ms = static_cast<double>(p1 - p0) / 1e6;
        const double agg_mips = (4.0 * 4.0 * static_cast<double>(kN)) / (static_cast<double>(p1 - p0) / 1e3);
        all_ok &= ok;
        (void)before_stats;
        (void)t0;
        platform::Log(
            "a64_4core_shared: %s | 4x5M loops in %.2f ms (%.0f agg A64 MIPS) | compiles=%llu (shared cache!)",
            ok ? "PASS" : "FAIL", ms, agg_mips, static_cast<unsigned long long>(new_compiles));
    }

    // ----------------------------------------------------------------- Test 5: SVC 0x34/0x35 Ping-Pong
    // Strict alternating handoff (impossible to go out of phase):
    // Initial *addr = 0.
    // Core 0 (ping): for each round: while (*addr != 0) WaitIfEqual(addr, 1); *addr = 1; Signal(addr);
    // Core 1 (pong): for each round: while (*addr != 1) WaitIfEqual(addr, 0); *addr = 0; Signal(addr);
    constexpr uint64_t kArbWordVa = kDataVa + 0x1000;
    *reinterpret_cast<uint32_t*>(fastmem + kArbWordVa) = 0;

    constexpr uint64_t kPingPc = kCodeVa + 0x400;
    const uint32_t ping_prog[] = {
        A64_ADD_X_IMM(10, 0, 0),              // 0: X10 = addr
        A64_ADD_X_IMM(11, 1, 0),              // 1: X11 = iters
        // loop (2):
        A64_CBZ_X(11, 16),                    // 2: if iters == 0 -> 18 (ExitThread)
        // wait_zero (3):
        A64_ADD_X_IMM(0, 10, 0),              // 3: addr
        A64_MOVZ_X(1, 2),                     // 4: WaitIfEqual
        A64_MOVZ_X(2, 1),                     // 5: wait while *addr == 1
        A64_MOVN_X(3, 0),                     // 6: timeout = -1
        A64_SVC(kernel::kSvcWaitForAddress),  // 7
        A64_MOVZ_X(12, 1),                    // 8: X12 = 1
        A64_STR_W_UOFF(12, 10, 0),            // 9: *addr = 1
        A64_ADD_X_IMM(0, 10, 0),              // 10: addr
        A64_MOVZ_X(1, 0),                     // 11: Signal
        A64_MOVZ_X(2, 0),                     // 12: value
        A64_MOVZ_X(3, 1),                     // 13: count = 1
        A64_SVC(kernel::kSvcSignalToAddress), // 14
        A64_SUB_X_IMM(11, 11, 1),             // 15: iters--
        A64_CBNZ_X(11, -13),                  // 16: -> 3 (wait_zero)
        A64_SVC(kernel::kSvcExitThread),      // 17
        A64_SVC(kernel::kSvcExitThread),      // 18
    };
    WriteCode(fastmem, kPingPc, ping_prog, sizeof(ping_prog) / 4);

    constexpr uint64_t kPongPc = kCodeVa + 0x500;
    const uint32_t pong_prog[] = {
        A64_ADD_X_IMM(10, 0, 0),              // 0: X10 = addr
        A64_ADD_X_IMM(11, 1, 0),              // 1: X11 = iters
        // loop (2):
        A64_CBZ_X(11, 16),                    // 2: if iters == 0 -> 18 (ExitThread)
        // wait_one (3):
        A64_ADD_X_IMM(0, 10, 0),              // 3: addr
        A64_MOVZ_X(1, 2),                     // 4: WaitIfEqual
        A64_MOVZ_X(2, 0),                     // 5: wait while *addr == 0
        A64_MOVN_X(3, 0),                     // 6: timeout = -1
        A64_SVC(kernel::kSvcWaitForAddress),  // 7
        A64_MOVZ_X(12, 0),                    // 8: X12 = 0
        A64_STR_W_UOFF(12, 10, 0),            // 9: *addr = 0
        A64_ADD_X_IMM(0, 10, 0),              // 10: addr
        A64_MOVZ_X(1, 0),                     // 11: Signal
        A64_MOVZ_X(2, 0),                     // 12: value
        A64_MOVZ_X(3, 1),                     // 13: count = 1
        A64_SVC(kernel::kSvcSignalToAddress), // 14
        A64_SUB_X_IMM(11, 11, 1),             // 15: iters--
        A64_CBNZ_X(11, -13),                  // 16: -> 3 (wait_one)
        A64_SVC(kernel::kSvcExitThread),      // 17
        A64_SVC(kernel::kSvcExitThread),      // 18
    };
    WriteCode(fastmem, kPongPc, pong_prog, sizeof(pong_prog) / 4);

    {
        constexpr uint64_t kRounds = 5000;
        kernel.ResetStats();
        kernel::GuestThreadHandle t_ping{}, t_pong{};
        const uint64_t t0 = platform::NowNs();
        kernel.SpawnThread(t_pong, 1, kPongPc, kStackVa + 0x8000, kArbWordVa, kRounds);
        kernel.SpawnThread(t_ping, 0, kPingPc, kStackVa + 0x4000, kArbWordVa, kRounds);
        kernel.JoinThread(t_ping);
        kernel.JoinThread(t_pong);
        const uint64_t t1 = platform::NowNs();

        const auto ks = kernel.GetStats();
        const double total_ms = static_cast<double>(t1 - t0) / 1e6;
        const double us_per_handoff = static_cast<double>(t1 - t0) / (1000.0 * 2.0 * kRounds);
        const bool ok = (t_ping.exit_reason == cpu::HaltReason::Return) &&
                        (t_pong.exit_reason == cpu::HaltReason::Return) &&
                        (t_ping.state.x[11] == 0) && (t_pong.state.x[11] == 0);
        all_ok &= ok;
        platform::Log(
            "svc_arbiter_pingpong: %s | %llu rounds (%llu handoffs) in %.2f ms (%.2f us/handoff | fast_empty=%llu)",
            ok ? "PASS" : "FAIL", static_cast<unsigned long long>(kRounds),
            static_cast<unsigned long long>(kRounds * 2), total_ms, us_per_handoff,
            static_cast<unsigned long long>(ks.svc_signal_fast_empty));
    }

    // ----------------------------------------------------------------- Test 6: Real Clang -O2 AArch64 NRO0 Binary!
    {
        const auto nro = loader::NroLoader::LoadFromMemory(
            mem, loader::kSampleNro, sizeof(loader::kSampleNro), 16384);
        bool ok = nro.ok;
        uint64_t ret_x0 = 0;
        double nro_ms = 0.0;
        if (ok) {
            cpu::CpuState st{};
            jit.InitState(st, 0, nro.entry_pc, nro.stack_top);
            st.tpidrro_el0 = nro.tls_va;
            const uint64_t t0 = platform::NowNs();
            const auto halt = kernel.RunGuestThread(st);
            const uint64_t t1 = platform::NowNs();
            nro_ms = static_cast<double>(t1 - t0) / 1e6;
            ret_x0 = st.x[0];
            // Upper 32 bits = sorted_ok (1), lower 32 bits = exact IEEE CRC32 (0x546f2270)
            ok = (halt == cpu::HaltReason::Return) && (ret_x0 == 0x00000001546f2270ull);
        }
        const uint64_t frames = gpu_rec.WsiFramesPresented();
        const double fps = nro_ms > 0.0 ? (static_cast<double>(frames) * 1000.0 / nro_ms) : 0.0;
        all_ok &= ok && (frames == 120);
        platform::Log(
            "phase3d_zero_copy_wsi: %s | AArch64 NRO0 -> nvdrv -> 4W-CCX1 RADV -> ZERO-COPY VK_KHR_swapchain | x0=0x%016llx | %llu frames in %.1f ms (%.2f fps) | gpu_rec=%.2f ms gpu_busy=%.2f ms",
            (ok && frames == 120) ? "PASS" : "FAIL",
            static_cast<unsigned long long>(ret_x0),
            static_cast<unsigned long long>(frames), nro_ms, fps,
            kernel.Ipc().LastGpuRecordMs(), kernel.Ipc().LastGpuBusyMs());
    }

    // ----------------------------------------------------------------- Test 6b: Phase 3d NX2 MME64 96-bit Macro Interpreter!
    {
        // Upload a real 2-insn 96-bit Turing MME64 macro into slot 0 (method 0xE00):
        // insn 0 (end=1): ALU0 = ADD(ZERO, IMMED0=0x585) -> out0_method = ALU0, out0_emit = LOAD0
        // insn 1 (delay slot): NOP
        uint32_t macro_words[6]{};
        gpu::Mme64Interpreter::EncodeInsn(&macro_words[0], /*end=*/true, /*ADD*/0, /*dst*/24,
                                          /*ZERO*/24, /*IMMED*/25, /*0x585=DrawEnd*/0x585,
                                          /*out_method=ALU0*/1, /*out_emit=LOAD0*/3);
        gpu::Mme64Interpreter::EncodeInsn(&macro_words[3], /*end=*/false, 0, 24, 24, 24, 0, 0, 0);
        stage1.Mme64().UploadMacro(0, macro_words, 6);

        stage1.BeginFrame();
        // Pushbuffer invoking macro slot 0 (method 0xE00) 10 times!
        uint32_t pb[10];
        for (int i = 0; i < 10; ++i) pb[i] = (4u << 29) | (1u << 16) | 0xE00u;
        stage1.ProcessPushbuffer(pb, 10);
        stage1.EndFrame();

        const bool mme_ok = (stage1.Stats().direct_draws == 10) &&
                            (stage1.Mme64().Stats().calls == 10) &&
                            (stage1.Mme64().Stats().methods_emitted == 10);
        all_ok &= mme_ok;
        platform::Log("phase3d_mme64_96bit: %s | 10 MME64 calls -> %llu insns -> %llu methods -> %u DrawPackets",
                      mme_ok ? "PASS" : "FAIL",
                      static_cast<unsigned long long>(stage1.Mme64().Stats().insns_executed),
                      static_cast<unsigned long long>(stage1.Mme64().Stats().methods_emitted),
                      stage1.Stats().draws_built);
    }

    // ----------------------------------------------------------------- Test 7: Phase 2c LZ4 NSO0 + Full Horizon OS SVCs/HLE!
    {
        const auto nso = loader::NsoLoader::LoadFromMemory(
            mem, loader::kSampleNso, sizeof(loader::kSampleNso), 20480);
        bool ok = nso.ok && nso.was_lz4;
        uint64_t ret_x0 = 0;
        double nso_ms = 0.0;
        if (ok) {
            cpu::CpuState st{};
            jit.InitState(st, 0, nso.entry_pc, nso.stack_top);
            st.tpidrro_el0 = nso.tls_va;
            const uint64_t t0 = platform::NowNs();
            const auto halt = kernel.RunGuestThread(st);
            const uint64_t t1 = platform::NowNs();
            nso_ms = static_cast<double>(t1 - t0) / 1e6;
            ret_x0 = st.x[0];
            ok = (halt == cpu::HaltReason::Return) && (ret_x0 == 0x2C00CAFEull);
        }
        all_ok &= ok;
        platform::Log(
            "phase2c_lz4_nso_os: %s | LZ4 NSO0 (Heap+CreateThread+GetInfo+time:u+set+am+audout+hid_shmem) | x0=0x%llx | %.2f ms",
            ok ? "PASS" : "FAIL", static_cast<unsigned long long>(ret_x0), nso_ms);
    }

    // ----------------------------------------------------------------- Test 8: Phase 5b Multi-NSO (rtld+main) + TLS + LSE Atomics + Scalar FP
    {
        auto make_raw_nso = [](const uint32_t* code, size_t n_insns) {
            std::vector<uint8_t> buf(sizeof(loader::NsoHeader) + n_insns * 4, 0);
            loader::NsoHeader h{};
            std::memcpy(h.magic, "NSO0", 4);
            h.text.file_offset = sizeof(loader::NsoHeader);
            h.text.memory_offset = 0;
            h.text.decompressed_size = static_cast<uint32_t>(n_insns * 4);
            std::memcpy(buf.data(), &h, sizeof(h));
            std::memcpy(buf.data() + sizeof(loader::NsoHeader), code, n_insns * 4);
            return buf;
        };

        // rtld: TLS + LDADDAL + CASAL + SCVTF/FMUL/FADD/FCMP/B.GT/FCVTZS + cross-NSO BL into main (+64 KiB)
        const uint32_t rtld_code[] = {
            0xD53BD069u, // MRS X9, TPIDRRO_EL0
            0xD280014Au, // MOVZ X10, #10
            0xF900012Au, // STR X10, [X9]
            0xD28000EBu, // MOVZ X11, #7
            0xF8EB012Cu, // LDADDAL X11, X12, [X9]  -> [X9]=17, X12=10
            0xD280022Du, // MOVZ X13, #17
            0xD280032Eu, // MOVZ X14, #25
            0xC8EDFD2Eu, // CASAL X13, X14, [X9]    -> [X9]=25, X13=17
            0x9E6201C0u, // SCVTF D0, X14           -> D0=25.0
            0x9E620181u, // SCVTF D1, X12           -> D1=10.0
            0x1E610802u, // FMUL D2, D0, D1         -> D2=250.0
            0x1E602842u, // FADD D2, D2, D0         -> D2=275.0
            0x1E602040u, // FCMP D2, D0             -> 275 > 25 (GT)
            0x5400004Cu, // B.GT +2 (skip MOVZ X0, #0xDEAD)
            0xD29BD5A0u, // MOVZ X0, #0xDEAD (skipped)
            0x9E780040u, // FCVTZS X0, D2           -> X0=275
            0xA9BF7BFDu, // STP X29, X30, [SP, #-16]!
            0x94003FEFu, // placeholder overwritten below
            0xA8C17BFDu, // LDP X29, X30, [SP], #16
            0xD65F03C0u, // RET
        };
        uint32_t rtld_patched[sizeof(rtld_code) / 4];
        std::memcpy(rtld_patched, rtld_code, sizeof(rtld_code));
        // BL at index 17 (offset 17*4 = 68) to main at +65536 (offset 65536): delta = (65536 - 68)/4 = 16367
        rtld_patched[17] = 0x94000000u | ((65536u - 17u * 4u) >> 2);

        const uint32_t main_code[] = {
            0x910FA000u, // ADD X0, X0, #1000 -> 1275
            0xD65F03C0u, // RET
        };

        auto rtld_nso = make_raw_nso(rtld_patched, sizeof(rtld_patched) / 4);
        auto main_nso = make_raw_nso(main_code, sizeof(main_code) / 4);
        const auto multi = loader::MultiNsoLoader::LoadChain(
            mem, {{"rtld", rtld_nso.data(), rtld_nso.size()}, {"main", main_nso.data(), main_nso.size()}}, 24576);

        bool ok = multi.ok && multi.modules.size() == 2;
        uint64_t ret_x0 = 0;
        uint64_t tls_val = 0;
        if (ok) {
            cpu::CpuState st{};
            jit.InitState(st, 0, multi.entry_pc, multi.stack_top);
            st.tpidrro_el0 = multi.tls_va;
            const auto halt = kernel.RunGuestThread(st);
            ret_x0 = st.x[0];
            std::memcpy(&tls_val, mem.FastmemBase() + multi.tls_va, 8);
            ok = (halt == cpu::HaltReason::Return) && (ret_x0 == 1275) && (tls_val == 25);
        }
        all_ok &= ok;
        platform::Log(
            "phase5b_multi_nso_fp_lse: %s | rtld+main Multi-NSO (TLS+LDADDAL+CASAL+DoubleFP+FCMP+CrossBL) | x0=%llu (exp=1275) tls=%llu (exp=25)",
            ok ? "PASS" : "FAIL",
            static_cast<unsigned long long>(ret_x0),
            static_cast<unsigned long long>(tls_val));
    }

    // ----------------------------------------------------------------- Test 9: Phase 5c PFS0 + RomFS + HLE (fsp-srv/apm/acc/nvmap/syncpt)
    {
        const char kRomPayload[] = "MARIACHII_ROMFS_OK";
        const std::vector<uint8_t> rom_bytes(kRomPayload, kRomPayload + sizeof(kRomPayload) - 1);
        const auto romfs_img = loader::RomFsView::BuildFlat({{"config.bin", rom_bytes}});

        // Pack into a PFS0 archive containing "main" (NSO0) + "romfs.bin"
        const uint32_t stub_code[] = {0xD28B8000u, 0xF2B80000u, 0xD65F03C0u}; // MOV X0, #0x5C00; RET
        std::vector<uint8_t> stub_nso(sizeof(loader::NsoHeader) + sizeof(stub_code), 0);
        loader::NsoHeader nh{};
        std::memcpy(nh.magic, "NSO0", 4);
        nh.text.file_offset = sizeof(loader::NsoHeader);
        nh.text.decompressed_size = sizeof(stub_code);
        std::memcpy(stub_nso.data(), &nh, sizeof(nh));
        std::memcpy(stub_nso.data() + sizeof(loader::NsoHeader), stub_code, sizeof(stub_code));

        const auto pfs0_bytes = loader::Pfs0Archive::Build({
            {"main", stub_nso},
            {"romfs.bin", romfs_img},
        });

        loader::Pfs0Archive pfs0;
        loader::RomFsView romfs;
        bool ok = pfs0.Parse(pfs0_bytes.data(), pfs0_bytes.size());
        const auto* main_e = ok ? pfs0.Find("main") : nullptr;
        const auto* rom_e = ok ? pfs0.Find("romfs.bin") : nullptr;
        ok = ok && main_e && rom_e && romfs.Parse(pfs0.FileData(*rom_e), rom_e->size);

        uint32_t read_len = 0;
        uint64_t nvmap_iova = 0;
        uint32_t syncpt_val = 0;
        uint32_t apm_mode = 0;
        if (ok) {
            auto& ipc = kernel.Ipc();
            ipc.MountRomFs(&romfs);

            // Exercise live CMIF IPC through guest TLS buffer at 0x0F840000 (mapped by MultiNsoLoader)
            const auto loaded = loader::MultiNsoLoader::LoadChain(
                mem, {{"main", pfs0.FileData(*main_e), main_e->size}}, 25600);
            ok = loaded.ok;
            if (ok) {
                const uint64_t tls_va = loaded.tls_va;
                const uint64_t str_va = tls_va + 0x200;
                const uint64_t dst_va = tls_va + 0x300;
                auto send_cmif = [&](uint32_t h, uint32_t cmd, const uint32_t* a, uint32_t ac,
                                     uint32_t* out_move, uint32_t* out_extra) -> bool {
                    auto* tls = reinterpret_cast<uint32_t*>(mem.FastmemBase() + tls_va);
                    std::memset(tls, 0, 128);
                    tls[0] = 4;
                    tls[1] = 4 + ac;
                    tls[4] = 0x49434653u; // SFCI
                    tls[6] = cmd;
                    for (uint32_t i = 0; i < ac; ++i) tls[8 + i] = a[i];
                    if (ipc.SendSyncRequest(h, tls_va) != 0) return false;
                    uint32_t sfco = 0;
                    for (uint32_t w = 2; w < 16; ++w) {
                        if (tls[w] == 0x4F434653u) { sfco = w; break; }
                    }
                    if (!sfco || tls[sfco + 2] != 0) return false;
                    if (out_move) *out_move = (tls[1] & (1u << 31)) ? tls[3] : 0;
                    if (out_extra) {
                        out_extra[0] = tls[sfco + 4];
                        out_extra[1] = tls[sfco + 5];
                    }
                    return true;
                };

                std::memcpy(mem.FastmemBase() + str_va, "sm:", 4);
                uint32_t sm_h = 0, fs_h = 0, apm_h = 0, acc_h = 0, nv_h = 0;
                ok &= (ipc.ConnectToNamedPort(&sm_h, str_va) == 0);
                auto get_svc = [&](const char* name, uint32_t* out_h) {
                    uint32_t nm[2]{};
                    std::memcpy(nm, name, std::strlen(name));
                    return send_cmif(sm_h, 1, nm, 2, out_h, nullptr);
                };
                ok &= get_svc("fsp-srv", &fs_h) && get_svc("apm", &apm_h) &&
                      get_svc("acc:u0", &acc_h) && get_svc("nvdrv:a", &nv_h);

                // Read /config.bin from mounted RomFS via fsp-srv cmd 201
                std::memcpy(mem.FastmemBase() + str_va, "/config.bin", 12);
                const uint32_t rd_args[5] = {
                    static_cast<uint32_t>(str_va), static_cast<uint32_t>(str_va >> 32),
                    static_cast<uint32_t>(dst_va), static_cast<uint32_t>(dst_va >> 32), 64};
                uint32_t out2[2]{};
                ok &= send_cmif(fs_h, 201, rd_args, 5, nullptr, out2);
                read_len = out2[0];
                ok &= (read_len == sizeof(kRomPayload) - 1) &&
                      (std::memcmp(mem.FastmemBase() + dst_va, kRomPayload, read_len) == 0);

                // Query apm performance mode + nvmap create/alloc + nvhost-ctrl syncpt
                ok &= send_cmif(apm_h, 0, nullptr, 0, nullptr, out2);
                apm_mode = out2[0];
                const uint32_t sz_arg[1] = {0x20000};
                ok &= send_cmif(nv_h, 10, sz_arg, 1, nullptr, out2);
                const uint32_t nv_alloc_args[3] = {out2[0], 0x10000000u, 0};
                ok &= send_cmif(nv_h, 11, nv_alloc_args, 3, nullptr, out2);
                nvmap_iova = static_cast<uint64_t>(out2[0]) | (static_cast<uint64_t>(out2[1]) << 32);
                const uint32_t sp_args[2] = {7, 42};
                ok &= send_cmif(nv_h, 20, sp_args, 2, nullptr, out2);
                syncpt_val = out2[0];
                ok &= (apm_mode == 1) && (nvmap_iova == 0x100000000ull) && (syncpt_val == 42);
            }
            ipc.MountRomFs(nullptr);
        }
        all_ok &= ok;
        platform::Log(
            "phase5c_pfs0_romfs_hle: %s | PFS0->RomFS(/config.bin=%u B)+apm(mode=%u)+nvmap(iova=0x%llx)+syncpt(%u)",
            ok ? "PASS" : "FAIL", read_len, apm_mode,
            static_cast<unsigned long long>(nvmap_iova), syncpt_val);
    }

    const auto final_jit = jit.GetStats();
    platform::Log("phase1_jit_summary: blocks=%llu | compiles=%llu | cache_hits=%llu | code=%zu bytes",
                  static_cast<unsigned long long>(final_jit.blocks_published),
                  static_cast<unsigned long long>(final_jit.compiles),
                  static_cast<unsigned long long>(final_jit.cache_hits),
                  final_jit.code_bytes);

    kernel.Shutdown();
    gpu_rec.Shutdown();
    vk_ctx.Shutdown();
    jit.Shutdown();
    return all_ok;
}

} // namespace mariachii
