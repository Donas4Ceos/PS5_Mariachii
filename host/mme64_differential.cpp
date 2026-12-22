// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: MIT
// Differential coverage of the real shared-bank decoder, interpreter and x86-64 MME64 JIT.
#include "gpu/mme64_jit.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace mariachii::gpu;
using U = uint32_t;
using Words = std::vector<U>;

enum Op : U {
    Add, AddC, Sub, SubB, Mul, MulH, MulU, Extended, Clz, Shl, Shr, Sar, And, Nand,
    Or, Xor, Merge, Slt, SltU, Sle, SleU, Seq, State, Loop, Jal, Blt, BltU, Ble, BleU,
    Beq, DRead, DWrite
};
enum Src : U { Zero = 24, Imm, Pair, Imm32, Load0, Load1 };
enum Output : U { None, A0, A1, L0, L1, I0, I1, Hi0 = 8, Hi1, Both };

struct Alu {
    U op = Add, dst = Zero, x = Zero, y = Zero, imm = 0;
};
struct Out {
    U method = None, emit = None;
};
struct Insn {
    Alu a{}, b{};
    Out lo{}, hi{};
    U pred_mode = 0, pred = Zero;
    bool end = false;

    // Wire order from Mesa's mme_tu104 encoder. Encode both ALUs independently
    // of the production decoder and reverse the three words for macro RAM.
    void append(Words& bank) const {
        using Wide = __uint128_t;
        auto pack = [](Alu v) -> Wide {
            return v.op | (v.dst << 5) | (v.x << 10) | (v.y << 15) | (Wide{v.imm} << 20);
        };
        const Wide bits = end | (pred_mode << 1) | (pred << 5) | (pack(a) << 10) | (pack(b) << 46) |
                          (Wide{lo.method} << 82) | (Wide{lo.emit} << 85) |
                          (Wide{hi.method} << 89) | (Wide{hi.emit} << 92);
        bank.insert(bank.end(), {U(bits >> 64), U(bits >> 32), U(bits)});
    }
};
using Program = std::vector<Insn>;

struct Event {
    U method, value;
    bool read = false;
    bool operator==(const Event&) const = default;
};
struct Case {
    std::string name;
    Program code;
    std::vector<Words> inputs;
    std::vector<Event> first_trace{};
};

struct Bus {
    std::array<U, 4096> regs{};
    std::vector<Event> trace;
    Mme64Interpreter* fifo = nullptr;
    Mme64JitCtx* ctx = nullptr;
    U specialized = 0;

    // SysV callbacks can overwrite scratch and argument registers. Make that
    // deterministic even for a trivial callback compiled with optimizations.
    static void clobber_scratch() {
        asm volatile("mov $0xa5, %%r8d; mov $0xb6, %%r9d; mov $0xc7, %%r10d; mov $0xd8, %%r11d;"
                     "mov $0xfd, %%edi; mov $0x3e, %%esi"
                     ::: "r8", "r9", "r10", "r11", "rdi", "rsi");
    }

    static U read(U m, void* user) {
        auto& s = *static_cast<Bus*>(user);
        const U value = m < s.regs.size() ? s.regs[m] : 0xcafe0000u | m;
        // Direct register reads in the Stage 1 path bypass the callback.
        if (!s.fifo || m >= s.regs.size()) s.trace.push_back({m, value, true});
        clobber_scratch();
        return value;
    }

    static void emit(U m, U value, void* user) {
        auto& s = *static_cast<Bus*>(user);
        s.regs.at(m) = value;
        if (s.fifo && (m == 0x230 || m == 0x231)) return; // Direct register stores.
        s.trace.push_back({m, value});
        if (s.fifo && m == 0x158) {
            const U reply[] = {value + 1, value + 2};
            s.fifo->PushDmaFifo(reply, 2);
            if (s.ctx) {
                s.ctx->dma_fifo = s.fifo->DmaFifoData();
                s.ctx->dma_fifo_len = U(s.fifo->DmaFifoSize());
            }
        }
        clobber_scratch();
    }

    static void special(U m, U value, void* user) {
        ++static_cast<Bus*>(user)->specialized;
        emit(m, value, user);
    }
};

Insn write(U method, U value) {
    return {{Add, Zero, Zero, Zero, method}, {Add, Zero, Zero, Zero, value}, {I0, I1}};
}

std::vector<Case> directed() {
    std::vector<Case> cases{
        {"dead pair consumes both inputs", {
            {{Add, 0, Load0}, {Xor, 1, Load1, Load0}},
            {{Or, 0, Load0, Zero, 0x1234}, {Or, 1, Load1}, {I0, A0}, {None, A1}}},
            {{7, 8, 9, 10}, {7, 8, 9}, {7}, {}}, {{0x234, 9}, {0x235, 10}}},
        {"folded method, dynamic cursor and live aliases", {
            {{Add, 1, Imm, Pair, 0x1100}, {Or, 2, Load0, Zero, 0x20}, {A0, A1}},
            {{Or, 3, 2}, {Add, 2, Load0, Imm, 1}, {None, A0}, {A1, A0}},
            {{Or, Zero, 3}, {Or, Zero, 2}, {None, A0}, {None, A1}}},
            {{41, 0x1ffe}, {}, {42}}, {{0x120, 41}, {0x121, 41}, {0xfff, 41}, {0, 41}, {1, 0x1fff}}},
        {"short straight-line input after method callback", {
            {{Or, Zero, Load0, Zero, 0x1420}, {Or, Zero, Load1}, {I0, A0}, {None, A1}},
            {{Or, Zero, Load0}, {Or, Zero, Load1}, {None, A0}, {None, A1}}},
            {{1, 2, 3}, {}, {5}, {5, 6}, {5, 6, 7, 8}},
            {{0x420, 1}, {0x421, 2}, {0x422, 3}, {0x423, 0}}},
        {"old operands and overlapping destinations", {
            {{Add, 1, Load0}, {Add, 2, Load1}},
            {{Add, 1, 1, Imm, 1}, {Xor, 3, 1, 2, 0x1fff}, {I1, A0}, {None, A1}},
            {{Or, 4, 1}, {Or, 4, 2}, {None, A0}},
            {{Or, Zero, 4}, {}, {None, A0}}},
            {{7, 11}}, {{0xfff, 8}, {0, 12}, {1, 8}, {2, 11}}},
        {"carry borrow and high multiply", {
            {{Add, 1, Load0, Load1, 0x1200}, {AddC}, {I0, A0}, {None, A1}},
            {{Sub, 2, Load0, Load1}, {SubB}, {None, A0}, {None, A1}},
            {{Mul, 3, Load0, Load1}, {MulH}, {None, A0}, {None, A1}},
            {{MulU, 4, Load0, Load1}, {MulH}, {None, A0}, {None, A1}}},
            {{~0u, 1, 0, 1, ~0u, 2, ~0u, 2}, {0, 0, 2, 2, 0x80000000u, ~0u, 0x80000000u, 4}},
            {{0x200, 0}, {0x201, 1}, {0x202, ~0u}, {0x203, ~0u}, {0x204, ~1u},
             {0x205, ~0u}, {0x206, ~1u}, {0x207, 1}}},
        {"STATE between callback emits", {
            write(0x321, 17),
            {{Add, 2, Load0, Imm, 3}, {State, 3, Imm, Zero, 0x321}, {I1, A0}, {None, A1}},
            {{State, 4, Imm, Zero, 0xffff}, {Xor, 5, 2, 3}, {None, A0}, {None, A1}}},
            {{6}, {}}, {{0x321, 17}, {0x321, 17, true}, {0x321, 9}, {0x321, 17},
                        {0xffff, 0xcafeffff, true}, {0x321, 0xcafeffff}, {0x321, 24}}},
        {"DWRITE output and persistent DREAD", {
            {{DRead, 1, Imm, Zero, 3}, {}, {None, A0}},
            {{DWrite, Zero, Load0, Load1, 0x220}, {}, {I0, A0}},
            {{DRead, 2, Imm, Zero, 0x1003}, {}, {None, A0}}},
            {{3, 42}, {0x1003, 0xface}}, {{0, 0}, {0x220, 0}, {0x220, 42}}},
        {"loop-carried inputs, zero entry and live exit", {
            {{Loop, Zero, Load0, Zero, 3}},
            {{Add, 3, 2, Imm, 1}},
            {{Add, 2, 3, Imm, 1}},
            {{Or, Zero, 2}, {Or, Zero, 3}, {None, A0}, {None, A1}}, {}},
            {{3}, {0}, {1}}, {{0, 6}, {0, 5}}},
        {"pinned operands across callbacks and a direct ALU1 branch", {
            {{Add, 0, Load0}, {Add, 1, Load1}},
            {{Add, 2, Load0}, {Add, 3, Load1}},
            {{Add, 0, 1, 0, 0x1320}, {Xor, 1, 0, 1}, {I0, A0}, {None, A1}},
            {{}, {Beq, Zero, 1, Zero, 0x8002}},
            {{Add, 2, 0, 2}, {Add, 0, 2, 3}},
            {{Add, Zero, 0, 1, 0x1330}, {Add, Zero, 2, 3}, {I0, A0}, {None, A1}}, {}},
            {{4, 4, 9, 10}, {1, 2, 3, 4}, {5, 6}, {}, {3}}, {{0x320, 8}, {0x321, 0}, {0x330, 8}, {0x331, 19}}},
        {"direct branch into a block with inherited output cursor", {
            {{Add, 0, Load0, Zero, 0x1410}, {}, {I0, A0}},
            {{Beq, Zero, 0, Zero, 0x8002}},
            {{Add, 1, 0, Imm, 1}, {}, {None, A0}},
            {{Add, Zero, 1, 0}, {}, {None, A0}}, {}},
            {{6}, {0}, {}}, {{0x410, 6}, {0x411, 7}, {0x412, 13}}},
        {"fixed four-word prefix before a branch", {
            {{Or, 0, Load0}, {Or, 1, Load1}},
            {{Or, 2, Load0}, {Or, 3, Load1}},
            {{Beq, Zero, 0, Zero, 0x8002}},
            {{Or, Zero, 1}, {}, {None, A0}},
            {{Or, Zero, 2}, {Or, Zero, 3}, {None, A0}, {None, A1}}, {}},
            {{9, 8, 7, 6}, {}, {1}, {0, 2}, {0, 5, 4}}, {{0, 8}, {0, 7}, {0, 6}}},
        {"repeated input at backward branch target", {
            {{Or, 0, Load0}},
            {{Or, Zero, Load0}, {}, {None, A0}},
            {{Sub, 0, 0, Imm, 1}},
            {{Blt, Zero, Zero, 0, 0x9ffe}},
            write(0, 12), {}},
            {{3, 7, 8, 9}, {2, 4}, {1}}, {{0, 7}, {0, 8}, {0, 9}, {0, 12}}},
        {"forward edge skips an input", {
            {{Beq, Zero, Load0, Zero, 0x8002}},
            {{Or, Zero, Load0}, {}, {None, A0}},
            {{Or, Zero, Load0}, {Or, Zero, Load1}, {None, A0}, {None, A1}}, {}},
            {{0, 7, 8, 9}, {1, 4, 5, 6}, {1, 2}, {}}, {{0, 7}, {0, 8}}},
        {"branch bypasses register write", {
            {{Beq, Zero, Load0, Zero, 0x8002}}, {{Add, 5, Imm, Zero, 21}},
            {{Add, Zero, 5, Imm, 1}, {}, {None, A0}}, {}},
            {{1}, {0}, {2}, {}}, {{0, 22}}},
        {"sequential loops", {
            {{Loop, Zero, Load0, Zero, 2}}, write(0x340, 1),
            {{Loop, Zero, Load0, Zero, 2}}, write(0x341, 2),
            write(0x342, 3), {}},
            {{2, 1}, {0, 3}, {1, 0}}, {{0x340, 1}, {0x340, 1}, {0x341, 2}, {0x342, 3}}},
        {"branch at loop tail", {
            {{Loop, Zero, Load0, Zero, 2}},
            {{Beq, Zero, Zero, Zero, 0x8002}, {}, {None, I0}},
            write(0, 0x456), write(0, 0x789), {}},
            {{3}, {1}, {0}}, {{0, 0x8002}, {0, 0x8002}, {0, 0x8002}, {0, 0x789}}},
        {"back edge and JAL", {
            {{Add, 1, Load0}}, {{Sub, 1, 1, Imm, 1}, {}, {None, A0}},
            {{Blt, Zero, Zero, 1, 0x9fff}}, {{Jal, Zero, Zero, Zero, 0x8002}},
            write(0, 99), write(0, 77), write(0, 88)},
            {{3}, {1}}, {{0, 2}, {0, 1}, {0, 0}, {0, 77}, {0, 88}}},
        {"delayed end follows a backward branch", {
            write(1, 11), {{Beq, Zero, Load0, Zero, 0x9fff}, {}, {}, {}, 0, Zero, true},
            write(2, 22), write(3, 33), write(4, 44)},
            {{0}, {1}}, {{1, 11}, {1, 11}}},
        {"delayed end follows counted loop transition", {
            {{Loop, Zero, Load0, Zero, 3}}, write(1, 11),
            {{Or, Zero, Zero, Zero}, {}, {}, {}, 0, Zero, true}, write(3, 33), write(4, 44)},
            {{2}, {1}, {0}}, {{1, 11}, {1, 11}}},
        {"branch cancels pending end", {
            {{Beq, Zero, Load0, Zero, 0xc002}, {}, {}, {}, 0, Zero, true},
            write(1, 11), write(2, 22), write(3, 33), write(4, 44)},
            {{0}, {1}}, {{2, 22}, {3, 33}, {4, 44}}},
        {"conditional stop", {
            {{Beq, Zero, Load0, Zero, 0x9000}, {}, {None, I0}}, write(1, 2), write(3, 4)},
            {{0}, {1}}, {{0, 0x9000}}},
    };
    for (U mode = 0; mode < 16; ++mode) {
        cases.push_back({"predicate " + std::to_string(mode), {
            {{Add, 1, Load1, Imm, 0x12}, {Sub, 2, Load1, Imm, 0x34},
             {I0, A0}, {I1, A1}, mode, Load0},
            {{Or, Zero, 1}, {Or, Zero, 2}, {None, A0}, {None, A1}},
            {{}, {}, {None, L0}, {None, L1}}},
            {{0, 123, 9, 10}, {1, 123, 9, 10}, {}}});
    }
    return cases;
}

Case generated(U seed, bool linear = false, bool sparse = false) {
    std::mt19937 rng(seed);
    auto pick = [&](U n) { return U(rng() % n); };
    auto source = [&] { return pick(2) ? pick(24) : 24 + pick(6); };
    constexpr U ops[] = {Add, Sub, Mul, MulU, Clz, Shl, Shr, Sar, And, Nand, Or, Xor,
                         Merge, Slt, SltU, Sle, SleU, Seq, State, DRead, DWrite};
    constexpr U emits[] = {None, A0, A1, L0, L1, I0, I1, Hi0, Hi1, Both};
    auto alu = [&]() {
        Alu a{ops[pick(std::size(ops))], pick(25), source(), source(), pick(65536)};
        if (a.op == DRead || a.op == Clz) a.y = Zero;
        if (a.op == DWrite) a.dst = Zero;
        return a;
    };
    auto out = [&] { return Out{pick(7), emits[pick(std::size(emits))]}; };

    Case test{"seed " + std::to_string(seed), {}, {{}, {0}, {~0u, 0x80000000u}, {}}};
    for (int i = 0; i < 64; ++i) test.inputs.back().push_back(U(rng()));
    // All generated edges go forward. Delay slots, counted loops and bounded
    // back edges are exercised separately so no arbitrary program can hang.
    const U length = 12 + pick(24);
    for (U i = 0; i < length; ++i) {
        Insn insn{alu(), alu(), out(), out(), pick(3) ? pick(16) : 0, source()};
        auto& a = insn.a;
        auto& b = insn.b;
        if (a.op == State && b.op == State) b.op = Or;
        if ((a.op == DWrite && b.op >= DRead) || (b.op == DWrite && a.op >= DRead))
            b.op = Xor;
        if (linear) {
            insn.pred_mode = 0;
            // Avoid the conservative DMA trigger. Keep the input count and
            // output selector distributions identical to the mixed tests.
            for (auto* lane : {&a, &b}) {
                const U m0 = lane->imm & 4095u;
                const U inc0 = (lane->imm >> 12) & 15u;
                if (m0 == 0x158u || (inc0 == 1u && m0 >= 0x154u && m0 <= 0x158u)) lane->imm += 5u;
            }
        }
        if (!linear && pick(8) == 0 && length - i >= 2) {
            const U offset = std::min(2 + pick(3), length - i);
            a = {Blt + pick(5), Zero, source(), source(), (pick(2) << 15) | offset};
        } else if (pick(5) == 0) {
            constexpr U low[] = {Add, Sub, Mul, MulU};
            a.op = low[pick(4)];
            if (a.op == Mul || a.op == MulU) b = {MulH, b.dst};
            else b.op = a.op == Add ? AddC : SubB;
        }
        if (sparse) {
            // Keep values live across branches and calls, with intervals
            // short enough that disjoint live ranges can share a register.
            if (pick(5)) insn.lo = insn.hi = {};
            if (pick(4)) insn.pred_mode = 0;
        }
        test.code.push_back(insn);
    }
    // Make the final value of every register observable, even if the original
    // instruction never emitted it. Branches cannot skip these probes.
    for (U r = 0; r < 24; r += 2) {
        test.code.push_back({{Or, Zero, r, Zero, 0x1600 + r}, {Or, Zero, r + 1},
                             {I0, A0}, {None, A1}});
    }
    return test;
}

Case fast_case() {
    // Match Stage1FrontEnd's direct-context entry. The callback must refresh
    // the DMA pointer on each append, and LOAD0/1 must drain DMA before params.
    return {"Stage 1 callbacks and DMA", {
        write(0x158, 10), {{Extended, Zero, Imm, Pair, 0x1000}, {Add, Zero, Zero, Zero, 1}},
        {{Add, 1, Load0}, {Add, 2, Load1, Zero, 0x1230}, {I1, A0}, {None, A1}},
        write(0x158, 20), {{Extended, Zero, Imm, Pair, 0x1000}, {Add, Zero, Zero, Zero, 1}},
        {{State, 3, Imm, Zero, 0x230}, {Add, 4, Load0, Load1, 0x8e4}, {I1, A0}, {I1, A1}},
        {{Add, 5, Load0, Zero, 0x904}, {Add, 6, Load1, Zero, 0x924}, {I0, A0}, {I1, A1}},
        write(0x141, 5), write(0x142, 6), write(0x09b, 7), write(0x09d, 8),
        write(0x586, 9), write(0x585, 10), write(0x049, 11)},
        {{88, 99}, {42}}, {{0x158, 10}, {0x158, 20}, {0x8e4, 11}, {0x8e4, 43},
                            {0x904, 88}, {0x924, 99}, {0x141, 5}, {0x142, 6}, {0x09b, 7},
                            {0x09d, 8}, {0x586, 9}, {0x585, 10}, {0x049, 11}}};
}

Case fast_linear_case() {
    // More simultaneously live inputs than callee-saved registers. Both
    // callback clobbers and the short FIFO slow path must preserve the spills.
    return {"linear register pressure across Stage 1 callbacks", {
        {{Or, 0, Load0}, {Or, 1, Load1}},
        {{Or, 2, Load0}, {Or, 3, Load1}},
        {{Or, 4, Load0}, {Or, 5, Load1}},
        {{Add, Zero, Imm, Pair, 0x1200}, {Or, Zero, 4, Zero, 0x30}, {A0, A1}},
        {{Or, Zero, 5}, {}, {None, A0}},
        {{Add, Zero, 0, 1, 0x904}, {Xor, Zero, 2, 3, 0x924}, {I0, A0}, {I1, A1}},
        {{Or, Zero, 4, Zero, 0x141}, {Or, Zero, 5, Zero, 0x142}, {I0, A0}, {I1, A1}}},
        {{1, 2, 3, 4, 5, 6}, {}, {1}, {1, 2, 3}, {1, 2, 3, 4, 5}},
        {{0x904, 3}, {0x924, 7}, {0x141, 5}, {0x142, 6}}};
}

struct Harness {
    Mme64Interpreter ref, native;
    Mme64Jit jit;
    std::array<uint8_t, 4096> actions{}, saved{};
    std::array<uint16_t, 4096> dirty{};
    U programs = 0, executions = 0;

    bool fast_execute(U slot, const Words& params, Bus& bus) {
        Mme64JitCtx ctx{};
        bus.ctx = &ctx;
        ctx.params = params.data();
        ctx.param_count = params.size();
        ctx.data_ram = native.DataRam();
        ctx.step_budget = 4096;
        ctx.user = &bus;
        ctx.emit_fn = Bus::emit;
        ctx.read_fn = Bus::read;
        ctx.emit_cb_data_fn = [](U v, void* u) { Bus::special(0x8e4, v, u); };
        ctx.emit_cb_bind_fn = [](U stage, U v, void* u) {
            constexpr U methods[] = {0x904, 0x924, 0x91c, 0x914};
            Bus::special(stage < 4 ? methods[stage] : 0, v, u);
        };
        ctx.emit_root_fn = [](U load, U v, void* u) { Bus::special(load ? 0x142 : 0x141, v, u); };
        ctx.emit_ampere_draw_fn = [](U indexed, U v, void* u) { Bus::special(indexed ? 0x09b : 0x09d, v, u); };
        ctx.emit_m3d_draw_fn = [](U end, U v, void* u) { Bus::special(end ? 0x585 : 0x586, v, u); };
        ctx.emit_shadow_ctrl_fn = [](U v, void* u) { Bus::special(0x049, v, u); };
        ctx.fast_regs = bus.regs.data();
        ctx.fast_reg_count = bus.regs.size();
        ctx.fast_action = actions.data();
        ctx.shadow_saved = saved.data();
        ctx.fast_dirty = dirty.data();
        native.ClearDmaFifo();
        bus.specialized = 0;
        saved[0x230] = saved[0x231] = 1;
        jit.GetSlot(slot)(&ctx);
        bus.ctx = nullptr;
        const bool linear = jit.SlotIsLinear(slot);
        return bus.specialized == (linear ? 4u : 11u) && ctx.state_dirty_mask == 3 &&
               ctx.dma_fifo_pos == (linear ? 0u : 4u) &&
               !saved[0x230] && !saved[0x231];
    }

    bool run(std::vector<Case> cases, bool fast = false) {
        if (fast) {
            actions.fill(1);
            actions[0x230] = actions[0x231] = 0;
            dirty[0x230] = 1;
            dirty[0x231] = 2;
            jit.SetFastActionTable(actions.data(), actions.size());
            jit.SetFastDirtyTable(dirty.data());
            jit.SetShadowSavedTable(saved.data());
            jit.SetEnableCbFastFns(true);
        }
        Words bank, slots;
        for (auto& test : cases) {
            slots.push_back(U(bank.size() / 3));
            test.code.at(test.code.size() - 2).end = true;
            for (auto& insn : test.code) insn.append(bank);
        }
        for (auto* engine : {&ref, &native}) {
            if (engine->LoadSharedMacroBank(bank.data(), bank.size(), slots.data(), slots.size()) != cases.size()) {
                std::fprintf(stderr, "MME64 bank load failed\n");
                return false;
            }
        }

        for (U slot = 0; slot < cases.size(); ++slot) {
            const auto& test = cases[slot];
            if (!jit.GetSlot(slot)) {
                std::fprintf(stderr, "%s: no native code\n", test.name.c_str());
                return false;
            }
            ++programs;
            Bus a, b;
            if (fast) {
                a.fifo = &ref;
                b.fifo = &native;
            }
            std::fill_n(ref.DataRam(), Mme64Interpreter::kDataRamWords, 0);
            std::fill_n(native.DataRam(), Mme64Interpreter::kDataRamWords, 0);
            for (const auto& params : test.inputs) {
                a.trace.clear();
                b.trace.clear();
                auto fail = [&](const char* msg) {
                    std::fprintf(stderr, "%s (%zu parameters): %s\n", test.name.c_str(), params.size(), msg);
                    return false;
                };
                const auto old_steps = ref.Stats().insns_executed;
                const auto old_calls = native.Stats().jit_calls;
                if (!ref.Execute(slot, params.data(), params.size(), Bus::read, Bus::emit, &a) ||
                    ref.Stats().insns_executed == old_steps) return fail("interpreter did not execute");
                if (fast) {
                    if (!fast_execute(slot, params, b)) return fail("fast callbacks, DMA, dirty mask or shadow");
                } else if (!native.Execute(slot, params.data(), params.size(), Bus::read, Bus::emit, &b) ||
                           native.Stats().jit_calls != old_calls + 1) {
                    return fail("JIT fell back");
                }
                ++executions;
                if (&params == &test.inputs.front() && !test.first_trace.empty() && a.trace != test.first_trace)
                    return fail("interpreter disagrees with directed reference");
                if (a.trace != b.trace) {
                    const auto [x, y] = std::mismatch(a.trace.begin(), a.trace.end(), b.trace.begin(), b.trace.end());
                    std::fprintf(stderr, "event %zu of %zu/%zu", size_t(x-a.trace.begin()), a.trace.size(), b.trace.size());
                    if (x != a.trace.end()) std::fprintf(stderr, " ref=%c%x:%08x", x->read ? 'R' : 'W', x->method, x->value);
                    if (y != b.trace.end()) std::fprintf(stderr, " jit=%c%x:%08x", y->read ? 'R' : 'W', y->method, y->value);
                    std::fprintf(stderr, "\n");
                    return fail("callback mismatch");
                }
                if (a.regs != b.regs) return fail("method register mismatch");
                if (!std::equal(ref.DataRam(), ref.DataRam() + Mme64Interpreter::kDataRamWords, native.DataRam()))
                    return fail("data RAM mismatch");
            }
        }
        return true;
    }
};
} // namespace

int main() {
    Harness h;
    if (!h.jit.Init(16 * 1024 * 1024)) return 1;
    h.native.AttachJit(&h.jit);
    if (!h.run(directed())) return 1;
    constexpr U seed = 0x644d4d45;
    for (U bank = 0; bank < 8; ++bank) {
        std::vector<Case> batch;
        for (U slot = 0; slot < 64; ++slot) batch.push_back(generated(seed + 64 * bank + slot));
        if (!h.run(std::move(batch))) return 1;
    }
    for (U bank = 0; bank < 8; ++bank) {
        std::vector<Case> batch;
        for (U slot = 0; slot < 64; ++slot) batch.push_back(generated(seed + 512 + 64 * bank + slot, true));
        if (!h.run(std::move(batch)) || h.jit.LinearSlotCount() != 64) return 1;
    }
    for (U bank = 0; bank < 6; ++bank) {
        std::vector<Case> batch;
        for (U slot = 0; slot < 64; ++slot) batch.push_back(generated(seed + 1024 + 64 * bank + slot, false, true));
        if (!h.run(std::move(batch))) return 1;
    }
    // Run again with all methods mapped to callbacks. This frees both cursor
    // registers for proven constant output streams, including branching code.
    h.actions.fill(1);
    h.jit.SetFastActionTable(h.actions.data(), h.actions.size());
    if (!h.run(directed())) return 1;
    if (!h.run({fast_case(), fast_linear_case()}, true)) return 1;
    std::printf("MME64 PASS: %u native programs, %u differential calls, %zu code bytes\n",
                h.programs, h.executions, h.jit.CodeBytesUsed());
}
