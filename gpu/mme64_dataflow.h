// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: MIT
#pragma once

#include "cpu/x64_emitter.h"
#include "gpu/mme64.h"

#include <algorithm>
#include <cstdint>

namespace mariachii::gpu::mme {

// Preserve both branch successors, the end delay slot and counted loop
// back-edges. Extra fall-through edges only retain more values. A conditional
// write cannot kill the previous value on the path where its lane is disabled.
struct FlowPlan {
    static constexpr unsigned kSteps = 256;
    struct Step {
        uint32_t live_in = 0;
        uint16_t jump[2]{};
        uint16_t loop_back = 0;
        uint8_t execute = 0;
        uint8_t write = 0;
    };
    Step steps[kSteps + 1]{};

    static uint32_t Bit(unsigned reg) { return reg < 24 ? 1u << reg : 0; }

    void Build(const Mme64Interpreter::DecodedInsn* code, unsigned count, bool carry) {
        // Branch ranges were checked by the decoder. Zero denotes no edge,
        // so a branch back to instruction zero is stored as one.
        for (unsigned n = 0; n < count; ++n) {
            const auto& i = code[n];
            for (unsigned a = 0; a < 2; ++a) {
                const auto op = i.op[a], imm = i.imm[a];
                if (op == 23) {
                    steps[n].jump[a] = n + imm + 1;
                    if (imm >= 2) steps[n + imm - 1].loop_back = n + 2;
                } else if (op == 24) {
                    steps[n].jump[a] = n + (imm & 0x7fffu) + 1;
                } else if (op >= 25 && op <= 29) {
                    const auto off = static_cast<int32_t>(imm << 19) >> 19;
                    if (off != -4096) steps[n].jump[a] = static_cast<int>(n) + off + 1;
                }
            }
        }
        bool changed;
        do {
            changed = false;
            for (unsigned n = count; n-- > 0;) {
                auto& s = steps[n];
                const auto& i = code[n];
                uint32_t live = steps[n + 1].live_in;
                for (auto edge : {s.jump[0], s.jump[1], s.loop_back})
                    if (edge && edge <= count) live |= steps[edge - 1].live_in;
                // ALU1 wins on matching destinations. Both read pre-bundle operands.
                uint32_t reads = (i.mask_true != i.mask_false) ? Bit(i.pred_reg) : 0;
                for (unsigned a = 2; a-- > 0;) {
                    const auto op = i.op[a];
                    const auto dest = Bit(i.dst[a]);
                    const bool write = (live & dest) != 0;
                    const bool output = i.out_method[0] == a + 1 || i.out_method[1] == a + 1 ||
                                        i.out_emit[0] == a + 1 || i.out_emit[1] == a + 1;
                    const bool effect = (op >= 22 && op <= 29) || op == 31 ||
                                        (carry && op <= 6 && !(op & 1));
                    if (!write && !output && !effect) continue;
                    s.execute |= 1u << a;
                    if (write) s.write |= 1u << a;
                    if (i.mask_true & i.mask_false & (1u << a)) live &= ~dest;
                    reads |= Bit(i.src_a[a]) | Bit(i.src_b[a]);
                }
                if ((live | reads) != s.live_in) {
                    s.live_in = live | reads;
                    changed = true;
                }
            }
        } while (changed);
    }

    // A block boundary invalidates the known output method. The cursor
    // registers can be reused only if every emit still has a direct address.
    bool StaticMethods(const Mme64Interpreter::DecodedInsn* code, unsigned count,
                       const bool* target, unsigned fast_count) const {
        unsigned method = 0, inc = 0;
        for (unsigned n = 0; n < count; ++n) {
            const auto& i = code[n];
            if (target[n]) method = fast_count;
            for (unsigned o = 0; o < 2; ++o) {
                if (unsigned m = i.out_method[o]) {
                    if (m != 5 && m != 6) return false;
                    const auto raw = i.imm[m - 5];
                    method = raw & 0xfffu;
                    inc = raw >> 12 & 15u;
                }
                if (i.out_emit[o]) {
                    if (method >= fast_count) return false;
                    method = (method + inc) & 0xfffu;
                }
            }
            for (auto op : i.op) if (op >= 23 && op <= 29) method = fast_count;
            if (steps[n].loop_back) method = fast_count;
        }
        return true;
    }

    // A macro has one allocation across all blocks. Two values may share
    // a register only if their live ranges never touch the same bundle.
    // The caller-saved bank is available between (but never across) calls.
    struct Bindings {
        using Reg = cpu::Reg;
        Reg regs[24];
        unsigned refs[24]{};
        uint32_t conflict[24]{};
        uint32_t across_call = 0;
        uint32_t clobbers_rsi = 0;
        uint32_t scratch[4]{};
        Bindings() { std::fill_n(regs, 24, cpu::RSP); }

        void Count(const FlowPlan& plan, const Mme64Interpreter::DecodedInsn* code, unsigned count,
                   const bool* target = nullptr, const uint8_t* fast_action = nullptr,
                   unsigned fast_count = 0, bool can_inline_pure = false,
                   bool enable_cb_fast = false, bool shadow_mode = false) {
            auto ref = [&](unsigned r) { if (r < 24) ++refs[r]; };
            int32_t known_m = 0, known_inc = 0;
            auto is_inline_emit = [&](int32_t m) -> bool {
                if (m < 0 || fast_action == nullptr || static_cast<unsigned>(m) >= fast_count) return false;
                if ((fast_action[m] & 1u) == 0u) return (m < 0x80) || can_inline_pure;
                if (enable_cb_fast &&
                    (m == 0x5F8 || m == 0x35E || m == 0x09A || m == 0x09C || (!shadow_mode && m == 0x65C))) {
                    return true;
                }
                return false;
            };
            for (unsigned n = 0; n < count; ++n) {
                const auto& i = code[n];
                const auto& s = plan.steps[n];
                if (target != nullptr && target[n]) known_m = -1;
                const bool pred_step = (i.mask_true != 15 || i.mask_false != 15);
                if (pred_step) known_m = -1;
                if (i.mask_true != i.mask_false) ref(i.pred_reg);
                for (unsigned a = 0; a < 2; ++a) {
                    if (s.execute & (1u << a)) {
                        ref(i.src_a[a]);
                        ref(i.src_b[a]);
                    }
                    if (s.write & (1u << a)) ref(i.dst[a]);
                }
                uint32_t out = plan.steps[n + 1].live_in;
                for (auto edge : {s.jump[0], s.jump[1], s.loop_back})
                    if (edge && edge <= count) out |= plan.steps[edge - 1].live_in;
                const uint32_t here = s.live_in | out;
                for (uint32_t mask = here; mask; mask &= mask - 1u)
                    conflict[__builtin_ctz(mask)] |= here;
                // A STATE callback can run before the second ALU reads
                // its inputs. Emit callbacks follow both writebacks.
                if (i.op[0] == 22 || i.op[1] == 22) across_call |= here;
                bool step_emit_calls = false;
                for (unsigned o = 0; o < 2; ++o) {
                    const unsigned ms = i.out_method[o];
                    if (ms == 5u || ms == 6u) {
                        const unsigned raw = i.imm[ms - 5u];
                        known_m = static_cast<int32_t>(raw & 0xFFFu);
                        known_inc = static_cast<int32_t>((raw >> 12) & 0xFu);
                    } else if (ms != 0u) {
                        known_m = -1;
                    }
                    if (i.out_emit[o]) {
                        clobbers_rsi |= out;
                        if (!is_inline_emit(known_m)) step_emit_calls = true;
                        if (known_m >= 0) known_m = (known_m + known_inc) & 0xFFF;
                    }
                }
                if (step_emit_calls) across_call |= out;
                for (unsigned a = 0; a < 2; ++a) {
                    if (i.op[a] >= 23 && i.op[a] <= 29) known_m = -1;
                }
                if (s.loop_back) known_m = -1;
                for (unsigned a = 0; a < 2; ++a) {
                    if (i.load[a]) scratch[a] |= here;
                    if (s.execute & (1u << a)) scratch[2 + a] |= here;
                }
            }
        }
        bool Bind(Reg reg, uint32_t excluded = 0) {
            bool used = false;
            for (;;) {
                int best = -1;
                for (unsigned r = 0; r < 24; ++r)
                    if (refs[r] >= 2 && !(excluded & Bit(r)) && (best < 0 || refs[r] > refs[best]))
                        best = static_cast<int>(r);
                if (best < 0) return used;
                regs[best] = reg;
                refs[best] = 0;
                excluded |= conflict[best];
                used = true;
            }
        }
        void BindTemporaries() {
            Bind(cpu::RDI, across_call);
            Bind(cpu::RSI, across_call | clobbers_rsi);
            Bind(cpu::R8, across_call | scratch[0]);
            Bind(cpu::R9, across_call | scratch[1]);
            Bind(cpu::R10, across_call | scratch[2]);
            Bind(cpu::R11, across_call | scratch[3]);
        }
    };
};

// One SSA definition per FIFO input or ALU result. Event order within a
// bundle is LOAD0, LOAD1, ALU0, ALU1, OUT0, OUT1. Both ALUs see the incoming
// register map. A value used by a callback can die at the call itself.
struct LinearPlan {
    static constexpr unsigned kSteps = 64;
    static constexpr unsigned kEvents = 6;
    struct Value {
        uint32_t bits = 0;
        uint16_t id = 0; // zero identifies an immediate
    };
    struct Event {
        Value x{}, y{};
        uint16_t last = 0;
        uint16_t spill = 0;
        cpu::Reg reg = cpu::RSP; // stack slot
        bool effect = false;
        bool call = false;
    };
    Event events[1 + kEvents * kSteps]{};
    unsigned stack_bytes = 0;
    bool static_methods = true;
    bool uses_params = false;
    bool saves12 = false;
    bool saves13 = false;

    static constexpr unsigned Index(unsigned step, unsigned unit) {
        return 1 + step * kEvents + unit;
    }

    static Value Fold(unsigned op, Value x, Value y, Value result) {
        // Carry-producing operations reach here only when carry is unobserved.
        if (!y.id && y.bits == 0 && (op == 0 || op == 2 || op == 9 || op == 10 ||
                                     op == 11 || op == 14 || op == 15)) return x;
        if (!x.id && x.bits == 0 && (op == 0 || op == 14 || op == 15)) return y;
        if (x.id || y.id) return result;
        switch (op) {
        case 0: return {x.bits + y.bits};
        case 2: return {x.bits - y.bits};
        case 4: case 6: return {x.bits * y.bits};
        case 9: return {x.bits << (y.bits & 31)};
        case 10: return {x.bits >> (y.bits & 31)};
        case 12: return {x.bits & y.bits};
        case 13: return {~(x.bits & y.bits)};
        case 14: return {x.bits | y.bits};
        case 15: return {x.bits ^ y.bits};
        default: return result;
        }
    }

    void Build(const Mme64Interpreter::DecodedInsn* code, unsigned count,
               bool carry, unsigned fast_count, const uint8_t* fast_action = nullptr,
               bool can_inline_pure = false, bool enable_cb_fast = false, bool shadow_mode = false) {
        Value regs[24]{};
        unsigned method = 0, inc = 0;
        bool method_known = true;
        for (unsigned step = 0; step < count; ++step) {
            const auto& i = code[step];
            const auto def = [step](unsigned unit) -> Value {
                return {0, static_cast<uint16_t>(Index(step, unit))};
            };
            const auto src = [&](unsigned s, unsigned a) -> Value {
                if (s < 24) return regs[s];
                if (s == 25 || s == 26)
                    return {static_cast<uint32_t>(static_cast<int16_t>(i.imm[a ^ (s == 26)]))};
                if (s == 27) return {(i.imm[0] << 16) | i.imm[1]};
                if (s == 28 || s == 29) return def(s - 28);
                return {};
            };
            Value results[2];
            for (unsigned a = 0; a < 2; ++a) {
                auto& node = events[Index(step, 2 + a)];
                const auto op = i.op[a];
                node.x = src(i.src_a[a], a);
                node.y = src(i.src_b[a], a);
                node.call = op == 22;
                node.effect = node.call || op == 31 || (carry && op <= 6 && !(op & 1));
                results[a] = node.effect ? def(2 + a) : Fold(op, node.x, node.y, def(2 + a));
                if (op == 31) results[a] = {}; // DWRITE returns zero
            }
            for (unsigned a = 0; a < 2; ++a)
                if (i.dst[a] < 24) regs[i.dst[a]] = results[a];
            const auto out = [&](unsigned s) -> Value {
                switch (s) {
                case 1: case 2: return results[s - 1];
                case 3: case 4: return def(s - 3);
                case 5: case 6: return {i.imm[s - 5]};
                case 8: case 9: return {i.imm[s - 8] >> 12};
                case 10: return {(i.imm[0] << 16) | i.imm[1]};
                default: return {};
                }
            };
            for (unsigned o = 0; o < 2; ++o) {
                auto& node = events[Index(step, 4 + o)];
                node.x = out(i.out_method[o]);
                node.y = out(i.out_emit[o]);
                node.effect = true;
                if (i.out_method[o]) {
                    method_known = !node.x.id;
                    static_methods &= method_known;
                    method = node.x.bits & 4095u;
                    inc = (node.x.bits >> 12) & 15u;
                }
                if (i.out_emit[o]) {
                    const bool inline_store =
                        method_known && fast_action != nullptr && method < fast_count &&
                        (((fast_action[method] & 1u) == 0u && (method < 0x80u || can_inline_pure)) ||
                         (enable_cb_fast &&
                          (method == 0x5F8u || method == 0x35Eu || method == 0x09Au || method == 0x09Cu ||
                           (!shadow_mode && method == 0x65Cu))));
                    node.call = !inline_store;
                    static_methods &= method_known && method < fast_count;
                    method = (method + inc) & 4095u;
                }
            }
        }

        // Trace dependencies back from observable effects. Even a dead load
        // consumes its FIFO position, which is assigned during code emission.
        const unsigned end = count * kEvents;
        for (unsigned n = end; n; --n) {
            auto& node = events[n];
            if (!node.last && !node.effect) continue;
            for (auto v : {node.x, node.y})
                if (v.id && !events[v.id].last) events[v.id].last = static_cast<uint16_t>(n);
        }

        // Linear scan. R12/R13 are free only if no output can materialize
        // the dynamic method cursor. Values spanning a call must survive SysV.
        constexpr cpu::Reg pool[] = {cpu::R8, cpu::R9, cpu::R10, cpu::R11, cpu::R12, cpu::R13};
        unsigned until[6]{};
        unsigned next_call = 0;
        for (unsigned n = 1; n <= end; ++n) {
            auto& node = events[n];
            if (!node.last) continue;
            if ((n - 1) % kEvents < 2) uses_params = true;
            if (next_call <= n) {
                next_call = n + 1;
                while (next_call <= end && !events[next_call].call) ++next_call;
            }
            for (unsigned r = next_call < node.last ? 4 : 0; r < (static_methods ? 6u : 4u); ++r) {
                if (until[r] > n) continue;
                until[r] = node.last;
                node.reg = pool[r];
                saves12 |= r == 4;
                saves13 |= r == 5;
                break;
            }
            if (node.reg == cpu::RSP) {
                node.spill = static_cast<uint16_t>(stack_bytes);
                stack_bytes += 4;
            }
        }
    }
};

} // namespace mariachii::gpu::mme
