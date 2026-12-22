// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/mme64_jit.h"
#include "gpu/mme64_dataflow.h"
#include "cpu/x64_emitter.h"
#include "platform/ps5/log.h"

#include <cstddef>
#include <cstring>

namespace mariachii::gpu {

using namespace cpu;

namespace {

inline int32_t SignExtend16(uint32_t v) {
    return static_cast<int32_t>(static_cast<int16_t>(v & 0xFFFFu));
}

// The caller owns this immutable FIFO for the entire macro call. A short
// input reads as zero after EOF and must never touch the next guest page.
void PadShortFifo(const Mme64JitCtx* ctx, uint32_t* dst, size_t words) {
    if (ctx->param_count) std::memcpy(dst, ctx->params, ctx->param_count * sizeof(uint32_t));
    std::memset(dst + ctx->param_count, 0, (words - ctx->param_count) * sizeof(uint32_t));
}

constexpr int32_t kOffRegs = static_cast<int32_t>(offsetof(Mme64JitCtx, regs));
constexpr int32_t kOffCarry = static_cast<int32_t>(offsetof(Mme64JitCtx, carry));
constexpr int32_t kOffParams = static_cast<int32_t>(offsetof(Mme64JitCtx, params));
constexpr int32_t kOffParamCount = static_cast<int32_t>(offsetof(Mme64JitCtx, param_count));
constexpr int32_t kOffDataRam = static_cast<int32_t>(offsetof(Mme64JitCtx, data_ram));
constexpr int32_t kOffReadFn = static_cast<int32_t>(offsetof(Mme64JitCtx, read_fn));
constexpr int32_t kOffEmitFn = static_cast<int32_t>(offsetof(Mme64JitCtx, emit_fn));
constexpr int32_t kOffEmitCbDataFn = static_cast<int32_t>(offsetof(Mme64JitCtx, emit_cb_data_fn));
constexpr int32_t kOffEmitCbDataBulkFn = static_cast<int32_t>(offsetof(Mme64JitCtx, emit_cb_data_bulk_fn));
constexpr int32_t kOffEmitCbBindFn = static_cast<int32_t>(offsetof(Mme64JitCtx, emit_cb_bind_fn));
constexpr int32_t kOffEmitAmpereDrawFn = static_cast<int32_t>(offsetof(Mme64JitCtx, emit_ampere_draw_fn));
constexpr int32_t kOffEmitM3dDrawFn = static_cast<int32_t>(offsetof(Mme64JitCtx, emit_m3d_draw_fn));
constexpr int32_t kOffEmitRootFn = static_cast<int32_t>(offsetof(Mme64JitCtx, emit_root_fn));
constexpr int32_t kOffEmitShadowCtrlFn = static_cast<int32_t>(offsetof(Mme64JitCtx, emit_shadow_ctrl_fn));
constexpr int32_t kOffUser = static_cast<int32_t>(offsetof(Mme64JitCtx, user));
constexpr int32_t kOffLoadVal = static_cast<int32_t>(offsetof(Mme64JitCtx, load_val));
constexpr int32_t kOffAluRes = static_cast<int32_t>(offsetof(Mme64JitCtx, alu_res));
constexpr int32_t kOffEndNext = static_cast<int32_t>(offsetof(Mme64JitCtx, end_next));
constexpr int32_t kOffLoopCount = static_cast<int32_t>(offsetof(Mme64JitCtx, loop_count));
constexpr int32_t kOffBranchTaken = static_cast<int32_t>(offsetof(Mme64JitCtx, branch_taken));
constexpr int32_t kOffStopped = static_cast<int32_t>(offsetof(Mme64JitCtx, stopped));
constexpr int32_t kOffBranchCancelsEnd = static_cast<int32_t>(offsetof(Mme64JitCtx, branch_cancels_end));
constexpr int32_t kOffStepBudget = static_cast<int32_t>(offsetof(Mme64JitCtx, step_budget));
constexpr int32_t kOffFastRegs = static_cast<int32_t>(offsetof(Mme64JitCtx, fast_regs));
constexpr int32_t kOffFastAction = static_cast<int32_t>(offsetof(Mme64JitCtx, fast_action));
constexpr int32_t kOffFastDirty = static_cast<int32_t>(offsetof(Mme64JitCtx, fast_dirty));
constexpr int32_t kOffShadowSaved = static_cast<int32_t>(offsetof(Mme64JitCtx, shadow_saved));
constexpr int32_t kOffFastRegCount = static_cast<int32_t>(offsetof(Mme64JitCtx, fast_reg_count));
constexpr int32_t kOffStateDirtyMask = static_cast<int32_t>(offsetof(Mme64JitCtx, state_dirty_mask));
constexpr int32_t kOffDmaFifo = static_cast<int32_t>(offsetof(Mme64JitCtx, dma_fifo));
constexpr int32_t kOffDmaFifoPos = static_cast<int32_t>(offsetof(Mme64JitCtx, dma_fifo_pos));
constexpr int32_t kOffDmaFifoLen = static_cast<int32_t>(offsetof(Mme64JitCtx, dma_fifo_len));
constexpr int32_t kOffShadowModePlus1 = static_cast<int32_t>(offsetof(Mme64JitCtx, shadow_ram_mode_plus1));
constexpr int32_t kOffCbFastRem = static_cast<int32_t>(offsetof(Mme64JitCtx, cb_fast_rem));
constexpr int32_t kOffCbFastPtr = static_cast<int32_t>(offsetof(Mme64JitCtx, cb_fast_ptr));

} // namespace

bool Mme64Jit::Init(size_t code_bytes) {
    if (ready_) return true;
    // MME64 dispatches through its own 256-slot array; skip the 32 MiB A64 PC hash table.
    ready_ = mem_.Init(code_bytes, /*allocate_lookup_table=*/false);
    Reset();
    return ready_;
}

void Mme64Jit::Shutdown() {
    if (ready_) {
        mem_.Shutdown();
        ready_ = false;
    }
    std::memset(fast_slots_, 0, sizeof(fast_slots_));
    std::memset(slots_, 0, sizeof(slots_));
    std::memset(shadow_fast_slots_, 0, sizeof(shadow_fast_slots_));
    std::memset(shadow_slots_, 0, sizeof(shadow_slots_));
    std::memset(shadow_compiled_, 0, sizeof(shadow_compiled_));
    std::memset(direct_, 0, sizeof(direct_));
    std::memset(impure_, 0, sizeof(impure_));
    std::memset(linear_, 0, sizeof(linear_));
    std::memset(has_cf_, 1, sizeof(has_cf_));
    std::memset(uses_dma_fifo_, 0, sizeof(uses_dma_fifo_));
    std::memset(written_blk_mask_, 0xFF, sizeof(written_blk_mask_));
    compiled_slots_ = 0;
}

void Mme64Jit::Reset() {
    std::memset(fast_slots_, 0, sizeof(fast_slots_));
    std::memset(slots_, 0, sizeof(slots_));
    std::memset(shadow_fast_slots_, 0, sizeof(shadow_fast_slots_));
    std::memset(shadow_slots_, 0, sizeof(shadow_slots_));
    std::memset(shadow_compiled_, 0, sizeof(shadow_compiled_));
    std::memset(direct_, 0, sizeof(direct_));
    std::memset(impure_, 0, sizeof(impure_));
    std::memset(linear_, 0, sizeof(linear_));
    std::memset(has_cf_, 1, sizeof(has_cf_));
    std::memset(uses_dma_fifo_, 0, sizeof(uses_dma_fifo_));
    std::memset(written_blk_mask_, 0xFF, sizeof(written_blk_mask_));
    compiled_slots_ = 0;
}

Mme64JitFn Mme64Jit::CompileSlot(uint32_t slot, const Mme64Interpreter::DecodedInsn* code,
                                 size_t code_size, uint32_t start_pc, bool* out_impure) {
    uint32_t cf_mask = 0u;
    bool uses_dma_fifo = false;
    bool had_const_reg_write = false;
    Mme64JitFn fn = CompileSlotInternal(slot, code, code_size, start_pc, /*shadow_mode=*/false,
                                        out_impure, &cf_mask, &uses_dma_fifo, &had_const_reg_write);
    if (fn != nullptr) {
        if (!had_const_reg_write) {
            shadow_slots_[slot] = fn;
            shadow_fast_slots_[slot] = fast_slots_[slot];
            shadow_compiled_[slot] = true;
        }
    } else if (slot < Mme64Interpreter::kMaxMacros) {
        shadow_compiled_[slot] = true;
    }
    return fn;
}

Mme64Jit::FastSlot Mme64Jit::CompileShadowSlot(uint32_t slot, const Mme64Interpreter::DecodedInsn* code,
                                               size_t code_size, uint32_t start_pc) {
    if (slot >= Mme64Interpreter::kMaxMacros) return FastSlot{};
    shadow_compiled_[slot] = true;
    if (!ready_ || !code || start_pc >= code_size) return FastSlot{};
    uint32_t cf_mask = 0u;
    bool uses_dma_fifo = false;
    bool had_const_reg_write = false;
    Mme64JitFn fn = CompileSlotInternal(slot, code, code_size, start_pc, /*shadow_mode=*/true,
                                        nullptr, &cf_mask, &uses_dma_fifo, &had_const_reg_write);
    shadow_slots_[slot] = fn;
    shadow_fast_slots_[slot] = {uses_dma_fifo ? nullptr : fn, cf_mask};
    return shadow_fast_slots_[slot];
}

Mme64JitFn Mme64Jit::CompileSlotInternal(uint32_t slot, const Mme64Interpreter::DecodedInsn* code,
                                         size_t code_size, uint32_t start_pc, bool shadow_mode,
                                         bool* out_impure, uint32_t* out_cf_mask,
                                         bool* out_uses_dma_fifo, bool* out_had_const_reg_write) {
    if (!ready_ || !code || slot >= Mme64Interpreter::kMaxMacros || start_pc >= code_size) {
        return nullptr;
    }

    // 1. Pre-scan macro starting at start_pc (up to 256 insns).
    // Supports ALL ALU ops (including ADDC/SUBB/MULH/CLZ), sequential LOOPs, JAL, and BLT..BEQ!
    constexpr uint32_t kMaxInsns = mme::FlowPlan::kSteps;
    uint32_t count = 0;
    uint32_t max_reach = start_pc;
    bool end_next = false;
    bool is_impure = false;
    bool has_cf = false;
    // END takes effect after exactly one executed successor. Only fallthrough,
    // branch targets and counted loop transitions from END can consume it.
    bool may_end[kMaxInsns + 1]{};
    bool may_stop[kMaxInsns]{};
    bool uses_carry = false;
    bool uses_dma_fifo = false;
    bool uses_params = false;
    bool uses_predicate = false;
    bool may_emit_049 = false;
    bool had_const_reg_write = false;
    uint64_t written_blk_mask = 0ull;
    struct LoopRec {
        int32_t start;
        int32_t end;
    };
    LoopRec loops[16]{};
    uint32_t num_loops = 0;
    bool is_target[kMaxInsns + 1]{};
    auto reject = [&](const char* why, uint32_t detail) -> Mme64JitFn {
        static uint32_t s_rej_logs = 0;
        if (s_rej_logs < 32u) {
            ++s_rej_logs;
            platform::Log("mme64_jit: reject slot=%u pc=%u reason=%s(%u) count=%u",
                          slot, start_pc, why, detail, count);
        }
        return nullptr;
    };
    bool has_imm_158 = false;
    bool has_dyn_out_method = false;
    for (uint32_t pc = start_pc; pc < code_size && (pc - start_pc) < kMaxInsns; ++pc) {
        const auto& insn = code[pc];
        const uint32_t step = pc - start_pc;
        const bool is_pred = (insn.mask_true != 15 || insn.mask_false != 15);
        uses_params |= insn.load[0] || insn.load[1];
        uses_predicate |= is_pred;
        for (uint32_t a = 0; a < 2; ++a) {
            const uint32_t op = insn.op[a];
            if (op == 7) {
                uses_dma_fifo = true;
                is_impure = true;
            }
            if ((insn.imm[a] & 0xFFFu) == 0x158u || ((insn.imm[a] >> 12) & 0xFFFu) == 0x158u) {
                has_imm_158 = true;
            }
            if (op == 1 || op == 3 || op == 5) {
                uses_carry = true;
            }
            if (op == 22 || op == 30 || op == 31) {
                is_impure = true;
            }
            if (op == 23) { // LOOP
                has_cf = true;
                for (uint32_t li = 0; li < num_loops; ++li) {
                    if (static_cast<int32_t>(step) >= loops[li].start && static_cast<int32_t>(step) <= loops[li].end) {
                        return reject("nested_loop", step);
                    }
                }
                if (!insn.imm[a]) return reject("loop_zero", pc);
                const uint32_t skip_pc = pc + insn.imm[a];
                if (skip_pc > code_size || (skip_pc - start_pc) > kMaxInsns) return reject("loop_range", skip_pc - start_pc);
                if (skip_pc > max_reach) max_reach = skip_pc;
                is_target[skip_pc - start_pc] = true;
                if (insn.end) may_end[skip_pc - start_pc] = true;
                if (insn.imm[a] >= 2u) {
                    if (num_loops >= 16u) return reject("many_loops", num_loops);
                    loops[num_loops++] = {static_cast<int32_t>(step), static_cast<int32_t>(step + insn.imm[a] - 1u)};
                    if (step + 1u <= kMaxInsns) is_target[step + 1u] = true;
                }
            } else if (op == 24) { // JAL
                has_cf = true;
                if (!(insn.imm[a] & 0x7fffu)) return reject("jal_zero", pc);
                const uint32_t tpc = pc + (insn.imm[a] & 0x7FFFu);
                if (tpc >= code_size || (tpc - start_pc) >= kMaxInsns) return reject("jal_range", tpc - start_pc);
                if (tpc > max_reach) max_reach = tpc;
                is_target[tpc - start_pc] = true;
                if (insn.end) may_end[tpc - start_pc] = true;
            } else if (op >= 25 && op <= 29) { // BLT..BEQ
                has_cf = true;
                const int32_t off = static_cast<int32_t>(insn.imm[a] << 19) >> 19;
                if (off == -4096) {
                    may_stop[step] = true;
                } else {
                    const int32_t tpc = static_cast<int32_t>(pc) + off;
                    if (tpc < static_cast<int32_t>(start_pc) || tpc >= static_cast<int32_t>(code_size) ||
                        static_cast<uint32_t>(tpc - static_cast<int32_t>(start_pc)) >= kMaxInsns) {
                        return reject("br_range", static_cast<uint32_t>(off & 0xFFFF));
                    }
                    if (static_cast<uint32_t>(tpc) > max_reach) max_reach = static_cast<uint32_t>(tpc);
                    is_target[static_cast<uint32_t>(tpc - static_cast<int32_t>(start_pc))] = true;
                    if (insn.end) may_end[tpc - static_cast<int32_t>(start_pc)] = true;
                }
            }
        }
        if (insn.end) may_end[step + 1u] = true;
        for (uint32_t o = 0; o < 2u; ++o) {
            const uint32_t msel = insn.out_method[o];
            uint32_t raw = 0u;
            bool is_const_m = false;
            if (msel == 5u || msel == 6u) {
                raw = insn.imm[msel - 5u];
                is_const_m = true;
            } else if (msel == 8u || msel == 9u) {
                raw = insn.imm[msel - 8u] >> 12;
                is_const_m = true;
            } else if (msel == 10u) {
                raw = (insn.imm[0] << 16) | insn.imm[1];
                is_const_m = true;
            } else if (msel != 0u && msel <= 4u) {
                has_dyn_out_method = true;
            }
            if (is_const_m) {
                const uint32_t m0 = raw & 0xFFFu;
                const uint32_t inc0 = (raw >> 12) & 0xFu;
                if (m0 == 0x049u) {
                    const uint32_t esel = insn.out_emit[o];
                    bool const_track = (esel == 0u);
                    if (esel == 5u || esel == 6u) {
                        const uint32_t imm_v = insn.imm[esel - 5u];
                        if ((imm_v & 3u) < 2u) const_track = true;
                    }
                    if (!const_track) may_emit_049 = true;
                } else if (m0 < 0x049u && inc0 != 0u) {
                    may_emit_049 = true;
                }
                if (m0 == 0x158u ||
                    (inc0 != 0u && m0 >= 0x154u && m0 < 0x158u && (0x158u - m0) % inc0 == 0u)) {
                    uses_dma_fifo = true;
                    is_impure = true;
                }
            }
        }
        if (insn.out_method[0] >= 8 || insn.out_method[1] >= 8 ||
            insn.out_emit[0] > 10 || insn.out_emit[1] > 10) {
            return reject("out_sel", insn.out_emit[0]);
        }
        ++count;
        if (end_next && pc >= max_reach) break;
        if (insn.end && pc >= max_reach) end_next = true;
    }
    if (has_imm_158 && has_dyn_out_method) {
        uses_dma_fifo = true;
        is_impure = true;
    }
    if (!end_next || count == 0) return reject("max_insns", count);
    for (uint32_t i = 0; i < num_loops; ++i) {
        if (code[start_pc + loops[i].end].end) may_end[loops[i].start + 1] = true;
    }
    bool simple_loop[16]{};
    for (uint32_t i = 0; i < num_loops; ++i) {
        const auto& h_insn = code[start_pc + loops[i].start];
        const auto& h_lane_pred = (h_insn.mask_true != 15 || h_insn.mask_false != 15);
        bool ok = !h_lane_pred && !h_insn.end && !may_end[loops[i].start] && !may_stop[loops[i].start];
        // Header must have only the LOOP op as control-flow (no second branch in the other ALU).
        for (uint32_t a = 0; a < 2u && ok; ++a) {
            if (h_insn.op[a] >= 24u && h_insn.op[a] <= 29u) ok = false;
        }
        // Body [start+1 .. end] must have no inner branches, no END, no STOP, and no external jump targets.
        for (int32_t s = loops[i].start + 1; s <= loops[i].end && ok; ++s) {
            const auto& bi = code[start_pc + s];
            if (bi.end || may_end[s] || may_stop[s]) ok = false;
            if (s > loops[i].start + 1 && is_target[s]) ok = false;
            for (uint32_t a = 0; a < 2u && ok; ++a) {
                if (bi.op[a] >= 23u && bi.op[a] <= 29u) ok = false;
            }
        }
        // Reject if any branch/loop outside the body jumps into [start+1 .. end].
        for (uint32_t s = 0; s < count && ok; ++s) {
            if (static_cast<int32_t>(s) == loops[i].start) continue;
            const auto& si = code[start_pc + s];
            for (uint32_t a = 0; a < 2u && ok; ++a) {
                int32_t tgt = -1;
                if (si.op[a] == 23u) tgt = static_cast<int32_t>(s + si.imm[a]);
                else if (si.op[a] == 24u) tgt = static_cast<int32_t>(s + (si.imm[a] & 0x7FFFu));
                else if (si.op[a] >= 25u && si.op[a] <= 29u) {
                    const int32_t off = static_cast<int32_t>(si.imm[a] << 19) >> 19;
                    if (off != -4096) tgt = static_cast<int32_t>(s) + off;
                }
                if (tgt >= loops[i].start + 1 && tgt <= loops[i].end) ok = false;
            }
        }
        simple_loop[i] = ok;
    }
    // 2. Allocate space in dual-view RX/RW JitMemory
    constexpr size_t kMaxBytes = 98304;
    const JitSlice slice = mem_.Reserve(kMaxBytes);
    if (!slice.rx || !slice.rw) return reject("oom", static_cast<uint32_t>(mem_.UsedBytes()));

    X64Emitter e(slice.rw, slice.capacity);

    struct Fixup {
        size_t j_off;
        uint32_t target_step; // 999 = epilogue
    };
    Fixup fixups[1024];
    uint32_t fixup_count = 0;
    size_t step_off[kMaxInsns + 1]{};
    auto add_fixup = [&](size_t j_off, uint32_t target) {
        if (fixup_count < 1024) {
            fixups[fixup_count++] = {j_off, target};
        }
    };

    // Branching macros often consume their entire FIFO before the first
    // control transfer. A branch cannot skip or repeat a load in that prefix
    // unless some edge reaches the prefix itself. DMA remains dynamic.
    bool fixed_inputs = !uses_dma_fifo;
    if (fixed_inputs && has_cf && uses_params) {
        bool redirected = false;
        for (uint32_t step = 0; step < count; ++step) {
            const auto& insn = code[start_pc + step];
            redirected |= is_target[step];
            if (redirected && (insn.load[0] || insn.load[1])) {
                fixed_inputs = false;
                break;
            }
            for (const uint32_t op : insn.op) redirected |= op >= 23 && op <= 29;
        }
    }
    const bool can_inline_pure = !shadow_mode && !may_emit_049;
    const bool linear = !has_cf && fixed_inputs && !uses_predicate && count <= mme::LinearPlan::kSteps;
    mme::LinearPlan plan;
    mme::FlowPlan flow;
    if (linear) {
        plan.Build(code + start_pc, count, uses_carry, fast_action_ ? fast_reg_count_ : 0u,
                   fast_action_, can_inline_pure, enable_cb_fast_fns_, shadow_mode);
        uses_params = plan.uses_params;
    } else {
        flow.Build(code + start_pc, count, uses_carry);
    }
    // Use one bounds check for a whole fixed FIFO. Skip unused trailing
    // loads and keep the per-load check for one- and two-word inputs.
    unsigned required = 0, words = 0;
    if (fixed_inputs && uses_params) {
        for (unsigned step = 0; step < count; ++step) {
            for (unsigned l = 0; l < 2; ++l) {
                if (!code[start_pc + step].load[l]) continue;
                ++words;
                if (linear && !plan.events[mme::LinearPlan::Index(step, l)].last) continue;
                required = words;
            }
        }
    }
    // One size check for the full static input prefix. The uncommon short
    // path pads only the words consumed by this program.
    const bool guard_fifo = required != 0;
    const unsigned frame_bytes = plan.stack_bytes + required * 4u;
    // Save only the registers the generated function needs. Entry RSP is 8
    // modulo 16, and every call must leave the spill area above the return PC.
    mme::FlowPlan::Bindings pins;
    if (!linear) {
        pins.Count(flow, code + start_pc, count, is_target, fast_action_,
                   fast_action_ ? fast_reg_count_ : 0u, can_inline_pure,
                   enable_cb_fast_fns_, shadow_mode);
    }
    const bool cursor = linear ? !plan.static_methods :
        uses_predicate || !flow.StaticMethods(code + start_pc, count, is_target, fast_action_ ? fast_reg_count_ : 0u);
    if (!linear) pins.BindTemporaries();
    const bool save12 = cursor || plan.saves12 || (!linear && pins.Bind(R12));
    const bool save13 = cursor || plan.saves13 || (!linear && pins.Bind(R13));
    const bool save14 = !fixed_inputs || uses_params || (!linear && pins.Bind(R14));
    const bool save15 = uses_predicate || (!linear && pins.Bind(R15));
    const unsigned saves = 2 + save12 + save13 + save14 + save15;
    const unsigned pad = (saves & 1u) ? 0u : 8u;
    const unsigned stack = frame_bytes + ((pad - frame_bytes) & 15u);
    e.Push(RBP);
    e.Push(RBX);
    if (save12) e.Push(R12);
    if (save13) e.Push(R13);
    if (save14) e.Push(R14);
    if (save15) e.Push(R15);
    if (stack) e.SubImm32(RSP, stack, true);
    e.Mov(RBP, RDI, true);
    e.Load64(RBX, RBP, kOffFastRegs);
    if (cursor) {
        e.Xor(R12, R12, false);
        e.Xor(R13, R13, false);
    }
    int32_t next_input = 0;
    size_t short_jump = 0, fifo_ready = 0;
    if (guard_fifo) {
        e.Load64(R14, RBP, kOffParams);
        e.Load64(RAX, RBP, kOffParamCount);
        e.CmpImm32(RAX, required, true);
        short_jump = e.JccRel32Placeholder(CC_B);
        fifo_ready = e.Size();
    } else if (!fixed_inputs) {
        e.Xor(R14, R14, false);
    }
    if (uses_carry) {
        e.Xor(RAX, RAX, false);
        e.Store32(RBP, kOffCarry, RAX);
    }
    if (flow.steps[0].live_in) e.Xor(RAX, RAX, false);
    for (auto live = flow.steps[0].live_in; live; live &= live - 1u) {
        const auto r = __builtin_ctz(live);
        if (pins.regs[r] == RSP) e.Store32(RBP, kOffRegs + r * 4, RAX);
        else e.Xor(pins.regs[r], pins.regs[r], false);
    }

    auto load_value = [&](Reg dst, mme::LinearPlan::Value value) {
        if (!value.id) {
            if (value.bits) e.MovImm32(dst, value.bits);
            else e.Xor(dst, dst, false);
        } else {
            const auto& def = plan.events[value.id];
            if (def.reg == RSP) e.Load32(dst, RSP, def.spill);
            else e.Mov(dst, def.reg, false);
        }
    };
    auto save_value = [&](const mme::LinearPlan::Event& def) {
        if (!def.last) return;
        if (def.reg == RSP) e.Store32(RSP, def.spill, RAX);
        else e.Mov(def.reg, RAX, false);
    };

    // Keep instruction-local FIFO values and ALU results in caller-saved registers
    // only when no callback can run before their final use.
    bool register_scratch = false;
    constexpr Reg scratch_regs[] = {R8, R9, R10, R11};
    auto load_scratch = [&](Reg dst, uint32_t index) {
        if (register_scratch) e.Mov(dst, scratch_regs[index], false);
        else e.Load32(dst, RBP, (index < 2 ? kOffLoadVal : kOffAluRes) + static_cast<int32_t>((index & 1u) * 4));
    };
    auto store_scratch = [&](uint32_t index) {
        if (register_scratch) e.Mov(scratch_regs[index], RAX, false);
        else e.Store32(RBP, (index < 2 ? kOffLoadVal : kOffAluRes) + static_cast<int32_t>((index & 1u) * 4), RAX);
    };
    auto emit_read_src = [&](Reg dst, uint32_t sel, uint32_t alu, const Mme64Interpreter::DecodedInsn& insn) {
        if (sel < 24) {
            if (pins.regs[sel] == RSP) e.Load32(dst, RBP, kOffRegs + static_cast<int32_t>(sel * 4));
            else e.Mov(dst, pins.regs[sel], false);
        } else if (sel == 24) {
            e.Xor(dst, dst, false);
        } else if (sel == 25) {
            e.MovImm32(dst, static_cast<uint32_t>(SignExtend16(insn.imm[alu])));
        } else if (sel == 26) {
            e.MovImm32(dst, static_cast<uint32_t>(SignExtend16(insn.imm[1u - alu])));
        } else if (sel == 27) {
            e.MovImm32(dst, (insn.imm[0] << 16) | insn.imm[1]);
        } else if (sel == 28) {
            load_scratch(dst, 0);
        } else if (sel == 29) {
            load_scratch(dst, 1);
        } else {
            e.Xor(dst, dst, false);
        }
    };

    auto emit_resolve_out = [&](Reg dst, uint32_t sel, uint32_t /*idx*/, const Mme64Interpreter::DecodedInsn& insn) {
        switch (sel) {
        case 1: load_scratch(dst, 2); break;
        case 2: load_scratch(dst, 3); break;
        case 3: load_scratch(dst, 0); break;
        case 4: load_scratch(dst, 1); break;
        case 5: e.MovImm32(dst, insn.imm[0]); break;
        case 6: e.MovImm32(dst, insn.imm[1]); break;
        case 8: e.MovImm32(dst, insn.imm[0] >> 12); break;
        case 9: e.MovImm32(dst, insn.imm[1] >> 12); break;
        case 10: e.MovImm32(dst, (insn.imm[0] << 16) | insn.imm[1]); break;
        default: e.Xor(dst, dst, false); break;
        }
    };

    uint32_t cf_mask = 0u;
    uint32_t pending_dirty_mask = 0u;
    bool used_cb_fast = false;
    auto flush_pending_dirty = [&]() {
        if (pending_dirty_mask != 0u) {
            e.OrMemImm32(RBP, kOffStateDirtyMask, pending_dirty_mask);
            pending_dirty_mask = 0u;
        }
    };
    // Track compile-time constant (method, inc) per basic block (even in macros with control flow!)
    int32_t known_method = 0;
    int32_t known_inc = 0;
    // Hint for the most recent static-method safe pure-register stride range [safe_lo, safe_hi)
    // verified against fast_action_ == 0 and uniform fast_dirty_ for counted loop burst fast-paths.
    uint32_t hint_safe_lo = 0u;
    uint32_t hint_safe_hi = 0u;
    uint32_t hint_safe_inc = 0u;
    uint32_t hint_safe_dirty = 0u;
    auto update_safe_hint = [&](uint32_t m0, uint32_t inc0) {
        if (shadow_mode || may_emit_049 || uses_dma_fifo || shadow_saved_ != nullptr ||
            fast_action_ == nullptr || m0 >= fast_reg_count_ ||
            (inc0 != 1u && inc0 != 2u && inc0 != 4u && inc0 != 8u)) {
            return;
        }
        if ((fast_action_[m0] & 1u) != 0u) return;
        const uint32_t d0 = (fast_dirty_ != nullptr) ? fast_dirty_[m0] : 0u;
        uint32_t end_m = m0;
        while (end_m < fast_reg_count_ && end_m < 0x1000u &&
               (fast_action_[end_m] & 1u) == 0u &&
               (fast_dirty_ == nullptr || fast_dirty_[end_m] == d0)) {
            end_m += inc0;
        }
        if (end_m > m0) {
            hint_safe_lo = m0;
            hint_safe_hi = end_m;
            hint_safe_inc = inc0;
            hint_safe_dirty = d0;
        }
    };
    auto materialize_known = [&]() {
        if (known_method >= 0) {
            if (cursor) {
                e.MovImm32(R12, static_cast<uint32_t>(known_method));
                e.MovImm32(R13, static_cast<uint32_t>(known_inc));
            }
            known_method = -1;
        }
    };

    // Terminal delay-slot optimization: if the last instruction (count - 1) has no control-flow
    // or loop back-edge, it already falls straight into epilogue, so checking/setting end_next
    // purely for step == count - 1 is dead work (clears kCfEnd on hot macros like cbuf-bind!).
    bool last_is_terminal = false;
    if (has_cf && count >= 2u) {
        const auto& last_insn = code[start_pc + count - 1u];
        bool last_cf = (flow.steps[count - 1u].loop_back != 0u);
        for (uint32_t a = 0; a < 2u && !last_cf; ++a) {
            if (last_insn.op[a] >= 23u && last_insn.op[a] <= 29u) last_cf = true;
        }
        last_is_terminal = !last_cf;
    }
    bool need_end_flag = false;
    if (has_cf) {
        for (uint32_t s = 0; s < count; ++s) {
            if (may_end[s] && !(last_is_terminal && s == count - 1u)) {
                need_end_flag = true;
                break;
            }
        }
    }
    for (uint32_t step = 0; step < count; ++step) {
        if (is_target[step]) {
            flush_pending_dirty();
            materialize_known();
        }
        step_off[step] = e.Size();
        const auto& insn = code[start_pc + step];
        const auto* nodes = linear ? &plan.events[mme::LinearPlan::Index(step, 0)] : nullptr;
        bool step_has_branch = false;
        bool step_branch_is_back = false;
        uint32_t branch_target_step = step + 1;
        bool step_has_loop = false;
        int32_t step_simple_loop_idx = -1;
        uint32_t loop_skip_step = step + 1;
        bool direct_branch = false;
        if (has_cf) {
            for (uint32_t a = 0; a < 2; ++a) {
                if (insn.op[a] >= 24 && insn.op[a] <= 29) step_has_branch = true;
                if (insn.op[a] == 23) step_has_loop = true;
            }
            if (step_has_loop) {
                for (uint32_t li = 0; li < num_loops; ++li) {
                    if (static_cast<int32_t>(step) == loops[li].start && simple_loop[li]) {
                        step_simple_loop_idx = static_cast<int32_t>(li);
                        break;
                    }
                }
            }
            // A single unpredicated branch (including STOP off==-4096) with no output or pending END
            // can branch directly. Preserve the step budget on back edges.
            const auto& lane = flow.steps[step];
            direct_branch = step_has_branch && !step_has_loop && !may_end[step] &&
                !lane.loop_back && !insn.end && !lane.write &&
                insn.mask_true == 15 && insn.mask_false == 15 &&
                !insn.out_method[0] && !insn.out_method[1] && !insn.out_emit[0] && !insn.out_emit[1] &&
                (lane.execute == 1 || lane.execute == 2);
            if (direct_branch) {
                flush_pending_dirty();
                materialize_known();
            }
            if (!direct_branch && (step_has_branch || (step_has_loop && step_simple_loop_idx < 0))) {
                e.Xor(RAX, RAX, false);
                e.Store32(RBP, kOffBranchTaken, RAX);
                if (insn.end) {
                    e.Store32(RBP, kOffBranchCancelsEnd, RAX);
                }
            }
        }

        const bool is_predicated = (insn.mask_true != 15 || insn.mask_false != 15);
        bool out0_may_call = false;
        if (insn.out_emit[0] != 0) {
            const bool out1_uses_scratch =
                (insn.out_method[1] >= 1u && insn.out_method[1] <= 4u) ||
                (insn.out_emit[1] >= 1u && insn.out_emit[1] <= 4u);
            if (out1_uses_scratch) {
                int32_t m0_est = known_method;
                if (insn.out_method[0] != 0) {
                    const uint32_t msel = insn.out_method[0];
                    if (msel == 5) m0_est = static_cast<int32_t>(insn.imm[0] & 0xFFFu);
                    else if (msel == 6) m0_est = static_cast<int32_t>(insn.imm[1] & 0xFFFu);
                    else if (msel == 8) m0_est = static_cast<int32_t>((insn.imm[0] >> 12) & 0xFFFu);
                    else if (msel == 9) m0_est = static_cast<int32_t>((insn.imm[1] >> 12) & 0xFFFu);
                    else if (msel == 10) m0_est = static_cast<int32_t>(((insn.imm[0] << 16) | insn.imm[1]) & 0xFFFu);
                    else m0_est = -1;
                }
                const bool pure_inline0 =
                    !is_predicated && m0_est >= 0 && fast_action_ != nullptr &&
                    static_cast<uint32_t>(m0_est) < fast_reg_count_ &&
                    ((((fast_action_[m0_est] & 1u) == 0u) && !(m0_est >= 0x80 && (shadow_mode || may_emit_049))) ||
                     (enable_cb_fast_fns_ &&
                      (m0_est == 0x5F8 || m0_est == 0x35E || m0_est == 0x09A || m0_est == 0x09C || m0_est == 0x65C)));
                out0_may_call = !pure_inline0;
            }
        }
        register_scratch = insn.op[0] != 22 && insn.op[1] != 22 && !out0_may_call;
        // 1. Load FIFO parameters if referenced
        for (uint32_t l = 0; l < 2; ++l) {
            if (!insn.load[l]) continue;
            if (linear && !nodes[l].last) {
                ++next_input;
                continue;
            }
            if (uses_dma_fifo) {
                // If DMA FIFO has unread words (from 0x158 MME_DMA_READ_FIFOED), consume from dma_fifo first.
                e.Load32(RCX, RBP, kOffDmaFifoPos);
                e.Load32(RDX, RBP, kOffDmaFifoLen);
                e.Cmp(RCX, RDX, false);
                const size_t j_no_dma = e.JccRel32Placeholder(CC_AE);
                e.Load64(RDX, RBP, kOffDmaFifo);
                e.Mov(RAX, RCX, false);
                e.ShlImm(RAX, 2, true);
                e.LoadIndexed32(RAX, RDX, RAX, 0);
                e.AddImm32(RCX, 1, false);
                e.Store32(RBP, kOffDmaFifoPos, RCX);
                const size_t j_done = e.JmpRel32Placeholder();
                e.PatchRel32(j_no_dma, e.Size());
                e.Xor(RAX, RAX, false);
                e.Load64(RDX, RBP, kOffParamCount);
                e.Cmp(R14, RDX, true);
                const size_t j_eof = e.JccRel32Placeholder(CC_AE);
                e.Load64(RDX, RBP, kOffParams);
                e.Mov(RCX, R14, true);
                e.ShlImm(RCX, 2, true);
                e.LoadIndexed32(RAX, RDX, RCX, 0);
                e.AddImm32(R14, 1, true);
                e.PatchRel32(j_eof, e.Size());
                e.PatchRel32(j_done, e.Size());
            } else if (guard_fifo) {
                if (linear && nodes[l].reg != RSP) {
                    e.Load32(nodes[l].reg, R14, next_input++ * 4);
                    continue;
                }
                e.Load32(RAX, R14, next_input++ * 4);
            } else {
                // if (R14 < ctx->param_count) { EAX = ctx->params[R14++]; } else { EAX = 0; }
                e.Xor(RAX, RAX, false);
                e.CmpMem64(R14, RBP, kOffParamCount);
                const size_t j_eof = e.JccRel32Placeholder(CC_AE);
                e.Load64(RDX, RBP, kOffParams);
                e.Mov(RCX, R14, true);
                e.ShlImm(RCX, 2, true);
                e.LoadIndexed32(RAX, RDX, RCX, 0);
                e.AddImm32(R14, 1, true);
                e.PatchRel32(j_eof, e.Size());
            }
            if (linear) save_value(nodes[l]);
            else store_scratch(l);
        }

        // 2. Predication
        if (is_predicated) {
            emit_read_src(RAX, insn.pred_reg, 0, insn);
            e.MovImm32(R15, insn.mask_false);
            e.MovImm32(RDX, insn.mask_true);
            e.Test(RAX, RAX, false);
            e.Cmovcc(CC_NE, R15, RDX, false);
        }

        // 3. ALU 0 & ALU 1 (VLIW: both ALUs read old registers BEFORE committing dst[0] / dst[1]!)
        bool alu_wrote_dst[2]{false, false};
        for (uint32_t a = 0; a < 2; ++a) {
            const bool out_uses_alu = (insn.out_method[0] == a + 1 || insn.out_method[1] == a + 1 ||
                                       insn.out_emit[0] == a + 1 || insn.out_emit[1] == a + 1);
            if (linear ? (!nodes[2 + a].last && !nodes[2 + a].effect)
                       : !(flow.steps[step].execute & (1u << a))) {
                continue;
            }

            size_t j_skip_alu = 0;
            if (is_predicated) {
                if (out_uses_alu) {
                    e.Xor(RAX, RAX, false);
                    store_scratch(2u + a);
                }
                e.TestImm32(R15, static_cast<int32_t>(1u << a), false);
                j_skip_alu = e.JccRel32Placeholder(CC_E);
            }

            const bool move = !linear && !uses_carry && insn.op[a] == 0 &&
                (insn.src_a[a] == 24 || insn.src_b[a] == 24);
            if (linear) {
                load_value(RAX, nodes[2 + a].x);
                if (insn.op[a] != 30) load_value(RDX, nodes[2 + a].y);
            } else if (insn.op[a] == 30) {
                emit_read_src(RAX, insn.src_a[a], a, insn);
            } else if (move) {
                emit_read_src(RAX, insn.src_a[a] == 24 ? insn.src_b[a] : insn.src_a[a], a, insn);
            } else {
                emit_read_src(RAX, insn.src_a[a], a, insn);
                emit_read_src(RDX, insn.src_b[a], a, insn);
            }
            const bool write_dst = (flow.steps[step].write & (1u << a)) != 0;

            switch (insn.op[a]) {
            case 0: // ADD
                if (move) break;
                if (uses_carry) e.Xor(RCX, RCX, false);
                e.Add(RAX, RDX, false);
                if (uses_carry) {
                    e.Setcc(CC_B, RCX);
                    e.Store32(RBP, kOffCarry, RCX);
                }
                break;
            case 1: // ADDC
                e.Add(RAX, RDX, false);
                e.Load32(RCX, RBP, kOffCarry);
                e.Add(RAX, RCX, false);
                break;
            case 2: // SUB
                if (uses_carry) e.Xor(RCX, RCX, false);
                e.Sub(RAX, RDX, false);
                if (uses_carry) {
                    e.Setcc(CC_B, RCX);
                    e.Store32(RBP, kOffCarry, RCX);
                }
                break;
            case 3: // SUBB
                e.Sub(RAX, RDX, false);
                e.Load32(RCX, RBP, kOffCarry);
                e.Sub(RAX, RCX, false);
                break;
            case 4: // MUL
                if (uses_carry) {
                    e.ImulRax(RDX, false);
                    e.Store32(RBP, kOffCarry, RDX);
                } else {
                    e.Imul(RAX, RDX, false);
                }
                break;
            case 5: // MULH
                e.Load32(RAX, RBP, kOffCarry);
                break;
            case 6: // MULU
                if (uses_carry) {
                    e.MulRax(RDX, false);
                    e.Store32(RBP, kOffCarry, RDX);
                } else {
                    e.Imul(RAX, RDX, false);
                }
                break;
            case 7: // EXTENDED (load barrier)
                e.Xor(RAX, RAX, false);
                break;
            case 8: // CLZ
                e.Lzcnt(RAX, RAX, false);
                break;
            case 9: // SLL
                e.Mov(RCX, RDX, false);
                e.ShlCl(RAX, false);
                break;
            case 10: // SRL
                e.Mov(RCX, RDX, false);
                e.ShrCl(RAX, false);
                break;
            case 11: // SRA
                e.Mov(RCX, RDX, false);
                e.SarCl(RAX, false);
                break;
            case 12: // AND
                e.And(RAX, RDX, false);
                break;
            case 13: // NAND
                e.And(RAX, RDX, false);
                e.Not(RAX, false);
                break;
            case 14: // OR
                e.Or(RAX, RDX, false);
                break;
            case 15: // XOR
                e.Xor(RAX, RDX, false);
                break;
            case 16: { // MERGE
                const uint32_t src_bit = insn.imm[a] & 31u;
                const uint32_t width = (insn.imm[a] >> 5) & 31u;
                const uint32_t dst_bit = (insn.imm[a] >> 10) & 63u;
                if (dst_bit < 32u) {
                    const uint32_t mask = (width == 32u) ? ~0u : ((1u << width) - 1u);
                    if (src_bit != 0) e.ShrImm(RDX, static_cast<uint8_t>(src_bit), false);
                    e.AndImm32(RDX, static_cast<int32_t>(mask), false);
                    if (dst_bit != 0) e.ShlImm(RDX, static_cast<uint8_t>(dst_bit), false);
                    e.AndImm32(RAX, static_cast<int32_t>(~(mask << dst_bit)), false);
                    e.Or(RAX, RDX, false);
                } else {
                    e.Xor(RAX, RAX, false);
                }
                break;
            }
            case 17: // SLT
                e.Xor(RCX, RCX, false);
                e.Cmp(RAX, RDX, false);
                e.Setcc(CC_L, RCX);
                e.Neg(RCX, false);
                e.Mov(RAX, RCX, false);
                break;
            case 18: // SLTU
                e.Xor(RCX, RCX, false);
                e.Cmp(RAX, RDX, false);
                e.Setcc(CC_B, RCX);
                e.Neg(RCX, false);
                e.Mov(RAX, RCX, false);
                break;
            case 19: // SLE
                e.Xor(RCX, RCX, false);
                e.Cmp(RAX, RDX, false);
                e.Setcc(CC_LE, RCX);
                e.Neg(RCX, false);
                e.Mov(RAX, RCX, false);
                break;
            case 20: // SLEU
                e.Xor(RCX, RCX, false);
                e.Cmp(RAX, RDX, false);
                e.Setcc(CC_BE, RCX);
                e.Neg(RCX, false);
                e.Mov(RAX, RCX, false);
                break;
            case 21: // SEQ
                e.Xor(RCX, RCX, false);
                e.Cmp(RAX, RDX, false);
                e.Setcc(CC_E, RCX);
                e.Neg(RCX, false);
                e.Mov(RAX, RCX, false);
                break;
            case 22: { // STATE: fast inline read from fast_regs[addr] when available!
                e.Add(RAX, RDX, false);
                e.AndImm32(RAX, 0xFFFF, false);
                size_t j_rslow1 = 0;
                if (trust_fast_tables_) {
                    e.Load32(RCX, RBP, kOffFastRegCount);
                    e.Cmp(RAX, RCX, false);
                    const size_t j_rslow2 = e.JccRel32Placeholder(CC_AE);
                    e.ShlImm(RAX, 2, true);
                    e.LoadIndexed32(RAX, RBX, RAX, 0);
                    const size_t j_rdone = e.JmpRel32Placeholder();
                    e.PatchRel32(j_rslow2, e.Size());
                    flush_pending_dirty();
                    e.Mov(RDI, RAX, false);
                    e.Load64(RSI, RBP, kOffUser);
                    e.Load64(RAX, RBP, kOffReadFn);
                    e.CallReg(RAX);
                    e.PatchRel32(j_rdone, e.Size());
                } else {
                    e.Load64(RDX, RBP, kOffFastRegs);
                    e.Test(RDX, RDX, true);
                    j_rslow1 = e.JccRel32Placeholder(CC_E);
                    e.Load32(RCX, RBP, kOffFastRegCount);
                    e.Cmp(RAX, RCX, false);
                    const size_t j_rslow2 = e.JccRel32Placeholder(CC_AE);
                    e.ShlImm(RAX, 2, true);
                    e.LoadIndexed32(RAX, RDX, RAX, 0);
                    const size_t j_rdone = e.JmpRel32Placeholder();
                    const size_t rslow_off = e.Size();
                    e.PatchRel32(j_rslow1, rslow_off);
                    e.PatchRel32(j_rslow2, rslow_off);
                    e.Mov(RDI, RAX, false);
                    e.Load64(RSI, RBP, kOffUser);
                    e.Load64(RAX, RBP, kOffReadFn);
                    e.CallReg(RAX);
                    e.PatchRel32(j_rdone, e.Size());
                }
                break;
            }
            case 23: { // LOOP
                loop_skip_step = step + insn.imm[a];
                if (step_simple_loop_idx >= 0) {
                    // Store raw trip count N in loop_count; 0-trip skip + hoisted step_budget run at step end.
                    e.Store32(RBP, kOffLoopCount, RAX);
                } else {
                    e.Test(RAX, RAX, false);
                    const size_t j_nz = e.JccRel32Placeholder(CC_NE);
                    e.MovImm32(RCX, 1u);
                    e.Store32(RBP, kOffBranchTaken, RCX);
                    const size_t j_done = e.JmpRel32Placeholder();
                    e.PatchRel32(j_nz, e.Size());
                    if (insn.imm[a] >= 2u) {
                        e.SubImm32(RAX, 1, false);
                        e.Store32(RBP, kOffLoopCount, RAX);
                    }
                    e.PatchRel32(j_done, e.Size());
                }
                e.Xor(RAX, RAX, false);
                break;
            }
            case 24: // JAL
                branch_target_step = step + (insn.imm[a] & 0x7FFFu);
                if (direct_branch) {
                    add_fixup(e.JmpRel32Placeholder(), branch_target_step);
                    continue;
                }
                e.MovImm32(RCX, 1u);
                e.Store32(RBP, kOffBranchTaken, RCX);
                e.Xor(RAX, RAX, false);
                break;
            case 25: case 26: case 27: case 28: case 29: { // BLT..BEQ
                const uint32_t imm = insn.imm[a];
                const bool want_true = (imm & 0x8000u) != 0;
                const int32_t off = static_cast<int32_t>(imm << 19) >> 19;
                Cc cc = CC_E;
                if (insn.op[a] == 25) cc = want_true ? CC_L : CC_GE;
                else if (insn.op[a] == 26) cc = want_true ? CC_B : CC_AE;
                else if (insn.op[a] == 27) cc = want_true ? CC_LE : CC_G;
                else if (insn.op[a] == 28) cc = want_true ? CC_BE : CC_A;
                else cc = want_true ? CC_E : CC_NE;
                e.Cmp(RAX, RDX, false);
                // Invert cc to skip when branch NOT taken
                Cc skip_cc = (cc == CC_L) ? CC_GE : (cc == CC_GE) ? CC_L :
                             (cc == CC_B) ? CC_AE : (cc == CC_AE) ? CC_B :
                             (cc == CC_LE) ? CC_G : (cc == CC_G) ? CC_LE :
                             (cc == CC_BE) ? CC_A : (cc == CC_A) ? CC_BE :
                             (cc == CC_E) ? CC_NE : CC_E;
                if (direct_branch) {
                    if (off == -4096) {
                        add_fixup(e.JccRel32Placeholder(cc), 999u);
                    } else {
                        const auto target = static_cast<uint32_t>(static_cast<int32_t>(step) + off);
                        if (off > 0) {
                            add_fixup(e.JccRel32Placeholder(cc), target);
                        } else {
                            cf_mask |= kCfBudget;
                            const auto skip = e.JccRel32Placeholder(skip_cc);
                            e.SubMemImm32(RBP, kOffStepBudget, 1, false);
                            add_fixup(e.JccRel32Placeholder(CC_E), 999u);
                            add_fixup(e.JmpRel32Placeholder(), target);
                            e.PatchRel32(skip, e.Size());
                        }
                    }
                    continue;
                }
                const size_t j_nt = e.JccRel32Placeholder(skip_cc);
                if (off == -4096) {
                    e.MovImm32(RCX, 1u);
                    e.Store32(RBP, kOffStopped, RCX);
                } else {
                    branch_target_step = static_cast<uint32_t>(static_cast<int32_t>(step) + off);
                    if (off <= 0) step_branch_is_back = true;
                    e.MovImm32(RCX, 1u);
                    e.Store32(RBP, kOffBranchTaken, RCX);
                    if (insn.end && (imm & 0x4000u) != 0) {
                        e.Store32(RBP, kOffBranchCancelsEnd, RCX);
                    }
                }
                e.PatchRel32(j_nt, e.Size());
                e.Xor(RAX, RAX, false);
                break;
            }
            case 30: // DREAD: data_ram_[va & (kDataRamWords - 1)]
                e.AndImm32(RAX, static_cast<int32_t>(Mme64Interpreter::kDataRamWords - 1), false);
                e.ShlImm(RAX, 2, true);
                e.Load64(RDX, RBP, kOffDataRam);
                e.LoadIndexed32(RAX, RDX, RAX, 0);
                break;
            case 31: // DWRITE: data_ram_[va & (kDataRamWords - 1)] = vb
                e.AndImm32(RAX, static_cast<int32_t>(Mme64Interpreter::kDataRamWords - 1), false);
                e.ShlImm(RAX, 2, true);
                e.Load64(RCX, RBP, kOffDataRam);
                e.StoreIndexed32(RCX, RAX, 0, RDX);
                // DWRITE emits the default ALU result, never the temporary RAM index.
                if (out_uses_alu || write_dst) e.Xor(RAX, RAX, false);
                break;
            default:
                break;
            }

            if (linear) {
                save_value(nodes[2 + a]);
                continue;
            }

            const bool a0_conflicts_a1 = (a == 0u) && (insn.dst[0] < 24u) &&
                                         (insn.src_a[1] == insn.dst[0] || insn.src_b[1] == insn.dst[0]);
            const bool a1_conflicts_a0 = (a == 1u) && alu_wrote_dst[0] && (insn.dst[1] == insn.dst[0]);
            if (write_dst && insn.dst[a] < 24 && !out_uses_alu && !a0_conflicts_a1 && !a1_conflicts_a0) {
                const auto reg = pins.regs[insn.dst[a]];
                if (reg == RSP) e.Store32(RBP, kOffRegs + static_cast<int32_t>(insn.dst[a] * 4), RAX);
                else e.Mov(reg, RAX, false);
            } else if (out_uses_alu || (write_dst && insn.dst[a] < 24)) {
                store_scratch(2u + a);
                if (write_dst && insn.dst[a] < 24) alu_wrote_dst[a] = true;
            }

            if (is_predicated) {
                e.PatchRel32(j_skip_alu, e.Size());
            }
        }
        // Commit ALU0 & ALU1 destination registers after both ALUs have read old register state
        for (uint32_t a = 0; a < 2; ++a) {
            if (!alu_wrote_dst[a]) continue;
            size_t j_skip_wb = 0;
            if (is_predicated) {
                e.TestImm32(R15, static_cast<int32_t>(1u << a), false);
                j_skip_wb = e.JccRel32Placeholder(CC_E);
            }
            const auto reg = pins.regs[insn.dst[a]];
            if (reg == RSP) {
                load_scratch(RAX, 2u + a);
                e.Store32(RBP, kOffRegs + static_cast<int32_t>(insn.dst[a] * 4), RAX);
            } else {
                load_scratch(reg, 2u + a);
            }
            if (is_predicated) {
                e.PatchRel32(j_skip_wb, e.Size());
            }
        }

        // 4. Method/Emit output units 0 & 1
        if (is_predicated && (insn.out_method[0] != 0 || insn.out_method[1] != 0 ||
                              insn.out_emit[0] != 0 || insn.out_emit[1] != 0)) {
            flush_pending_dirty();
            materialize_known();
        }
        for (uint32_t o = 0; o < 2; ++o) {
            if (insn.out_method[o] == 0 && insn.out_emit[o] == 0) continue;

            size_t j_skip_out = 0;
            if (is_predicated) {
                e.TestImm32(R15, static_cast<int32_t>(1u << (2u + o)), false);
                j_skip_out = e.JccRel32Placeholder(CC_E);
            }

            int32_t slot_const_m = -1;
            int32_t slot_const_inc = 0;
            if (insn.out_method[o] != 0) {
                const uint32_t msel = insn.out_method[o];
                bool is_const_m = false;
                uint32_t cval = 0;
                if (linear) {
                    is_const_m = !nodes[4 + o].x.id;
                    cval = nodes[4 + o].x.bits;
                } else if (msel == 5) { cval = insn.imm[0]; is_const_m = true; }
                else if (msel == 6) { cval = insn.imm[1]; is_const_m = true; }
                else if (msel == 8) { cval = insn.imm[0] >> 12; is_const_m = true; }
                else if (msel == 9) { cval = insn.imm[1] >> 12; is_const_m = true; }
                else if (msel == 10) { cval = (insn.imm[0] << 16) | insn.imm[1]; is_const_m = true; }
                if (is_const_m && !is_predicated) {
                    known_method = static_cast<int32_t>(cval & 0xFFFu);
                    known_inc = static_cast<int32_t>((cval >> 12) & 0xFu);
                    update_safe_hint(static_cast<uint32_t>(known_method), static_cast<uint32_t>(known_inc));
                } else if (is_const_m) {
                    known_method = -1;
                    slot_const_m = static_cast<int32_t>(cval & 0xFFFu);
                    slot_const_inc = static_cast<int32_t>((cval >> 12) & 0xFu);
                    if (insn.out_emit[o] == 0) {
                        e.MovImm32(R12, static_cast<uint32_t>(slot_const_m));
                        e.MovImm32(R13, static_cast<uint32_t>(slot_const_inc));
                    }
                } else {
                    known_method = -1;
                    if (linear) load_value(RAX, nodes[4 + o].x);
                    else emit_resolve_out(RAX, msel, o, insn);
                    e.Mov(R12, RAX, false);
                    e.AndImm32(R12, 0xFFF, false);
                    e.Mov(R13, RAX, false);
                    e.ShrImm(R13, 12, false);
                    e.AndImm32(R13, 0xF, false);
                }
            }
            if (insn.out_emit[o] != 0) {
                if (linear) load_value(RSI, nodes[4 + o].y);
                else emit_resolve_out(RSI, insn.out_emit[o], o, insn);
                const int32_t eff_m = (known_method >= 0) ? known_method : slot_const_m;
                const int32_t eff_inc = (known_method >= 0) ? known_inc : slot_const_inc;
                if (eff_m >= 0 && eff_m < 0xE00 && eff_inc == 0 && !may_emit_049) {
                    if (eff_m < 0x8E4 || eff_m > 0x8F3) {
                        written_blk_mask |= (1ull << (static_cast<uint32_t>(eff_m) >> 6));
                    }
                } else if (eff_m >= 0 && eff_m < 0xE00 && num_loops == 0 && !may_emit_049) {
                    if (eff_m < 0x8E4 || eff_m > 0x8F3) {
                        written_blk_mask |= (1ull << (static_cast<uint32_t>(eff_m) >> 6));
                    }
                } else if (eff_m < 0 && num_loops == 0 && !may_emit_049) {
                    // Dynamic emits check fast_action_[R12] != 0 at runtime (shadow_saved_ sets bit 1),
                    // so they do not need to poison written_blk_mask to ~0ull when shadow_dirty_cnt_ == 1!
                } else {
                    written_blk_mask = ~0ull;
                }
                if (eff_m >= 0 && fast_action_ != nullptr &&
                    static_cast<uint32_t>(eff_m) < fast_reg_count_) {
                    if ((fast_action_[eff_m] & 1u) == 0u) {
                        if (eff_m >= 0x80) had_const_reg_write = true;
                        if (eff_m >= 0x80 && (shadow_mode || may_emit_049)) {
                            // Exact shadow-RAM-aware direct store: falls back to emit_fn whenever
                            // fast_action_[eff_m] != 0 (covers both shadow_saved_ bit 1 AND mid-macro
                            // shadow_ram_special_ via kAllActionTable pointer swap!).
                            // Defer pending_dirty_mask flush into the slow branch (zero RMWs on fast path).
                            e.Load64(RAX, RBP, kOffFastAction);
                            e.CmpMem8Imm(RAX, eff_m, 0);
                            const size_t j_slow_fa = e.JccRel32Placeholder(CC_NE);
                            e.Store32(RBX, eff_m * 4, RSI);
                            if (enable_cb_fast_fns_ && eff_m >= 0x8E0 && eff_m <= 0x8E3) {
                                e.Xor(RAX, RAX, false);
                                e.Store32(RBP, kOffCbFastRem, RAX);
                            }
                            if (fast_dirty_ != nullptr && fast_dirty_[eff_m] != 0u) {
                                if (is_predicated) {
                                    e.OrMemImm32(RBP, kOffStateDirtyMask, fast_dirty_[eff_m]);
                                } else {
                                    pending_dirty_mask |= fast_dirty_[eff_m];
                                }
                            }
                            if (shadow_saved_ != nullptr && !shadow_mode) {
                                e.Load64(RAX, RBP, kOffShadowSaved);
                                e.StoreImm8(RAX, eff_m, 0);
                            }
                            const size_t j_done = e.JmpRel32Placeholder();
                            e.PatchRel32(j_slow_fa, e.Size());
                            if (pending_dirty_mask != 0u) {
                                e.OrMemImm32(RBP, kOffStateDirtyMask, pending_dirty_mask);
                            }
                            e.MovImm32(RDI, static_cast<uint32_t>(eff_m));
                            e.Load64(RDX, RBP, kOffUser);
                            e.Load64(RAX, RBP, kOffEmitFn);
                            e.CallReg(RAX);
                            e.PatchRel32(j_done, e.Size());
                        } else {
                            // Zero-overhead direct register store (!shadow_active_ && !may_emit_049)!
                            e.Store32(RBX, eff_m * 4, RSI);
                            if (enable_cb_fast_fns_ && eff_m >= 0x8E0 && eff_m <= 0x8E3) {
                                e.Xor(RAX, RAX, false);
                                e.Store32(RBP, kOffCbFastRem, RAX);
                            }
                            if (fast_dirty_ != nullptr && fast_dirty_[eff_m] != 0u) {
                                if (is_predicated) {
                                    e.OrMemImm32(RBP, kOffStateDirtyMask, fast_dirty_[eff_m]);
                                } else {
                                    pending_dirty_mask |= fast_dirty_[eff_m];
                                }
                            }
                            if (shadow_saved_ != nullptr && eff_m >= 0x80) {
                                e.Load64(RAX, RBP, kOffShadowSaved);
                                e.StoreImm8(RAX, eff_m, 0);
                            }
                        }
                    } else if (enable_cb_fast_fns_ && eff_m == 0x5F8) {
                        // kM3dIndexCount: regs_[0x5F8] = v; regs_[0x35E] = 0; (0 function calls!)
                        e.Store32(RBX, 0x5F8 * 4, RSI);
                        e.Xor(RAX, RAX, false);
                        e.Store32(RBX, 0x35E * 4, RAX);
                    } else if (enable_cb_fast_fns_ && eff_m == 0x35E) {
                        // kM3dVertexCount: regs_[0x35E] = v; regs_[0x5F8] = 0; (0 function calls!)
                        e.Store32(RBX, 0x35E * 4, RSI);
                        e.Xor(RAX, RAX, false);
                        e.Store32(RBX, 0x5F8 * 4, RAX);
                    } else if (enable_cb_fast_fns_ && eff_m == 0x09A) {
                        // kAmpereDrawFirstIndex: regs_[0x09A] = v; regs_[kM3dIndexFirst(0x5F7)] = v; (0 function calls!)
                        e.Store32(RBX, 0x09A * 4, RSI);
                        e.Store32(RBX, 0x5F7 * 4, RSI);
                    } else if (enable_cb_fast_fns_ && eff_m == 0x09C) {
                        // kAmpereDrawFirstVertex: regs_[0x09C] = v; regs_[kM3dVertexFirst(0x35D)] = v; (0 function calls!)
                        e.Store32(RBX, 0x09C * 4, RSI);
                        e.Store32(RBX, 0x35D * 4, RSI);
                    } else if (enable_cb_fast_fns_ && eff_m == 0x65C) {
                        // kAmpereDrawTopology: branchless inline AmpereToMaxwellTopology(RSI) -> regs_[0x586] (0 calls!)
                        // In shadow_mode, guard on shadow_ram_mode_plus1 <= 2 && fast_action[0x65C] == 1 (not shadow-saved).
                        size_t j_65c_slow1 = 0, j_65c_slow2 = 0, j_65c_done = 0;
                        if (shadow_mode) {
                            e.Load32(RAX, RBP, kOffShadowModePlus1);
                            e.CmpImm32(RAX, 2, false);
                            j_65c_slow1 = e.JccRel32Placeholder(CC_A);
                            e.Load64(RAX, RBP, kOffFastAction);
                            e.CmpMem8Imm(RAX, 0x65C, 1);
                            j_65c_slow2 = e.JccRel32Placeholder(CC_NE);
                        }
                        e.Store32(RBX, 0x65C * 4, RSI);
                        e.Mov(RCX, RSI, false);
                        e.AndImm32(RCX, 0xFFFF, false);
                        e.Mov(RAX, RCX, false);
                        e.AndImm32(RAX, 0xF, false);
                        e.MovImm32(RDX, 6u);
                        e.CmpImm32(RCX, 0x15, false);
                        e.Cmovcc(CC_E, RAX, RDX, false);
                        e.CmpImm32(RCX, 0x1015, false);
                        e.Cmovcc(CC_E, RAX, RDX, false);
                        e.MovImm32(RDX, 1u);
                        e.CmpImm32(RCX, 2, false);
                        e.Cmovcc(CC_E, RAX, RDX, false);
                        e.Xor(RDX, RDX, false);
                        e.CmpImm32(RCX, 1, false);
                        e.Cmovcc(CC_E, RAX, RDX, false);
                        e.Store32(RBX, 0x586 * 4, RAX);
                        if (shadow_mode) {
                            j_65c_done = e.JmpRel32Placeholder();
                            const size_t slow65c = e.Size();
                            e.PatchRel32(j_65c_slow1, slow65c);
                            e.PatchRel32(j_65c_slow2, slow65c);
                            if (pending_dirty_mask != 0u) {
                                e.OrMemImm32(RBP, kOffStateDirtyMask, pending_dirty_mask);
                            }
                            e.MovImm32(RDI, 0x65Cu);
                            e.Load64(RDX, RBP, kOffUser);
                            e.Load64(RAX, RBP, kOffEmitFn);
                            e.CallReg(RAX);
                            e.PatchRel32(j_65c_done, e.Size());
                        }
                    } else if (enable_cb_fast_fns_ && (eff_m == 0x09B || eff_m == 0x09D)) {
                        // Direct specialized Ampere draw packet emitter (skips 20-branch emit_fn dispatch!)
                        flush_pending_dirty();
                        e.Store32(RBX, eff_m * 4, RSI);
                        e.MovImm32(RDI, (eff_m == 0x09B) ? 1u : 0u);
                        e.Load64(RDX, RBP, kOffUser);
                        e.Load64(RAX, RBP, kOffEmitAmpereDrawFn);
                        e.CallReg(RAX);
                    } else if (enable_cb_fast_fns_ && (eff_m == 0x585 || eff_m == 0x586)) {
                        // Direct specialized Maxwell3D DrawBegin / DrawEnd emitter!
                        flush_pending_dirty();
                        e.Store32(RBX, eff_m * 4, RSI);
                        e.MovImm32(RDI, (eff_m == 0x585) ? 1u : 0u);
                        e.Load64(RDX, RBP, kOffUser);
                        e.Load64(RAX, RBP, kOffEmitM3dDrawFn);
                        e.CallReg(RAX);
                    } else if (enable_cb_fast_fns_ && (eff_m == 0x141 || eff_m == 0x142)) {
                        // Direct specialized Ampere RootTableSelect / RootTableLoad emitter!
                        flush_pending_dirty();
                        e.MovImm32(RDI, (eff_m == 0x142) ? 1u : 0u);
                        e.Load64(RDX, RBP, kOffUser);
                        e.Load64(RAX, RBP, kOffEmitRootFn);
                        e.CallReg(RAX);
                    } else if (enable_cb_fast_fns_ && eff_m == 0x049) {
                        // Direct specialized kM3dMmeShadowRamControl emitter (~26,000 calls/frame in 0xe02/0xe96!):
                        // Skip the indirect C++ call and dirty-mask flush when mode is unchanged.
                        e.Store32(RBX, 0x049 * 4, RSI);
                        e.Mov(RAX, RSI, false);
                        e.AndImm32(RAX, 3, false);
                        e.AddImm32(RAX, 1, false);
                        e.Load32(RCX, RBP, kOffShadowModePlus1);
                        e.Cmp(RAX, RCX, false);
                        const size_t j_noop = e.JccRel32Placeholder(CC_E);
                        if (pending_dirty_mask != 0u) {
                            e.OrMemImm32(RBP, kOffStateDirtyMask, pending_dirty_mask);
                        }
                        e.Mov(RDI, RSI, false);
                        e.Load64(RSI, RBP, kOffUser);
                        e.Load64(RAX, RBP, kOffEmitShadowCtrlFn);
                        e.CallReg(RAX);
                        e.PatchRel32(j_noop, e.Size());
                    } else if (enable_cb_fast_fns_ && eff_m >= 0x8E4 && eff_m <= 0x8F3) {
                        // Fast inline cbuf word store when cb_fast_rem >= 4 (0 function calls!),
                        // falling back to emit_cb_data_fn on page boundary, first word, or SSBO overlap.
                        flush_pending_dirty();
                        used_cb_fast = true;
                        e.Load32(RAX, RBP, kOffCbFastRem);
                        e.CmpImm32(RAX, 4, false);
                        const size_t j_slow_cb = e.JccRel32Placeholder(CC_B);
                        e.SubImm32(RAX, 4, false);
                        e.Store32(RBP, kOffCbFastRem, RAX);
                        e.Load64(RCX, RBP, kOffCbFastPtr);
                        e.Store32(RCX, 0, RSI);
                        e.AddImm32(RCX, 4, true);
                        e.Store64(RBP, kOffCbFastPtr, RCX);
                        e.Load32(RAX, RBX, 0x8E3 * 4);
                        e.AddImm32(RAX, 4, false);
                        e.Store32(RBX, 0x8E3 * 4, RAX);
                        const size_t j_done_cb = e.JmpRel32Placeholder();
                        e.PatchRel32(j_slow_cb, e.Size());
                        e.Mov(RDI, RSI, false);
                        e.Load64(RSI, RBP, kOffUser);
                        e.Load64(RAX, RBP, kOffEmitCbDataFn);
                        e.CallReg(RAX);
                        e.PatchRel32(j_done_cb, e.Size());
                    } else if (enable_cb_fast_fns_ &&
                               (eff_m == 0x904 || eff_m == 0x90C || eff_m == 0x914 || eff_m == 0x91C || eff_m == 0x924)) {
                        // Direct specialized cbuf bind with compile-time stage index!
                        flush_pending_dirty();
                        e.Store32(RBX, eff_m * 4, RSI);
                        const uint32_t st_idx = (eff_m == 0x904) ? 0u
                                              : ((eff_m == 0x924) ? 1u
                                              : ((eff_m == 0x91C) ? 2u
                                              : ((eff_m == 0x914) ? 3u : 4u)));
                        e.MovImm32(RDI, st_idx);
                        e.Load64(RDX, RBP, kOffUser);
                        e.Load64(RAX, RBP, kOffEmitCbBindFn);
                        e.CallReg(RAX);
                    } else {
                        flush_pending_dirty();
                        e.MovImm32(RDI, static_cast<uint32_t>(eff_m));
                        e.Load64(RDX, RBP, kOffUser);
                        e.Load64(RAX, RBP, kOffEmitFn);
                        e.CallReg(RAX);
                    }
                    const uint32_t next_m = static_cast<uint32_t>((eff_m + eff_inc) & 0xFFF);
                    if (known_method >= 0) {
                        known_method = static_cast<int32_t>(next_m);
                    } else {
                        e.MovImm32(R12, next_m);
                        e.MovImm32(R13, static_cast<uint32_t>(eff_inc));
                    }
                } else {
                    flush_pending_dirty();
                    if (slot_const_m >= 0) {
                        e.MovImm32(R12, static_cast<uint32_t>(slot_const_m));
                        e.MovImm32(R13, static_cast<uint32_t>(slot_const_inc));
                    }
                    materialize_known();
                    // Fast inlined register store when R12 < fast_reg_count && fast_action[R12] == 0
                    size_t j_slow2 = 0;
                    const bool check_bound = !trust_fast_tables_ || fast_reg_count_ < 0x1000u;
                    if (check_bound) {
                        e.Load32(RAX, RBP, kOffFastRegCount);
                        e.Cmp(R12, RAX, false);
                        j_slow2 = e.JccRel32Placeholder(CC_AE);
                    }
                    e.Load64(RCX, RBP, kOffFastAction);
                    e.CmpMem8IndexedImm(RCX, R12, 0, 0);
                    const size_t j_slow3 = e.JccRel32Placeholder(CC_NE);
                    e.Mov(RCX, R12, false);
                    e.ShlImm(RCX, 2, true);
                    // Skip store, cb_fast_rem flush, and false state_dirty_mask OR when value is unchanged!
                    e.LoadIndexed32(RAX, RBX, RCX, 0);
                    e.Cmp(RAX, RSI, false);
                    const size_t j_noop_dyn = e.JccRel32Placeholder(CC_E);
                    e.StoreIndexed32(RBX, RCX, 0, RSI);
                    if (enable_cb_fast_fns_) {
                        e.Mov(RAX, R12, false);
                        e.SubImm32(RAX, 0x8E0, false);
                        e.CmpImm32(RAX, 3, false);
                        const size_t j_no_cb_wipe = e.JccRel8Placeholder(CC_A);
                        e.Xor(RAX, RAX, false);
                        e.Store32(RBP, kOffCbFastRem, RAX);
                        e.PatchRel8(j_no_cb_wipe, e.Size());
                    }
                    if (fast_dirty_ != nullptr) {
                        e.Load64(RCX, RBP, kOffFastDirty);
                        if (!trust_fast_tables_) {
                            e.Test(RCX, RCX, true);
                            const size_t j_nodirty = e.JccRel32Placeholder(CC_E);
                            e.Mov(RDX, R12, true);
                            e.ShlImm(RDX, 1, true);
                            e.LoadIndexed16Zx(RAX, RCX, RDX, 0);
                            e.Test(RAX, RAX, false);
                            const size_t j_zero_d = e.JccRel8Placeholder(CC_E);
                            e.OrMemReg32(RBP, kOffStateDirtyMask, RAX);
                            e.PatchRel8(j_zero_d, e.Size());
                            e.PatchRel32(j_nodirty, e.Size());
                        } else {
                            e.Mov(RDX, R12, true);
                            e.ShlImm(RDX, 1, true);
                            e.LoadIndexed16Zx(RAX, RCX, RDX, 0);
                            e.Test(RAX, RAX, false);
                            const size_t j_zero_d = e.JccRel8Placeholder(CC_E);
                            e.OrMemReg32(RBP, kOffStateDirtyMask, RAX);
                            e.PatchRel8(j_zero_d, e.Size());
                        }
                    }
                    const size_t j_done = e.JmpRel32Placeholder();

                    const size_t slow_off = e.Size();
                    if (check_bound) e.PatchRel32(j_slow2, slow_off);
                    e.PatchRel32(j_slow3, slow_off);
                    size_t j_dyn_cb_done = 0;
                    size_t j_dyn_bind_done = 0;
                    if (enable_cb_fast_fns_) {
                        // Fast dynamic dispatch for 0x8E4..0x8F3 (inline cbuf) and kM3dCbBind* (0x904..0x924)
                        // before falling back to the 20-branch emit_fn (hits ~13.6k/frame in 0xe02!).
                        used_cb_fast = true;
                        e.Mov(RAX, R12, false);
                        e.SubImm32(RAX, 0x8E4, false);
                        e.CmpImm32(RAX, 0xF, false);
                        const size_t j_not_cbd = e.JccRel32Placeholder(CC_A);
                        e.Load32(RAX, RBP, kOffCbFastRem);
                        e.CmpImm32(RAX, 4, false);
                        const size_t j_dyn_cbd_slow = e.JccRel32Placeholder(CC_B);
                        e.SubImm32(RAX, 4, false);
                        e.Store32(RBP, kOffCbFastRem, RAX);
                        e.Load64(RCX, RBP, kOffCbFastPtr);
                        e.Store32(RCX, 0, RSI);
                        e.AddImm32(RCX, 4, true);
                        e.Store64(RBP, kOffCbFastPtr, RCX);
                        e.Load32(RAX, RBX, 0x8E3 * 4);
                        e.AddImm32(RAX, 4, false);
                        e.Store32(RBX, 0x8E3 * 4, RAX);
                        j_dyn_cb_done = e.JmpRel32Placeholder();
                        e.PatchRel32(j_dyn_cbd_slow, e.Size());
                        e.Mov(RDI, RSI, false);
                        e.Load64(RSI, RBP, kOffUser);
                        e.Load64(RAX, RBP, kOffEmitCbDataFn);
                        e.CallReg(RAX);
                        j_dyn_bind_done = e.JmpRel32Placeholder();
                        e.PatchRel32(j_not_cbd, e.Size());
                        // Check kM3dCbBind*: 0x904(0), 0x90C(4), 0x914(3), 0x91C(2), 0x924(1)
                        e.Mov(RAX, R12, false);
                        e.SubImm32(RAX, 0x904, false);
                        e.CmpImm32(RAX, 0x20, false);
                        const size_t j_not_bind1 = e.JccRel32Placeholder(CC_A);
                        e.TestImm32(RAX, 7, false);
                        const size_t j_not_bind2 = e.JccRel32Placeholder(CC_NE);
                        // Guard against shadow_ram_special_ (only bypass when mode < 2!)
                        e.Load32(RCX, RBP, kOffShadowModePlus1);
                        e.CmpImm32(RCX, 2, false);
                        const size_t j_not_bind3 = e.JccRel32Placeholder(CC_A);
                        // Store regs_[R12] = RSI; map idx=(RAX>>3) via (0->0, 1->4, 2->3, 3->2, 4->1):
                        // idx==0 ? 0 : (5 - idx)!
                        e.Mov(RCX, R12, false);
                        e.ShlImm(RCX, 2, true);
                        e.StoreIndexed32(RBX, RCX, 0, RSI);
                        e.ShrImm(RAX, 3, false);
                        e.MovImm32(RDX, 5u);
                        e.Sub(RDX, RAX, false);
                        e.Test(RAX, RAX, false);
                        e.Cmovcc(CC_NE, RAX, RDX, false);
                        e.Mov(RDI, RAX, false);
                        e.Load64(RDX, RBP, kOffUser);
                        e.Load64(RAX, RBP, kOffEmitCbBindFn);
                        e.CallReg(RAX);
                        const size_t j_dyn_bind_ok = e.JmpRel32Placeholder();
                        const size_t fallback_emit = e.Size();
                        e.PatchRel32(j_not_bind1, fallback_emit);
                        e.PatchRel32(j_not_bind2, fallback_emit);
                        e.PatchRel32(j_not_bind3, fallback_emit);
                        e.Mov(RDI, R12, false);
                        e.Load64(RDX, RBP, kOffUser);
                        e.Load64(RAX, RBP, kOffEmitFn);
                        e.CallReg(RAX);
                        e.PatchRel32(j_dyn_bind_ok, e.Size());
                        e.PatchRel32(j_dyn_cb_done, e.Size());
                        e.PatchRel32(j_dyn_bind_done, e.Size());
                    } else {
                        e.Mov(RDI, R12, false);
                        e.Load64(RDX, RBP, kOffUser);
                        e.Load64(RAX, RBP, kOffEmitFn);
                        e.CallReg(RAX);
                    }

                    e.PatchRel32(j_noop_dyn, e.Size());
                    e.PatchRel32(j_done, e.Size());

                    e.Add(R12, R13, false);
                    e.AndImm32(R12, 0xFFF, false);
                }
            }

            if (is_predicated) {
                e.PatchRel32(j_skip_out, e.Size());
            }
        }

        if (has_cf && !direct_branch) {
            // 5. Control-flow termination & transitions (skip unreachable / terminal end_next checks!)
            const bool can_have_end = may_end[step] && !(last_is_terminal && step == count - 1u);
            const bool has_stop_branch = may_stop[step] && !(last_is_terminal && step == count - 1u);
            if (can_have_end && has_stop_branch) {
                flush_pending_dirty();
                cf_mask |= kCfEnd | kCfStopped;
                e.Load32(RAX, RBP, kOffEndNext);
                e.Load32(RDX, RBP, kOffStopped);
                e.Or(RAX, RDX, false);
                e.Test(RAX, RAX, false);
                add_fixup(e.JccRel32Placeholder(CC_NE), 999u);
            } else if (can_have_end) {
                flush_pending_dirty();
                cf_mask |= kCfEnd;
                e.Load32(RAX, RBP, kOffEndNext);
                e.Test(RAX, RAX, false);
                add_fixup(e.JccRel32Placeholder(CC_NE), 999u);
            } else if (has_stop_branch) {
                flush_pending_dirty();
                cf_mask |= kCfStopped;
                e.Load32(RAX, RBP, kOffStopped);
                e.Test(RAX, RAX, false);
                add_fixup(e.JccRel32Placeholder(CC_NE), 999u);
            }
            if (insn.end && need_end_flag) {
                if (step_has_branch) {
                    e.Load32(RAX, RBP, kOffBranchCancelsEnd);
                    e.Test(RAX, RAX, false);
                    const size_t j_cancel = e.JccRel32Placeholder(CC_NE);
                    e.MovImm32(RAX, 1u);
                    e.Store32(RBP, kOffEndNext, RAX);
                    e.PatchRel32(j_cancel, e.Size());
                } else {
                    e.MovImm32(RAX, 1u);
                    e.Store32(RBP, kOffEndNext, RAX);
                }
            }
            // A continuing counted loop overrides next_pc, even for a taken branch.
            for (uint32_t li = 0; li < num_loops; ++li) {
                if (static_cast<int32_t>(step) == loops[li].end) {
                    flush_pending_dirty();
                    materialize_known();
                    if (simple_loop[li]) {
                        // Simple counted loop: step_budget was charged once at LOOP entry.
                        e.SubMemImm32(RBP, kOffLoopCount, 1, false);
                        add_fixup(e.JccRel32Placeholder(CC_NE), static_cast<uint32_t>(loops[li].start + 1));
                        e.Load32(RAX, RBP, kOffStepBudget);
                        e.Test(RAX, RAX, false);
                        add_fixup(e.JccRel32Placeholder(CC_E), 999u);
                    } else {
                        cf_mask |= kCfBudget | kCfLoop;
                        e.Load32(RAX, RBP, kOffLoopCount);
                        e.Test(RAX, RAX, false);
                        const size_t j_loop_done = e.JccRel32Placeholder(CC_E);
                        e.SubImm32(RAX, 1, false);
                        e.Store32(RBP, kOffLoopCount, RAX);
                        e.SubMemImm32(RBP, kOffStepBudget, 1, false);
                        add_fixup(e.JccRel32Placeholder(CC_E), 999u);
                        add_fixup(e.JmpRel32Placeholder(), static_cast<uint32_t>(loops[li].start + 1));
                        e.PatchRel32(j_loop_done, e.Size());
                    }
                    break;
                }
            }
            if (step_has_loop) {
                flush_pending_dirty();
                materialize_known();
                if (step_simple_loop_idx >= 0) {
                    cf_mask |= kCfBudget;
                    e.Load32(RAX, RBP, kOffLoopCount);
                    e.Test(RAX, RAX, false);
                    add_fixup(e.JccRel32Placeholder(CC_E), loop_skip_step < count ? loop_skip_step : 999u);
                    // Generic fast burst path for 1-instruction counted inline-cbuf (0x8E4..0x8F3, inc==0)
                    // and register-upload / constant-fill loops.
                    const auto& lp = loops[step_simple_loop_idx];
                    if (lp.end == lp.start + 1 && !uses_dma_fifo && shadow_saved_ == nullptr && fast_action_ != nullptr) {
                        const auto& bi = code[start_pc + lp.start + 1];
                        const auto& bf = flow.steps[lp.start + 1];
                        const bool body_unpred = (bi.mask_true == 15 && bi.mask_false == 15);
                        const bool body_no_m = (bi.out_method[0] == 0 && bi.out_method[1] == 0);
                        const bool body_no_wr = (bf.write == 0u);
                        const bool body_no_state = (bi.op[0] != 22 && bi.op[1] != 22 && bi.op[0] != 31 && bi.op[1] != 31);
                        const bool body_fifo_pair =
                            body_unpred && body_no_m && body_no_wr && body_no_state && !uses_carry &&
                            bi.load[0] && bi.load[1] && bi.out_emit[0] == 3u && bi.out_emit[1] == 4u;
                        const bool body_fifo_single =
                            !body_fifo_pair && body_unpred && body_no_m && body_no_wr && body_no_state && !uses_carry &&
                            ((bi.load[0] && !bi.load[1] && bi.out_emit[0] == 3u && bi.out_emit[1] == 0u) ||
                             (!bi.load[0] && bi.load[1] && bi.out_emit[0] == 0u && bi.out_emit[1] == 4u));
                        if (enable_cb_fast_fns_ && (body_fifo_pair || body_fifo_single)) {
                            // Bulk 0x8E4..0x8F3 inline constant-buffer upload burst (inc == 0 or inc == 1)!
                            // Guards: N <= step_budget, 0x8E4 <= R12 <= 0x8F3,
                            //         (R13 == 0 || (R13 == 1 && (R12 - 0x8E4) + N*w_per <= 16)),
                            //         R14 + N * w_per <= param_count, emit_cb_data_bulk_fn != nullptr.
                            e.Load32(RCX, RBP, kOffStepBudget);
                            e.Cmp(RAX, RCX, false);
                            const size_t j_cb1 = e.JccRel32Placeholder(CC_A);
                            e.Mov(RDX, R12, false);
                            e.SubImm32(RDX, 0x8E4, false);
                            e.CmpImm32(RDX, 0xF, false);
                            const size_t j_cb3 = e.JccRel32Placeholder(CC_A);
                            e.Mov(RSI, RAX, true);
                            if (body_fifo_pair) e.Add(RSI, RSI, true); // RSI = N * w_per
                            e.Test(R13, R13, false);
                            const size_t j_inc0 = e.JccRel8Placeholder(CC_E);
                            e.CmpImm32(R13, 1, false);
                            const size_t j_cb2 = e.JccRel32Placeholder(CC_NE);
                            e.Add(RDX, RSI, false);
                            e.CmpImm32(RDX, 16, false);
                            const size_t j_cb2b = e.JccRel32Placeholder(CC_A);
                            e.PatchRel8(j_inc0, e.Size());
                            e.Mov(RCX, RSI, true);
                            e.Add(RCX, R14, true);
                            e.CmpMem64(RCX, RBP, kOffParamCount);
                            const size_t j_cb4 = e.JccRel32Placeholder(CC_A);
                            e.Load64(RDX, RBP, kOffEmitCbDataBulkFn);
                            e.Test(RDX, RDX, true);
                            const size_t j_cb5 = e.JccRel32Placeholder(CC_E);
                            // Commit step_budget, loop_count = 0, advance R12 if inc == 1, call emit_cb_data_bulk_fn
                            e.Load32(RCX, RBP, kOffStepBudget);
                            e.Sub(RCX, RAX, false);
                            e.AddImm32(RCX, 1, false);
                            e.Store32(RBP, kOffStepBudget, RCX);
                            e.StoreImm32(RBP, kOffLoopCount, 0u);
                            e.Test(R13, R13, false);
                            const size_t j_no_adv = e.JccRel8Placeholder(CC_E);
                            e.Add(R12, RSI, false);
                            e.AndImm32(R12, 0xFFF, false);
                            e.PatchRel8(j_no_adv, e.Size());
                            e.Load64(RDI, RBP, kOffParams);
                            e.LeaIndexedScale(RDI, RDI, R14, 2, 0, true);
                            e.Add(R14, RSI, true);
                            e.Mov(RAX, RDX, true);
                            e.Load64(RDX, RBP, kOffUser);
                            e.CallReg(RAX);
                            add_fixup(e.JmpRel32Placeholder(), loop_skip_step < count ? loop_skip_step : 999u);
                            const size_t cb_fb = e.Size();
                            e.PatchRel32(j_cb1, cb_fb);
                            e.PatchRel32(j_cb2, cb_fb);
                            e.PatchRel32(j_cb2b, cb_fb);
                            e.PatchRel32(j_cb3, cb_fb);
                            e.PatchRel32(j_cb4, cb_fb);
                            e.PatchRel32(j_cb5, cb_fb);
                        }
                        if (!shadow_mode && !may_emit_049 && hint_safe_hi > hint_safe_lo) {
                        auto resolve_loop_const_emit = [&](uint32_t sel, bool* is_imm, uint32_t* imm_val, uint32_t* reg_src) -> bool {
                            if (sel == 5u || sel == 6u) {
                                *is_imm = true; *imm_val = bi.imm[sel - 5u]; return true;
                            }
                            if (sel == 8u || sel == 9u) {
                                *is_imm = true; *imm_val = bi.imm[sel - 8u] >> 12; return true;
                            }
                            if (sel == 10u) {
                                *is_imm = true; *imm_val = (bi.imm[0] << 16) | bi.imm[1]; return true;
                            }
                            if (sel == 1u || sel == 2u) {
                                const uint32_t a = sel - 1u;
                                if (bi.op[a] == 0u && (bi.src_a[a] == 24u || bi.src_b[a] == 24u)) {
                                    const uint32_t s = (bi.src_a[a] == 24u) ? bi.src_b[a] : bi.src_a[a];
                                    if (s < 24u) { *is_imm = false; *reg_src = s; return true; }
                                    if (s == 24u) { *is_imm = true; *imm_val = 0u; return true; }
                                }
                            }
                            return false;
                        };
                        bool f0_imm = false, f1_imm = false;
                        uint32_t f0_val = 0, f1_val = 0, f0_reg = 0, f1_reg = 0;
                        const bool body_fill_pair =
                            !body_fifo_pair && body_unpred && body_no_m && body_no_wr && body_no_state && !uses_carry &&
                            !bi.load[0] && !bi.load[1] && bi.out_emit[0] != 0u && bi.out_emit[1] != 0u &&
                            resolve_loop_const_emit(bi.out_emit[0], &f0_imm, &f0_val, &f0_reg) &&
                            resolve_loop_const_emit(bi.out_emit[1], &f1_imm, &f1_val, &f1_reg);
                        if (body_fifo_pair || body_fill_pair) {
                            const uint32_t inc = hint_safe_inc;
                            const uint32_t inc_shift = (inc == 1u) ? 0u : ((inc == 2u) ? 1u : ((inc == 4u) ? 2u : 3u));
                            // Guard 1: N <= step_budget (RAX holds N > 0)
                            e.Load32(RCX, RBP, kOffStepBudget);
                            e.Cmp(RAX, RCX, false);
                            const size_t j_fb1 = e.JccRel32Placeholder(CC_A);
                            // Guard 2: R13 == inc && R12 >= hint_safe_lo && alignment && R12 + N*2*inc <= hint_safe_hi
                            e.CmpImm32(R13, static_cast<int32_t>(inc), false);
                            const size_t j_fb2 = e.JccRel32Placeholder(CC_NE);
                            e.CmpImm32(R12, static_cast<int32_t>(hint_safe_lo), false);
                            const size_t j_fb3 = e.JccRel32Placeholder(CC_B);
                            size_t j_fb4 = 0;
                            if (inc > 1u) {
                                e.Mov(RDX, R12, false);
                                e.SubImm32(RDX, static_cast<int32_t>(hint_safe_lo), false);
                                e.TestImm32(RDX, static_cast<int32_t>(inc - 1u), false);
                                j_fb4 = e.JccRel32Placeholder(CC_NE);
                            }
                            e.Mov(RDX, RAX, false);
                            e.ShlImm(RDX, static_cast<uint8_t>(1u + inc_shift), false); // RDX = N * 2 * inc
                            e.Add(RDX, R12, false);
                            e.CmpImm32(RDX, static_cast<int32_t>(hint_safe_hi), false);
                            const size_t j_fb5 = e.JccRel32Placeholder(CC_A);
                            size_t j_fb6 = 0;
                            if (body_fifo_pair) {
                                // Guard 3: R14 + N*2 <= param_count
                                e.Mov(RCX, RAX, true);
                                e.Add(RCX, RCX, true);
                                e.Add(RCX, R14, true);
                                e.CmpMem64(RCX, RBP, kOffParamCount);
                                j_fb6 = e.JccRel32Placeholder(CC_A);
                            }
                            // All runtime guards passed! Commit step_budget, loop_count=0, dirty mask once.
                            e.Load32(RCX, RBP, kOffStepBudget);
                            e.Sub(RCX, RAX, false);
                            e.AddImm32(RCX, 1, false);
                            e.Store32(RBP, kOffStepBudget, RCX);
                            e.StoreImm32(RBP, kOffLoopCount, 0u);
                            if (hint_safe_dirty != 0u) {
                                e.OrMemImm32(RBP, kOffStateDirtyMask, hint_safe_dirty);
                            }
                            // RCX = &regs_[R12], update R12 = R12 + N*2*inc (already in RDX!)
                            e.LeaIndexedScale(RCX, RBX, R12, 2, 0, true);
                            e.Mov(R12, RDX, false);
                            if (body_fifo_pair) {
                                // RDX = ctx->params + R14 * 4; R14 += N * 2
                                e.Load64(RDX, RBP, kOffParams);
                                e.LeaIndexedScale(RDX, RDX, R14, 2, 0, true);
                                e.Add(R14, RAX, true);
                                e.Add(R14, RAX, true);
                                const size_t lp_top = e.Size();
                                e.Load32(RDI, RDX, 0);
                                e.Load32(RSI, RDX, 4);
                                e.Store32(RCX, 0, RDI);
                                e.Store32(RCX, static_cast<int32_t>(inc * 4u), RSI);
                                e.AddImm32(RDX, 8, true);
                                e.AddImm32(RCX, static_cast<int32_t>(inc * 8u), true);
                                e.SubImm32(RAX, 1, false);
                                const size_t j_back = e.JccRel32Placeholder(CC_NE);
                                e.PatchRel32(j_back, lp_top);
                            } else {
                                if (f0_imm) {
                                    if (f0_val == 0u) e.Xor(RDI, RDI, false);
                                    else e.MovImm32(RDI, f0_val);
                                } else {
                                    if (pins.regs[f0_reg] == RSP) e.Load32(RDI, RBP, kOffRegs + static_cast<int32_t>(f0_reg * 4));
                                    else e.Mov(RDI, pins.regs[f0_reg], false);
                                }
                                if (f1_imm) {
                                    if (f1_val == 0u) e.Xor(RSI, RSI, false);
                                    else e.MovImm32(RSI, f1_val);
                                } else if (!f0_imm && f1_reg == f0_reg) {
                                    e.Mov(RSI, RDI, false);
                                } else {
                                    if (pins.regs[f1_reg] == RSP) e.Load32(RSI, RBP, kOffRegs + static_cast<int32_t>(f1_reg * 4));
                                    else e.Mov(RSI, pins.regs[f1_reg], false);
                                }
                                const size_t lp_top = e.Size();
                                e.Store32(RCX, 0, RDI);
                                e.Store32(RCX, static_cast<int32_t>(inc * 4u), RSI);
                                e.AddImm32(RCX, static_cast<int32_t>(inc * 8u), true);
                                e.SubImm32(RAX, 1, false);
                                const size_t j_back = e.JccRel32Placeholder(CC_NE);
                                e.PatchRel32(j_back, lp_top);
                            }
                            add_fixup(e.JmpRel32Placeholder(), loop_skip_step < count ? loop_skip_step : 999u);
                            const size_t fb_off = e.Size();
                            e.PatchRel32(j_fb1, fb_off);
                            e.PatchRel32(j_fb2, fb_off);
                            e.PatchRel32(j_fb3, fb_off);
                            if (inc > 1u) e.PatchRel32(j_fb4, fb_off);
                            e.PatchRel32(j_fb5, fb_off);
                            if (body_fifo_pair) e.PatchRel32(j_fb6, fb_off);
                        }
                        } // hint_safe_hi > hint_safe_lo
                    }
                    // Charge (N - 1) back-edges against step_budget once on entry; if N > step_budget,
                    // clamp to step_budget iterations and zero step_budget so exit jumps to epilogue.
                    e.Load32(RCX, RBP, kOffStepBudget);
                    e.Cmp(RAX, RCX, false);
                    const size_t j_over = e.JccRel32Placeholder(CC_A);
                    e.Sub(RCX, RAX, false);
                    e.AddImm32(RCX, 1, false);
                    e.Store32(RBP, kOffStepBudget, RCX);
                    const size_t j_enter = e.JmpRel32Placeholder();
                    e.PatchRel32(j_over, e.Size());
                    e.Store32(RBP, kOffLoopCount, RCX);
                    e.Xor(RCX, RCX, false);
                    e.Store32(RBP, kOffStepBudget, RCX);
                    e.PatchRel32(j_enter, e.Size());
                } else {
                    e.Load32(RAX, RBP, kOffBranchTaken);
                    e.Test(RAX, RAX, false);
                    add_fixup(e.JccRel32Placeholder(CC_NE), loop_skip_step < count ? loop_skip_step : 999u);
                }
            } else if (step_has_branch) {
                flush_pending_dirty();
                materialize_known();
                e.Load32(RAX, RBP, kOffBranchTaken);
                e.Test(RAX, RAX, false);
                if (step_branch_is_back) {
                    cf_mask |= kCfBudget;
                    const size_t j_not_taken = e.JccRel32Placeholder(CC_E);
                    e.SubMemImm32(RBP, kOffStepBudget, 1, false);
                    add_fixup(e.JccRel32Placeholder(CC_E), 999u);
                    add_fixup(e.JmpRel32Placeholder(), branch_target_step < count ? branch_target_step : 999u);
                    e.PatchRel32(j_not_taken, e.Size());
                } else {
                    add_fixup(e.JccRel32Placeholder(CC_NE), branch_target_step < count ? branch_target_step : 999u);
                }
            }
        }
    }

    // Epilogue
    flush_pending_dirty();
    const size_t epilogue_off = e.Size();
    step_off[count] = epilogue_off;
    for (uint32_t fi = 0; fi < fixup_count; ++fi) {
        const uint32_t tgt = fixups[fi].target_step;
        const size_t off = (tgt == 999u || tgt >= count) ? epilogue_off : step_off[tgt];
        e.PatchRel32(fixups[fi].j_off, off);
    }
    if (used_cb_fast) {
        e.Xor(RAX, RAX, false);
        e.Store32(RBP, kOffCbFastRem, RAX);
    }
    if (stack) e.AddImm32(RSP, stack, true);
    if (save15) e.Pop(R15);
    if (save14) e.Pop(R14);
    if (save13) e.Pop(R13);
    if (save12) e.Pop(R12);
    e.Pop(RBX);
    e.Pop(RBP);
    e.Ret();
    if (guard_fifo) {
        e.PatchRel32(short_jump, e.Size());
        e.Lea(R14, RSP, plan.stack_bytes);
        e.Mov(RDI, RBP, true);
        e.Mov(RSI, R14, true);
        e.MovImm32(RDX, required);
        e.MovImm64(RAX, reinterpret_cast<uint64_t>(&PadShortFifo));
        e.CallReg(RAX);
        e.JmpRel32To(fifo_ready);
    }

    if (e.Overflowed()) return reject("overflow", count);
    mem_.Commit(slice, e.Size());

    auto fn = reinterpret_cast<Mme64JitFn>(slice.rx);
    if (!shadow_mode) {
        slots_[slot] = fn;
        fast_slots_[slot] = {uses_dma_fifo ? nullptr : fn, cf_mask};
        direct_[slot] = !has_cf && fixed_inputs ? fn : nullptr;
        impure_[slot] = is_impure;
        linear_[slot] = linear;
        has_cf_[slot] = has_cf;
        uses_dma_fifo_[slot] = uses_dma_fifo;
        written_blk_mask_[slot] = (may_emit_049 || uses_dma_fifo) ? ~0ull : written_blk_mask;
        ++compiled_slots_;
    }
    if (out_impure) *out_impure = is_impure;
    if (out_cf_mask) *out_cf_mask = cf_mask;
    if (out_uses_dma_fifo) *out_uses_dma_fifo = uses_dma_fifo;
    if (out_had_const_reg_write) *out_had_const_reg_write = had_const_reg_write;
    return fn;
}

} // namespace mariachii::gpu
