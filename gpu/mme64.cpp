// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/mme64.h"
#include "gpu/mme64_jit.h"

#include <cstring>

namespace mariachii::gpu {

namespace {

inline uint32_t ExtractBits(const uint32_t w[3], uint32_t low, uint32_t count) {
    uint64_t v = w[low / 32];
    if (low / 32 < 2) {
        v |= static_cast<uint64_t>(w[low / 32 + 1]) << 32;
    }
    return static_cast<uint32_t>((v >> (low % 32)) & ((1ull << count) - 1ull));
}

inline void InsertBits(uint32_t w[3], uint32_t low, uint32_t count, uint32_t val) {
    const uint64_t mask = (1ull << count) - 1ull;
    const uint64_t shifted = (static_cast<uint64_t>(val) & mask) << (low % 32);
    const uint32_t idx = low / 32;
    w[idx] |= static_cast<uint32_t>(shifted & 0xFFFFFFFFull);
    if (idx < 2 && (low % 32) + count > 32) {
        w[idx + 1] |= static_cast<uint32_t>(shifted >> 32);
    }
}

inline int32_t SignExtend16(uint32_t v) {
    return static_cast<int32_t>(static_cast<int16_t>(v & 0xFFFFu));
}

} // namespace

void Mme64Interpreter::ClearMemo() {
    if (memo_table_.size() != kMemoTableSize) {
        memo_table_.assign(kMemoTableSize, MemoEntry{});
    } else {
        std::fill(memo_table_.begin(), memo_table_.end(), MemoEntry{});
    }
    memo_arena_.clear();
    memo_arena_.reserve(65536);
}

void Mme64Interpreter::Reset() {
    for (auto& m : macros_) m.clear();
    ClearDmaFifo();
    shared_code_.clear();
    std::memset(shared_positions_, 0, sizeof(shared_positions_));
    std::memset(shared_bound_, 0, sizeof(shared_bound_));
    loaded_slots_ = 0;
    std::memset(data_ram_, 0, sizeof(data_ram_));
    std::memset(slot_misses_, 0, sizeof(slot_misses_));
    ClearMemo();
    if (jit_) jit_->Reset();
    stats_ = {};
}

Mme64Interpreter::DecodedInsn Mme64Interpreter::Decode(const uint32_t w[3]) {
    DecodedInsn d{};
    d.end = ExtractBits(w, 0, 1) != 0;
    const uint32_t pred_mode = ExtractBits(w, 1, 4);
    d.pred_reg = ExtractBits(w, 5, 5);
    d.op[0] = ExtractBits(w, 10, 5);
    d.dst[0] = ExtractBits(w, 15, 5);
    d.src_a[0] = ExtractBits(w, 20, 5);
    d.src_b[0] = ExtractBits(w, 25, 5);
    d.imm[0] = ExtractBits(w, 30, 16);
    d.op[1] = ExtractBits(w, 46, 5);
    d.dst[1] = ExtractBits(w, 51, 5);
    d.src_a[1] = ExtractBits(w, 56, 5);
    d.src_b[1] = ExtractBits(w, 61, 5);
    d.imm[1] = ExtractBits(w, 66, 16);
    d.out_method[0] = ExtractBits(w, 82, 3);
    d.out_emit[0] = ExtractBits(w, 85, 4);
    d.out_method[1] = ExtractBits(w, 89, 3);
    d.out_emit[1] = ExtractBits(w, 92, 4);

    static constexpr const char* kPreds[16] = {
        "UUUU", "TTTT", "FFFF", "TTUU", "FFUU", "TFUU", "TUUU", "FUUU",
        "UUTT", "UUTF", "UUTU", "UUFT", "UUFF", "UUFU", "UUUT", "UUUF",
    };
    d.mask_true = 15;
    d.mask_false = 15;
    if (pred_mode != 0) {
        d.mask_true = 0;
        d.mask_false = 0;
        for (uint32_t i = 0; i < 4; ++i) {
            if (kPreds[pred_mode][i] != 'T') d.mask_true |= (1u << i);
            if (kPreds[pred_mode][i] != 'F') d.mask_false |= (1u << i);
        }
    }
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t reg = 28u + i;
        const uint32_t out = 3u + i;
        d.load[i] = (d.pred_reg == reg) || (d.src_a[0] == reg) || (d.src_a[1] == reg) ||
                    (d.src_b[0] == reg) || (d.src_b[1] == reg) || (d.out_method[0] == out) ||
                    (d.out_method[1] == out) || (d.out_emit[0] == out) || (d.out_emit[1] == out);
    }
    return d;
}

void Mme64Interpreter::EncodeInsn(uint32_t out[3], bool end, uint32_t op0, uint32_t dst0,
                                  uint32_t src0a, uint32_t src0b, uint32_t imm0,
                                  uint32_t out0_method, uint32_t out0_emit) {
    out[0] = out[1] = out[2] = 0;
    InsertBits(out, 0, 1, end ? 1u : 0u);
    InsertBits(out, 10, 5, op0);
    InsertBits(out, 15, 5, dst0);
    InsertBits(out, 20, 5, src0a);
    InsertBits(out, 25, 5, src0b);
    InsertBits(out, 30, 16, imm0);
    InsertBits(out, 51, 5, 24); // dst1 = ZERO (no-op ALU1)
    InsertBits(out, 82, 3, out0_method);
    InsertBits(out, 85, 4, out0_emit);
}

bool Mme64Interpreter::UploadMacro(uint32_t macro_slot, const uint32_t* words, size_t word_count) {
    if (macro_slot >= kMaxMacros || !words || word_count < 3 || (word_count % 3) != 0) {
        return false;
    }
    const size_t n = word_count / 3;
    auto& dst = macros_[macro_slot];
    dst.resize(n);
    for (size_t i = 0; i < n; ++i) {
        dst[i] = Decode(words + i * 3);
    }
    ClearMemo();
    return true;
}

uint32_t Mme64Interpreter::LoadSharedMacroBank(const uint32_t* code_words, size_t word_count,
                                               const uint32_t* positions, size_t num_slots) {
    if (!code_words || word_count < 3 || !positions) return 0;
    const size_t n_insns = word_count / 3;
    shared_code_.resize(n_insns);
    for (size_t i = 0; i < n_insns; ++i) {
        // Turing/Ampere MME64 stores 96-bit instructions in big-endian word order: {w[2], w[1], w[0]}
        const uint32_t be_words[3] = {
            code_words[i * 3 + 2],
            code_words[i * 3 + 1],
            code_words[i * 3 + 0],
        };
        shared_code_[i] = Decode(be_words);
    }
    std::memset(shared_positions_, 0, sizeof(shared_positions_));
    std::memset(shared_bound_, 0, sizeof(shared_bound_));
    loaded_slots_ = 0;
    const size_t limit = num_slots < kMaxMacros ? num_slots : kMaxMacros;
    for (size_t s = 0; s < limit; ++s) {
        const uint32_t pos = positions[s];
        // A bound Switch 2 macro slot points to a valid instruction index with non-zero code
        if (pos < n_insns) {
            const uint32_t* w = code_words + static_cast<size_t>(pos) * 3;
            if ((w[0] | w[1] | w[2]) != 0) {
                shared_positions_[s] = pos;
                shared_bound_[s] = true;
                ++loaded_slots_;
            }
        }
    }
    std::memset(slot_misses_, 0, sizeof(slot_misses_));
    ClearMemo();
    if (jit_ && jit_->IsReady()) {
        jit_->Reset();
        for (uint32_t s = 0; s < limit; ++s) {
            if (shared_bound_[s]) {
                jit_->CompileSlot(s, shared_code_.data(), shared_code_.size(), shared_positions_[s]);
            }
        }
    }
    return loaded_slots_;
}

bool Mme64Interpreter::HasMacro(uint32_t macro_slot) const {
    if (macro_slot >= kMaxMacros) return false;
    return !macros_[macro_slot].empty() || shared_bound_[macro_slot];
}

namespace {
uint32_t DummyReadReg(uint32_t, void*) { return 0; }
void DummyEmitMethod(uint32_t, uint32_t, void*) {}
} // namespace

bool Mme64Interpreter::Execute(uint32_t macro_slot, const uint32_t* params, size_t param_count,
                               ReadRegFn read_fn, EmitMethodFn emit_fn, void* user,
                               uint32_t* fast_regs, const uint8_t* fast_action,
                               uint32_t fast_reg_count) {
    if (!HasMacro(macro_slot)) return false;
    ++stats_.calls;

    const bool can_memo = (param_count <= kMemoMaxParams);
    // Fast path 1: Native Zen 2 x86-64 JIT with direct inlined regs_[] stores!
    // Skip JIT when CbFastFnsEnabled() is set because custom callers (e.g. indirect macro probes)
    // supply their own emit_fn instead of Stage1FrontEnd's specialized cbuf callbacks.
    if (jit_ && !jit_->CbFastFnsEnabled()) {
        if (Mme64JitFn jit_fn = jit_->GetSlot(macro_slot)) {
            Mme64JitCtx ctx;
            ctx.params = params;
            ctx.param_count = param_count;
            ctx.data_ram = DataRam();
            ctx.read_fn = read_fn ? read_fn : DummyReadReg;
            ctx.emit_fn = emit_fn ? emit_fn : DummyEmitMethod;
            ctx.emit_cb_data_fn = nullptr;
            ctx.emit_cb_bind_fn = nullptr;
            ctx.user = user;
            ctx.methods_emitted = 0;
            if (jit_->SlotHasCf(macro_slot)) {
                ctx.end_next = 0;
                ctx.loop_count = 0;
                ctx.branch_taken = 0;
                ctx.stopped = 0;
                ctx.branch_cancels_end = 0;
                ctx.step_budget = 4096;
            }
            ctx.fast_regs = fast_regs;
            ctx.fast_action = fast_action;
            ctx.fast_dirty = nullptr;
            ctx.fast_reg_count = fast_reg_count;
            ctx.state_dirty_mask = 0;
            if (jit_->SlotUsesDmaFifo(macro_slot)) {
                ClearDmaFifo();
                ctx.dma_fifo = nullptr;
                ctx.dma_fifo_pos = 0;
                ctx.dma_fifo_len = 0;
            }
            jit_fn(&ctx);
            ++stats_.jit_calls;
            stats_.methods_emitted += ctx.methods_emitted;
            return true;
        }
    }

    // Fast path 2: O(1) memoized replay for pure parameter-driven MME64 calls
    uint64_t memo_hash = 0;
    if (can_memo) {
        if (memo_table_.size() != kMemoTableSize) {
            ClearMemo();
        }
        uint64_t h = (static_cast<uint64_t>(macro_slot) << 32) ^ (static_cast<uint64_t>(param_count) * 0x9e3779b97f4a7c15ull);
        for (size_t i = 0; i < param_count; ++i) {
            h = (h ^ params[i]) * 0xbf58476d1ce4e5b9ull;
        }
        h ^= (h >> 31);
        memo_hash = h ? h : 1ull;

        const MemoEntry& e = memo_table_[memo_hash & (kMemoTableSize - 1)];
        if (e.hash == memo_hash && e.slot == macro_slot && e.param_count == param_count &&
            (param_count == 0 || std::memcmp(e.params, params, param_count * sizeof(uint32_t)) == 0)) {
            ++stats_.memo_hits;
            const EmittedPair* pairs = memo_arena_.data() + e.arena_offset;
            if (emit_fn) {
                for (uint32_t k = 0; k < e.emit_count; ++k) {
                    emit_fn(pairs[k].method, pairs[k].value, user);
                }
                stats_.methods_emitted += e.emit_count;
            }
            return true;
        }
    }
    ++stats_.memo_misses;
    ++slot_misses_[macro_slot];

    const bool use_shared = macros_[macro_slot].empty() && shared_bound_[macro_slot];
    const auto& code = use_shared ? shared_code_ : macros_[macro_slot];
    const DecodedInsn* code_ptr = code.data();
    const size_t code_size = code.size();

    uint32_t regs[24]{};
    uint32_t carry = 0;
    uint32_t cur_method = 0;
    uint32_t cur_inc = 0;
    size_t param_pos = 0;
    uint32_t pc = use_shared ? shared_positions_[macro_slot] : 0;
    uint32_t loop_count = 0, loop_start = 0, loop_end = 0;
    bool end_next = false;
    bool stopped = false;
    bool read_state = false;
    bool touched_dram = false;
    bool used_dma_fifo = false;
    ClearDmaFifo();
    EmittedPair rec_pairs[kMemoMaxEmits];
    uint32_t rec_count = 0;
    bool rec_overflow = false;

    auto next_param = [&]() -> uint32_t {
        if (dma_fifo_pos_ < dma_fifo_.size()) {
            used_dma_fifo = true;
            return dma_fifo_[dma_fifo_pos_++];
        }
        return param_pos < param_count ? params[param_pos++] : 0u;
    };

    for (uint32_t step = 0; step < 4096 && pc < code_size; ++step) {
        const DecodedInsn& insn = code_ptr[pc];
        ++stats_.insns_executed;

        const uint32_t load_val[2] = {
            insn.load[0] ? next_param() : 0u,
            insn.load[1] ? next_param() : 0u,
        };

        auto read_src = [&](uint32_t sel, uint32_t alu) -> uint32_t {
            if (sel < 24) return regs[sel];
            if (sel == 24) return 0u; // ZERO
            if (sel == 25) return static_cast<uint32_t>(SignExtend16(insn.imm[alu])); // IMMED
            if (sel == 26) return static_cast<uint32_t>(SignExtend16(insn.imm[1u - alu])); // IMMEDPAIR
            if (sel == 27) return (insn.imm[0] << 16) | insn.imm[1]; // IMMED32
            if (sel == 28) return load_val[0];
            if (sel == 29) return load_val[1];
            return 0u;
        };

        const uint32_t pred_v = read_src(insn.pred_reg, 0);
        const uint32_t active_mask = (pred_v != 0) ? insn.mask_true : insn.mask_false;

        // Both ALUs read operands before either commits its destination register.
        uint32_t xs[2]{0, 0}, ys[2]{0, 0};
        for (uint32_t a = 0; a < 2; ++a) {
            if ((active_mask & (1u << a)) != 0) {
                xs[a] = read_src(insn.src_a[a], a);
                ys[a] = read_src(insn.src_b[a], a);
            }
        }

        uint32_t alu_res[2]{0, 0};
        uint32_t next_pc = pc + 1;
        bool branch_cancels_end = false;

        auto eval_cond = [](uint32_t op, uint32_t x, uint32_t y) -> bool {
            switch (op) {
            case 17: case 25: return static_cast<int32_t>(x) < static_cast<int32_t>(y);
            case 18: case 26: return x < y;
            case 19: case 27: return static_cast<int32_t>(x) <= static_cast<int32_t>(y);
            case 20: case 28: return x <= y;
            default: return x == y;
            }
        };

        for (uint32_t a = 0; a < 2; ++a) {
            if ((active_mask & (1u << a)) == 0) continue;
            const uint32_t va = xs[a];
            const uint32_t vb = ys[a];
            const uint32_t imm = insn.imm[a];
            uint32_t r = 0;

            switch (insn.op[a]) {
            case 0: r = va + vb; carry = (r < va) ? 1u : 0u; break; // ADD
            case 1: r = va + vb + carry; break; // ADDC
            case 2: r = va - vb; carry = (r > va) ? 1u : 0u; break; // SUB
            case 3: r = va - vb - carry; break; // SUBB
            case 4: case 6: { // MUL / MULU
                const uint64_t ma = (insn.op[a] == 4) ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(va))) : va;
                const uint64_t mb = (insn.op[a] == 4) ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(vb))) : vb;
                const uint64_t prod = ma * mb;
                r = static_cast<uint32_t>(prod);
                carry = static_cast<uint32_t>(prod >> 32);
                break;
            }
            case 5: r = carry; break; // MULH
            case 7: used_dma_fifo = true; break; // EXTENDED (DMA FIFO load barrier)
            case 8: r = va ? static_cast<uint32_t>(__builtin_clz(va)) : 32u; break; // CLZ
            case 9: r = va << (vb & 31u); break; // SLL
            case 10: r = va >> (vb & 31u); break; // SRL
            case 11: r = static_cast<uint32_t>(static_cast<int32_t>(va) >> (vb & 31u)); break; // SRA
            case 12: r = va & vb; break; // AND
            case 13: r = ~(va & vb); break; // NAND
            case 14: r = va | vb; break; // OR
            case 15: r = va ^ vb; break; // XOR
            case 16: { // MERGE
                const uint32_t dst_bit = (imm >> 10) & 63u;
                const uint32_t width = (imm >> 5) & 31u;
                const uint32_t src_bit = imm & 31u;
                if (dst_bit < 32u) {
                    const uint32_t mask = (width == 32u) ? ~0u : ((1u << width) - 1u);
                    r = (va & ~(mask << dst_bit)) | (((vb >> src_bit) & mask) << dst_bit);
                }
                break;
            }
            case 17: case 18: case 19: case 20: case 21: // SLT..SEQ
                r = eval_cond(insn.op[a], va, vb) ? ~0u : 0u;
                break;
            case 22: // STATE
                read_state = true;
                r = read_fn ? read_fn((va + vb) & 0xFFFFu, user) : 0u;
                break;
            case 23: // LOOP
                if (va == 0) {
                    next_pc = pc + imm;
                } else if (imm >= 2) {
                    loop_count = va - 1;
                    loop_start = pc;
                    loop_end = pc + imm - 1;
                }
                break;
            case 24: // JAL
                next_pc = pc + (imm & 0x7FFFu);
                break;
            case 25: case 26: case 27: case 28: case 29: // BLT..BEQ
                if (eval_cond(insn.op[a], va, vb) == ((imm & 0x8000u) != 0)) {
                    const int32_t off = static_cast<int32_t>(imm << 19) >> 19;
                    if (off == -4096) {
                        stopped = true;
                    } else {
                        next_pc = static_cast<uint32_t>(static_cast<int32_t>(pc) + off);
                        branch_cancels_end = (imm & 0x4000u) != 0;
                    }
                }
                break;
            case 30: // DREAD
                touched_dram = true;
                r = DataRam()[va & (kDataRamWords - 1)];
                break;
            case 31: // DWRITE
                touched_dram = true;
                DataRam()[va & (kDataRamWords - 1)] = vb;
                break;
            default:
                break;
            }
            alu_res[a] = r;
            if (insn.dst[a] < 24) {
                regs[insn.dst[a]] = r;
            }
        }

        // Process the 2 method/emit output units
        auto resolve_out = [&](uint32_t sel) -> uint32_t {
            switch (sel) {
            case 1: return alu_res[0];
            case 2: return alu_res[1];
            case 3: return load_val[0];
            case 4: return load_val[1];
            case 5: return insn.imm[0];
            case 6: return insn.imm[1];
            case 8: return insn.imm[0] >> 12;
            case 9: return insn.imm[1] >> 12;
            case 10: return (insn.imm[0] << 16) | insn.imm[1];
            default: return 0u;
            }
        };

        for (uint32_t o = 0; o < 2; ++o) {
            if ((active_mask & (4u << o)) == 0) continue;
            if (insn.out_method[o] != 0) {
                const uint32_t m = resolve_out(insn.out_method[o]);
                cur_method = m & 0xFFFu;
                cur_inc = (m >> 12) & 0xFu;
            }
            if (insn.out_emit[o] != 0) {
                const uint32_t val = resolve_out(insn.out_emit[o]);
                if (rec_count < kMemoMaxEmits) {
                    rec_pairs[rec_count++] = {cur_method, val};
                } else {
                    rec_overflow = true;
                }
                if (emit_fn) {
                    emit_fn(cur_method, val, user);
                    ++stats_.methods_emitted;
                }
                cur_method = (cur_method + cur_inc) & 0xFFFu;
            }
        }

        if (end_next || stopped) break;
        end_next = insn.end && !branch_cancels_end;
        if (loop_count > 0 && pc == loop_end) {
            --loop_count;
            next_pc = loop_start + 1;
        }
        pc = next_pc;
    }

    ClearDmaFifo();
    if (can_memo && !read_state && !touched_dram && !used_dma_fifo && !rec_overflow) {
        if (memo_arena_.size() + rec_count > 262144) {
            ClearMemo();
        }
        MemoEntry& e = memo_table_[memo_hash & (kMemoTableSize - 1)];
        e.hash = memo_hash;
        e.slot = macro_slot;
        e.param_count = static_cast<uint32_t>(param_count);
        if (param_count > 0) {
            std::memcpy(e.params, params, param_count * sizeof(uint32_t));
        }
        e.arena_offset = static_cast<uint32_t>(memo_arena_.size());
        e.emit_count = rec_count;
        memo_arena_.insert(memo_arena_.end(), rec_pairs, rec_pairs + rec_count);
    }
    return true;
}

} // namespace mariachii::gpu
