// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mariachii::gpu {

class Mme64Jit;

// NX2 Turing/Ampere 96-bit MME64 (Macro Method Expander) interpreter.
// Each 96-bit (3x u32) instruction has 2 ALUs + 2 method/emit outputs + predication.
// Pre-decodes instructions once on upload for fast Stage 1 execution.
class Mme64Interpreter {
public:
    static constexpr size_t kMaxMacros = 256;
    static constexpr size_t kDataRamWords = 4096;

    struct DecodedInsn {
        uint32_t imm[2]{};
        uint32_t op[2]{};
        uint32_t dst[2]{};
        uint32_t src_a[2]{};
        uint32_t src_b[2]{};
        uint32_t out_method[2]{};
        uint32_t out_emit[2]{};
        uint32_t pred_reg = 0;
        uint32_t mask_true = 15;
        uint32_t mask_false = 15;
        bool end = false;
        bool load[2]{};
    };

    struct ExecStats {
        uint64_t calls = 0;
        uint64_t insns_executed = 0;
        uint64_t methods_emitted = 0;
        uint64_t memo_hits = 0;
        uint64_t memo_misses = 0;
        uint64_t jit_calls = 0;
    };

    using ReadRegFn = uint32_t (*)(uint32_t method, void* user);
    using EmitMethodFn = void (*)(uint32_t method, uint32_t value, void* user);

    void Reset();
    void AttachJit(Mme64Jit* jit) { jit_ = jit; }

    // Uploads 96-bit (3x u32 per insn) MME64 bytecode and binds it to `macro_slot` (0..255).
    bool UploadMacro(uint32_t macro_slot, const uint32_t* words, size_t word_count);
    // Loads the Switch 2 shared MME64 macro RAM (0x8000 u32 words) + bind position table (0x80 slots)
    // directly from an .lxtrace StateKind::MacroContext record.
    uint32_t LoadSharedMacroBank(const uint32_t* code_words, size_t word_count,
                                 const uint32_t* positions, size_t num_slots);
    bool HasMacro(uint32_t macro_slot) const;
    uint32_t LoadedMacroSlots() const { return loaded_slots_; }

    // Executes `macro_slot` with `params` FIFO, calling `emit_fn` for every emitted method.
    bool Execute(uint32_t macro_slot, const uint32_t* params, size_t param_count,
                 ReadRegFn read_fn, EmitMethodFn emit_fn, void* user,
                 uint32_t* fast_regs = nullptr, const uint8_t* fast_action = nullptr,
                 uint32_t fast_reg_count = 0);

    const ExecStats& Stats() const { return stats_; }
    uint64_t SlotMisses(uint32_t slot) const { return slot < kMaxMacros ? slot_misses_[slot] : 0ull; }
    uint32_t* DataRam() { return shared_dram_ ? shared_dram_ : data_ram_; }
    // A channel has one macro data RAM: the compute engine's macros use the 3D engine's.
    void ShareDataRam(uint32_t* ram) { shared_dram_ = ram; }
    // Feeds words from NVC797_MME_DMA_READ_FIFOED (0x158) into the active macro's load FIFO.
    void ReserveDmaFifo() { dma_fifo_.reserve(4096); }
    uint32_t* AppendDmaFifo(size_t count) {
        const auto start = dma_fifo_.size();
        dma_fifo_.resize(start + count);
        return dma_fifo_.data() + start;
    }
    void PushDmaFifo(const uint32_t* words, size_t count) {
        if (words == nullptr || count == 0) return;
        dma_fifo_.insert(dma_fifo_.end(), words, words + count);
    }
    void ClearDmaFifo() {
        dma_fifo_.clear();
        dma_fifo_pos_ = 0;
    }
    const uint32_t* DmaFifoData() const { return dma_fifo_.data(); }
    size_t DmaFifoSize() const { return dma_fifo_.size(); }
    const DecodedInsn* SharedCode() const { return shared_code_.data(); }
    size_t SharedCodeSize() const { return shared_code_.size(); }
    uint32_t SlotStartPc(uint32_t slot) const {
        return (slot < kMaxMacros && shared_bound_[slot]) ? shared_positions_[slot] : UINT32_MAX;
    }

    // Helper: encodes a simple 96-bit MME64 instruction for tests/tools.
    static void EncodeInsn(uint32_t out[3], bool end, uint32_t op0, uint32_t dst0,
                           uint32_t src0a, uint32_t src0b, uint32_t imm0,
                           uint32_t out0_method, uint32_t out0_emit);

private:
    static constexpr size_t kMemoTableSize = 32768;
    static constexpr size_t kMemoMaxParams = 16;
    static constexpr size_t kMemoMaxEmits = 64;

    struct MemoEntry {
        uint64_t hash = 0;
        uint32_t slot = 0;
        uint32_t param_count = 0;
        uint32_t params[kMemoMaxParams]{};
        uint32_t arena_offset = 0;
        uint32_t emit_count = 0;
    };
    struct EmittedPair {
        uint32_t method;
        uint32_t value;
    };

    static DecodedInsn Decode(const uint32_t w[3]);
    void ClearMemo();

    std::vector<DecodedInsn> macros_[kMaxMacros];
    std::vector<DecodedInsn> shared_code_;
    uint32_t shared_positions_[kMaxMacros]{};
    bool shared_bound_[kMaxMacros]{};
    uint32_t loaded_slots_ = 0;
    uint32_t data_ram_[kDataRamWords]{};
    uint32_t* shared_dram_ = nullptr;
    std::vector<uint32_t> dma_fifo_;
    size_t dma_fifo_pos_ = 0;
    std::vector<MemoEntry> memo_table_;
    std::vector<EmittedPair> memo_arena_;
    Mme64Jit* jit_ = nullptr;
    uint32_t slot_misses_[kMaxMacros]{};
    ExecStats stats_{};
};

} // namespace mariachii::gpu
