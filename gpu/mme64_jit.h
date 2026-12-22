// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "cpu/jit_memory.h"
#include "gpu/mme64.h"

#include <cstddef>
#include <cstdint>

namespace mariachii::gpu {

// Runtime state block passed in RDI (saved to RBP) to JIT-compiled MME64 macro functions.
// Trivially default-constructible so straight-line macros avoid zeroing regs[24] on every call.
struct alignas(16) Mme64JitCtx {
    uint32_t regs[24];
    uint32_t carry;
    uint32_t cur_method;
    uint32_t cur_inc;
    uint32_t pad0;
    const uint32_t* params;
    size_t param_count;
    size_t param_pos;
    uint32_t* data_ram;
    Mme64Interpreter::ReadRegFn read_fn;
    Mme64Interpreter::EmitMethodFn emit_fn;
    void (*emit_cb_data_fn)(uint32_t value, void* user);
    void (*emit_cb_data_bulk_fn)(const uint32_t* words, uint32_t count, void* user);
    void (*emit_cb_bind_fn)(uint32_t st_idx, uint32_t value, void* user);
    void (*emit_ampere_draw_fn)(uint32_t indexed, uint32_t count, void* user);
    void (*emit_m3d_draw_fn)(uint32_t is_end, uint32_t value, void* user);
    void (*emit_root_fn)(uint32_t is_load, uint32_t value, void* user);
    void (*emit_shadow_ctrl_fn)(uint32_t value, void* user);
    void* user;
    uint64_t methods_emitted;
    uint32_t load_val[2];
    uint32_t alu_res[2];
    uint32_t end_next;
    uint32_t loop_count;
    uint32_t branch_taken;
    uint32_t stopped;
    uint32_t branch_cancels_end;
    uint32_t step_budget;
    uint32_t* fast_regs;
    const uint8_t* fast_action;
    const uint16_t* fast_dirty;
    uint8_t* shadow_saved;
    uint32_t fast_reg_count;
    uint32_t state_dirty_mask;
    const uint32_t* dma_fifo;
    uint32_t dma_fifo_pos;
    uint32_t dma_fifo_len;
    uint32_t shadow_ram_mode_plus1; // 0 = unset (always invoke callback); 1..4 = (shadow_ram_mode & 3) + 1
    uint32_t cb_fast_rem;           // remaining writable bytes on current 4 KiB inline cbuf page
    uint8_t* cb_fast_ptr;           // host pointer to next inline cbuf word (valid iff cb_fast_rem >= 4)
};

using Mme64JitFn = void (*)(Mme64JitCtx* ctx);

// Compiles 96-bit Turing/Ampere MME64 macros directly into native
// Zen 2 x86-64 machine code using Mariachii's dual-view RX/RW JitMemory.
class Mme64Jit {
public:
    bool Init(size_t code_bytes = 4 * 1024 * 1024);
    void Shutdown();
    void Reset();
    void SetFastActionTable(const uint8_t* fast_action, uint32_t fast_reg_count) {
        fast_action_ = fast_action;
        fast_reg_count_ = fast_reg_count;
    }
    void SetFastDirtyTable(const uint16_t* fast_dirty) {
        fast_dirty_ = fast_dirty;
    }
    void SetShadowSavedTable(uint8_t* shadow_saved) {
        shadow_saved_ = shadow_saved;
    }
    void SetEnableCbFastFns(bool en) { enable_cb_fast_fns_ = en; }
    void SetTrustFastTables(bool trust) { trust_fast_tables_ = trust; }
    bool CbFastFnsEnabled() const { return enable_cb_fast_fns_; }

    static constexpr uint32_t kCfEnd     = 1u << 0;
    static constexpr uint32_t kCfStopped = 1u << 1;
    static constexpr uint32_t kCfBudget  = 1u << 2;
    static constexpr uint32_t kCfLoop    = 1u << 3;
    static constexpr uint32_t kCfAll     = kCfEnd | kCfStopped | kCfBudget | kCfLoop;
    struct FastSlot {
        Mme64JitFn fn;
        uint32_t cf_mask;
    };

    // Attempts to compile `code[start .. end]` for `slot`. Returns nullptr if unsupported,
    // in which case Mme64Interpreter falls back seamlessly.
    Mme64JitFn CompileSlot(uint32_t slot, const Mme64Interpreter::DecodedInsn* code,
                           size_t code_size, uint32_t start_pc, bool* out_impure = nullptr);

    // Lazily compiles or returns the shadow-RAM-aware variant for `slot` (used only when
    // shadow_dirty_cnt_ > 0 in TRACK mode so !shadow_active_ calls stay 100% check-free).
    inline FastSlot GetOrCompileShadowFastSlot(uint32_t slot, const Mme64Interpreter::DecodedInsn* code,
                                               size_t code_size, uint32_t start_pc) {
        if (slot >= Mme64Interpreter::kMaxMacros) return FastSlot{};
        if (__builtin_expect(shadow_compiled_[slot], 1)) return shadow_fast_slots_[slot];
        return CompileShadowSlot(slot, code, code_size, start_pc);
    }
    inline Mme64JitFn GetOrCompileShadowSlot(uint32_t slot, const Mme64Interpreter::DecodedInsn* code,
                                             size_t code_size, uint32_t start_pc) {
        if (slot >= Mme64Interpreter::kMaxMacros) return nullptr;
        if (!shadow_compiled_[slot]) CompileShadowSlot(slot, code, code_size, start_pc);
        return shadow_slots_[slot];
    }

    // Direct entries require only parameter setup. Cold/control-flow paths
    // still initialize the DMA FIFO and branch state. Native code owns register initialization.
    Mme64JitFn DirectSlot(uint32_t slot) const {
        return slot < Mme64Interpreter::kMaxMacros ? direct_[slot] : nullptr;
    }
    inline FastSlot GetFastSlot(uint32_t slot) const {
        return slot < Mme64Interpreter::kMaxMacros ? fast_slots_[slot] : FastSlot{};
    }
    FastSlot CachedShadowSlot(uint32_t slot) const {
        if (slot >= Mme64Interpreter::kMaxMacros || !shadow_compiled_[slot]) return {};
        return shadow_fast_slots_[slot];
    }
    Mme64JitFn GetSlot(uint32_t slot) const {
        return slot < Mme64Interpreter::kMaxMacros ? slots_[slot] : nullptr;
    }
    bool IsSlotImpure(uint32_t slot) const {
        return slot < Mme64Interpreter::kMaxMacros ? impure_[slot] : false;
    }
    bool SlotIsLinear(uint32_t slot) const {
        return slot < Mme64Interpreter::kMaxMacros && linear_[slot];
    }
    uint32_t LinearSlotCount() const {
        uint32_t count = 0;
        for (bool linear : linear_) count += linear;
        return count;
    }
    bool SlotHasCf(uint32_t slot) const {
        return slot < Mme64Interpreter::kMaxMacros ? has_cf_[slot] : true;
    }
    bool SlotUsesDmaFifo(uint32_t slot) const {
        return slot < Mme64Interpreter::kMaxMacros ? uses_dma_fifo_[slot] : false;
    }
    uint64_t SlotWrittenBlkMask(uint32_t slot) const {
        return slot < Mme64Interpreter::kMaxMacros ? written_blk_mask_[slot] : ~0ull;
    }
    uint32_t CompiledSlotCount() const { return compiled_slots_; }
    size_t CodeBytesUsed() const { return mem_.UsedBytes(); }
    bool IsReady() const { return ready_; }

private:
    Mme64JitFn CompileSlotInternal(uint32_t slot, const Mme64Interpreter::DecodedInsn* code,
                                   size_t code_size, uint32_t start_pc, bool shadow_mode,
                                   bool* out_impure, uint32_t* out_cf_mask,
                                   bool* out_uses_dma_fifo, bool* out_had_const_reg_write);
    FastSlot CompileShadowSlot(uint32_t slot, const Mme64Interpreter::DecodedInsn* code,
                               size_t code_size, uint32_t start_pc);

    cpu::JitMemory mem_{};
    bool ready_ = false;
    FastSlot fast_slots_[Mme64Interpreter::kMaxMacros]{};
    Mme64JitFn slots_[Mme64Interpreter::kMaxMacros]{};
    FastSlot shadow_fast_slots_[Mme64Interpreter::kMaxMacros]{};
    Mme64JitFn shadow_slots_[Mme64Interpreter::kMaxMacros]{};
    bool shadow_compiled_[Mme64Interpreter::kMaxMacros]{};
    Mme64JitFn direct_[Mme64Interpreter::kMaxMacros]{};
    bool impure_[Mme64Interpreter::kMaxMacros]{};
    bool linear_[Mme64Interpreter::kMaxMacros]{};
    bool has_cf_[Mme64Interpreter::kMaxMacros]{};
    bool uses_dma_fifo_[Mme64Interpreter::kMaxMacros]{};
    uint64_t written_blk_mask_[Mme64Interpreter::kMaxMacros]{};
    uint32_t compiled_slots_ = 0;
    const uint8_t* fast_action_ = nullptr;
    const uint16_t* fast_dirty_ = nullptr;
    uint8_t* shadow_saved_ = nullptr;
    uint32_t fast_reg_count_ = 0;
    bool enable_cb_fast_fns_ = false;
    bool trust_fast_tables_ = false;
};

} // namespace mariachii::gpu
