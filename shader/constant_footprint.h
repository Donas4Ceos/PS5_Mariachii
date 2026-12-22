// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "shader_recompiler/frontend/ir/value.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <utility>

namespace mariachii::shader {

// Bound the byte ranges of graphics constants before the backend rewrites IR.
// The compiled shader and descriptor layout stay unchanged.
struct ConstantFootprint {
    static constexpr uint32_t kFull = 65536u;
    std::array<uint32_t, 18> ends{};
    bool indirect = false;

    // Only follow expressions with an immediate operand. No control-flow or
    // input assumptions, and no narrowing across signed arithmetic or wrap.
    static uint32_t MaxOffset(Shader::IR::Value value, unsigned depth = 0) {
        using Op = Shader::IR::Opcode;
        if (value.IsImmediate()) return std::min(value.U32(), kFull);
        if (depth == 8) return kFull;
        const auto* inst = value.InstRecursive();
        const auto op = inst->GetOpcode();
        if (op != Op::UMin32 && op != Op::BitwiseAnd32 &&
            op != Op::ShiftLeftLogical32 && op != Op::IAdd32) return kFull;
        auto lhs = inst->Arg(0);
        auto rhs = inst->Arg(1);
        if (!rhs.IsImmediate() && op != Op::ShiftLeftLogical32) std::swap(lhs, rhs);
        if (!rhs.IsImmediate()) return kFull;
        const auto imm = rhs.U32();
        if (op == Op::UMin32 || op == Op::BitwiseAnd32) return std::min(imm, kFull);
        const uint32_t x = MaxOffset(lhs, depth + 1);
        if (op == Op::ShiftLeftLogical32)
            return imm < 16 && x < (kFull >> imm) ? x << imm : kFull;
        return imm < kFull - x ? x + imm : kFull;
    }

    void Observe(const Shader::IR::Inst& inst) {
        using Op = Shader::IR::Opcode;
        unsigned width;
        switch (inst.GetOpcode()) {
        case Op::GetCbufU8: case Op::GetCbufS8: width = 1; break;
        case Op::GetCbufU16: case Op::GetCbufS16: width = 2; break;
        case Op::GetCbufU32: case Op::GetCbufF32: width = 4; break;
        case Op::GetCbufU32x2: width = 8; break;
        default: return;
        }
        const auto bank = inst.Arg(0);
        if (!bank.IsImmediate() || bank.U32() >= ends.size()) {
            indirect = true;
            return;
        }
        auto& end = ends[bank.U32()];
        if (end == kFull) return;
        // Some profiles read a complete uvec4 even for one scalar.
        const uint32_t upper = MaxOffset(inst.Arg(1));
        end = std::max(end, std::min(kFull, (upper + width + 15u) & ~15u));
    }
    uint32_t Narrow(uint32_t bank, uint32_t original) const {
        if (original != kFull || indirect || bank >= ends.size() || !ends[bank]) return original;
        return ends[bank];
    }
};

} // namespace mariachii::shader
