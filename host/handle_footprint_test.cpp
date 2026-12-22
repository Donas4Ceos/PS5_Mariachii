// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/constant_footprint.h"
#include "shader/lichii_sass_bridge.h"
#include "shader_recompiler/shader_info.h"

#include <algorithm>
#include <array>
#include <cstdio>

static bool CheckIndexedReads() {
    using mariachii::shader::ConstantFootprint;
    using Shader::IR::Inst;
    using Op = Shader::IR::Opcode;
    using Shader::IR::Value;
    constexpr auto full = ConstantFootprint::kFull;
    // c[1][32 + 4 * min(c[3][48], 4)] consumes at most bytes [0, 56).
    Inst index(Op::GetCbufU32, 0u);
    index.SetArg(0, Value{3u});
    index.SetArg(1, Value{48u});
    Inst cap(Op::UMin32, 0u);
    cap.SetArg(0, Value{&index});
    cap.SetArg(1, Value{4u});
    Inst scale(Op::ShiftLeftLogical32, 0u);
    scale.SetArg(0, Value{&cap});
    scale.SetArg(1, Value{2u});
    Inst offset(Op::IAdd32, 0u);
    offset.SetArg(0, Value{32u});
    offset.SetArg(1, Value{&scale});
    Inst read(Op::GetCbufU32x2, 0u);
    read.SetArg(0, Value{1u});
    read.SetArg(1, Value{&offset});
    ConstantFootprint f;
    f.Observe(index);
    f.Observe(read);
    if (f.Narrow(1, full) != 64 || f.Narrow(1, 768) != 768 ||
        f.Narrow(3, full) != 64 || f.Narrow(2, full) != full) return false;
    read.SetArg(1, Value{91u});
    f.Observe(read);
    if (f.Narrow(1, full) != 112) return false;
    Inst mask(Op::BitwiseAnd32, 0u);
    mask.SetArg(0, Value{255u});
    mask.SetArg(1, Value{&index});
    if (ConstantFootprint::MaxOffset(Value{&mask}) != 255) return false;
    // Unknown offsets cancel narrowing for their bank. A dynamic bank
    // invalidates the entire analysis, even for previously bounded reads.
    read.SetArg(1, Value{&index});
    f.Observe(read);
    if (f.Narrow(1, full) != full || f.Narrow(3, full) != 64) return false;
    read.SetArg(0, Value{&index});
    f.Observe(read);
    if (f.Narrow(3, full) != full) return false;
    offset.SetArg(0, Value{~0u});
    scale.SetArg(1, Value{32u});
    if (ConstantFootprint::MaxOffset(Value{&scale}) != full) return false;
    scale.SetArg(1, Value{2u});
    return ConstantFootprint::MaxOffset(Value{&offset}) == full;
}

static bool CheckMeshRanges() {
    using mariachii::shader::Switch2MeshSpirvBundle;
    using Op = Shader::HandleOp;
    Switch2MeshSpirvBundle bundle;
    bundle.has_task = true;
    bundle.cbuf_sizes[0][1] = 48;
    bundle.cbuf_sizes[2][1] = 1024;
    bundle.handle_programs = {{uint32_t(Op::Cbuf), 6, 12, uint32_t(Op::CbufDynamic), 7}};
    bundle.bindings = {
        {.type = 0, .stage_mask = 1, .cbuf_index = 1},
        {.type = 0, .stage_mask = 8, .cbuf_index = 1},
        {.type = 1, .stage_mask = 1, .cbuf_index = 1, .cbuf_offset = 64, .indirect_offset = 32},
        {.type = 2, .stage_mask = 2, .cbuf_index = 3, .cbuf_offset = 8,
         .has_secondary = true, .sec_cbuf_index = 4, .sec_cbuf_offset = 28},
        {.type = 2, .stage_mask = 8, .handle_program = 0},
        {.type = 0, .stage_mask = 8, .cbuf_index = 9},
    };
    uint32_t masks[5]{0x3ffff, 0x3ffff, 0x3ffff, 0x3ffff, 0x3ffff};
    uint32_t sizes[5][18]{{65536}};
    bundle.ResolveConstantRanges(masks, sizes);
    if (masks[0] != 2 || masks[1] != 24 || masks[2] != (2 | 64 | 128 | 512) || masks[3] != 0 || masks[4] != 0 ||
        sizes[0][0] != 0 || sizes[0][1] != 80 || sizes[1][3] != 12 || sizes[1][4] != 32 ||
        sizes[2][1] != 1024 || sizes[2][6] != 16 || sizes[2][7] != 65536 || sizes[2][9] != 65536) return false;
    bundle.has_task = false;
    bundle.bindings.resize(1);
    bundle.ResolveConstantRanges(masks, sizes);
    return masks[0] == 2 && sizes[0][1] == 48 && masks[1] == 0 && masks[2] == 0 &&
           masks[3] == 0 && masks[4] == 0 && sizes[2][1] == 0;
}

int main() {
    if (!CheckMeshRanges()) return 6;
    if (!CheckIndexedReads()) return 5;
    using namespace mariachii::shader;
    using Op = Shader::HandleOp;
    using Banks = std::array<uint32_t, 18>;
    uint32_t mask = 1u << 5;
    Banks sizes{};
    sizes[5] = 96;
    // Some literal operands have the same value as a cbuf opcode.
    const std::vector<uint32_t> code{
        uint32_t(Op::Cbuf), 2, 28, uint32_t(Op::CbufDynamic), 7,
        uint32_t(Op::Tee), 1, uint32_t(Op::Immediate), 1, uint32_t(Op::Storage), 2,
        uint32_t(Op::Or), uint32_t(Op::Load), 1, uint32_t(Op::Or),
        uint32_t(Op::Cbuf), 5, 0, uint32_t(Op::Or),
        uint32_t(Op::Index), uint32_t(Op::CbufDynamic), 9, uint32_t(Op::Or)};
    ScanSwitch2HandleProgramCbufs(code, &mask, sizes.data());
    Banks expected{};
    expected[2] = 32;
    expected[5] = 96;
    expected[7] = expected[9] = 65536;
    if (mask != ((1u << 2) | (1u << 5) | (1u << 7) | (1u << 9)) || sizes != expected) return 1;
    for (const uint32_t offset : {0u, 256u, 65532u}) {
        const auto result = Shader::EvaluateHandleProgram(code,
            [&](uint32_t bank, uint32_t at) {
                if (bank >= sizes.size() || at > 65532u || at + 4u > sizes[bank]) return ~0u;
                return bank == 2 ? offset : 1u << bank;
            },
            [](uint32_t slot, uint32_t at) { return slot == 2 && at == 1 ? 1u : ~0u; },
            offset);
        if (!result || *result != ((1u << 7) | (1u << 5) | (1u << 9) | 1u)) return 2;
    }
    ScanSwitch2HandleProgramCbufs({uint32_t(Op::Cbuf), 2, 65532}, &mask, sizes.data());
    if (sizes[2] != 65536) return 3;
    const auto conservative = [](const std::vector<uint32_t>& bad) {
        uint32_t mask = 0;
        Banks sizes{};
        ScanSwitch2HandleProgramCbufs(bad, &mask, sizes.data());
        return mask == 0x3ffff && std::all_of(sizes.begin(), sizes.end(), [](auto n) { return n == 65536; });
    };
    if (!conservative({uint32_t(Op::Cbuf), 3}) || !conservative({uint32_t(Op::CbufDynamic)}) ||
        !conservative({uint32_t(Op::Storage)}) || !conservative({uint32_t(Op::Cbuf), 18, 4}) ||
        !conservative({~0u})) return 4;
    std::puts("Shader constants and computed texture handles retain all indexed reads.");
}
