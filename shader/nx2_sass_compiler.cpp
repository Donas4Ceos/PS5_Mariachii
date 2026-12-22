// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/nx2_sass_compiler.h"
#include "shader/spirv_builder.h"
#include "platform/ps5/log.h"

#include <cstring>

namespace mariachii::shader {

Sm86Insn Nx2SassCompiler::EncodeReg3(uint32_t op, uint8_t rd, uint8_t ra, uint8_t rb, uint8_t rc,
                                     uint32_t hi_extra) {
    Sm86Insn i{};
    i.lo = (static_cast<uint64_t>(op) & 0xFFFull) |
           (static_cast<uint64_t>(rd) << 16) |
           (static_cast<uint64_t>(ra) << 24) |
           (static_cast<uint64_t>(rb) << 32);
    i.hi = static_cast<uint64_t>(rc) | (static_cast<uint64_t>(hi_extra) << 8);
    return i;
}

Sm86Insn Nx2SassCompiler::EncodeImm(uint32_t op, uint8_t rd, uint8_t ra, uint32_t imm32,
                                    uint32_t hi_extra) {
    Sm86Insn i{};
    i.lo = (static_cast<uint64_t>(op) & 0xFFFull) |
           (static_cast<uint64_t>(rd) << 16) |
           (static_cast<uint64_t>(ra) << 24) |
           (static_cast<uint64_t>(imm32) << 32);
    i.hi = static_cast<uint64_t>(hi_extra);
    return i;
}

Sm86Insn Nx2SassCompiler::EncodeImmF32(uint32_t op, uint8_t rd, uint8_t ra, float imm,
                                       uint32_t hi_extra) {
    uint32_t bits = 0;
    std::memcpy(&bits, &imm, 4);
    return EncodeImm(op, rd, ra, bits, hi_extra);
}

Sm86Insn Nx2SassCompiler::EncodeCbuf(uint32_t op, uint8_t rd, uint8_t ra, uint8_t bank,
                                     uint32_t byte_offset, uint8_t rc, uint32_t hi_extra) {
    Sm86Insn i{};
    i.lo = (static_cast<uint64_t>(op) & 0xFFFull) |
           (static_cast<uint64_t>(rd) << 16) |
           (static_cast<uint64_t>(ra) << 24) |
           ((static_cast<uint64_t>(byte_offset) & 0xFFFFull) << 38) |
           ((static_cast<uint64_t>(bank) & 0x1Full) << 54);
    i.hi = static_cast<uint64_t>(rc) | (static_cast<uint64_t>(hi_extra) << 8);
    return i;
}

Sm86Insn Nx2SassCompiler::EncodeBra(int32_t rel_insns) {
    return EncodeImm(sm86::kBra, 0, 0, static_cast<uint32_t>(rel_insns));
}

Sm86Insn Nx2SassCompiler::WithPred(Sm86Insn insn, uint8_t pred_idx, bool invert) {
    const uint64_t p = (static_cast<uint64_t>(pred_idx & 7u) | (invert ? 8ull : 0ull)) << 12;
    insn.lo = (insn.lo & ~(0xFull << 12)) | p;
    return insn;
}

Sm86Insn Nx2SassCompiler::EncodeExit() {
    return {sm86::kExit, 0};
}

CompileResult Nx2SassCompiler::Compile(ShaderStage stage, const Sm86Insn* insns, size_t count) {
    const uint64_t t0 = platform::NowNs();
    CompileResult res{};
    if (!insns || count == 0) return res;

    // Pre-scan for texture sampling usage
    bool uses_tex = false;
    for (size_t i = 0; i < count; ++i) {
        const uint32_t op = static_cast<uint32_t>(insns[i].lo & 0xFFFu);
        if (op == sm86::kTex) uses_tex = true;
        if (op == sm86::kExit) break;
    }
    res.uses_texture = uses_tex;

    SpirvBuilder spv;
    const uint32_t glsl_id = spv.ImportGlsl450();

    const uint32_t t_void = spv.TypeVoid();
    const uint32_t t_bool = spv.TypeBool();
    const uint32_t t_u32 = spv.TypeInt(32, 0);
    const uint32_t t_s32 = spv.TypeInt(32, 1);
    const uint32_t t_f32 = spv.TypeFloat(32);
    const uint32_t t_vec2 = spv.TypeVector(t_f32, 2);
    const uint32_t t_vec4 = spv.TypeVector(t_f32, 4);
    const uint32_t t_uvec3 = spv.TypeVector(t_u32, 3);
    const uint32_t t_fn = spv.TypeFunction(t_void);

    const uint32_t c_true = spv.ConstTrue(t_bool);
    const uint32_t c_false = spv.ConstFalse(t_bool);
    const uint32_t c_u0 = spv.ConstU32(t_u32, 0);
    const uint32_t c_u16 = spv.ConstU32(t_u32, 16);
    const uint32_t c_s0 = spv.ConstS32(t_s32, 0);
    const uint32_t c_f0 = spv.ConstF32(t_f32, 0.0f);
    const uint32_t c_f1 = spv.ConstF32(t_f32, 1.0f);

    std::vector<uint32_t> iface;
    uint32_t p_ubo_vec4 = 0;
    uint32_t v_ubo = 0;
    uint32_t v_pos_out = 0;
    uint32_t v_gen0_out = 0;
    uint32_t v_gen0_in = 0;
    uint32_t v_vidx_in = 0;
    uint32_t t_samp_img = 0;
    uint32_t v_tex = 0;
    uint32_t v_gid_in = 0;
    uint32_t v_ssbo = 0;
    uint32_t p_ssbo_f32 = 0;

    if (stage == ShaderStage::Compute) {
        // Compute SSBO at set=0, binding=0: buffer { float data[]; }
        const uint32_t t_rta = spv.TypeRuntimeArray(t_f32);
        spv.DecorateU32(t_rta, SpirvBuilder::DecArrayStride, 4);
        const uint32_t t_ssbo_struct = spv.TypeStruct({t_rta});
        spv.Decorate(t_ssbo_struct, SpirvBuilder::DecBlock);
        spv.MemberDecorateU32(t_ssbo_struct, 0, SpirvBuilder::DecOffset, 0);
        const uint32_t p_ssbo_struct = spv.TypePointer(SpirvBuilder::StorageStorageBuffer, t_ssbo_struct);
        p_ssbo_f32 = spv.TypePointer(SpirvBuilder::StorageStorageBuffer, t_f32);
        v_ssbo = spv.GlobalVar(p_ssbo_struct, SpirvBuilder::StorageStorageBuffer);
        spv.DecorateU32(v_ssbo, SpirvBuilder::DecDescriptorSet, 0);
        spv.DecorateU32(v_ssbo, SpirvBuilder::DecBinding, 0);

        const uint32_t p_in_uvec3 = spv.TypePointer(SpirvBuilder::StorageInput, t_uvec3);
        v_gid_in = spv.GlobalVar(p_in_uvec3, SpirvBuilder::StorageInput);
        spv.DecorateU32(v_gid_in, SpirvBuilder::DecBuiltIn, SpirvBuilder::BuiltInGlobalInvocationId);

        iface = {v_ssbo, v_gid_in};
    } else {
        // Graphics UBO at set=0, binding=0: struct { vec4 cb[16]; }
        const uint32_t t_cb_arr = spv.TypeArray(t_vec4, c_u16);
        spv.DecorateU32(t_cb_arr, SpirvBuilder::DecArrayStride, 16);
        const uint32_t t_cb_struct = spv.TypeStruct({t_cb_arr});
        spv.Decorate(t_cb_struct, SpirvBuilder::DecBlock);
        spv.MemberDecorateU32(t_cb_struct, 0, SpirvBuilder::DecOffset, 0);
        const uint32_t p_ubo_struct = spv.TypePointer(SpirvBuilder::StorageUniform, t_cb_struct);
        p_ubo_vec4 = spv.TypePointer(SpirvBuilder::StorageUniform, t_vec4);
        v_ubo = spv.GlobalVar(p_ubo_struct, SpirvBuilder::StorageUniform);
        spv.DecorateU32(v_ubo, SpirvBuilder::DecDescriptorSet, 0);
        spv.DecorateU32(v_ubo, SpirvBuilder::DecBinding, 0);

        const uint32_t p_in_vec4 = spv.TypePointer(SpirvBuilder::StorageInput, t_vec4);
        const uint32_t p_out_vec4 = spv.TypePointer(SpirvBuilder::StorageOutput, t_vec4);
        const uint32_t p_in_s32 = spv.TypePointer(SpirvBuilder::StorageInput, t_s32);

        if (stage == ShaderStage::Vertex) {
            v_vidx_in = spv.GlobalVar(p_in_s32, SpirvBuilder::StorageInput);
            spv.DecorateU32(v_vidx_in, SpirvBuilder::DecBuiltIn, SpirvBuilder::BuiltInVertexIndex);
            v_pos_out = spv.GlobalVar(p_out_vec4, SpirvBuilder::StorageOutput);
            spv.DecorateU32(v_pos_out, SpirvBuilder::DecBuiltIn, SpirvBuilder::BuiltInPosition);
            v_gen0_out = spv.GlobalVar(p_out_vec4, SpirvBuilder::StorageOutput);
            spv.DecorateU32(v_gen0_out, SpirvBuilder::DecLocation, 0);
            iface = {v_ubo, v_vidx_in, v_pos_out, v_gen0_out};
        } else {
            v_gen0_in = spv.GlobalVar(p_in_vec4, SpirvBuilder::StorageInput);
            spv.DecorateU32(v_gen0_in, SpirvBuilder::DecLocation, 0);
            v_gen0_out = spv.GlobalVar(p_out_vec4, SpirvBuilder::StorageOutput);
            spv.DecorateU32(v_gen0_out, SpirvBuilder::DecLocation, 0);
            iface = {v_ubo, v_gen0_in, v_gen0_out};
            if (uses_tex) {
                const uint32_t t_img2d = spv.TypeImage2D(t_f32);
                t_samp_img = spv.TypeSampledImage(t_img2d);
                const uint32_t p_samp = spv.TypePointer(SpirvBuilder::StorageUniformConstant, t_samp_img);
                v_tex = spv.GlobalVar(p_samp, SpirvBuilder::StorageUniformConstant);
                spv.DecorateU32(v_tex, SpirvBuilder::DecDescriptorSet, 0);
                spv.DecorateU32(v_tex, SpirvBuilder::DecBinding, 1);
                iface.push_back(v_tex);
            }
        }
    }

    uint32_t cur_lbl = 0;
    const uint32_t fn_id = spv.BeginMain(t_void, t_fn, &cur_lbl);
    const uint32_t exec_model = (stage == ShaderStage::Vertex)     ? SpirvBuilder::ExecVertex
                                : (stage == ShaderStage::Fragment) ? SpirvBuilder::ExecFragment
                                                                   : SpirvBuilder::ExecGLCompute;
    spv.SetEntryPoint(exec_model, fn_id, "main", iface);
    if (stage == ShaderStage::Fragment) {
        spv.SetOriginUpperLeft(fn_id);
    } else if (stage == ShaderStage::Compute) {
        spv.SetLocalSize(fn_id, 64, 1, 1);
    }

    // 256 SSA register slots (stored as f32; bitcast to/from u32/s32 for integer ops)
    uint32_t regs[256]{};
    for (uint32_t i = 0; i < 256; ++i) regs[i] = c_f0;

    // 8 predicate registers (P0..P6, P7 = PT = true)
    uint32_t preds[8]{c_false, c_false, c_false, c_false, c_false, c_false, c_false, c_true};

    struct ActiveMerge {
        size_t target_idx;
        uint32_t entry_lbl;
        uint32_t body_lbl;
        uint32_t merge_lbl;
        uint32_t regs_before[255];
        uint32_t preds_before[8];
    };
    std::vector<ActiveMerge> merges;

    auto close_merge = [&]() {
        const ActiveMerge m = merges.back();
        merges.pop_back();
        spv.EmitBranch(m.merge_lbl);
        spv.EmitLabel(m.merge_lbl);
        for (uint32_t r = 0; r < 255; ++r) {
            if (regs[r] != m.regs_before[r]) {
                regs[r] = spv.EmitPhi2(t_f32, m.regs_before[r], m.entry_lbl, regs[r], cur_lbl);
            }
        }
        for (uint32_t p = 1; p <= 6; ++p) {
            if (preds[p] != m.preds_before[p]) {
                preds[p] = spv.EmitPhi2(t_bool, m.preds_before[p], m.entry_lbl, preds[p], cur_lbl);
            }
        }
        cur_lbl = m.merge_lbl;
    };

    auto load_cbuf_byte = [&](uint32_t byte_off) -> uint32_t {
        if (v_ubo == 0) return c_f0;
        const uint32_t vec_idx = (byte_off >> 4) & 15u;
        const uint32_t comp_idx = (byte_off >> 2) & 3u;
        const uint32_t c_vi = spv.ConstU32(t_u32, vec_idx);
        const uint32_t ptr = spv.EmitAccessChain(p_ubo_vec4, v_ubo, {c_s0, c_vi});
        const uint32_t vec = spv.EmitLoad(t_vec4, ptr);
        return spv.EmitCompositeExtract(t_f32, vec, comp_idx);
    };

    auto read_f32 = [&](uint32_t r) -> uint32_t {
        return (r < 255) ? regs[r] : c_f0;
    };
    auto read_u32 = [&](uint32_t r) -> uint32_t {
        return (r < 255) ? spv.EmitUnaryOp(SpirvBuilder::OpBitcast, t_u32, regs[r]) : c_u0;
    };
    auto read_s32 = [&](uint32_t r) -> uint32_t {
        return (r < 255) ? spv.EmitUnaryOp(SpirvBuilder::OpBitcast, t_s32, regs[r]) : c_s0;
    };
    auto get_pred_guard = [&](uint64_t lo) -> uint32_t {
        const uint32_t pbits = static_cast<uint32_t>((lo >> 12) & 0xFu);
        const uint32_t pidx = pbits & 7u;
        const bool inv = (pbits & 8u) != 0;
        if (pidx == 0 || pidx == 7) return 0; // Unconditional
        uint32_t cond = preds[pidx];
        if (inv) cond = spv.EmitUnaryOp(SpirvBuilder::OpLogicalNot, t_bool, cond);
        return cond;
    };
    auto write_f32 = [&](uint32_t r, uint32_t id, uint32_t guard_cond) {
        if (r >= 255) return;
        regs[r] = (guard_cond != 0) ? spv.EmitSelect(t_f32, guard_cond, id, regs[r]) : id;
    };
    auto write_u32 = [&](uint32_t r, uint32_t id_u32, uint32_t guard_cond) {
        if (r >= 255) return;
        const uint32_t f = spv.EmitUnaryOp(SpirvBuilder::OpBitcast, t_f32, id_u32);
        write_f32(r, f, guard_cond);
    };

    uint32_t pos_comp[4] = {c_f0, c_f0, c_f0, c_f1};
    uint32_t gen0_comp[4] = {c_f0, c_f0, c_f0, c_f1};
    bool wrote_pos = false;
    bool wrote_gen0 = false;
    uint32_t fs_in_loaded = 0;

    for (size_t i = 0; i < count; ++i) {
        while (!merges.empty() && merges.back().target_idx == i) {
            close_merge();
        }
        const uint64_t lo = insns[i].lo;
        const uint64_t hi = insns[i].hi;
        const uint32_t op = static_cast<uint32_t>(lo & 0xFFFu);
        const uint32_t rd = static_cast<uint32_t>((lo >> 16) & 0xFFu);
        const uint32_t ra = static_cast<uint32_t>((lo >> 24) & 0xFFu);
        const uint32_t rb = static_cast<uint32_t>((lo >> 32) & 0xFFu);
        const uint32_t imm32 = static_cast<uint32_t>((lo >> 32) & 0xFFFFFFFFu);
        const uint32_t cbuf_off = static_cast<uint32_t>((lo >> 38) & 0xFFFFu);
        const uint32_t rc = static_cast<uint32_t>(hi & 0xFFu);
        const uint32_t hi_extra = static_cast<uint32_t>((hi >> 8) & 0xFFFFFFu);
        const uint32_t guard = get_pred_guard(lo);
        ++res.sass_insns;

        if (op == sm86::kExit) {
            ++res.lowered_insns;
            break;
        }
        if (op == sm86::kBra) {
            ++res.lowered_insns;
            const int32_t rel = static_cast<int32_t>(imm32);
            if (rel > 0 && guard != 0) {
                const size_t target_idx = i + 1 + static_cast<size_t>(rel);
                if (target_idx < count && (merges.empty() || target_idx <= merges.back().target_idx)) {
                    ActiveMerge m{};
                    m.target_idx = target_idx;
                    m.entry_lbl = cur_lbl;
                    m.body_lbl = spv.AllocId();
                    m.merge_lbl = spv.AllocId();
                    std::memcpy(m.regs_before, regs, sizeof(m.regs_before));
                    std::memcpy(m.preds_before, preds, sizeof(m.preds_before));
                    merges.push_back(m);
                    spv.EmitSelectionMerge(m.merge_lbl);
                    spv.EmitBranchConditional(guard, m.merge_lbl, m.body_lbl);
                    spv.EmitLabel(m.body_lbl);
                    cur_lbl = m.body_lbl;
                }
            }
            continue;
        }
        if (op == sm86::kMovCbuf) {
            ++res.lowered_insns;
            write_f32(rd, load_cbuf_byte(cbuf_off), guard);
            continue;
        }
        if (op == sm86::kFmulCbuf) {
            ++res.lowered_insns;
            write_f32(rd, spv.EmitBinOp(SpirvBuilder::OpFMul, t_f32, read_f32(ra), load_cbuf_byte(cbuf_off)), guard);
            continue;
        }
        if (op == sm86::kFaddCbuf) {
            ++res.lowered_insns;
            write_f32(rd, spv.EmitBinOp(SpirvBuilder::OpFAdd, t_f32, read_f32(ra), load_cbuf_byte(cbuf_off)), guard);
            continue;
        }
        if (op == sm86::kFfmaCbufB) {
            ++res.lowered_insns;
            write_f32(rd, spv.EmitFma(t_f32, glsl_id, read_f32(ra), load_cbuf_byte(cbuf_off), read_f32(rc)), guard);
            continue;
        }
        if (op == sm86::kFfmaCbufC) {
            ++res.lowered_insns;
            write_f32(rd, spv.EmitFma(t_f32, glsl_id, read_f32(ra), read_f32(rc), load_cbuf_byte(cbuf_off)), guard);
            continue;
        }
        if (op == sm86::kFfmaImm) {
            ++res.lowered_insns;
            float f = 0.0f;
            std::memcpy(&f, &imm32, 4);
            write_f32(rd, spv.EmitFma(t_f32, glsl_id, read_f32(ra), spv.ConstF32(t_f32, f), read_f32(rc)), guard);
            continue;
        }
        if (op == sm86::kFsetpCbuf) {
            ++res.lowered_insns;
            const uint32_t cmp_mode = static_cast<uint32_t>(hi & 7u);
            uint16_t spv_op = SpirvBuilder::OpFOrdEqual;
            switch (cmp_mode) {
            case sm86::kCmpLt: spv_op = SpirvBuilder::OpFOrdLessThan; break;
            case sm86::kCmpEq: spv_op = SpirvBuilder::OpFOrdEqual; break;
            case sm86::kCmpLe: spv_op = SpirvBuilder::OpFOrdLessThanEqual; break;
            case sm86::kCmpGt: spv_op = SpirvBuilder::OpFOrdGreaterThan; break;
            case sm86::kCmpNe: spv_op = SpirvBuilder::OpFOrdNotEqual; break;
            case sm86::kCmpGe: spv_op = SpirvBuilder::OpFOrdGreaterThanEqual; break;
            default: break;
            }
            const uint32_t p_res = spv.EmitBinOp(spv_op, t_bool, read_f32(ra), load_cbuf_byte(cbuf_off));
            const uint32_t dst_p = rd & 7u;
            if (dst_p >= 1 && dst_p <= 6) {
                preds[dst_p] = (guard != 0) ? spv.EmitSelect(t_bool, guard, p_res, preds[dst_p]) : p_res;
            }
            continue;
        }

        if (op == sm86::kMovReg) {
            ++res.lowered_insns;
            write_f32(rd, read_f32(ra), guard);
            continue;
        }
        if (op == sm86::kMovImm) {
            float f = 0.0f;
            std::memcpy(&f, &imm32, 4);
            write_f32(rd, spv.ConstF32(t_f32, f), guard);
            continue;
        }
        if (op == sm86::kSelReg) {
            const uint32_t p = preds[rc & 7u];
            write_f32(rd, spv.EmitSelect(t_f32, p, read_f32(ra), read_f32(rb)), guard);
            continue;
        }
        if (op == sm86::kFmnmxReg) {
            const uint32_t ext = (hi_extra & 1u) ? SpirvBuilder::GlslFMax : SpirvBuilder::GlslFMin;
            write_f32(rd, spv.EmitExtInst2(t_f32, glsl_id, ext, read_f32(ra), read_f32(rb)), guard);
            continue;
        }
        if (op == sm86::kFsetpReg || op == sm86::kFsetpImm) {
            const uint32_t a = read_f32(ra);
            uint32_t b = 0;
            if (op == sm86::kFsetpReg) {
                b = read_f32(rb);
            } else {
                float f = 0.0f;
                std::memcpy(&f, &imm32, 4);
                b = spv.ConstF32(t_f32, f);
            }
            const uint32_t cmp_mode = static_cast<uint32_t>(hi & 7u);
            uint16_t spv_op = SpirvBuilder::OpFOrdEqual;
            switch (cmp_mode) {
            case sm86::kCmpLt: spv_op = SpirvBuilder::OpFOrdLessThan; break;
            case sm86::kCmpEq: spv_op = SpirvBuilder::OpFOrdEqual; break;
            case sm86::kCmpLe: spv_op = SpirvBuilder::OpFOrdLessThanEqual; break;
            case sm86::kCmpGt: spv_op = SpirvBuilder::OpFOrdGreaterThan; break;
            case sm86::kCmpNe: spv_op = SpirvBuilder::OpFOrdNotEqual; break;
            case sm86::kCmpGe: spv_op = SpirvBuilder::OpFOrdGreaterThanEqual; break;
            default: break;
            }
            const uint32_t p_res = spv.EmitBinOp(spv_op, t_bool, a, b);
            const uint32_t dst_p = rd & 7u;
            if (dst_p >= 1 && dst_p <= 6) {
                preds[dst_p] = (guard != 0) ? spv.EmitSelect(t_bool, guard, p_res, preds[dst_p]) : p_res;
            }
            continue;
        }
        if (op == sm86::kIsetpReg || op == sm86::kIsetpImm) {
            const uint32_t a = read_s32(ra);
            const uint32_t b = (op == sm86::kIsetpReg)
                                   ? read_s32(rb)
                                   : spv.ConstS32(t_s32, static_cast<int32_t>(imm32));
            const uint32_t cmp_mode = static_cast<uint32_t>(hi & 7u);
            uint16_t spv_op = SpirvBuilder::OpIEqual;
            switch (cmp_mode) {
            case sm86::kCmpLt: spv_op = SpirvBuilder::OpSLessThan; break;
            case sm86::kCmpEq: spv_op = SpirvBuilder::OpIEqual; break;
            case sm86::kCmpLe: spv_op = SpirvBuilder::OpSLessThanEqual; break;
            case sm86::kCmpGt: spv_op = SpirvBuilder::OpSGreaterThan; break;
            case sm86::kCmpNe: spv_op = SpirvBuilder::OpINotEqual; break;
            case sm86::kCmpGe: spv_op = SpirvBuilder::OpSGreaterThanEqual; break;
            default: break;
            }
            const uint32_t p_res = spv.EmitBinOp(spv_op, t_bool, a, b);
            const uint32_t dst_p = rd & 7u;
            if (dst_p >= 1 && dst_p <= 6) {
                preds[dst_p] = (guard != 0) ? spv.EmitSelect(t_bool, guard, p_res, preds[dst_p]) : p_res;
            }
            continue;
        }
        if (op == sm86::kIadd3Reg) {
            const uint32_t s1 = spv.EmitBinOp(SpirvBuilder::OpIAdd, t_u32, read_u32(ra), read_u32(rb));
            const uint32_t s2 = (rc < 255) ? spv.EmitBinOp(SpirvBuilder::OpIAdd, t_u32, s1, read_u32(rc)) : s1;
            write_u32(rd, s2, guard);
            continue;
        }
        if (op == sm86::kIadd3Imm) {
            const uint32_t s = spv.EmitBinOp(SpirvBuilder::OpIAdd, t_u32, read_u32(ra), spv.ConstU32(t_u32, imm32));
            write_u32(rd, s, guard);
            continue;
        }
        if (op == sm86::kImadReg) {
            const uint32_t p = spv.EmitBinOp(SpirvBuilder::OpIMul, t_u32, read_u32(ra), read_u32(rb));
            const uint32_t s = (rc < 255) ? spv.EmitBinOp(SpirvBuilder::OpIAdd, t_u32, p, read_u32(rc)) : p;
            write_u32(rd, s, guard);
            continue;
        }
        if (op == sm86::kLop3Reg) {
            const uint32_t lut = hi_extra & 0xFFu;
            const uint32_t a = read_u32(ra);
            const uint32_t b = read_u32(rb);
            const uint32_t c = read_u32(rc);
            uint32_t out = c_u0;
            if (lut == 0xC0) out = spv.EmitBinOp(SpirvBuilder::OpBitwiseAnd, t_u32, a, b);
            else if (lut == 0xFC) out = spv.EmitBinOp(SpirvBuilder::OpBitwiseOr, t_u32, a, b);
            else if (lut == 0x3C) out = spv.EmitBinOp(SpirvBuilder::OpBitwiseXor, t_u32, a, b);
            else if (lut == 0x0F) out = spv.EmitUnaryOp(SpirvBuilder::OpNot, t_u32, a);
            else if (lut == 0x96) {
                const uint32_t ab = spv.EmitBinOp(SpirvBuilder::OpBitwiseXor, t_u32, a, b);
                out = spv.EmitBinOp(SpirvBuilder::OpBitwiseXor, t_u32, ab, c);
            } else {
                // General 8-bit truth table evaluation
                const uint32_t na = spv.EmitUnaryOp(SpirvBuilder::OpNot, t_u32, a);
                const uint32_t nb = spv.EmitUnaryOp(SpirvBuilder::OpNot, t_u32, b);
                const uint32_t nc = spv.EmitUnaryOp(SpirvBuilder::OpNot, t_u32, c);
                bool has_term = false;
                for (uint32_t m = 0; m < 8; ++m) {
                    if ((lut & (1u << m)) == 0) continue;
                    const uint32_t ta = (m & 4u) ? a : na;
                    const uint32_t tb = (m & 2u) ? b : nb;
                    const uint32_t tc = (m & 1u) ? c : nc;
                    const uint32_t term = spv.EmitBinOp(
                        SpirvBuilder::OpBitwiseAnd, t_u32,
                        spv.EmitBinOp(SpirvBuilder::OpBitwiseAnd, t_u32, ta, tb), tc);
                    out = has_term ? spv.EmitBinOp(SpirvBuilder::OpBitwiseOr, t_u32, out, term) : term;
                    has_term = true;
                }
            }
            write_u32(rd, out, guard);
            continue;
        }
        if (op == sm86::kShfReg) {
            const uint32_t mode = hi_extra & 3u;
            const uint32_t a = read_u32(ra);
            const uint32_t sh = read_u32(rb);
            uint32_t r = a;
            if (mode == 0) r = spv.EmitBinOp(SpirvBuilder::OpShiftLeftLogical, t_u32, a, sh);
            else if (mode == 1) r = spv.EmitBinOp(SpirvBuilder::OpShiftRightLogical, t_u32, a, sh);
            else r = spv.EmitBinOp(SpirvBuilder::OpShiftRightArithmetic, t_u32, a, sh);
            write_u32(rd, r, guard);
            continue;
        }
        if (op == sm86::kFaddReg) {
            write_f32(rd, spv.EmitBinOp(SpirvBuilder::OpFAdd, t_f32, read_f32(ra), read_f32(rb)), guard);
            continue;
        }
        if (op == sm86::kFaddImm) {
            float f = 0.0f;
            std::memcpy(&f, &imm32, 4);
            write_f32(rd, spv.EmitBinOp(SpirvBuilder::OpFAdd, t_f32, read_f32(ra), spv.ConstF32(t_f32, f)), guard);
            continue;
        }
        if (op == sm86::kFmulReg) {
            write_f32(rd, spv.EmitBinOp(SpirvBuilder::OpFMul, t_f32, read_f32(ra), read_f32(rb)), guard);
            continue;
        }
        if (op == sm86::kFmulImm) {
            float f = 0.0f;
            std::memcpy(&f, &imm32, 4);
            write_f32(rd, spv.EmitBinOp(SpirvBuilder::OpFMul, t_f32, read_f32(ra), spv.ConstF32(t_f32, f)), guard);
            continue;
        }
        if (op == sm86::kFfmaReg) {
            write_f32(rd, spv.EmitFma(t_f32, glsl_id, read_f32(ra), read_f32(rb), read_f32(rc)), guard);
            continue;
        }
        if (op == sm86::kI2fReg) {
            write_f32(rd, spv.EmitUnaryOp(SpirvBuilder::OpConvertSToF, t_f32, read_s32(ra)), guard);
            continue;
        }
        if (op == sm86::kF2iReg) {
            const uint32_t si = spv.EmitUnaryOp(SpirvBuilder::OpConvertFToS, t_s32, read_f32(ra));
            write_u32(rd, spv.EmitUnaryOp(SpirvBuilder::OpBitcast, t_u32, si), guard);
            continue;
        }
        if (op == sm86::kMufu) {
            const uint32_t a = read_f32(ra);
            uint32_t r = a;
            switch (imm32) {
            case sm86::kMufuCos:  r = spv.EmitExtInst1(t_f32, glsl_id, SpirvBuilder::GlslCos, a); break;
            case sm86::kMufuSin:  r = spv.EmitExtInst1(t_f32, glsl_id, SpirvBuilder::GlslSin, a); break;
            case sm86::kMufuEx2:  r = spv.EmitExtInst1(t_f32, glsl_id, SpirvBuilder::GlslExp2, a); break;
            case sm86::kMufuLg2:  r = spv.EmitExtInst1(t_f32, glsl_id, SpirvBuilder::GlslLog2, a); break;
            case sm86::kMufuRcp:  r = spv.EmitBinOp(SpirvBuilder::OpFDiv, t_f32, c_f1, a); break;
            case sm86::kMufuRsq:  r = spv.EmitExtInst1(t_f32, glsl_id, SpirvBuilder::GlslInverseSqrt, a); break;
            case sm86::kMufuSqrt: r = spv.EmitExtInst1(t_f32, glsl_id, SpirvBuilder::GlslSqrt, a); break;
            case sm86::kMufuAbs:  r = spv.EmitExtInst1(t_f32, glsl_id, SpirvBuilder::GlslFAbs, a); break;
            default: break;
            }
            write_f32(rd, r, guard);
            continue;
        }
        if (op == sm86::kTex && stage == ShaderStage::Fragment && v_tex != 0) {
            const uint32_t samp = spv.EmitLoad(t_samp_img, v_tex);
            const uint32_t uv = spv.EmitCompositeConstruct(t_vec2, {read_f32(ra), read_f32(rb)});
            const uint32_t rgba = spv.EmitImageSampleImplicitLod(t_vec4, samp, uv);
            for (uint32_t c = 0; c < 4; ++c) {
                write_f32(rd + c, spv.EmitCompositeExtract(t_f32, rgba, c), guard);
            }
            continue;
        }
        if (op == sm86::kS2r && stage == ShaderStage::Compute) {
            const uint32_t gid = spv.EmitLoad(t_uvec3, v_gid_in);
            const uint32_t gx = spv.EmitCompositeExtract(t_u32, gid, 0);
            write_u32(rd, gx, guard);
            continue;
        }
        if (op == sm86::kLdg && stage == ShaderStage::Compute) {
            uint32_t idx = read_u32(ra);
            if (imm32 != 0) {
                idx = spv.EmitBinOp(SpirvBuilder::OpIAdd, t_u32, idx, spv.ConstU32(t_u32, imm32));
            }
            const uint32_t ptr = spv.EmitAccessChain(p_ssbo_f32, v_ssbo, {c_s0, idx});
            write_f32(rd, spv.EmitLoad(t_f32, ptr), guard);
            continue;
        }
        if (op == sm86::kStg && stage == ShaderStage::Compute) {
            uint32_t idx = read_u32(ra);
            if (imm32 != 0) {
                idx = spv.EmitBinOp(SpirvBuilder::OpIAdd, t_u32, idx, spv.ConstU32(t_u32, imm32));
            }
            const uint32_t ptr = spv.EmitAccessChain(p_ssbo_f32, v_ssbo, {c_s0, idx});
            const uint32_t val = (guard != 0)
                                     ? spv.EmitSelect(t_f32, guard, read_f32(rd), spv.EmitLoad(t_f32, ptr))
                                     : read_f32(rd);
            spv.EmitStore(ptr, val);
            continue;
        }
        if (op == sm86::kLdc && v_ubo != 0) {
            const uint32_t vec_idx = (imm32 >> 4) & 15u;
            const uint32_t comp_idx = (imm32 >> 2) & 3u;
            const uint32_t c_vi = spv.ConstU32(t_u32, vec_idx);
            const uint32_t ptr = spv.EmitAccessChain(p_ubo_vec4, v_ubo, {c_s0, c_vi});
            const uint32_t vec = spv.EmitLoad(t_vec4, ptr);
            write_f32(rd, spv.EmitCompositeExtract(t_f32, vec, comp_idx), guard);
            continue;
        }
        if (op == sm86::kAld) {
            if (stage == ShaderStage::Fragment && imm32 >= sm86::kAttrGeneric0 && imm32 < sm86::kAttrGeneric0 + 16) {
                if (fs_in_loaded == 0) {
                    fs_in_loaded = spv.EmitLoad(t_vec4, v_gen0_in);
                }
                const uint32_t comp = (imm32 - sm86::kAttrGeneric0) >> 2;
                write_f32(rd, spv.EmitCompositeExtract(t_f32, fs_in_loaded, comp), guard);
                continue;
            }
            if (stage == ShaderStage::Vertex && (imm32 == 0x00 || imm32 == 0x04)) {
                const uint32_t vidx = spv.EmitLoad(t_s32, v_vidx_in);
                const uint32_t c_1 = spv.ConstS32(t_s32, 1);
                if (imm32 == 0x00) {
                    const uint32_t c_4 = spv.ConstS32(t_s32, 4);
                    const uint32_t bit0 = spv.EmitBinOp(SpirvBuilder::OpBitwiseAnd, t_s32, vidx, c_1);
                    const uint32_t xi = spv.EmitBinOp(SpirvBuilder::OpISub, t_s32,
                                                      spv.EmitBinOp(SpirvBuilder::OpIMul, t_s32, bit0, c_4), c_1);
                    write_f32(rd, spv.EmitUnaryOp(SpirvBuilder::OpConvertSToF, t_f32, xi), guard);
                } else {
                    const uint32_t c_2 = spv.ConstS32(t_s32, 2);
                    const uint32_t bit1 = spv.EmitBinOp(SpirvBuilder::OpBitwiseAnd, t_s32, vidx, c_2);
                    const uint32_t yi = spv.EmitBinOp(SpirvBuilder::OpISub, t_s32,
                                                      spv.EmitBinOp(SpirvBuilder::OpIMul, t_s32, bit1, c_2), c_1);
                    write_f32(rd, spv.EmitUnaryOp(SpirvBuilder::OpConvertSToF, t_f32, yi), guard);
                }
                continue;
            }
        }
        if (op == sm86::kAst) {
            if (imm32 >= sm86::kAttrPosition && imm32 < sm86::kAttrPosition + 16) {
                pos_comp[(imm32 - sm86::kAttrPosition) >> 2] = read_f32(ra);
                wrote_pos = true;
                continue;
            }
            if (imm32 >= sm86::kAttrGeneric0 && imm32 < sm86::kAttrGeneric0 + 16) {
                gen0_comp[(imm32 - sm86::kAttrGeneric0) >> 2] = read_f32(ra);
                wrote_gen0 = true;
                continue;
            }
        }
    }

    while (!merges.empty()) {
        close_merge();
    }

    if (stage == ShaderStage::Vertex && wrote_pos) {
        const uint32_t v = spv.EmitCompositeConstruct(t_vec4, {pos_comp[0], pos_comp[1], pos_comp[2], pos_comp[3]});
        spv.EmitStore(v_pos_out, v);
    }
    if (stage != ShaderStage::Compute && wrote_gen0) {
        const uint32_t v = spv.EmitCompositeConstruct(t_vec4, {gen0_comp[0], gen0_comp[1], gen0_comp[2], gen0_comp[3]});
        spv.EmitStore(v_gen0_out, v);
    }
    (void)c_u0;

    spv.EndMain();
    res.spirv = spv.Finalize();
    res.ok = !res.spirv.empty();
    res.compile_us = static_cast<double>(platform::NowNs() - t0) / 1000.0;
    return res;
}

} // namespace mariachii::shader
