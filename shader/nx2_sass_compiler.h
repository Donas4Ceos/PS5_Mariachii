// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mariachii::shader {

enum class ShaderStage : uint32_t {
    Vertex = 0,
    Fragment = 1,
    Compute = 2,
};

// NVIDIA Ampere/SM86 (Switch 2 T239) 128-bit SASS instruction word pair.
struct Sm86Insn {
    uint64_t lo = 0;
    uint64_t hi = 0;
};
static_assert(sizeof(Sm86Insn) == 16);

// SM86 opcodes (low 12 bits of lo)
namespace sm86 {
constexpr uint32_t kMovReg = 0x202;
constexpr uint32_t kMovImm = 0x802;
constexpr uint32_t kSelReg = 0x207;    // Rd = P[rc] ? Ra : Rb
constexpr uint32_t kFmnmxReg = 0x209;  // hi bit 0: 0=FMIN, 1=FMAX
constexpr uint32_t kFsetpReg = 0x20B;  // P[rd] = cmp_f32(Ra, Rb); cmp in hi[2:0]
constexpr uint32_t kFsetpImm = 0x80B;  // P[rd] = cmp_f32(Ra, imm32); cmp in hi[2:0]
constexpr uint32_t kIsetpReg = 0x20C;  // P[rd] = cmp_s32(Ra, Rb); cmp in hi[2:0]
constexpr uint32_t kIsetpImm = 0x80C;  // P[rd] = cmp_s32(Ra, imm32); cmp in hi[2:0]
constexpr uint32_t kIadd3Reg = 0x210;  // Rd = Ra + Rb + Rc (u32)
constexpr uint32_t kIadd3Imm = 0x810;  // Rd = Ra + imm32 (u32)
constexpr uint32_t kLop3Reg = 0x212;   // Rd = LUT8(Ra, Rb, Rc, lut=(hi>>8)&0xFF)
constexpr uint32_t kShfReg = 0x219;    // Shift: hi bit 0: 0=SHL, 1=SHR_U, 2=SHR_S
constexpr uint32_t kFmulReg = 0x220;
constexpr uint32_t kFmulImm = 0x820;
constexpr uint32_t kFaddReg = 0x221;
constexpr uint32_t kFaddImm = 0x821;
constexpr uint32_t kFfmaReg = 0x223;
constexpr uint32_t kImadReg = 0x224;   // Rd = Ra * Rb + Rc (u32)
constexpr uint32_t kI2fReg = 0x304;    // Rd = float(int32(Ra))
constexpr uint32_t kF2iReg = 0x305;    // Rd = int32(Ra)
constexpr uint32_t kMufu = 0x308;      // Special math (subop in imm32: 0=COS,1=SIN,2=EX2,3=LG2,4=RCP,5=RSQ,6=SQRT,7=ABS)
constexpr uint32_t kAld = 0x321;       // Attribute load (attr_byte_offset in imm32)
constexpr uint32_t kAst = 0x322;       // Attribute store (attr_byte_offset in imm32)
constexpr uint32_t kTex = 0x361;       // 2D texture sample: R[rd..rd+3] = texture(tex0, vec2(Ra, Rb))
constexpr uint32_t kLdg = 0x381;       // Compute SSBO load:  Rd = ssbo[Ra + imm32]
constexpr uint32_t kStg = 0x386;       // Compute SSBO store: ssbo[Ra + imm32] = Rd
constexpr uint32_t kS2r = 0x919;       // Special reg load (imm32: 0=GlobalInvocationId.x)
constexpr uint32_t kBra = 0x947;       // Relative branch (signed insn offset in imm32)
constexpr uint32_t kExit = 0x94D;      // Shader exit
constexpr uint32_t kMovCbuf = 0xA02;   // Rd = c[bank][off]
constexpr uint32_t kFsetpCbuf = 0xA0B; // P[rd] = cmp_f32(Ra, c[bank][off])
constexpr uint32_t kFmulCbuf = 0xA20;  // Rd = Ra * c[bank][off]
constexpr uint32_t kFaddCbuf = 0xA21;  // Rd = Ra + c[bank][off]
constexpr uint32_t kFfmaCbufC = 0x623; // Rd = Ra * Rb + c[bank][off]
constexpr uint32_t kFfmaCbufB = 0xA23; // Rd = Ra * c[bank][off] + Rc
constexpr uint32_t kFfmaImm = 0x823;   // Rd = Ra * imm32 + Rc
constexpr uint32_t kLdc = 0xB82;       // Load constant buffer c[bank][byte_offset]

// Comparison modes for FSETP / ISETP (stored in hi[2:0])
constexpr uint32_t kCmpLt = 1;
constexpr uint32_t kCmpEq = 2;
constexpr uint32_t kCmpLe = 3;
constexpr uint32_t kCmpGt = 4;
constexpr uint32_t kCmpNe = 5;
constexpr uint32_t kCmpGe = 6;

// MUFU sub-operations (stored in imm32)
constexpr uint32_t kMufuCos = 0;
constexpr uint32_t kMufuSin = 1;
constexpr uint32_t kMufuEx2 = 2;
constexpr uint32_t kMufuLg2 = 3;
constexpr uint32_t kMufuRcp = 4;
constexpr uint32_t kMufuRsq = 5;
constexpr uint32_t kMufuSqrt = 6;
constexpr uint32_t kMufuAbs = 7;

constexpr uint32_t kAttrPosition = 0x70; // gl_Position (4x f32: 0x70, 0x74, 0x78, 0x7C)
constexpr uint32_t kAttrGeneric0 = 0x80; // location 0  (4x f32: 0x80, 0x84, 0x88, 0x8C)
constexpr uint32_t kRegZero = 255;       // RZ
} // namespace sm86

struct CompileResult {
    bool ok = false;
    std::vector<uint32_t> spirv;
    uint32_t sass_insns = 0;
    uint32_t lowered_insns = 0;
    bool uses_texture = false;
    double compile_us = 0.0;
};

// Translates Switch 2 (SM86 / Ampere) 128-bit SASS bytecode into SPIR-V 1.5 for PS5 RADV ACO.
class Nx2SassCompiler {
public:
    static CompileResult Compile(ShaderStage stage, const Sm86Insn* insns, size_t count);

    // Encoders for building SM86 128-bit SASS shaders in tests.
    static Sm86Insn EncodeReg3(uint32_t op, uint8_t rd, uint8_t ra, uint8_t rb, uint8_t rc = 255,
                               uint32_t hi_extra = 0);
    static Sm86Insn EncodeImm(uint32_t op, uint8_t rd, uint8_t ra, uint32_t imm32,
                              uint32_t hi_extra = 0);
    static Sm86Insn EncodeImmF32(uint32_t op, uint8_t rd, uint8_t ra, float imm,
                                 uint32_t hi_extra = 0);
    // Encodes an SM86 constant-buffer operand instruction: c[bank][byte_offset] in lo[58:38].
    static Sm86Insn EncodeCbuf(uint32_t op, uint8_t rd, uint8_t ra, uint8_t bank,
                               uint32_t byte_offset, uint8_t rc = 255, uint32_t hi_extra = 0);
    // Encodes an SM86 relative branch (BRA +rel_insns).
    static Sm86Insn EncodeBra(int32_t rel_insns);
    // Attaches predicate guard P[pred_idx] (1..6) with optional inversion to an instruction.
    static Sm86Insn WithPred(Sm86Insn insn, uint8_t pred_idx, bool invert = false);
    static Sm86Insn EncodeExit();
};

} // namespace mariachii::shader
