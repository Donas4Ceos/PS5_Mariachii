// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "x64_emitter.h"

namespace mariachii::cpu {

void X64Emitter::EmitRex(bool w, uint8_t r, uint8_t x, uint8_t b, bool force) {
    const uint8_t rex = 0x40u | (w ? 8u : 0u) | ((r & 8u) >> 1) | ((x & 8u) >> 2) | ((b & 8u) >> 3);
    if (rex != 0x40u || force) {
        Emit8(rex);
    }
}

void X64Emitter::EmitModRM(uint8_t mod, uint8_t reg, uint8_t rm) {
    Emit8(static_cast<uint8_t>(((mod & 3u) << 6) | ((reg & 7u) << 3) | (rm & 7u)));
}

void X64Emitter::EmitSIB(uint8_t scale, uint8_t index, uint8_t base) {
    Emit8(static_cast<uint8_t>(((scale & 3u) << 6) | ((index & 7u) << 3) | (base & 7u)));
}

void X64Emitter::EmitMemBaseDisp(uint8_t reg_field, Reg base, int32_t disp) {
    const uint8_t b = base & 7u;
    if (disp == 0 && b != 5) { // RBP/R13 require disp8/disp32
        EmitModRM(0, reg_field, b);
        if (b == 4) EmitSIB(0, 4, 4); // RSP/R12 require SIB
    } else if (disp >= -128 && disp <= 127) {
        EmitModRM(1, reg_field, b);
        if (b == 4) EmitSIB(0, 4, 4);
        Emit8(static_cast<uint8_t>(disp));
    } else {
        EmitModRM(2, reg_field, b);
        if (b == 4) EmitSIB(0, 4, 4);
        Emit32(static_cast<uint32_t>(disp));
    }
}

void X64Emitter::EmitMemIndexed(uint8_t reg_field, Reg base, Reg idx, int32_t disp) {
    // Assumes idx != RSP (R4 cannot be SIB index)
    const uint8_t b = base & 7u;
    if (disp == 0 && b != 5) {
        EmitModRM(0, reg_field, 4);
        EmitSIB(0, idx, base);
    } else if (disp >= -128 && disp <= 127) {
        EmitModRM(1, reg_field, 4);
        EmitSIB(0, idx, base);
        Emit8(static_cast<uint8_t>(disp));
    } else {
        EmitModRM(2, reg_field, 4);
        EmitSIB(0, idx, base);
        Emit32(static_cast<uint32_t>(disp));
    }
}

void X64Emitter::MovImm64(Reg dst, uint64_t imm) {
    GprWrite write{*this, dst};
    if (imm == 0) {
        Xor(dst, dst, false);
        return;
    }
    if (imm <= 0xffffffffull) {
        MovImm32(dst, static_cast<uint32_t>(imm));
        return;
    }
    EmitRex(true, 0, 0, dst);
    Emit8(static_cast<uint8_t>(0xB8u + (dst & 7u)));
    Emit64(imm);
}

void X64Emitter::MovImm32(Reg dst, uint32_t imm) {
    GprWrite write{*this, dst};
    if (imm == 0) {
        Xor(dst, dst, false);
        return;
    }
    EmitRex(false, 0, 0, dst);
    Emit8(static_cast<uint8_t>(0xB8u + (dst & 7u)));
    Emit32(imm);
}

void X64Emitter::Mov(Reg dst, Reg src, bool is64) {
    if (dst == src && is64) return;
    GprWrite write{*this, dst};
    EmitRex(is64, src, 0, dst);
    Emit8(0x89);
    EmitModRM(3, src, dst);
}

void X64Emitter::Add(Reg dst, Reg src, bool is64) {
    GprWrite write{*this, dst};
    EmitRex(is64, src, 0, dst);
    Emit8(0x01);
    EmitModRM(3, src, dst);
}

void X64Emitter::Sub(Reg dst, Reg src, bool is64) {
    GprWrite write{*this, dst};
    EmitRex(is64, src, 0, dst);
    Emit8(0x29);
    EmitModRM(3, src, dst);
}

void X64Emitter::Adc(Reg dst, Reg src, bool is64) {
    GprWrite write{*this, dst};
    EmitRex(is64, src, 0, dst);
    Emit8(0x11);
    EmitModRM(3, src, dst);
}

void X64Emitter::Sbb(Reg dst, Reg src, bool is64) {
    GprWrite write{*this, dst};
    EmitRex(is64, src, 0, dst);
    Emit8(0x19);
    EmitModRM(3, src, dst);
}

void X64Emitter::And(Reg dst, Reg src, bool is64) {
    GprWrite write{*this, dst};
    EmitRex(is64, src, 0, dst);
    Emit8(0x21);
    EmitModRM(3, src, dst);
}

void X64Emitter::Or(Reg dst, Reg src, bool is64) {
    GprWrite write{*this, dst};
    EmitRex(is64, src, 0, dst);
    Emit8(0x09);
    EmitModRM(3, src, dst);
}

void X64Emitter::Xor(Reg dst, Reg src, bool is64) {
    GprWrite write{*this, dst};
    EmitRex(is64, src, 0, dst);
    Emit8(0x31);
    EmitModRM(3, src, dst);
}

void X64Emitter::Cmp(Reg lhs, Reg rhs, bool is64) {
    EmitRex(is64, rhs, 0, lhs);
    Emit8(0x39);
    EmitModRM(3, rhs, lhs);
}

void X64Emitter::Test(Reg lhs, Reg rhs, bool is64) {
    EmitRex(is64, rhs, 0, lhs);
    Emit8(0x85);
    EmitModRM(3, rhs, lhs);
}

void X64Emitter::AddImm32(Reg dst, int32_t imm, bool is64) {
    GprWrite write{*this, dst};
    EmitRex(is64, 0, 0, dst);
    if (imm >= -128 && imm <= 127) {
        Emit8(0x83); EmitModRM(3, 0, dst); Emit8(static_cast<uint8_t>(imm));
    } else {
        Emit8(0x81); EmitModRM(3, 0, dst); Emit32(static_cast<uint32_t>(imm));
    }
}

void X64Emitter::SubImm32(Reg dst, int32_t imm, bool is64) {
    GprWrite write{*this, dst};
    EmitRex(is64, 0, 0, dst);
    if (imm >= -128 && imm <= 127) {
        Emit8(0x83); EmitModRM(3, 5, dst); Emit8(static_cast<uint8_t>(imm));
    } else {
        Emit8(0x81); EmitModRM(3, 5, dst); Emit32(static_cast<uint32_t>(imm));
    }
}

void X64Emitter::AndImm32(Reg dst, int32_t imm, bool is64) {
    GprWrite write{*this, dst};
    EmitRex(is64, 0, 0, dst);
    if (imm >= -128 && imm <= 127) {
        Emit8(0x83); EmitModRM(3, 4, dst); Emit8(static_cast<uint8_t>(imm));
    } else {
        Emit8(0x81); EmitModRM(3, 4, dst); Emit32(static_cast<uint32_t>(imm));
    }
}

void X64Emitter::OrImm32(Reg dst, int32_t imm, bool is64) {
    GprWrite write{*this, dst};
    EmitRex(is64, 0, 0, dst);
    if (imm >= -128 && imm <= 127) {
        Emit8(0x83); EmitModRM(3, 1, dst); Emit8(static_cast<uint8_t>(imm));
    } else {
        Emit8(0x81); EmitModRM(3, 1, dst); Emit32(static_cast<uint32_t>(imm));
    }
}

void X64Emitter::XorImm32(Reg dst, int32_t imm, bool is64) {
    GprWrite write{*this, dst};
    EmitRex(is64, 0, 0, dst);
    if (imm >= -128 && imm <= 127) {
        Emit8(0x83); EmitModRM(3, 6, dst); Emit8(static_cast<uint8_t>(imm));
    } else {
        Emit8(0x81); EmitModRM(3, 6, dst); Emit32(static_cast<uint32_t>(imm));
    }
}

void X64Emitter::CmpImm32(Reg dst, int32_t imm, bool is64) {
    EmitRex(is64, 0, 0, dst);
    if (imm >= -128 && imm <= 127) {
        Emit8(0x83); EmitModRM(3, 7, dst); Emit8(static_cast<uint8_t>(imm));
    } else {
        Emit8(0x81); EmitModRM(3, 7, dst); Emit32(static_cast<uint32_t>(imm));
    }
}

void X64Emitter::TestImm32(Reg dst, int32_t imm, bool is64) {
    EmitRex(is64, 0, 0, dst);
    Emit8(0xF7);
    EmitModRM(3, 0, dst);
    Emit32(static_cast<uint32_t>(imm));
}

void X64Emitter::TestMem8Imm(Reg base, int32_t disp, uint8_t mask) {
    EmitRex(false, 0, 0, base);
    Emit8(0xF6);
    EmitMemBaseDisp(0, base, disp);
    Emit8(mask);
}

void X64Emitter::BitTest32(Reg bits, Reg index) {
    EmitRex(false, index, 0, bits);
    Emit8(0x0F); Emit8(0xA3);
    EmitModRM(3, index, bits);
}

void X64Emitter::ImulImm32(Reg dst, Reg src, uint32_t imm) {
    EmitRex(false, dst, 0, src);
    Emit8(0x69);
    EmitModRM(3, dst, src);
    Emit32(imm);
}

void X64Emitter::Neg(Reg dst, bool is64) {
    EmitRex(is64, 0, 0, dst);
    Emit8(0xF7);
    EmitModRM(3, 3, dst);
}

void X64Emitter::Not(Reg dst, bool is64) {
    EmitRex(is64, 0, 0, dst);
    Emit8(0xF7);
    EmitModRM(3, 2, dst);
}

void X64Emitter::Imul(Reg dst, Reg src, bool is64) {
    EmitRex(is64, dst, 0, src);
    Emit8(0x0F); Emit8(0xAF);
    EmitModRM(3, dst, src);
}

void X64Emitter::MulRax(Reg src, bool is64) {
    EmitRex(is64, 0, 0, src);
    Emit8(0xF7);
    EmitModRM(3, 4, src);
}

void X64Emitter::ImulRax(Reg src, bool is64) {
    EmitRex(is64, 0, 0, src);
    Emit8(0xF7);
    EmitModRM(3, 5, src);
}

void X64Emitter::DivRax(Reg src, bool is64) {
    EmitRex(is64, 0, 0, src);
    Emit8(0xF7);
    EmitModRM(3, 6, src);
}

void X64Emitter::IdivRax(Reg src, bool is64) {
    EmitRex(is64, 0, 0, src);
    Emit8(0xF7);
    EmitModRM(3, 7, src);
}

void X64Emitter::Cqo() { Emit8(0x48); Emit8(0x99); }
void X64Emitter::Cdq() { Emit8(0x99); }

void X64Emitter::ShlImm(Reg dst, uint8_t shift, bool is64) {
    GprWrite write{*this, dst};
    EmitRex(is64, 0, 0, dst);
    Emit8(0xC1); EmitModRM(3, 4, dst); Emit8(shift);
}

void X64Emitter::ShrImm(Reg dst, uint8_t shift, bool is64) {
    GprWrite write{*this, dst};
    EmitRex(is64, 0, 0, dst);
    Emit8(0xC1); EmitModRM(3, 5, dst); Emit8(shift);
}

void X64Emitter::SarImm(Reg dst, uint8_t shift, bool is64) {
    GprWrite write{*this, dst};
    EmitRex(is64, 0, 0, dst);
    Emit8(0xC1); EmitModRM(3, 7, dst); Emit8(shift);
}

void X64Emitter::RorImm(Reg dst, uint8_t shift, bool is64) {
    GprWrite write{*this, dst};
    EmitRex(is64, 0, 0, dst);
    Emit8(0xC1); EmitModRM(3, 1, dst); Emit8(shift);
}

void X64Emitter::ShlCl(Reg dst, bool is64) {
    EmitRex(is64, 0, 0, dst);
    Emit8(0xD3); EmitModRM(3, 4, dst);
}

void X64Emitter::ShrCl(Reg dst, bool is64) {
    EmitRex(is64, 0, 0, dst);
    Emit8(0xD3); EmitModRM(3, 5, dst);
}

void X64Emitter::SarCl(Reg dst, bool is64) {
    EmitRex(is64, 0, 0, dst);
    Emit8(0xD3); EmitModRM(3, 7, dst);
}

void X64Emitter::RorCl(Reg dst, bool is64) {
    EmitRex(is64, 0, 0, dst);
    Emit8(0xD3); EmitModRM(3, 1, dst);
}

void X64Emitter::Movsx32To64(Reg dst, Reg src) {
    GprWrite write{*this, dst};
    EmitRex(true, dst, 0, src);
    Emit8(0x63); EmitModRM(3, dst, src);
}

void X64Emitter::Movsx16To64(Reg dst, Reg src) {
    GprWrite write{*this, dst};
    EmitRex(true, dst, 0, src);
    Emit8(0x0F); Emit8(0xBF); EmitModRM(3, dst, src);
}

void X64Emitter::Movsx8To64(Reg dst, Reg src) {
    GprWrite write{*this, dst};
    EmitRex(true, dst, 0, src);
    Emit8(0x0F); Emit8(0xBE); EmitModRM(3, dst, src);
}

void X64Emitter::Movzx16To32(Reg dst, Reg src) {
    GprWrite write{*this, dst};
    EmitRex(false, dst, 0, src);
    Emit8(0x0F); Emit8(0xB7); EmitModRM(3, dst, src);
}

void X64Emitter::Movzx8To32(Reg dst, Reg src) {
    GprWrite write{*this, dst};
    EmitRex(false, dst, 0, src, src >= 4);
    Emit8(0x0F); Emit8(0xB6); EmitModRM(3, dst, src);
}

void X64Emitter::Setcc(Cc cc, Reg dst_low8) {
    EmitRex(false, 0, 0, dst_low8, dst_low8 >= 4);
    Emit8(0x0F);
    Emit8(static_cast<uint8_t>(0x90u | cc));
    EmitModRM(3, 0, dst_low8);
}

void X64Emitter::Cmovcc(Cc cc, Reg dst, Reg src, bool is64) {
    EmitRex(is64, dst, 0, src);
    Emit8(0x0F);
    Emit8(static_cast<uint8_t>(0x40u | cc));
    EmitModRM(3, dst, src);
}

// --- Memory [base + disp32] ---

void X64Emitter::Load64(Reg dst, Reg base, int32_t disp) {
    GprWrite write{*this, dst};
    EmitRex(true, dst, 0, base);
    Emit8(0x8B);
    EmitMemBaseDisp(dst, base, disp);
}

void X64Emitter::CmpMem64(Reg lhs, Reg base, int32_t disp) {
    EmitRex(true, lhs, 0, base);
    Emit8(0x3B);
    EmitMemBaseDisp(lhs, base, disp);
}

void X64Emitter::Load32(Reg dst, Reg base, int32_t disp) {
    GprWrite write{*this, dst};
    EmitRex(false, dst, 0, base);
    Emit8(0x8B);
    EmitMemBaseDisp(dst, base, disp);
}

void X64Emitter::Store64(Reg base, int32_t disp, Reg src) {
    EmitRex(true, src, 0, base);
    Emit8(0x89);
    EmitMemBaseDisp(src, base, disp);
}

void X64Emitter::Store32(Reg base, int32_t disp, Reg src) {
    EmitRex(false, src, 0, base);
    Emit8(0x89);
    EmitMemBaseDisp(src, base, disp);
}

void X64Emitter::StoreImm32(Reg base, int32_t disp, uint32_t imm) {
    EmitRex(false, 0, 0, base);
    Emit8(0xC7);
    EmitMemBaseDisp(0, base, disp);
    Emit32(imm);
}

void X64Emitter::StoreImm8(Reg base, int32_t disp, uint8_t imm) {
    EmitRex(false, 0, 0, base);
    Emit8(0xC6);
    EmitMemBaseDisp(0, base, disp);
    Emit8(imm);
}

void X64Emitter::CmpMem8Imm(Reg base, int32_t disp, uint8_t imm) {
    EmitRex(false, 0, 0, base);
    Emit8(0x80);
    EmitMemBaseDisp(7, base, disp);
    Emit8(imm);
}

void X64Emitter::OrMemImm32(Reg base, int32_t disp, uint32_t imm) {
    EmitRex(false, 0, 0, base);
    if (imm <= 127u) {
        Emit8(0x83);
        EmitMemBaseDisp(1, base, disp);
        Emit8(static_cast<uint8_t>(imm));
    } else {
        Emit8(0x81);
        EmitMemBaseDisp(1, base, disp);
        Emit32(imm);
    }
}

void X64Emitter::OrMemReg32(Reg base, int32_t disp, Reg src) {
    EmitRex(false, src, 0, base);
    Emit8(0x09);
    EmitMemBaseDisp(src, base, disp);
}

void X64Emitter::AddMemImm32(Reg base, int32_t disp, int32_t imm, bool is64) {
    EmitRex(is64, 0, 0, base);
    if (imm >= -128 && imm <= 127) {
        Emit8(0x83);
        EmitMemBaseDisp(0, base, disp);
        Emit8(static_cast<uint8_t>(imm));
    } else {
        Emit8(0x81);
        EmitMemBaseDisp(0, base, disp);
        Emit32(static_cast<uint32_t>(imm));
    }
}

void X64Emitter::SubMemImm32(Reg base, int32_t disp, int32_t imm, bool is64) {
    EmitRex(is64, 0, 0, base);
    if (imm >= -128 && imm <= 127) {
        Emit8(0x83);
        EmitMemBaseDisp(5, base, disp);
        Emit8(static_cast<uint8_t>(imm));
    } else {
        Emit8(0x81);
        EmitMemBaseDisp(5, base, disp);
        Emit32(static_cast<uint32_t>(imm));
    }
}

void X64Emitter::Lea(Reg dst, Reg base, int32_t disp, bool is64) {
    GprWrite write{*this, dst};
    EmitRex(is64, dst, 0, base);
    Emit8(0x8D);
    EmitMemBaseDisp(dst, base, disp);
}

void X64Emitter::LeaIndexedScale(Reg dst, Reg base, Reg idx, uint8_t scale_pow2, int32_t disp, bool is64) {
    GprWrite write{*this, dst};
    EmitRex(is64, dst, idx, base);
    Emit8(0x8D);
    const uint8_t b = base & 7u;
    if (disp == 0 && b != 5) {
        EmitModRM(0, dst, 4);
        EmitSIB(scale_pow2 & 3u, idx, base);
    } else if (disp >= -128 && disp <= 127) {
        EmitModRM(1, dst, 4);
        EmitSIB(scale_pow2 & 3u, idx, base);
        Emit8(static_cast<uint8_t>(disp));
    } else {
        EmitModRM(2, dst, 4);
        EmitSIB(scale_pow2 & 3u, idx, base);
        Emit32(static_cast<uint32_t>(disp));
    }
}

void X64Emitter::CmpRipRelImm8(int32_t rel32, uint8_t imm8) {
    Emit8(0x83);
    Emit8(0x3D);
    Emit32(static_cast<uint32_t>(rel32));
    Emit8(imm8);
}

void X64Emitter::TestRipRelImm8(int32_t rel32, uint8_t imm8) {
    Emit8(0xF6);
    Emit8(0x05);
    Emit32(static_cast<uint32_t>(rel32));
    Emit8(imm8);
}

// --- Memory [base + idx + disp32] ---

void X64Emitter::LoadIndexed64(Reg dst, Reg base, Reg idx, int32_t disp) {
    GprWrite write{*this, dst};
    EmitRex(true, dst, idx, base);
    Emit8(0x8B);
    EmitMemIndexed(dst, base, idx, disp);
}

void X64Emitter::LoadIndexed32(Reg dst, Reg base, Reg idx, int32_t disp) {
    GprWrite write{*this, dst};
    EmitRex(false, dst, idx, base);
    Emit8(0x8B);
    EmitMemIndexed(dst, base, idx, disp);
}

void X64Emitter::LoadIndexed16Zx(Reg dst, Reg base, Reg idx, int32_t disp) {
    GprWrite write{*this, dst};
    EmitRex(false, dst, idx, base);
    Emit8(0x0F); Emit8(0xB7);
    EmitMemIndexed(dst, base, idx, disp);
}

void X64Emitter::LoadIndexed8Zx(Reg dst, Reg base, Reg idx, int32_t disp) {
    GprWrite write{*this, dst};
    EmitRex(false, dst, idx, base);
    Emit8(0x0F); Emit8(0xB6);
    EmitMemIndexed(dst, base, idx, disp);
}

void X64Emitter::LoadIndexed32Sx64(Reg dst, Reg base, Reg idx, int32_t disp) {
    GprWrite write{*this, dst};
    EmitRex(true, dst, idx, base);
    Emit8(0x63);
    EmitMemIndexed(dst, base, idx, disp);
}

void X64Emitter::LoadIndexed16Sx64(Reg dst, Reg base, Reg idx, int32_t disp) {
    GprWrite write{*this, dst};
    EmitRex(true, dst, idx, base);
    Emit8(0x0F); Emit8(0xBF);
    EmitMemIndexed(dst, base, idx, disp);
}

void X64Emitter::LoadIndexed8Sx64(Reg dst, Reg base, Reg idx, int32_t disp) {
    GprWrite write{*this, dst};
    EmitRex(true, dst, idx, base);
    Emit8(0x0F); Emit8(0xBE);
    EmitMemIndexed(dst, base, idx, disp);
}

void X64Emitter::Bswap(Reg dst, bool is64) {
    EmitRex(is64, 0, 0, dst);
    Emit8(0x0F);
    Emit8(static_cast<uint8_t>(0xC8u + (dst & 7u)));
}

void X64Emitter::Lzcnt(Reg dst, Reg src, bool is64) {
    Emit8(0xF3);
    EmitRex(is64, dst, 0, src);
    Emit8(0x0F); Emit8(0xBD);
    EmitModRM(3, dst, src);
}

void X64Emitter::StoreIndexed64(Reg base, Reg idx, int32_t disp, Reg src) {
    GuestStore store{*this, base};
    EmitRex(true, src, idx, base);
    Emit8(0x89);
    EmitMemIndexed(src, base, idx, disp);
}

void X64Emitter::StoreIndexed32(Reg base, Reg idx, int32_t disp, Reg src) {
    GuestStore store{*this, base};
    EmitRex(false, src, idx, base);
    Emit8(0x89);
    EmitMemIndexed(src, base, idx, disp);
}

void X64Emitter::StoreIndexed16(Reg base, Reg idx, int32_t disp, Reg src) {
    GuestStore store{*this, base};
    Emit8(0x66);
    EmitRex(false, src, idx, base);
    Emit8(0x89);
    EmitMemIndexed(src, base, idx, disp);
}

void X64Emitter::StoreIndexed8(Reg base, Reg idx, int32_t disp, Reg src) {
    GuestStore store{*this, base};
    EmitRex(false, src, idx, base, src >= 4);
    Emit8(0x88);
    EmitMemIndexed(src, base, idx, disp);
}

void X64Emitter::StoreImm8Indexed(Reg base, Reg idx, int32_t disp, uint8_t imm) {
    EmitRex(false, 0, idx, base);
    Emit8(0xC6);
    EmitMemIndexed(0, base, idx, disp);
    Emit8(imm);
}

void X64Emitter::CmpMem8IndexedImm(Reg base, Reg idx, int32_t disp, uint8_t imm) {
    EmitRex(false, 0, idx, base);
    Emit8(0x80);
    EmitMemIndexed(7, base, idx, disp);
    Emit8(imm);
}

void X64Emitter::LockCmpxchgIndexed(Reg base, Reg idx, Reg src, bool is64) {
    Emit8(0xF0);
    EmitRex(is64, src, idx, base);
    Emit8(0x0F); Emit8(0xB1);
    EmitMemIndexed(src, base, idx, 0);
}

void X64Emitter::LockCmpxchgIndexed16(Reg base, Reg idx, Reg src) {
    Emit8(0x66); Emit8(0xF0);
    EmitRex(false, src, idx, base);
    Emit8(0x0F); Emit8(0xB1);
    EmitMemIndexed(src, base, idx, 0);
}

void X64Emitter::LockCmpxchgIndexed8(Reg base, Reg idx, Reg src) {
    Emit8(0xF0);
    EmitRex(false, src, idx, base, src >= 4);
    Emit8(0x0F); Emit8(0xB0);
    EmitMemIndexed(src, base, idx, 0);
}

void X64Emitter::LockCmpxchg16bIndexed(Reg base, Reg idx) {
    Emit8(0xF0);
    EmitRex(true, 0, idx, base);
    Emit8(0x0F); Emit8(0xC7);
    EmitMemIndexed(1, base, idx, 0); // /1 = CMPXCHG16B
}

// --- Stack & Control Flow ---

void X64Emitter::Push(Reg r) {
    if (r >= 8) Emit8(0x41);
    Emit8(static_cast<uint8_t>(0x50u + (r & 7u)));
}

void X64Emitter::Pop(Reg r) {
    if (r >= 8) Emit8(0x41);
    Emit8(static_cast<uint8_t>(0x58u + (r & 7u)));
}

void X64Emitter::Ret() { Emit8(0xC3); }

void X64Emitter::RetImm16(uint16_t imm) {
    Emit8(0xC2);
    Emit8(static_cast<uint8_t>(imm & 0xFFu));
    Emit8(static_cast<uint8_t>((imm >> 8) & 0xFFu));
}

void X64Emitter::JmpReg(Reg r) {
    if (r >= 8) Emit8(0x41);
    Emit8(0xFF); EmitModRM(3, 4, r);
}

void X64Emitter::CallReg(Reg r) {
    if (r >= 8) Emit8(0x41);
    Emit8(0xFF); EmitModRM(3, 2, r);
}

size_t X64Emitter::CallRel32Placeholder() {
    Emit8(0xE8);
    const size_t off = Size();
    Emit32(0);
    return off;
}

void X64Emitter::CallRel32Imm(int32_t rel) {
    Emit8(0xE8);
    Emit32(static_cast<uint32_t>(rel));
}

size_t X64Emitter::JmpRel32Placeholder() {
    Emit8(0xE9);
    const size_t off = Size();
    Emit32(0);
    return off;
}

size_t X64Emitter::JccRel32Placeholder(Cc cc) {
    Emit8(0x0F);
    Emit8(static_cast<uint8_t>(0x80u | cc));
    const size_t off = Size();
    Emit32(0);
    return off;
}

size_t X64Emitter::JccRel8Placeholder(Cc cc) {
    Emit8(static_cast<uint8_t>(0x70u | cc));
    const size_t off = Size();
    Emit8(0);
    return off;
}

size_t X64Emitter::JmpRel8Placeholder() {
    Emit8(0xEB);
    const size_t off = Size();
    Emit8(0);
    return off;
}

void X64Emitter::PatchRel32(size_t patch_offset, size_t target_offset) {
    ForgetGpr();
    const int32_t rel = static_cast<int32_t>(target_offset) - static_cast<int32_t>(patch_offset + 4);
    std::memcpy(start_ + patch_offset, &rel, 4);
}

void X64Emitter::PatchRel8(size_t patch_offset, size_t target_offset) {
    ForgetGpr();
    const int32_t rel = static_cast<int32_t>(target_offset) - static_cast<int32_t>(patch_offset + 1);
    start_[patch_offset] = static_cast<uint8_t>(static_cast<int8_t>(rel));
}

void X64Emitter::JmpRel32To(size_t target_offset) {
    const size_t patch = JmpRel32Placeholder();
    PatchRel32(patch, target_offset);
}

void X64Emitter::JmpRel32Imm(int32_t rel) {
    Emit8(0xE9);
    Emit32(static_cast<uint32_t>(rel));
}

// --- System ---

void X64Emitter::Rdtsc() { Emit8(0x0F); Emit8(0x31); }
void X64Emitter::Pause() { Emit8(0xF3); Emit8(0x90); }
// Zen 2 full Store-Load memory barrier: LOCK OR byte ptr [RSP], 0 (~3x faster than MFENCE,
// which serializes the pipeline on AMD Zen 2). Only used at standalone A64 DMB/DSB/STLR sites.
void X64Emitter::Mfence() { Emit8(0xF0); Emit8(0x80); Emit8(0x0C); Emit8(0x24); Emit8(0x00); }
void X64Emitter::Nop() { Emit8(0x90); }

// --- SSE / NEON ---

void X64Emitter::MovdquLoad(Xmm dst, Reg base, int32_t disp) {
    Emit8(0xF3);
    EmitRex(false, dst, 0, base);
    Emit8(0x0F); Emit8(0x6F);
    EmitMemBaseDisp(dst, base, disp);
}

void X64Emitter::MovdquStore(Reg base, int32_t disp, Xmm src) {
    Emit8(0xF3);
    EmitRex(false, src, 0, base);
    Emit8(0x0F); Emit8(0x7F);
    EmitMemBaseDisp(src, base, disp);
}

void X64Emitter::MovdquLoadIndexed(Xmm dst, Reg base, Reg idx, int32_t disp) {
    Emit8(0xF3);
    EmitRex(false, dst, idx, base);
    Emit8(0x0F); Emit8(0x6F);
    EmitMemIndexed(dst, base, idx, disp);
}

void X64Emitter::MovdquStoreIndexed(Reg base, Reg idx, int32_t disp, Xmm src) {
    GuestStore store{*this, base};
    Emit8(0xF3);
    EmitRex(false, src, idx, base);
    Emit8(0x0F); Emit8(0x7F);
    EmitMemIndexed(src, base, idx, disp);
}

void X64Emitter::MovssLoad(Xmm dst, Reg base, int32_t disp) {
    Emit8(0xF3);
    EmitRex(false, dst, 0, base);
    Emit8(0x0F); Emit8(0x10);
    EmitMemBaseDisp(dst, base, disp);
}

void X64Emitter::MovsdLoad(Xmm dst, Reg base, int32_t disp) {
    Emit8(0xF2);
    EmitRex(false, dst, 0, base);
    Emit8(0x0F); Emit8(0x10);
    EmitMemBaseDisp(dst, base, disp);
}

void X64Emitter::MovssLoadIndexed(Xmm dst, Reg base, Reg idx, int32_t disp) {
    Emit8(0xF3);
    EmitRex(false, dst, idx, base);
    Emit8(0x0F); Emit8(0x10);
    EmitMemIndexed(dst, base, idx, disp);
}

void X64Emitter::MovssStoreIndexed(Reg base, Reg idx, int32_t disp, Xmm src) {
    GuestStore store{*this, base};
    Emit8(0xF3);
    EmitRex(false, src, idx, base);
    Emit8(0x0F); Emit8(0x11);
    EmitMemIndexed(src, base, idx, disp);
}

void X64Emitter::MovsdLoadIndexed(Xmm dst, Reg base, Reg idx, int32_t disp) {
    Emit8(0xF2);
    EmitRex(false, dst, idx, base);
    Emit8(0x0F); Emit8(0x10);
    EmitMemIndexed(dst, base, idx, disp);
}

void X64Emitter::MovsdStoreIndexed(Reg base, Reg idx, int32_t disp, Xmm src) {
    GuestStore store{*this, base};
    Emit8(0xF2);
    EmitRex(false, src, idx, base);
    Emit8(0x0F); Emit8(0x11);
    EmitMemIndexed(src, base, idx, disp);
}

void X64Emitter::MovddupLoad(Xmm dst, Reg base, int32_t disp) {
    Emit8(0xF2);
    EmitRex(false, dst, 0, base);
    Emit8(0x0F); Emit8(0x12);
    EmitMemBaseDisp(dst, base, disp);
}

void X64Emitter::Movdqa(Xmm dst, Xmm src) {
    if (dst == src) return;
    Emit8(0x66);
    EmitRex(false, dst, 0, src);
    Emit8(0x0F); Emit8(0x6F);
    EmitModRM(3, dst, src);
}

void X64Emitter::MovqXmm(Xmm dst, Xmm src) {
    Emit8(0xF3);
    EmitRex(false, dst, 0, src);
    Emit8(0x0F); Emit8(0x7E);
    EmitModRM(3, dst, src);
}

void X64Emitter::MovssReg(Xmm dst, Xmm src) {
    Emit8(0xF3);
    EmitRex(false, dst, 0, src);
    Emit8(0x0F); Emit8(0x10);
    EmitModRM(3, dst, src);
}

void X64Emitter::MovsdReg(Xmm dst, Xmm src) {
    Emit8(0xF2);
    EmitRex(false, dst, 0, src);
    Emit8(0x0F); Emit8(0x10);
    EmitModRM(3, dst, src);
}

void X64Emitter::Xorps(Xmm dst, Xmm src) { EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x57); EmitModRM(3, dst, src); }
void X64Emitter::Andps(Xmm dst, Xmm src) { EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x54); EmitModRM(3, dst, src); }
void X64Emitter::Shufps(Xmm dst, Xmm src, uint8_t imm8) { EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0xC6); EmitModRM(3, dst, src); Emit8(imm8); }
void X64Emitter::Pshufd(Xmm dst, Xmm src, uint8_t imm8) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x70); EmitModRM(3, dst, src); Emit8(imm8); }
void X64Emitter::Pshuflw(Xmm dst, Xmm src, uint8_t imm8) { Emit8(0xF2); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x70); EmitModRM(3, dst, src); Emit8(imm8); }
void X64Emitter::Pshufhw(Xmm dst, Xmm src, uint8_t imm8) { Emit8(0xF3); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x70); EmitModRM(3, dst, src); Emit8(imm8); }
void X64Emitter::Psrldq(Xmm dst, uint8_t imm8) { Emit8(0x66); EmitRex(false, 0, 0, dst); Emit8(0x0F); Emit8(0x73); EmitModRM(3, 3, dst); Emit8(imm8); }
void X64Emitter::Punpcklbw(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x60); EmitModRM(3, dst, src); }
void X64Emitter::Punpckhbw(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x68); EmitModRM(3, dst, src); }
void X64Emitter::Punpcklwd(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x61); EmitModRM(3, dst, src); }
void X64Emitter::Punpckhwd(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x69); EmitModRM(3, dst, src); }
void X64Emitter::Punpckldq(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x62); EmitModRM(3, dst, src); }
void X64Emitter::Punpckhdq(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x6A); EmitModRM(3, dst, src); }
void X64Emitter::Punpcklqdq(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x6C); EmitModRM(3, dst, src); }
void X64Emitter::Punpckhqdq(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x6D); EmitModRM(3, dst, src); }
void X64Emitter::Packsswb(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x63); EmitModRM(3, dst, src); }
void X64Emitter::Packuswb(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x67); EmitModRM(3, dst, src); }
void X64Emitter::Packssdw(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x6B); EmitModRM(3, dst, src); }
void X64Emitter::Packusdw(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x38); Emit8(0x2B); EmitModRM(3, dst, src); }
void X64Emitter::Pmovzxbw(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x38); Emit8(0x30); EmitModRM(3, dst, src); }
void X64Emitter::Pmovzxwd(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x38); Emit8(0x33); EmitModRM(3, dst, src); }
void X64Emitter::Pmovzxdq(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x38); Emit8(0x35); EmitModRM(3, dst, src); }
void X64Emitter::Pmovsxbw(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x38); Emit8(0x20); EmitModRM(3, dst, src); }
void X64Emitter::Pmovsxwd(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x38); Emit8(0x23); EmitModRM(3, dst, src); }
void X64Emitter::Pmovsxdq(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x38); Emit8(0x25); EmitModRM(3, dst, src); }
void X64Emitter::Crc32(Reg dst, Reg src, uint32_t size_bytes) {
    if (size_bytes == 2u) Emit8(0x66);
    Emit8(0xF2);
    if (size_bytes == 8u) {
        EmitRex(true, dst, 0, src);
    } else if (dst >= 8 || src >= 8 || (size_bytes == 1u && src >= 4)) {
        Emit8(static_cast<uint8_t>(0x40u | ((dst >> 3) << 2) | (src >> 3)));
    }
    Emit8(0x0F); Emit8(0x38);
    Emit8(size_bytes == 1u ? 0xF0u : 0xF1u);
    EmitModRM(3, dst, src);
}
void X64Emitter::Palignr(Xmm dst, Xmm src, uint8_t imm8) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x3A); Emit8(0x0F); EmitModRM(3, dst, src); Emit8(imm8); }
void X64Emitter::Pshufb(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x38); Emit8(0x00); EmitModRM(3, dst, src); }
void X64Emitter::Paddusb(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0xDC); EmitModRM(3, dst, src); }
void X64Emitter::Paddusw(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0xDD); EmitModRM(3, dst, src); }
void X64Emitter::Paddsb(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0xEC); EmitModRM(3, dst, src); }
void X64Emitter::Paddsw(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0xED); EmitModRM(3, dst, src); }
void X64Emitter::Psubusb(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0xD8); EmitModRM(3, dst, src); }
void X64Emitter::Psubusw(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0xD9); EmitModRM(3, dst, src); }
void X64Emitter::Psubsb(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0xE8); EmitModRM(3, dst, src); }
void X64Emitter::Psubsw(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0xE9); EmitModRM(3, dst, src); }
void X64Emitter::Pavgb(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0xE0); EmitModRM(3, dst, src); }
void X64Emitter::Pavgw(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0xE3); EmitModRM(3, dst, src); }
void X64Emitter::Paddb(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0xFC); EmitModRM(3, dst, src); }
void X64Emitter::Paddw(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0xFD); EmitModRM(3, dst, src); }
void X64Emitter::Paddd(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0xFE); EmitModRM(3, dst, src); }
void X64Emitter::Paddq(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0xD4); EmitModRM(3, dst, src); }
void X64Emitter::Psubb(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0xF8); EmitModRM(3, dst, src); }
void X64Emitter::Psubw(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0xF9); EmitModRM(3, dst, src); }
void X64Emitter::Psubd(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0xFA); EmitModRM(3, dst, src); }
void X64Emitter::Psubq(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0xFB); EmitModRM(3, dst, src); }
void X64Emitter::Pcmpeqb(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x74); EmitModRM(3, dst, src); }
void X64Emitter::Pcmpeqw(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x75); EmitModRM(3, dst, src); }
void X64Emitter::Pcmpeqd(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x76); EmitModRM(3, dst, src); }
void X64Emitter::Pcmpeqq(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x38); Emit8(0x29); EmitModRM(3, dst, src); }
void X64Emitter::Pcmpgtb(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x64); EmitModRM(3, dst, src); }
void X64Emitter::Pcmpgtw(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x65); EmitModRM(3, dst, src); }
void X64Emitter::Pcmpgtd(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x66); EmitModRM(3, dst, src); }
void X64Emitter::Pmullw(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0xD5); EmitModRM(3, dst, src); }
void X64Emitter::Pmulld(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x38); Emit8(0x40); EmitModRM(3, dst, src); }
void X64Emitter::Pmaxsb(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x38); Emit8(0x3C); EmitModRM(3, dst, src); }
void X64Emitter::Pminsb(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x38); Emit8(0x38); EmitModRM(3, dst, src); }
void X64Emitter::Pmaxub(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0xDE); EmitModRM(3, dst, src); }
void X64Emitter::Pminub(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0xDA); EmitModRM(3, dst, src); }
void X64Emitter::Pmaxsw(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0xEE); EmitModRM(3, dst, src); }
void X64Emitter::Pminsw(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0xEA); EmitModRM(3, dst, src); }
void X64Emitter::Pmaxuw(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x38); Emit8(0x3E); EmitModRM(3, dst, src); }
void X64Emitter::Pminuw(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x38); Emit8(0x3A); EmitModRM(3, dst, src); }
void X64Emitter::Pmaxsd(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x38); Emit8(0x3D); EmitModRM(3, dst, src); }
void X64Emitter::Pminsd(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x38); Emit8(0x39); EmitModRM(3, dst, src); }
void X64Emitter::Pmaxud(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x38); Emit8(0x3F); EmitModRM(3, dst, src); }
void X64Emitter::Pminud(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x38); Emit8(0x3B); EmitModRM(3, dst, src); }
void X64Emitter::Por(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0xEB); EmitModRM(3, dst, src); }
void X64Emitter::Pand(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0xDB); EmitModRM(3, dst, src); }
void X64Emitter::Pandn(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0xDF); EmitModRM(3, dst, src); }
void X64Emitter::Pxor(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0xEF); EmitModRM(3, dst, src); }
void X64Emitter::Psllw(Xmm dst, uint8_t imm8) { Emit8(0x66); EmitRex(false, 0, 0, dst); Emit8(0x0F); Emit8(0x71); EmitModRM(3, 6, dst); Emit8(imm8); }
void X64Emitter::Pslld(Xmm dst, uint8_t imm8) { Emit8(0x66); EmitRex(false, 0, 0, dst); Emit8(0x0F); Emit8(0x72); EmitModRM(3, 6, dst); Emit8(imm8); }
void X64Emitter::Psllq(Xmm dst, uint8_t imm8) { Emit8(0x66); EmitRex(false, 0, 0, dst); Emit8(0x0F); Emit8(0x73); EmitModRM(3, 6, dst); Emit8(imm8); }
void X64Emitter::Psrlw(Xmm dst, uint8_t imm8) { Emit8(0x66); EmitRex(false, 0, 0, dst); Emit8(0x0F); Emit8(0x71); EmitModRM(3, 2, dst); Emit8(imm8); }
void X64Emitter::Psrld(Xmm dst, uint8_t imm8) { Emit8(0x66); EmitRex(false, 0, 0, dst); Emit8(0x0F); Emit8(0x72); EmitModRM(3, 2, dst); Emit8(imm8); }
void X64Emitter::Psrlq(Xmm dst, uint8_t imm8) { Emit8(0x66); EmitRex(false, 0, 0, dst); Emit8(0x0F); Emit8(0x73); EmitModRM(3, 2, dst); Emit8(imm8); }
void X64Emitter::Psraw(Xmm dst, uint8_t imm8) { Emit8(0x66); EmitRex(false, 0, 0, dst); Emit8(0x0F); Emit8(0x71); EmitModRM(3, 4, dst); Emit8(imm8); }
void X64Emitter::Psrad(Xmm dst, uint8_t imm8) { Emit8(0x66); EmitRex(false, 0, 0, dst); Emit8(0x0F); Emit8(0x72); EmitModRM(3, 4, dst); Emit8(imm8); }
void X64Emitter::Pabsb(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x38); Emit8(0x1C); EmitModRM(3, dst, src); }
void X64Emitter::Pabsw(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x38); Emit8(0x1D); EmitModRM(3, dst, src); }
void X64Emitter::Pabsd(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x38); Emit8(0x1E); EmitModRM(3, dst, src); }
void X64Emitter::Addps(Xmm dst, Xmm src) { EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x58); EmitModRM(3, dst, src); }
void X64Emitter::Subps(Xmm dst, Xmm src) { EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x5C); EmitModRM(3, dst, src); }
void X64Emitter::Mulps(Xmm dst, Xmm src) { EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x59); EmitModRM(3, dst, src); }
void X64Emitter::Divps(Xmm dst, Xmm src) { EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x5E); EmitModRM(3, dst, src); }
void X64Emitter::Minps(Xmm dst, Xmm src) { EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x5D); EmitModRM(3, dst, src); }
void X64Emitter::Maxps(Xmm dst, Xmm src) { EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x5F); EmitModRM(3, dst, src); }
void X64Emitter::Sqrtps(Xmm dst, Xmm src) { EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x51); EmitModRM(3, dst, src); }
void X64Emitter::Haddps(Xmm dst, Xmm src) { Emit8(0xF2); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x7C); EmitModRM(3, dst, src); }
void X64Emitter::Cmpps(Xmm dst, Xmm src, uint8_t imm8) { EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0xC2); EmitModRM(3, dst, src); Emit8(imm8); }
void X64Emitter::Cvtdq2ps(Xmm dst, Xmm src) { EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x5B); EmitModRM(3, dst, src); }
void X64Emitter::Cvttps2dq(Xmm dst, Xmm src) { Emit8(0xF3); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x5B); EmitModRM(3, dst, src); }
void X64Emitter::Addpd(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x58); EmitModRM(3, dst, src); }
void X64Emitter::Subpd(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x5C); EmitModRM(3, dst, src); }
void X64Emitter::Mulpd(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x59); EmitModRM(3, dst, src); }
void X64Emitter::Divpd(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x5E); EmitModRM(3, dst, src); }
void X64Emitter::Sqrtpd(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x51); EmitModRM(3, dst, src); }

void X64Emitter::Addss(Xmm dst, Xmm src) { Emit8(0xF3); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x58); EmitModRM(3, dst, src); }
void X64Emitter::Subss(Xmm dst, Xmm src) { Emit8(0xF3); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x5C); EmitModRM(3, dst, src); }
void X64Emitter::Mulss(Xmm dst, Xmm src) { Emit8(0xF3); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x59); EmitModRM(3, dst, src); }
void X64Emitter::Divss(Xmm dst, Xmm src) { Emit8(0xF3); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x5E); EmitModRM(3, dst, src); }
void X64Emitter::Addsd(Xmm dst, Xmm src) { Emit8(0xF2); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x58); EmitModRM(3, dst, src); }
void X64Emitter::Subsd(Xmm dst, Xmm src) { Emit8(0xF2); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x5C); EmitModRM(3, dst, src); }
void X64Emitter::Mulsd(Xmm dst, Xmm src) { Emit8(0xF2); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x59); EmitModRM(3, dst, src); }
void X64Emitter::Divsd(Xmm dst, Xmm src) { Emit8(0xF2); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x5E); EmitModRM(3, dst, src); }
void X64Emitter::Sqrtss(Xmm dst, Xmm src) { Emit8(0xF3); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x51); EmitModRM(3, dst, src); }
void X64Emitter::Sqrtsd(Xmm dst, Xmm src) { Emit8(0xF2); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x51); EmitModRM(3, dst, src); }
void X64Emitter::Minss(Xmm dst, Xmm src) { Emit8(0xF3); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x5D); EmitModRM(3, dst, src); }
void X64Emitter::Maxss(Xmm dst, Xmm src) { Emit8(0xF3); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x5F); EmitModRM(3, dst, src); }
void X64Emitter::Minsd(Xmm dst, Xmm src) { Emit8(0xF2); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x5D); EmitModRM(3, dst, src); }
void X64Emitter::Maxsd(Xmm dst, Xmm src) { Emit8(0xF2); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x5F); EmitModRM(3, dst, src); }
void X64Emitter::Cvtss2sd(Xmm dst, Xmm src) { Emit8(0xF3); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x5A); EmitModRM(3, dst, src); }
void X64Emitter::Cvtsd2ss(Xmm dst, Xmm src) { Emit8(0xF2); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x5A); EmitModRM(3, dst, src); }
void X64Emitter::Roundps(Xmm dst, Xmm src, uint8_t mode) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x3A); Emit8(0x08); EmitModRM(3, dst, src); Emit8(mode); }
void X64Emitter::Roundpd(Xmm dst, Xmm src, uint8_t mode) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x3A); Emit8(0x09); EmitModRM(3, dst, src); Emit8(mode); }
void X64Emitter::Roundss(Xmm dst, Xmm src, uint8_t mode) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x3A); Emit8(0x0A); EmitModRM(3, dst, src); Emit8(mode); }
void X64Emitter::Roundsd(Xmm dst, Xmm src, uint8_t mode) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x3A); Emit8(0x0B); EmitModRM(3, dst, src); Emit8(mode); }
void X64Emitter::Ucomiss(Xmm lhs, Xmm rhs) { EmitRex(false, lhs, 0, rhs); Emit8(0x0F); Emit8(0x2E); EmitModRM(3, lhs, rhs); }
void X64Emitter::Ucomisd(Xmm lhs, Xmm rhs) { Emit8(0x66); EmitRex(false, lhs, 0, rhs); Emit8(0x0F); Emit8(0x2E); EmitModRM(3, lhs, rhs); }
void X64Emitter::Cvtsi2ss(Xmm dst, Reg src, bool is64) { Emit8(0xF3); EmitRex(is64, dst, 0, src); Emit8(0x0F); Emit8(0x2A); EmitModRM(3, dst, src); }
void X64Emitter::Cvtsi2sd(Xmm dst, Reg src, bool is64) { Emit8(0xF2); EmitRex(is64, dst, 0, src); Emit8(0x0F); Emit8(0x2A); EmitModRM(3, dst, src); }
void X64Emitter::Cvttss2si(Reg dst, Xmm src, bool is64) { Emit8(0xF3); EmitRex(is64, dst, 0, src); Emit8(0x0F); Emit8(0x2C); EmitModRM(3, dst, src); }
void X64Emitter::Cvttsd2si(Reg dst, Xmm src, bool is64) { Emit8(0xF2); EmitRex(is64, dst, 0, src); Emit8(0x0F); Emit8(0x2C); EmitModRM(3, dst, src); }
void X64Emitter::MovGprToXmm(Xmm dst, Reg src, bool is64) { Emit8(0x66); EmitRex(is64, dst, 0, src); Emit8(0x0F); Emit8(0x6E); EmitModRM(3, dst, src); }
void X64Emitter::MovXmmToGpr(Reg dst, Xmm src, bool is64) { Emit8(0x66); EmitRex(is64, src, 0, dst); Emit8(0x0F); Emit8(0x7E); EmitModRM(3, src, dst); }
void X64Emitter::Movmskps(Reg dst, Xmm src) { EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x50); EmitModRM(3, dst, src); }

static inline uint8_t Vex0F38Rxb(Xmm dst, Xmm src2) {
    return static_cast<uint8_t>(0xE2u ^ ((dst >= 8 ? 0x80u : 0u) | (src2 >= 8 ? 0x20u : 0u)));
}

void X64Emitter::Vfmadd231ps(Xmm dst, Xmm src1, Xmm src2) {
    Emit8(0xC4);
    Emit8(Vex0F38Rxb(dst, src2));
    Emit8(static_cast<uint8_t>(((~src1 & 0xFu) << 3) | 0x01u)); // W=0, L=0, pp=01
    Emit8(0xB8);
    EmitModRM(3, dst, src2);
}

void X64Emitter::Vfnmadd231ps(Xmm dst, Xmm src1, Xmm src2) {
    Emit8(0xC4); Emit8(Vex0F38Rxb(dst, src2));
    Emit8(static_cast<uint8_t>(((~src1 & 0xFu) << 3) | 0x01u));
    Emit8(0xBC); EmitModRM(3, dst, src2);
}

void X64Emitter::Vfmadd231pd(Xmm dst, Xmm src1, Xmm src2) {
    Emit8(0xC4); Emit8(Vex0F38Rxb(dst, src2));
    Emit8(static_cast<uint8_t>(0x80u | ((~src1 & 0xFu) << 3) | 0x01u));
    Emit8(0xB8); EmitModRM(3, dst, src2);
}

void X64Emitter::Vfnmadd231pd(Xmm dst, Xmm src1, Xmm src2) {
    Emit8(0xC4); Emit8(Vex0F38Rxb(dst, src2));
    Emit8(static_cast<uint8_t>(0x80u | ((~src1 & 0xFu) << 3) | 0x01u));
    Emit8(0xBC); EmitModRM(3, dst, src2);
}

void X64Emitter::Vfmadd231ss(Xmm dst, Xmm src1, Xmm src2) {
    Emit8(0xC4); Emit8(Vex0F38Rxb(dst, src2));
    Emit8(static_cast<uint8_t>(((~src1 & 0xFu) << 3) | 0x01u));
    Emit8(0xB9); EmitModRM(3, dst, src2);
}

void X64Emitter::Vfnmadd231ss(Xmm dst, Xmm src1, Xmm src2) {
    Emit8(0xC4); Emit8(Vex0F38Rxb(dst, src2));
    Emit8(static_cast<uint8_t>(((~src1 & 0xFu) << 3) | 0x01u));
    Emit8(0xBD); EmitModRM(3, dst, src2);
}

void X64Emitter::Vfmsub231ss(Xmm dst, Xmm src1, Xmm src2) {
    Emit8(0xC4); Emit8(Vex0F38Rxb(dst, src2));
    Emit8(static_cast<uint8_t>(((~src1 & 0xFu) << 3) | 0x01u));
    Emit8(0xBB); EmitModRM(3, dst, src2);
}

void X64Emitter::Vfnmsub231ss(Xmm dst, Xmm src1, Xmm src2) {
    Emit8(0xC4); Emit8(Vex0F38Rxb(dst, src2));
    Emit8(static_cast<uint8_t>(((~src1 & 0xFu) << 3) | 0x01u));
    Emit8(0xBF); EmitModRM(3, dst, src2);
}

void X64Emitter::Vfmadd231sd(Xmm dst, Xmm src1, Xmm src2) {
    Emit8(0xC4); Emit8(Vex0F38Rxb(dst, src2));
    Emit8(static_cast<uint8_t>(0x80u | ((~src1 & 0xFu) << 3) | 0x01u));
    Emit8(0xB9); EmitModRM(3, dst, src2);
}

void X64Emitter::Vfnmadd231sd(Xmm dst, Xmm src1, Xmm src2) {
    Emit8(0xC4); Emit8(Vex0F38Rxb(dst, src2));
    Emit8(static_cast<uint8_t>(0x80u | ((~src1 & 0xFu) << 3) | 0x01u));
    Emit8(0xBD); EmitModRM(3, dst, src2);
}

void X64Emitter::Vfmsub231sd(Xmm dst, Xmm src1, Xmm src2) {
    Emit8(0xC4); Emit8(Vex0F38Rxb(dst, src2));
    Emit8(static_cast<uint8_t>(0x80u | ((~src1 & 0xFu) << 3) | 0x01u));
    Emit8(0xBB); EmitModRM(3, dst, src2);
}

void X64Emitter::Vfnmsub231sd(Xmm dst, Xmm src1, Xmm src2) {
    Emit8(0xC4); Emit8(Vex0F38Rxb(dst, src2));
    Emit8(static_cast<uint8_t>(0x80u | ((~src1 & 0xFu) << 3) | 0x01u));
    Emit8(0xBF); EmitModRM(3, dst, src2);
}

void X64Emitter::Pmuludq(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0xF4); EmitModRM(3, dst, src); }
void X64Emitter::Pmuldq(Xmm dst, Xmm src) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x38); Emit8(0x28); EmitModRM(3, dst, src); }

void X64Emitter::Vpsllvd(Xmm dst, Xmm src, Xmm cnt) {
    Emit8(0xC4); Emit8(Vex0F38Rxb(dst, cnt));
    Emit8(static_cast<uint8_t>(((~src & 0xFu) << 3) | 0x01u)); // W=0, L=0, pp=66
    Emit8(0x47); EmitModRM(3, dst, cnt);
}

void X64Emitter::Vpsrlvd(Xmm dst, Xmm src, Xmm cnt) {
    Emit8(0xC4); Emit8(Vex0F38Rxb(dst, cnt));
    Emit8(static_cast<uint8_t>(((~src & 0xFu) << 3) | 0x01u)); // W=0, L=0, pp=66
    Emit8(0x45); EmitModRM(3, dst, cnt);
}

void X64Emitter::Vpsravd(Xmm dst, Xmm src, Xmm cnt) {
    Emit8(0xC4); Emit8(Vex0F38Rxb(dst, cnt));
    Emit8(static_cast<uint8_t>(((~src & 0xFu) << 3) | 0x01u)); // W=0, L=0, pp=66
    Emit8(0x46); EmitModRM(3, dst, cnt);
}

static inline uint8_t Vex0FRxb(Xmm dst, Xmm src2) {
    return static_cast<uint8_t>(0xE1u ^ ((dst >= 8 ? 0x80u : 0u) | (src2 >= 8 ? 0x20u : 0u)));
}
static inline uint8_t Vex0F3ARxb(Xmm dst, Xmm src2) {
    return static_cast<uint8_t>(0xE3u ^ ((dst >= 8 ? 0x80u : 0u) | (src2 >= 8 ? 0x20u : 0u)));
}
void X64Emitter::Vaddps(Xmm dst, Xmm src1, Xmm src2) { Emit8(0xC4); Emit8(Vex0FRxb(dst, src2)); Emit8(static_cast<uint8_t>((~src1 & 0xFu) << 3)); Emit8(0x58); EmitModRM(3, dst, src2); }
void X64Emitter::Vsubps(Xmm dst, Xmm src1, Xmm src2) { Emit8(0xC4); Emit8(Vex0FRxb(dst, src2)); Emit8(static_cast<uint8_t>((~src1 & 0xFu) << 3)); Emit8(0x5C); EmitModRM(3, dst, src2); }
void X64Emitter::Vmulps(Xmm dst, Xmm src1, Xmm src2) { Emit8(0xC4); Emit8(Vex0FRxb(dst, src2)); Emit8(static_cast<uint8_t>((~src1 & 0xFu) << 3)); Emit8(0x59); EmitModRM(3, dst, src2); }
void X64Emitter::Vdivps(Xmm dst, Xmm src1, Xmm src2) { Emit8(0xC4); Emit8(Vex0FRxb(dst, src2)); Emit8(static_cast<uint8_t>((~src1 & 0xFu) << 3)); Emit8(0x5E); EmitModRM(3, dst, src2); }
void X64Emitter::Vaddpd(Xmm dst, Xmm src1, Xmm src2) { Emit8(0xC4); Emit8(Vex0FRxb(dst, src2)); Emit8(static_cast<uint8_t>(((~src1 & 0xFu) << 3) | 0x01u)); Emit8(0x58); EmitModRM(3, dst, src2); }
void X64Emitter::Vsubpd(Xmm dst, Xmm src1, Xmm src2) { Emit8(0xC4); Emit8(Vex0FRxb(dst, src2)); Emit8(static_cast<uint8_t>(((~src1 & 0xFu) << 3) | 0x01u)); Emit8(0x5C); EmitModRM(3, dst, src2); }
void X64Emitter::Vmulpd(Xmm dst, Xmm src1, Xmm src2) { Emit8(0xC4); Emit8(Vex0FRxb(dst, src2)); Emit8(static_cast<uint8_t>(((~src1 & 0xFu) << 3) | 0x01u)); Emit8(0x59); EmitModRM(3, dst, src2); }
void X64Emitter::Vdivpd(Xmm dst, Xmm src1, Xmm src2) { Emit8(0xC4); Emit8(Vex0FRxb(dst, src2)); Emit8(static_cast<uint8_t>(((~src1 & 0xFu) << 3) | 0x01u)); Emit8(0x5E); EmitModRM(3, dst, src2); }
void X64Emitter::Vaddss(Xmm dst, Xmm src1, Xmm src2) { Emit8(0xC4); Emit8(Vex0FRxb(dst, src2)); Emit8(static_cast<uint8_t>(((~src1 & 0xFu) << 3) | 0x02u)); Emit8(0x58); EmitModRM(3, dst, src2); }
void X64Emitter::Vsubss(Xmm dst, Xmm src1, Xmm src2) { Emit8(0xC4); Emit8(Vex0FRxb(dst, src2)); Emit8(static_cast<uint8_t>(((~src1 & 0xFu) << 3) | 0x02u)); Emit8(0x5C); EmitModRM(3, dst, src2); }
void X64Emitter::Vmulss(Xmm dst, Xmm src1, Xmm src2) { Emit8(0xC4); Emit8(Vex0FRxb(dst, src2)); Emit8(static_cast<uint8_t>(((~src1 & 0xFu) << 3) | 0x02u)); Emit8(0x59); EmitModRM(3, dst, src2); }
void X64Emitter::Vdivss(Xmm dst, Xmm src1, Xmm src2) { Emit8(0xC4); Emit8(Vex0FRxb(dst, src2)); Emit8(static_cast<uint8_t>(((~src1 & 0xFu) << 3) | 0x02u)); Emit8(0x5E); EmitModRM(3, dst, src2); }
void X64Emitter::Vaddsd(Xmm dst, Xmm src1, Xmm src2) { Emit8(0xC4); Emit8(Vex0FRxb(dst, src2)); Emit8(static_cast<uint8_t>(((~src1 & 0xFu) << 3) | 0x03u)); Emit8(0x58); EmitModRM(3, dst, src2); }
void X64Emitter::Vsubsd(Xmm dst, Xmm src1, Xmm src2) { Emit8(0xC4); Emit8(Vex0FRxb(dst, src2)); Emit8(static_cast<uint8_t>(((~src1 & 0xFu) << 3) | 0x03u)); Emit8(0x5C); EmitModRM(3, dst, src2); }
void X64Emitter::Vmulsd(Xmm dst, Xmm src1, Xmm src2) { Emit8(0xC4); Emit8(Vex0FRxb(dst, src2)); Emit8(static_cast<uint8_t>(((~src1 & 0xFu) << 3) | 0x03u)); Emit8(0x59); EmitModRM(3, dst, src2); }
void X64Emitter::Vdivsd(Xmm dst, Xmm src1, Xmm src2) { Emit8(0xC4); Emit8(Vex0FRxb(dst, src2)); Emit8(static_cast<uint8_t>(((~src1 & 0xFu) << 3) | 0x03u)); Emit8(0x5E); EmitModRM(3, dst, src2); }
void X64Emitter::Vinsertps(Xmm dst, Xmm src1, Xmm src2, uint8_t imm8) { Emit8(0xC4); Emit8(Vex0F3ARxb(dst, src2)); Emit8(static_cast<uint8_t>(((~src1 & 0xFu) << 3) | 0x01u)); Emit8(0x21); EmitModRM(3, dst, src2); Emit8(imm8); }
void X64Emitter::VbroadcastssLoad(Xmm dst, Reg base, int32_t disp) {
    Emit8(0xC4);
    Emit8(static_cast<uint8_t>(0xE2u ^ ((dst >= 8 ? 0x80u : 0u) | (base >= 8 ? 0x20u : 0u))));
    Emit8(0x79); Emit8(0x18);
    EmitMemBaseDisp(dst, base, disp);
}
void X64Emitter::Vpand(Xmm dst, Xmm src1, Xmm src2) { Emit8(0xC4); Emit8(Vex0FRxb(dst, src2)); Emit8(static_cast<uint8_t>(((~src1 & 0xFu) << 3) | 0x01u)); Emit8(0xDB); EmitModRM(3, dst, src2); }
void X64Emitter::Vpandn(Xmm dst, Xmm src1, Xmm src2) { Emit8(0xC4); Emit8(Vex0FRxb(dst, src2)); Emit8(static_cast<uint8_t>(((~src1 & 0xFu) << 3) | 0x01u)); Emit8(0xDF); EmitModRM(3, dst, src2); }
void X64Emitter::Vpor(Xmm dst, Xmm src1, Xmm src2) { Emit8(0xC4); Emit8(Vex0FRxb(dst, src2)); Emit8(static_cast<uint8_t>(((~src1 & 0xFu) << 3) | 0x01u)); Emit8(0xEB); EmitModRM(3, dst, src2); }
void X64Emitter::Vpxor(Xmm dst, Xmm src1, Xmm src2) { Emit8(0xC4); Emit8(Vex0FRxb(dst, src2)); Emit8(static_cast<uint8_t>(((~src1 & 0xFu) << 3) | 0x01u)); Emit8(0xEF); EmitModRM(3, dst, src2); }
void X64Emitter::Vpsubd(Xmm dst, Xmm src1, Xmm src2) { Emit8(0xC4); Emit8(Vex0FRxb(dst, src2)); Emit8(static_cast<uint8_t>(((~src1 & 0xFu) << 3) | 0x01u)); Emit8(0xFA); EmitModRM(3, dst, src2); }
void X64Emitter::Vpsubq(Xmm dst, Xmm src1, Xmm src2) { Emit8(0xC4); Emit8(Vex0FRxb(dst, src2)); Emit8(static_cast<uint8_t>(((~src1 & 0xFu) << 3) | 0x01u)); Emit8(0xFB); EmitModRM(3, dst, src2); }
void X64Emitter::Vpunpckldq(Xmm dst, Xmm src1, Xmm src2) { Emit8(0xC4); Emit8(Vex0FRxb(dst, src2)); Emit8(static_cast<uint8_t>(((~src1 & 0xFu) << 3) | 0x01u)); Emit8(0x62); EmitModRM(3, dst, src2); }
void X64Emitter::Vpunpckhdq(Xmm dst, Xmm src1, Xmm src2) { Emit8(0xC4); Emit8(Vex0FRxb(dst, src2)); Emit8(static_cast<uint8_t>(((~src1 & 0xFu) << 3) | 0x01u)); Emit8(0x6A); EmitModRM(3, dst, src2); }
void X64Emitter::Vpunpcklqdq(Xmm dst, Xmm src1, Xmm src2) { Emit8(0xC4); Emit8(Vex0FRxb(dst, src2)); Emit8(static_cast<uint8_t>(((~src1 & 0xFu) << 3) | 0x01u)); Emit8(0x6C); EmitModRM(3, dst, src2); }
void X64Emitter::Vpunpckhqdq(Xmm dst, Xmm src1, Xmm src2) { Emit8(0xC4); Emit8(Vex0FRxb(dst, src2)); Emit8(static_cast<uint8_t>(((~src1 & 0xFu) << 3) | 0x01u)); Emit8(0x6D); EmitModRM(3, dst, src2); }
void X64Emitter::Vshufps(Xmm dst, Xmm src1, Xmm src2, uint8_t imm8) { Emit8(0xC4); Emit8(Vex0FRxb(dst, src2)); Emit8(static_cast<uint8_t>((~src1 & 0xFu) << 3)); Emit8(0xC6); EmitModRM(3, dst, src2); Emit8(imm8); }
void X64Emitter::Pinsrd(Xmm dst, Reg src, uint8_t lane) { Emit8(0x66); EmitRex(false, dst, 0, src); Emit8(0x0F); Emit8(0x3A); Emit8(0x22); EmitModRM(3, dst, src); Emit8(lane & 3u); }
void X64Emitter::Pinsrq(Xmm dst, Reg src, uint8_t lane) { Emit8(0x66); EmitRex(true, dst, 0, src); Emit8(0x0F); Emit8(0x3A); Emit8(0x22); EmitModRM(3, dst, src); Emit8(lane & 1u); }
void X64Emitter::Pextrd(Reg dst, Xmm src, uint8_t lane) { Emit8(0x66); EmitRex(false, src, 0, dst); Emit8(0x0F); Emit8(0x3A); Emit8(0x16); EmitModRM(3, src, dst); Emit8(lane & 3u); }
void X64Emitter::Pextrq(Reg dst, Xmm src, uint8_t lane) { Emit8(0x66); EmitRex(true, src, 0, dst); Emit8(0x0F); Emit8(0x3A); Emit8(0x16); EmitModRM(3, src, dst); Emit8(lane & 1u); }

} // namespace mariachii::cpu
