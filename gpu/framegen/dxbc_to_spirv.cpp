// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/framegen/dxbc_to_spirv.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <unordered_map>

namespace mariachii::gpu {
namespace {

// SPIR-V 1.5 constants (from Khronos unified1 specification).
constexpr uint32_t kSpvMagic = 0x07230203u;
constexpr uint32_t kSpvVersion15 = 0x00010500u;
constexpr uint32_t kSpvGenerator = 0u;

namespace spv {
constexpr uint32_t OpExtInstImport = 11u;
constexpr uint32_t OpExtInst = 12u;
constexpr uint32_t OpMemoryModel = 14u;
constexpr uint32_t OpEntryPoint = 15u;
constexpr uint32_t OpExecutionMode = 16u;
constexpr uint32_t OpCapability = 17u;
constexpr uint32_t OpTypeVoid = 19u;
constexpr uint32_t OpTypeBool = 20u;
constexpr uint32_t OpTypeInt = 21u;
constexpr uint32_t OpTypeFloat = 22u;
constexpr uint32_t OpTypeVector = 23u;
constexpr uint32_t OpTypeImage = 25u;
constexpr uint32_t OpTypeSampler = 26u;
constexpr uint32_t OpTypeSampledImage = 27u;
constexpr uint32_t OpTypeArray = 28u;
constexpr uint32_t OpTypeStruct = 30u;
constexpr uint32_t OpTypePointer = 32u;
constexpr uint32_t OpTypeFunction = 33u;
constexpr uint32_t OpConstant = 43u;
constexpr uint32_t OpConstantComposite = 44u;
constexpr uint32_t OpFunction = 54u;
constexpr uint32_t OpFunctionEnd = 56u;
constexpr uint32_t OpVariable = 59u;
constexpr uint32_t OpLoad = 61u;
constexpr uint32_t OpStore = 62u;
constexpr uint32_t OpAccessChain = 65u;
constexpr uint32_t OpDecorate = 71u;
constexpr uint32_t OpMemberDecorate = 72u;
constexpr uint32_t OpVectorShuffle = 79u;
constexpr uint32_t OpCompositeConstruct = 80u;
constexpr uint32_t OpCompositeExtract = 81u;
constexpr uint32_t OpSampledImage = 86u;
constexpr uint32_t OpImageSampleExplicitLod = 88u;
constexpr uint32_t OpImageFetch = 95u;
constexpr uint32_t OpImageWrite = 99u;
constexpr uint32_t OpImageQuerySizeLod = 103u;
constexpr uint32_t OpImageQuerySize = 104u;
constexpr uint32_t OpImageQueryLevels = 106u;
constexpr uint32_t OpConvertFToU = 109u;
constexpr uint32_t OpConvertSToF = 111u;
constexpr uint32_t OpConvertUToF = 112u;
constexpr uint32_t OpBitcast = 124u;
constexpr uint32_t OpFNegate = 127u;
constexpr uint32_t OpIAdd = 128u;
constexpr uint32_t OpFAdd = 129u;
constexpr uint32_t OpIMul = 132u;
constexpr uint32_t OpFMul = 133u;
constexpr uint32_t OpFDiv = 136u;
constexpr uint32_t OpDot = 148u;
constexpr uint32_t OpSelect = 169u;
constexpr uint32_t OpIEqual = 170u;
constexpr uint32_t OpINotEqual = 171u;
constexpr uint32_t OpFOrdLessThan = 184u;
constexpr uint32_t OpShiftRightLogical = 194u;
constexpr uint32_t OpShiftLeftLogical = 196u;
constexpr uint32_t OpBitwiseAnd = 199u;
constexpr uint32_t OpBitFieldInsert = 201u;
constexpr uint32_t OpBitFieldUExtract = 203u;
constexpr uint32_t OpControlBarrier = 224u;
constexpr uint32_t OpSelectionMerge = 247u;
constexpr uint32_t OpLabel = 248u;
constexpr uint32_t OpBranch = 249u;
constexpr uint32_t OpBranchConditional = 250u;
constexpr uint32_t OpReturn = 253u;

// Capabilities
constexpr uint32_t CapShader = 1u;
constexpr uint32_t CapImageQuery = 50u;
constexpr uint32_t CapStorageImageWriteWithoutFormat = 56u;

// Addressing / Memory / ExecutionModel / ExecutionMode
constexpr uint32_t AddrLogical = 0u;
constexpr uint32_t MemGLSL450 = 1u;
constexpr uint32_t ExecGLCompute = 5u;
constexpr uint32_t ModeLocalSize = 17u;

// Storage classes
constexpr uint32_t ScUniformConstant = 0u;
constexpr uint32_t ScInput = 1u;
constexpr uint32_t ScUniform = 2u;
constexpr uint32_t ScWorkgroup = 4u;
constexpr uint32_t ScPrivate = 6u;
constexpr uint32_t ScFunction = 7u;

// Decorations
constexpr uint32_t DecBlock = 2u;
constexpr uint32_t DecArrayStride = 6u;
constexpr uint32_t DecBuiltIn = 11u;
constexpr uint32_t DecNonReadable = 25u;
constexpr uint32_t DecBinding = 33u;
constexpr uint32_t DecDescriptorSet = 34u;
constexpr uint32_t DecOffset = 35u;

// BuiltIns
constexpr uint32_t BuiltInLocalInvocationId = 27u;
constexpr uint32_t BuiltInGlobalInvocationId = 28u;

// Image operands / Dim / Format
constexpr uint32_t Dim2D = 1u;
constexpr uint32_t ImgFmtUnknown = 0u;
constexpr uint32_t ImgOpLod = 0x02u;
constexpr uint32_t ImgOpConstOffset = 0x08u;

// GLSL.std.450 ext opcodes
constexpr uint32_t GlslFAbs = 4u;
constexpr uint32_t GlslExp2 = 29u;
constexpr uint32_t GlslLog2 = 30u;
constexpr uint32_t GlslFMin = 37u;
constexpr uint32_t GlslFMax = 40u;
constexpr uint32_t GlslFClamp = 43u;
constexpr uint32_t GlslFma = 50u;

// Scopes & MemorySemantics
constexpr uint32_t ScopeWorkgroup = 2u;
constexpr uint32_t SemAcquireRelease = 0x8u;
constexpr uint32_t SemWorkgroupMemory = 0x100u;
} // namespace spv

// D3D10/11 SM5 opcodes & operand types.
namespace dx {
constexpr uint32_t OpAdd = 0x00u;
constexpr uint32_t OpAnd = 0x01u;
constexpr uint32_t OpDiv = 0x0eu;
constexpr uint32_t OpDp3 = 0x10u;
constexpr uint32_t OpDp4 = 0x11u;
constexpr uint32_t OpElse = 0x12u;
constexpr uint32_t OpEndIf = 0x15u;
constexpr uint32_t OpExp = 0x19u;
constexpr uint32_t OpFToU = 0x1cu;
constexpr uint32_t OpIAdd = 0x1eu;
constexpr uint32_t OpIf = 0x1fu;
constexpr uint32_t OpIEq = 0x20u;
constexpr uint32_t OpIMad = 0x23u;
constexpr uint32_t OpIMul = 0x26u;
constexpr uint32_t OpIShl = 0x29u;
constexpr uint32_t OpIToF = 0x2bu;
constexpr uint32_t OpLd = 0x2du;
constexpr uint32_t OpLog = 0x2fu;
constexpr uint32_t OpLt = 0x31u;
constexpr uint32_t OpMad = 0x32u;
constexpr uint32_t OpMin = 0x33u;
constexpr uint32_t OpMax = 0x34u;
constexpr uint32_t OpCustomData = 0x35u;
constexpr uint32_t OpMov = 0x36u;
constexpr uint32_t OpMovC = 0x37u;
constexpr uint32_t OpMul = 0x38u;
constexpr uint32_t OpResInfo = 0x3du;
constexpr uint32_t OpRet = 0x3eu;
constexpr uint32_t OpSampleL = 0x48u;
constexpr uint32_t OpUShr = 0x55u;
constexpr uint32_t OpUToF = 0x56u;
constexpr uint32_t OpDclResource = 0x58u;
constexpr uint32_t OpDclConstantBuffer = 0x59u;
constexpr uint32_t OpDclSampler = 0x5au;
constexpr uint32_t OpDclInput = 0x5fu;
constexpr uint32_t OpDclTemps = 0x68u;
constexpr uint32_t OpDclGlobalFlags = 0x6au;
constexpr uint32_t OpUbfe = 0x8au;
constexpr uint32_t OpBfi = 0x8cu;
constexpr uint32_t OpDclThreadGroup = 0x9bu;
constexpr uint32_t OpDclUavTyped = 0x9cu;
constexpr uint32_t OpDclTgsmStructured = 0xa0u;
constexpr uint32_t OpStoreUavTyped = 0xa4u;
constexpr uint32_t OpLdStructured = 0xa7u;
constexpr uint32_t OpStoreStructured = 0xa8u;
constexpr uint32_t OpSync = 0xbeu;

constexpr uint32_t OperandTemp = 0u;
constexpr uint32_t OperandImm32 = 4u;
constexpr uint32_t OperandCb = 8u;
constexpr uint32_t OperandIcb = 9u;
constexpr uint32_t OperandNull = 13u;
constexpr uint32_t OperandUav = 30u;
constexpr uint32_t OperandThreadId = 32u;
constexpr uint32_t OperandThreadIdInGroup = 34u;
} // namespace dx

struct OperandIndex {
    uint32_t rep = 0; // 0=imm32, 2=rel, 3=imm32+rel
    uint32_t imm = 0;
    // Relative index operand (only simple r#.c used in LSFG4 ICB indexing)
    bool has_rel = false;
    uint32_t rel_type = 0;
    uint32_t rel_reg = 0;
    uint32_t rel_comp = 0;
};

struct Operand {
    uint32_t type = 0;
    uint32_t num_comp = 0;  // 0=0, 1=1, 2=4
    uint32_t sel_mode = 0;  // 0=mask, 1=swizzle, 2=scalar
    uint32_t mask = 0xfu;   // 4-bit write mask
    uint8_t swiz[4] = {0, 1, 2, 3};
    uint32_t modifier = 0;  // 0=none, 1=neg, 2=abs, 3=abs+neg
    uint32_t imm[4]{};
    uint32_t idx_dim = 0;
    OperandIndex idx[2]{};
};

bool DecodeSimpleOperand(const uint32_t* words, size_t count, size_t& cur, Operand& out) {
    if (cur >= count) return false;
    const uint32_t tok = words[cur++];
    out = {};
    out.num_comp = tok & 3u;
    out.sel_mode = (tok >> 2) & 3u;
    out.type = (tok >> 12) & 0xffu;
    out.idx_dim = (tok >> 20) & 3u;
    if (out.num_comp == 2u) {
        if (out.sel_mode == 0u) {
            out.mask = (tok >> 4) & 0xfu;
        } else if (out.sel_mode == 1u) {
            for (int c = 0; c < 4; ++c) {
                out.swiz[c] = static_cast<uint8_t>((tok >> (4 + c * 2)) & 3u);
            }
        } else if (out.sel_mode == 2u) {
            const uint8_t s = static_cast<uint8_t>((tok >> 4) & 3u);
            out.swiz[0] = out.swiz[1] = out.swiz[2] = out.swiz[3] = s;
        }
    } else if (out.num_comp == 1u) {
        out.mask = 1u;
        out.swiz[0] = out.swiz[1] = out.swiz[2] = out.swiz[3] = 0u;
    }

    bool ext = (tok >> 31) != 0u;
    while (ext) {
        if (cur >= count) return false;
        const uint32_t et = words[cur++];
        if ((et & 0x3fu) == 1u) {
            out.modifier = (et >> 6) & 0x3u;
        }
        ext = (et >> 31) != 0u;
    }

    if (out.type == dx::OperandImm32) {
        const uint32_t n = (out.num_comp == 1u) ? 1u : 4u;
        if (cur + n > count) return false;
        for (uint32_t i = 0; i < n; ++i) out.imm[i] = words[cur++];
        if (n == 1u) out.imm[1] = out.imm[2] = out.imm[3] = out.imm[0];
        return true;
    }

    if (out.idx_dim > 2u) return false;
    for (uint32_t d = 0; d < out.idx_dim; ++d) {
        const uint32_t rep = (tok >> (22u + d * 3u)) & 7u;
        out.idx[d].rep = rep;
        if (rep == 0u) {
            if (cur >= count) return false;
            out.idx[d].imm = words[cur++];
        } else if (rep == 1u) {
            if (cur + 2u > count) return false;
            out.idx[d].imm = words[cur];
            cur += 2u;
        } else if (rep == 2u || rep == 3u) {
            if (rep == 3u) {
                if (cur >= count) return false;
                out.idx[d].imm = words[cur++];
            }
            Operand rel{};
            if (!DecodeSimpleOperand(words, count, cur, rel)) return false;
            out.idx[d].has_rel = true;
            out.idx[d].rel_type = rel.type;
            out.idx[d].rel_reg = (rel.idx_dim > 0u) ? rel.idx[0].imm : 0u;
            out.idx[d].rel_comp = rel.swiz[0];
        } else {
            return false;
        }
    }
    return true;
}

int32_t SignExtend4(uint32_t v) {
    v &= 0xfu;
    return (v & 0x8u) ? static_cast<int32_t>(v | 0xfffffff0u) : static_cast<int32_t>(v);
}

class SpirvEmitter {
public:
    uint32_t NextId() { return next_id_++; }

    static void Emit(std::vector<uint32_t>& dst, uint32_t op, std::initializer_list<uint32_t> args) {
        const uint32_t wc = static_cast<uint32_t>(args.size()) + 1u;
        dst.push_back((wc << 16) | op);
        for (uint32_t a : args) dst.push_back(a);
    }

    static void EmitVec(std::vector<uint32_t>& dst, uint32_t op, const std::vector<uint32_t>& args) {
        const uint32_t wc = static_cast<uint32_t>(args.size()) + 1u;
        dst.push_back((wc << 16) | op);
        for (uint32_t a : args) dst.push_back(a);
    }

    static void AppendString(std::vector<uint32_t>& out, const char* s) {
        const size_t len = std::strlen(s) + 1u;
        const size_t words = (len + 3u) / 4u;
        for (size_t i = 0; i < words; ++i) {
            uint32_t w = 0;
            for (size_t b = 0; b < 4u; ++b) {
                const size_t idx = i * 4u + b;
                if (idx < len) w |= static_cast<uint32_t>(static_cast<uint8_t>(s[idx])) << (b * 8u);
            }
            out.push_back(w);
        }
    }

    void InitBaseTypes() {
        ext_glsl_ = NextId();
        t_void_ = NextId();
        Emit(types_, spv::OpTypeVoid, {t_void_});
        t_fn_ = NextId();
        Emit(types_, spv::OpTypeFunction, {t_fn_, t_void_});
        t_bool_ = NextId();
        Emit(types_, spv::OpTypeBool, {t_bool_});
        t_bvec4_ = NextId();
        Emit(types_, spv::OpTypeVector, {t_bvec4_, t_bool_, 4u});

        t_f32_ = NextId();
        Emit(types_, spv::OpTypeFloat, {t_f32_, 32u});
        t_vec2_ = NextId();
        Emit(types_, spv::OpTypeVector, {t_vec2_, t_f32_, 2u});
        t_vec3_ = NextId();
        Emit(types_, spv::OpTypeVector, {t_vec3_, t_f32_, 3u});
        t_vec4_ = NextId();
        Emit(types_, spv::OpTypeVector, {t_vec4_, t_f32_, 4u});

        t_u32_ = NextId();
        Emit(types_, spv::OpTypeInt, {t_u32_, 32u, 0u});
        t_uvec2_ = NextId();
        Emit(types_, spv::OpTypeVector, {t_uvec2_, t_u32_, 2u});
        t_uvec3_ = NextId();
        Emit(types_, spv::OpTypeVector, {t_uvec3_, t_u32_, 3u});
        t_uvec4_ = NextId();
        Emit(types_, spv::OpTypeVector, {t_uvec4_, t_u32_, 4u});

        t_i32_ = NextId();
        Emit(types_, spv::OpTypeInt, {t_i32_, 32u, 1u});
        t_ivec2_ = NextId();
        Emit(types_, spv::OpTypeVector, {t_ivec2_, t_i32_, 2u});
        t_ivec4_ = NextId();
        Emit(types_, spv::OpTypeVector, {t_ivec4_, t_i32_, 4u});

        t_ptr_fn_vec4_ = NextId();
        Emit(types_, spv::OpTypePointer, {t_ptr_fn_vec4_, spv::ScFunction, t_vec4_});
        t_ptr_in_uvec3_ = NextId();
        Emit(types_, spv::OpTypePointer, {t_ptr_in_uvec3_, spv::ScInput, t_uvec3_});
    }

    uint32_t ConstU32(uint32_t v) {
        auto it = const_u32_.find(v);
        if (it != const_u32_.end()) return it->second;
        const uint32_t id = NextId();
        Emit(types_, spv::OpConstant, {t_u32_, id, v});
        const_u32_[v] = id;
        return id;
    }

    uint32_t ConstI32(int32_t v) {
        const uint32_t bits = static_cast<uint32_t>(v);
        auto it = const_i32_.find(bits);
        if (it != const_i32_.end()) return it->second;
        const uint32_t id = NextId();
        Emit(types_, spv::OpConstant, {t_i32_, id, bits});
        const_i32_[bits] = id;
        return id;
    }

    uint32_t ConstF32Bits(uint32_t bits) {
        auto it = const_f32_.find(bits);
        if (it != const_f32_.end()) return it->second;
        const uint32_t id = NextId();
        Emit(types_, spv::OpConstant, {t_f32_, id, bits});
        const_f32_[bits] = id;
        return id;
    }

    uint32_t ConstF32(float f) {
        uint32_t bits = 0;
        std::memcpy(&bits, &f, 4u);
        return ConstF32Bits(bits);
    }

    uint32_t ConstVec4F32Bits(uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
        const uint32_t c0 = ConstF32Bits(b0);
        const uint32_t c1 = ConstF32Bits(b1);
        const uint32_t c2 = ConstF32Bits(b2);
        const uint32_t c3 = ConstF32Bits(b3);
        const uint32_t id = NextId();
        Emit(types_, spv::OpConstantComposite, {t_vec4_, id, c0, c1, c2, c3});
        return id;
    }

    uint32_t ConstIVec2(int32_t x, int32_t y) {
        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(x)) << 32) |
                             static_cast<uint32_t>(y);
        auto it = const_ivec2_.find(key);
        if (it != const_ivec2_.end()) return it->second;
        const uint32_t cx = ConstI32(x);
        const uint32_t cy = ConstI32(y);
        const uint32_t id = NextId();
        Emit(types_, spv::OpConstantComposite, {t_ivec2_, id, cx, cy});
        const_ivec2_[key] = id;
        return id;
    }

    void EnsureImageTypes() {
        if (t_tex2d_ != 0u) return;
        t_tex2d_ = NextId();
        Emit(types_, spv::OpTypeImage, {t_tex2d_, t_f32_, spv::Dim2D, 0u, 0u, 0u, 1u, spv::ImgFmtUnknown});
        t_ptr_tex2d_ = NextId();
        Emit(types_, spv::OpTypePointer, {t_ptr_tex2d_, spv::ScUniformConstant, t_tex2d_});
        t_sampler_ = NextId();
        Emit(types_, spv::OpTypeSampler, {t_sampler_});
        t_ptr_sampler_ = NextId();
        Emit(types_, spv::OpTypePointer, {t_ptr_sampler_, spv::ScUniformConstant, t_sampler_});
        t_sampled_tex2d_ = NextId();
        Emit(types_, spv::OpTypeSampledImage, {t_sampled_tex2d_, t_tex2d_});
    }

    void EnsureUavTypes() {
        if (t_uav2d_ != 0u) return;
        uses_uav_write_no_fmt_ = true;
        t_uav2d_ = NextId();
        Emit(types_, spv::OpTypeImage, {t_uav2d_, t_f32_, spv::Dim2D, 0u, 0u, 0u, 2u, spv::ImgFmtUnknown});
        t_ptr_uav2d_ = NextId();
        Emit(types_, spv::OpTypePointer, {t_ptr_uav2d_, spv::ScUniformConstant, t_uav2d_});
    }

    uint32_t DeclareSampler(uint32_t slot) {
        if (slot >= DxbcBindingMap::kMaxSamplers) return 0u;
        if (var_samplers_[slot]) return var_samplers_[slot];
        EnsureImageTypes();
        const uint32_t id = NextId();
        Emit(types_, spv::OpVariable, {t_ptr_sampler_, id, spv::ScUniformConstant});
        Emit(decorations_, spv::OpDecorate, {id, spv::DecDescriptorSet, 0u});
        Emit(decorations_, spv::OpDecorate, {id, spv::DecBinding, DxbcBindingMap::kSamplerBindingBase + slot});
        var_samplers_[slot] = id;
        return id;
    }

    uint32_t DeclareSrv(uint32_t slot) {
        if (slot >= DxbcBindingMap::kMaxSrvs) return 0u;
        if (var_srvs_[slot]) return var_srvs_[slot];
        EnsureImageTypes();
        const uint32_t id = NextId();
        Emit(types_, spv::OpVariable, {t_ptr_tex2d_, id, spv::ScUniformConstant});
        Emit(decorations_, spv::OpDecorate, {id, spv::DecDescriptorSet, 0u});
        Emit(decorations_, spv::OpDecorate, {id, spv::DecBinding, DxbcBindingMap::kSrvBindingBase + slot});
        var_srvs_[slot] = id;
        return id;
    }

    uint32_t DeclareUav(uint32_t slot) {
        if (slot >= DxbcBindingMap::kMaxUavs) return 0u;
        if (var_uavs_[slot]) return var_uavs_[slot];
        EnsureUavTypes();
        const uint32_t id = NextId();
        Emit(types_, spv::OpVariable, {t_ptr_uav2d_, id, spv::ScUniformConstant});
        Emit(decorations_, spv::OpDecorate, {id, spv::DecDescriptorSet, 0u});
        Emit(decorations_, spv::OpDecorate, {id, spv::DecBinding, DxbcBindingMap::kUavBindingBase + slot});
        Emit(decorations_, spv::OpDecorate, {id, spv::DecNonReadable});
        var_uavs_[slot] = id;
        return id;
    }

    void DeclareCb0(uint32_t vec4_count) {
        if (var_cb0_ || vec4_count == 0u) return;
        cb0_vec4s_ = vec4_count;
        const uint32_t len_id = ConstU32(vec4_count);
        const uint32_t t_arr = NextId();
        Emit(types_, spv::OpTypeArray, {t_arr, t_uvec4_, len_id});
        Emit(decorations_, spv::OpDecorate, {t_arr, spv::DecArrayStride, 16u});
        const uint32_t t_blk = NextId();
        Emit(types_, spv::OpTypeStruct, {t_blk, t_arr});
        Emit(decorations_, spv::OpDecorate, {t_blk, spv::DecBlock});
        Emit(decorations_, spv::OpMemberDecorate, {t_blk, 0u, spv::DecOffset, 0u});
        const uint32_t t_ptr_blk = NextId();
        Emit(types_, spv::OpTypePointer, {t_ptr_blk, spv::ScUniform, t_blk});
        t_ptr_uni_uvec4_ = NextId();
        Emit(types_, spv::OpTypePointer, {t_ptr_uni_uvec4_, spv::ScUniform, t_uvec4_});
        var_cb0_ = NextId();
        Emit(types_, spv::OpVariable, {t_ptr_blk, var_cb0_, spv::ScUniform});
        Emit(decorations_, spv::OpDecorate, {var_cb0_, spv::DecDescriptorSet, 0u});
        Emit(decorations_, spv::OpDecorate, {var_cb0_, spv::DecBinding, DxbcBindingMap::kCbBindingBase});
    }

    void DeclareIcb(const std::vector<uint32_t>& words_vec4_flat) {
        if (var_icb_ || words_vec4_flat.empty() || (words_vec4_flat.size() % 4u) != 0u) return;
        const uint32_t count = static_cast<uint32_t>(words_vec4_flat.size() / 4u);
        const uint32_t len_id = ConstU32(count);
        const uint32_t t_arr = NextId();
        Emit(types_, spv::OpTypeArray, {t_arr, t_vec4_, len_id});
        std::vector<uint32_t> elems;
        elems.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            elems.push_back(ConstVec4F32Bits(words_vec4_flat[i * 4u + 0u],
                                             words_vec4_flat[i * 4u + 1u],
                                             words_vec4_flat[i * 4u + 2u],
                                             words_vec4_flat[i * 4u + 3u]));
        }
        const uint32_t init_id = NextId();
        std::vector<uint32_t> comp_args;
        comp_args.push_back(t_arr);
        comp_args.push_back(init_id);
        for (uint32_t e : elems) comp_args.push_back(e);
        EmitVec(types_, spv::OpConstantComposite, comp_args);

        const uint32_t t_ptr_arr = NextId();
        Emit(types_, spv::OpTypePointer, {t_ptr_arr, spv::ScPrivate, t_arr});
        t_ptr_priv_vec4_ = NextId();
        Emit(types_, spv::OpTypePointer, {t_ptr_priv_vec4_, spv::ScPrivate, t_vec4_});
        var_icb_ = NextId();
        Emit(types_, spv::OpVariable, {t_ptr_arr, var_icb_, spv::ScPrivate, init_id});
    }

    void DeclareTgsm(uint32_t stride_bytes, uint32_t struct_count) {
        if (var_tgsm_ || stride_bytes == 0u || (stride_bytes % 4u) != 0u || struct_count == 0u) return;
        tgsm_stride_words_ = stride_bytes / 4u;
        const uint32_t total_words = tgsm_stride_words_ * struct_count;
        const uint32_t len_id = ConstU32(total_words);
        const uint32_t t_arr = NextId();
        Emit(types_, spv::OpTypeArray, {t_arr, t_f32_, len_id});
        const uint32_t t_ptr_arr = NextId();
        Emit(types_, spv::OpTypePointer, {t_ptr_arr, spv::ScWorkgroup, t_arr});
        t_ptr_wg_f32_ = NextId();
        Emit(types_, spv::OpTypePointer, {t_ptr_wg_f32_, spv::ScWorkgroup, t_f32_});
        var_tgsm_ = NextId();
        Emit(types_, spv::OpVariable, {t_ptr_arr, var_tgsm_, spv::ScWorkgroup});
    }

    uint32_t EnsureGlobalInvocationId() {
        if (var_gid_) return var_gid_;
        var_gid_ = NextId();
        Emit(types_, spv::OpVariable, {t_ptr_in_uvec3_, var_gid_, spv::ScInput});
        Emit(decorations_, spv::OpDecorate, {var_gid_, spv::DecBuiltIn, spv::BuiltInGlobalInvocationId});
        return var_gid_;
    }

    uint32_t EnsureLocalInvocationId() {
        if (var_lid_) return var_lid_;
        var_lid_ = NextId();
        Emit(types_, spv::OpVariable, {t_ptr_in_uvec3_, var_lid_, spv::ScInput});
        Emit(decorations_, spv::OpDecorate, {var_lid_, spv::DecBuiltIn, spv::BuiltInLocalInvocationId});
        return var_lid_;
    }

    void AllocateTemps(uint32_t n) {
        temps_.resize(n);
        const uint32_t zero_vec = ConstVec4F32Bits(0u, 0u, 0u, 0u);
        for (uint32_t i = 0; i < n; ++i) {
            temps_[i] = NextId();
            Emit(func_vars_, spv::OpVariable, {t_ptr_fn_vec4_, temps_[i], spv::ScFunction, zero_vec});
        }
    }

    uint32_t SwizzleVec4(uint32_t v, const uint8_t swiz[4]) {
        if (swiz[0] == 0u && swiz[1] == 1u && swiz[2] == 2u && swiz[3] == 3u) return v;
        const uint32_t id = NextId();
        Emit(body_, spv::OpVectorShuffle, {t_vec4_, id, v, v, swiz[0], swiz[1], swiz[2], swiz[3]});
        return id;
    }

    uint32_t LoadRawVec4(const Operand& op) {
        uint32_t base = 0u;
        if (op.type == dx::OperandTemp) {
            const uint32_t reg = (op.idx_dim > 0u) ? op.idx[0].imm : 0u;
            if (reg >= temps_.size()) return ConstVec4F32Bits(0u, 0u, 0u, 0u);
            base = NextId();
            Emit(body_, spv::OpLoad, {t_vec4_, base, temps_[reg]});
        } else if (op.type == dx::OperandImm32) {
            return ConstVec4F32Bits(op.imm[0], op.imm[1], op.imm[2], op.imm[3]);
        } else if (op.type == dx::OperandCb) {
            const uint32_t elem = (op.idx_dim >= 2u) ? op.idx[1].imm : 0u;
            const uint32_t ptr = NextId();
            Emit(body_, spv::OpAccessChain, {t_ptr_uni_uvec4_, ptr, var_cb0_, ConstU32(0u), ConstU32(elem)});
            const uint32_t uval = NextId();
            Emit(body_, spv::OpLoad, {t_uvec4_, uval, ptr});
            base = NextId();
            Emit(body_, spv::OpBitcast, {t_vec4_, base, uval});
        } else if (op.type == dx::OperandIcb) {
            uint32_t idx_id = ConstU32(op.idx[0].imm);
            if (op.idx[0].has_rel) {
                const uint32_t rreg = op.idx[0].rel_reg;
                const uint32_t rvec = NextId();
                Emit(body_, spv::OpLoad, {t_vec4_, rvec, temps_[rreg]});
                const uint32_t fcomp = NextId();
                Emit(body_, spv::OpCompositeExtract, {t_f32_, fcomp, rvec, op.idx[0].rel_comp});
                const uint32_t ucomp = NextId();
                Emit(body_, spv::OpBitcast, {t_u32_, ucomp, fcomp});
                if (op.idx[0].rep == 3u && op.idx[0].imm != 0u) {
                    const uint32_t sum = NextId();
                    Emit(body_, spv::OpIAdd, {t_u32_, sum, ucomp, ConstU32(op.idx[0].imm)});
                    idx_id = sum;
                } else {
                    idx_id = ucomp;
                }
            }
            const uint32_t ptr = NextId();
            Emit(body_, spv::OpAccessChain, {t_ptr_priv_vec4_, ptr, var_icb_, idx_id});
            base = NextId();
            Emit(body_, spv::OpLoad, {t_vec4_, base, ptr});
        } else if (op.type == dx::OperandThreadId || op.type == dx::OperandThreadIdInGroup) {
            const uint32_t v = (op.type == dx::OperandThreadId)
                                   ? EnsureGlobalInvocationId()
                                   : EnsureLocalInvocationId();
            const uint32_t u3 = NextId();
            Emit(body_, spv::OpLoad, {t_uvec3_, u3, v});
            const uint32_t ux = NextId();
            const uint32_t uy = NextId();
            const uint32_t uz = NextId();
            Emit(body_, spv::OpCompositeExtract, {t_u32_, ux, u3, 0u});
            Emit(body_, spv::OpCompositeExtract, {t_u32_, uy, u3, 1u});
            Emit(body_, spv::OpCompositeExtract, {t_u32_, uz, u3, 2u});
            const uint32_t u4 = NextId();
            Emit(body_, spv::OpCompositeConstruct, {t_uvec4_, u4, ux, uy, uz, ConstU32(0u)});
            base = NextId();
            Emit(body_, spv::OpBitcast, {t_vec4_, base, u4});
        } else {
            return ConstVec4F32Bits(0u, 0u, 0u, 0u);
        }
        return SwizzleVec4(base, op.swiz);
    }

    uint32_t LoadFloatVec4(const Operand& op) {
        uint32_t v = LoadRawVec4(op);
        if (op.modifier == 2u || op.modifier == 3u) {
            const uint32_t a = NextId();
            Emit(body_, spv::OpExtInst, {t_vec4_, a, ext_glsl_, spv::GlslFAbs, v});
            v = a;
        }
        if (op.modifier == 1u || op.modifier == 3u) {
            const uint32_t n = NextId();
            Emit(body_, spv::OpFNegate, {t_vec4_, n, v});
            v = n;
        }
        return v;
    }

    uint32_t LoadUintVec4(const Operand& op) {
        const uint32_t raw = LoadRawVec4(op);
        const uint32_t id = NextId();
        Emit(body_, spv::OpBitcast, {t_uvec4_, id, raw});
        return id;
    }

    uint32_t LoadIntVec4(const Operand& op) {
        const uint32_t raw = LoadRawVec4(op);
        const uint32_t id = NextId();
        Emit(body_, spv::OpBitcast, {t_ivec4_, id, raw});
        return id;
    }

    void StoreVec4Masked(const Operand& dst, uint32_t val_vec4, bool sat = false) {
        if (dst.type == dx::OperandNull || dst.type != dx::OperandTemp) return;
        const uint32_t reg = (dst.idx_dim > 0u) ? dst.idx[0].imm : 0u;
        if (reg >= temps_.size()) return;
        if (sat) {
            const uint32_t zero4 = ConstVec4F32Bits(0u, 0u, 0u, 0u);
            const uint32_t one_bits = 0x3f800000u;
            const uint32_t one4 = ConstVec4F32Bits(one_bits, one_bits, one_bits, one_bits);
            const uint32_t clamped = NextId();
            Emit(body_, spv::OpExtInst, {t_vec4_, clamped, ext_glsl_, spv::GlslFClamp, val_vec4, zero4, one4});
            val_vec4 = clamped;
        }
        if (dst.mask == 0xfu) {
            Emit(body_, spv::OpStore, {temps_[reg], val_vec4});
        } else {
            const uint32_t old_v = NextId();
            Emit(body_, spv::OpLoad, {t_vec4_, old_v, temps_[reg]});
            uint32_t s[4]{};
            for (uint32_t c = 0; c < 4u; ++c) {
                s[c] = ((dst.mask & (1u << c)) != 0u) ? (4u + c) : c;
            }
            const uint32_t merged = NextId();
            Emit(body_, spv::OpVectorShuffle, {t_vec4_, merged, old_v, val_vec4, s[0], s[1], s[2], s[3]});
            Emit(body_, spv::OpStore, {temps_[reg], merged});
        }
    }

    void StoreUintVec4Masked(const Operand& dst, uint32_t uval) {
        if (dst.type == dx::OperandNull || dst.type != dx::OperandTemp) return;
        const uint32_t fval = NextId();
        Emit(body_, spv::OpBitcast, {t_vec4_, fval, uval});
        StoreVec4Masked(dst, fval, false);
    }

    void StoreIntVec4Masked(const Operand& dst, uint32_t ival) {
        if (dst.type == dx::OperandNull || dst.type != dx::OperandTemp) return;
        const uint32_t fval = NextId();
        Emit(body_, spv::OpBitcast, {t_vec4_, fval, ival});
        StoreVec4Masked(dst, fval, false);
    }

    void Finalize(std::vector<uint32_t>& out, uint32_t lx, uint32_t ly, uint32_t lz) {
        const uint32_t fn_id = NextId();
        const uint32_t entry_lbl = NextId();

        // Header
        out.clear();
        out.push_back(kSpvMagic);
        out.push_back(kSpvVersion15);
        out.push_back(kSpvGenerator);
        out.push_back(next_id_); // bound
        out.push_back(0u);

        // Capabilities
        Emit(out, spv::OpCapability, {spv::CapShader});
        if (uses_image_query_) Emit(out, spv::OpCapability, {spv::CapImageQuery});
        if (uses_uav_write_no_fmt_) Emit(out, spv::OpCapability, {spv::CapStorageImageWriteWithoutFormat});

        // ExtInstImport "GLSL.std.450"
        {
            std::vector<uint32_t> args;
            args.push_back(ext_glsl_);
            AppendString(args, "GLSL.std.450");
            EmitVec(out, spv::OpExtInstImport, args);
        }

        // MemoryModel
        Emit(out, spv::OpMemoryModel, {spv::AddrLogical, spv::MemGLSL450});

        // EntryPoint (SPIR-V 1.4+ requires ALL global variables referenced by the entry point)
        {
            std::vector<uint32_t> ep;
            ep.push_back(spv::ExecGLCompute);
            ep.push_back(fn_id);
            AppendString(ep, "main");
            if (var_gid_) ep.push_back(var_gid_);
            if (var_lid_) ep.push_back(var_lid_);
            if (var_cb0_) ep.push_back(var_cb0_);
            if (var_icb_) ep.push_back(var_icb_);
            if (var_tgsm_) ep.push_back(var_tgsm_);
            for (uint32_t id : var_samplers_) if (id) ep.push_back(id);
            for (uint32_t id : var_srvs_) if (id) ep.push_back(id);
            for (uint32_t id : var_uavs_) if (id) ep.push_back(id);
            EmitVec(out, spv::OpEntryPoint, ep);
        }

        // ExecutionMode LocalSize
        Emit(out, spv::OpExecutionMode, {fn_id, spv::ModeLocalSize, lx, ly, lz});

        // Decorations
        out.insert(out.end(), decorations_.begin(), decorations_.end());

        // Types, Constants, Global Variables
        out.insert(out.end(), types_.begin(), types_.end());

        // Function main()
        Emit(out, spv::OpFunction, {t_void_, fn_id, 0u, t_fn_});
        Emit(out, spv::OpLabel, {entry_lbl});
        out.insert(out.end(), func_vars_.begin(), func_vars_.end());
        out.insert(out.end(), body_.begin(), body_.end());
        if (!ended_with_ret_) {
            Emit(out, spv::OpReturn, {});
        }
        Emit(out, spv::OpFunctionEnd, {});

        // Patch bound word
        out[3] = next_id_;
    }

    uint32_t next_id_ = 1u;
    uint32_t ext_glsl_ = 0u;
    uint32_t t_void_ = 0u, t_fn_ = 0u, t_bool_ = 0u, t_bvec4_ = 0u;
    uint32_t t_f32_ = 0u, t_vec2_ = 0u, t_vec3_ = 0u, t_vec4_ = 0u;
    uint32_t t_u32_ = 0u, t_uvec2_ = 0u, t_uvec3_ = 0u, t_uvec4_ = 0u;
    uint32_t t_i32_ = 0u, t_ivec2_ = 0u, t_ivec4_ = 0u;
    uint32_t t_ptr_fn_vec4_ = 0u, t_ptr_in_uvec3_ = 0u;
    uint32_t t_tex2d_ = 0u, t_ptr_tex2d_ = 0u, t_sampler_ = 0u, t_ptr_sampler_ = 0u, t_sampled_tex2d_ = 0u;
    uint32_t t_uav2d_ = 0u, t_ptr_uav2d_ = 0u;
    uint32_t t_ptr_uni_uvec4_ = 0u, t_ptr_priv_vec4_ = 0u, t_ptr_wg_f32_ = 0u;

    uint32_t var_gid_ = 0u, var_lid_ = 0u, var_cb0_ = 0u, var_icb_ = 0u, var_tgsm_ = 0u;
    uint32_t cb0_vec4s_ = 0u;
    uint32_t tgsm_stride_words_ = 0u;
    std::array<uint32_t, DxbcBindingMap::kMaxSamplers> var_samplers_{};
    std::array<uint32_t, DxbcBindingMap::kMaxSrvs> var_srvs_{};
    std::array<uint32_t, DxbcBindingMap::kMaxUavs> var_uavs_{};
    std::vector<uint32_t> temps_;

    bool uses_image_query_ = false;
    bool uses_uav_write_no_fmt_ = false;
    bool ended_with_ret_ = false;

    std::unordered_map<uint32_t, uint32_t> const_u32_;
    std::unordered_map<uint32_t, uint32_t> const_i32_;
    std::unordered_map<uint32_t, uint32_t> const_f32_;
    std::unordered_map<uint64_t, uint32_t> const_ivec2_;

    std::vector<uint32_t> decorations_;
    std::vector<uint32_t> types_;
    std::vector<uint32_t> func_vars_;
    std::vector<uint32_t> body_;
};

} // namespace

DxbcSpirvResult TranslateDxbcComputeToSpirv(const uint8_t* dxbc, size_t size) {
    DxbcSpirvResult res{};
    if (!dxbc || size < 36u || dxbc[0] != 'D' || dxbc[1] != 'X' || dxbc[2] != 'B' || dxbc[3] != 'C') {
        res.error = "dxbc: invalid DXBC header";
        return res;
    }

    uint32_t chunk_count = 0;
    std::memcpy(&chunk_count, dxbc + 28u, 4u);
    if (chunk_count == 0u || chunk_count > 32u || 32u + static_cast<size_t>(chunk_count) * 4u > size) {
        res.error = "dxbc: invalid chunk table";
        return res;
    }

    const uint32_t* shex_words = nullptr;
    size_t shex_count = 0;
    for (uint32_t i = 0; i < chunk_count; ++i) {
        uint32_t coff = 0;
        std::memcpy(&coff, dxbc + 32u + static_cast<size_t>(i) * 4u, 4u);
        if (static_cast<size_t>(coff) + 8u > size) continue;
        uint32_t csz = 0;
        std::memcpy(&csz, dxbc + coff + 4u, 4u);
        if (static_cast<size_t>(coff) + 8u + static_cast<size_t>(csz) > size) continue;
        if ((std::memcmp(dxbc + coff, "SHEX", 4u) == 0 || std::memcmp(dxbc + coff, "SHDR", 4u) == 0) &&
            csz >= 8u) {
            uint32_t n_tok = 0;
            std::memcpy(&n_tok, dxbc + coff + 12u, 4u);
            if (static_cast<size_t>(n_tok) * 4u <= static_cast<size_t>(csz)) {
                shex_words = reinterpret_cast<const uint32_t*>(dxbc + coff + 8u);
                shex_count = n_tok;
                break;
            }
        }
    }
    if (!shex_words || shex_count < 2u) {
        res.error = "dxbc: missing SHEX/SHDR chunk";
        return res;
    }

    const uint32_t ver_tok = shex_words[0];
    if (((ver_tok >> 16) & 0xffffu) != 5u) {
        res.error = "dxbc: not a compute shader";
        return res;
    }

    SpirvEmitter em;
    em.InitBaseTypes();

    struct IfFrame {
        uint32_t else_lbl = 0;
        uint32_t merge_lbl = 0;
        bool has_else = false;
    };
    std::vector<IfFrame> if_stack;

    size_t idx = 2u;
    while (idx < shex_count) {
        const uint32_t tok = shex_words[idx];
        const uint32_t op = tok & 0x7ffu;

        if (op == dx::OpCustomData) {
            if (idx + 2u > shex_count) {
                res.error = "dxbc: truncated customdata";
                return res;
            }
            const uint32_t len = shex_words[idx + 1u];
            if (len < 2u || idx + len > shex_count) {
                res.error = "dxbc: invalid customdata length";
                return res;
            }
            const uint32_t cls = tok >> 11;
            if (cls == 3u) { // D3D10_SB_CUSTOMDATA_DCL_IMMEDIATE_CONSTANT_BUFFER
                std::vector<uint32_t> icb(shex_words + idx + 2u, shex_words + idx + len);
                em.DeclareIcb(icb);
            }
            idx += len;
            continue;
        }

        uint32_t len = (tok >> 24) & 0x7fu;
        if (len == 0u) len = 1u;
        const size_t end = idx + len;
        if (end > shex_count) {
            res.error = "dxbc: instruction overruns SHEX";
            return res;
        }

        // Declarations
        if (op == dx::OpDclGlobalFlags) {
            idx = end;
            continue;
        }
        if (op == dx::OpDclThreadGroup && len >= 4u) {
            res.local_size_x = std::max(1u, shex_words[idx + 1u]);
            res.local_size_y = std::max(1u, shex_words[idx + 2u]);
            res.local_size_z = std::max(1u, shex_words[idx + 3u]);
            idx = end;
            continue;
        }
        if (op == dx::OpDclTemps && len >= 2u) {
            em.AllocateTemps(shex_words[idx + 1u]);
            idx = end;
            continue;
        }
        if (op == dx::OpDclConstantBuffer) {
            size_t cur = idx + 1u;
            Operand cb{};
            if (!DecodeSimpleOperand(shex_words, end, cur, cb) || cb.idx_dim < 2u) {
                res.error = "dxbc: bad dcl_constant_buffer";
                return res;
            }
            if (cb.idx[0].imm == 0u) {
                res.uses_cb0 = true;
                res.cb0_vec4_count = std::max(1u, cb.idx[1].imm);
                em.DeclareCb0(res.cb0_vec4_count);
            }
            idx = end;
            continue;
        }
        if (op == dx::OpDclSampler) {
            size_t cur = idx + 1u;
            Operand s{};
            if (!DecodeSimpleOperand(shex_words, end, cur, s) || s.idx_dim < 1u) {
                res.error = "dxbc: bad dcl_sampler";
                return res;
            }
            if (s.idx[0].imm < DxbcBindingMap::kMaxSamplers) {
                res.sampler_mask |= (1u << s.idx[0].imm);
                em.DeclareSampler(s.idx[0].imm);
            }
            idx = end;
            continue;
        }
        if (op == dx::OpDclResource) {
            size_t cur = idx + 1u;
            Operand t{};
            if (!DecodeSimpleOperand(shex_words, end, cur, t) || t.idx_dim < 1u) {
                res.error = "dxbc: bad dcl_resource";
                return res;
            }
            if (t.idx[0].imm < DxbcBindingMap::kMaxSrvs) {
                res.srv_mask |= (1u << t.idx[0].imm);
                em.DeclareSrv(t.idx[0].imm);
            }
            idx = end;
            continue;
        }
        if (op == dx::OpDclUavTyped) {
            size_t cur = idx + 1u;
            Operand u{};
            if (!DecodeSimpleOperand(shex_words, end, cur, u) || u.idx_dim < 1u) {
                res.error = "dxbc: bad dcl_uav_typed";
                return res;
            }
            if (u.idx[0].imm < DxbcBindingMap::kMaxUavs) {
                res.uav_mask |= (1u << u.idx[0].imm);
                em.DeclareUav(u.idx[0].imm);
            }
            idx = end;
            continue;
        }
        if (op == dx::OpDclTgsmStructured) {
            size_t cur = idx + 1u;
            Operand g{};
            if (!DecodeSimpleOperand(shex_words, end, cur, g) || cur + 2u > end) {
                res.error = "dxbc: bad dcl_tgsm_structured";
                return res;
            }
            em.DeclareTgsm(shex_words[cur], shex_words[cur + 1u]);
            idx = end;
            continue;
        }
        if (op == dx::OpDclInput) {
            size_t cur = idx + 1u;
            Operand inp{};
            if (DecodeSimpleOperand(shex_words, end, cur, inp)) {
                if (inp.type == dx::OperandThreadId) em.EnsureGlobalInvocationId();
                else if (inp.type == dx::OperandThreadIdInGroup) em.EnsureLocalInvocationId();
            }
            idx = end;
            continue;
        }

        // Control flow
        if (op == dx::OpRet) {
            if (if_stack.empty()) {
                SpirvEmitter::Emit(em.body_, spv::OpReturn, {});
                em.ended_with_ret_ = true;
            } else {
                SpirvEmitter::Emit(em.body_, spv::OpReturn, {});
            }
            idx = end;
            continue;
        }

        // Extended opcode tokens (sample offsets, resource dim, return type)
        size_t cur = idx + 1u;
        bool has_offset = false;
        int32_t off_u = 0, off_v = 0;
        bool ext = (tok >> 31) != 0u;
        while (ext) {
            if (cur >= end) {
                res.error = "dxbc: truncated extended opcode";
                return res;
            }
            const uint32_t et = shex_words[cur++];
            if ((et & 0x3fu) == 1u) { // SAMPLE_CONTROLS (aoffimmi)
                has_offset = true;
                off_u = SignExtend4(et >> 9);
                off_v = SignExtend4(et >> 13);
            }
            ext = (et >> 31) != 0u;
        }

        const bool sat = ((tok >> 13) & 1u) != 0u;
        auto decode_ops = [&](Operand* arr, int count_needed) -> bool {
            for (int k = 0; k < count_needed; ++k) {
                if (!DecodeSimpleOperand(shex_words, end, cur, arr[k])) return false;
            }
            return true;
        };

        Operand ops[6]{};
        switch (op) {
            case dx::OpIf: {
                if (!decode_ops(ops, 1)) { res.error = "dxbc: bad if"; return res; }
                const bool test_nz = ((tok >> 18) & 1u) != 0u;
                const uint32_t u4 = em.LoadUintVec4(ops[0]);
                const uint32_t ux = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpCompositeExtract, {em.t_u32_, ux, u4, 0u});
                const uint32_t cond = em.NextId();
                SpirvEmitter::Emit(em.body_, test_nz ? spv::OpINotEqual : spv::OpIEqual,
                                   {em.t_bool_, cond, ux, em.ConstU32(0u)});
                const uint32_t then_lbl = em.NextId();
                const uint32_t else_lbl = em.NextId();
                const uint32_t merge_lbl = em.NextId();
                // Peek if this if-block has a matching else before its endif.
                bool has_else = false;
                {
                    int depth = 1;
                    size_t scan = end;
                    while (scan < shex_count && depth > 0) {
                        const uint32_t st = shex_words[scan];
                        const uint32_t sop = st & 0x7ffu;
                        uint32_t slen = (sop == dx::OpCustomData && scan + 1u < shex_count)
                                            ? shex_words[scan + 1u]
                                            : ((st >> 24) & 0x7fu);
                        if (slen == 0u) slen = 1u;
                        if (sop == dx::OpIf) ++depth;
                        else if (sop == dx::OpEndIf) --depth;
                        else if (sop == dx::OpElse && depth == 1) { has_else = true; break; }
                        scan += slen;
                    }
                }
                SpirvEmitter::Emit(em.body_, spv::OpSelectionMerge, {merge_lbl, 0u});
                SpirvEmitter::Emit(em.body_, spv::OpBranchConditional,
                                   {cond, then_lbl, has_else ? else_lbl : merge_lbl});
                SpirvEmitter::Emit(em.body_, spv::OpLabel, {then_lbl});
                if_stack.push_back({else_lbl, merge_lbl, has_else});
                break;
            }
            case dx::OpElse: {
                if (if_stack.empty() || !if_stack.back().has_else) {
                    res.error = "dxbc: unmatched else";
                    return res;
                }
                SpirvEmitter::Emit(em.body_, spv::OpBranch, {if_stack.back().merge_lbl});
                SpirvEmitter::Emit(em.body_, spv::OpLabel, {if_stack.back().else_lbl});
                break;
            }
            case dx::OpEndIf: {
                if (if_stack.empty()) {
                    res.error = "dxbc: unmatched endif";
                    return res;
                }
                const uint32_t ml = if_stack.back().merge_lbl;
                if_stack.pop_back();
                SpirvEmitter::Emit(em.body_, spv::OpBranch, {ml});
                SpirvEmitter::Emit(em.body_, spv::OpLabel, {ml});
                break;
            }
            case dx::OpMov: {
                if (!decode_ops(ops, 2)) { res.error = "dxbc: bad mov"; return res; }
                em.StoreVec4Masked(ops[0], em.LoadFloatVec4(ops[1]), sat);
                break;
            }
            case dx::OpMovC: {
                if (!decode_ops(ops, 4)) { res.error = "dxbc: bad movc"; return res; }
                const uint32_t cu = em.LoadUintVec4(ops[1]);
                const uint32_t z4 = em.NextId();
                const uint32_t z = em.ConstU32(0u);
                SpirvEmitter::Emit(em.body_, spv::OpCompositeConstruct, {em.t_uvec4_, z4, z, z, z, z});
                const uint32_t cond = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpINotEqual, {em.t_bvec4_, cond, cu, z4});
                const uint32_t a = em.LoadFloatVec4(ops[2]);
                const uint32_t b = em.LoadFloatVec4(ops[3]);
                const uint32_t sel = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpSelect, {em.t_vec4_, sel, cond, a, b});
                em.StoreVec4Masked(ops[0], sel, sat);
                break;
            }
            case dx::OpAdd:
            case dx::OpMul:
            case dx::OpDiv: {
                if (!decode_ops(ops, 3)) { res.error = "dxbc: bad float binop"; return res; }
                const uint32_t a = em.LoadFloatVec4(ops[1]);
                const uint32_t b = em.LoadFloatVec4(ops[2]);
                const uint32_t r = em.NextId();
                const uint32_t spv_op = (op == dx::OpAdd) ? spv::OpFAdd
                                        : (op == dx::OpMul) ? spv::OpFMul
                                                            : spv::OpFDiv;
                SpirvEmitter::Emit(em.body_, spv_op, {em.t_vec4_, r, a, b});
                em.StoreVec4Masked(ops[0], r, sat);
                break;
            }
            case dx::OpMad: {
                if (!decode_ops(ops, 4)) { res.error = "dxbc: bad mad"; return res; }
                const uint32_t a = em.LoadFloatVec4(ops[1]);
                const uint32_t b = em.LoadFloatVec4(ops[2]);
                const uint32_t c = em.LoadFloatVec4(ops[3]);
                const uint32_t r = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpExtInst, {em.t_vec4_, r, em.ext_glsl_, spv::GlslFma, a, b, c});
                em.StoreVec4Masked(ops[0], r, sat);
                break;
            }
            case dx::OpMin:
            case dx::OpMax: {
                if (!decode_ops(ops, 3)) { res.error = "dxbc: bad min/max"; return res; }
                const uint32_t a = em.LoadFloatVec4(ops[1]);
                const uint32_t b = em.LoadFloatVec4(ops[2]);
                const uint32_t r = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpExtInst,
                                   {em.t_vec4_, r, em.ext_glsl_,
                                    (op == dx::OpMin) ? spv::GlslFMin : spv::GlslFMax, a, b});
                em.StoreVec4Masked(ops[0], r, sat);
                break;
            }
            case dx::OpExp:
            case dx::OpLog: {
                if (!decode_ops(ops, 2)) { res.error = "dxbc: bad exp/log"; return res; }
                const uint32_t a = em.LoadFloatVec4(ops[1]);
                const uint32_t r = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpExtInst,
                                   {em.t_vec4_, r, em.ext_glsl_,
                                    (op == dx::OpExp) ? spv::GlslExp2 : spv::GlslLog2, a});
                em.StoreVec4Masked(ops[0], r, sat);
                break;
            }
            case dx::OpDp3:
            case dx::OpDp4: {
                if (!decode_ops(ops, 3)) { res.error = "dxbc: bad dp3/dp4"; return res; }
                const uint32_t a = em.LoadFloatVec4(ops[1]);
                const uint32_t b = em.LoadFloatVec4(ops[2]);
                uint32_t dot_s = 0u;
                if (op == dx::OpDp4) {
                    dot_s = em.NextId();
                    SpirvEmitter::Emit(em.body_, spv::OpDot, {em.t_f32_, dot_s, a, b});
                } else {
                    const uint32_t a3 = em.NextId();
                    const uint32_t b3 = em.NextId();
                    SpirvEmitter::Emit(em.body_, spv::OpVectorShuffle, {em.t_vec3_, a3, a, a, 0u, 1u, 2u});
                    SpirvEmitter::Emit(em.body_, spv::OpVectorShuffle, {em.t_vec3_, b3, b, b, 0u, 1u, 2u});
                    dot_s = em.NextId();
                    SpirvEmitter::Emit(em.body_, spv::OpDot, {em.t_f32_, dot_s, a3, b3});
                }
                const uint32_t splat = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpCompositeConstruct, {em.t_vec4_, splat, dot_s, dot_s, dot_s, dot_s});
                em.StoreVec4Masked(ops[0], splat, sat);
                break;
            }
            case dx::OpLt: {
                if (!decode_ops(ops, 3)) { res.error = "dxbc: bad lt"; return res; }
                const uint32_t a = em.LoadFloatVec4(ops[1]);
                const uint32_t b = em.LoadFloatVec4(ops[2]);
                const uint32_t cmp = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpFOrdLessThan, {em.t_bvec4_, cmp, a, b});
                const uint32_t all1 = em.ConstU32(0xffffffffu);
                const uint32_t all0 = em.ConstU32(0u);
                const uint32_t t4 = em.NextId();
                const uint32_t f4 = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpCompositeConstruct, {em.t_uvec4_, t4, all1, all1, all1, all1});
                SpirvEmitter::Emit(em.body_, spv::OpCompositeConstruct, {em.t_uvec4_, f4, all0, all0, all0, all0});
                const uint32_t sel = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpSelect, {em.t_uvec4_, sel, cmp, t4, f4});
                em.StoreUintVec4Masked(ops[0], sel);
                break;
            }
            case dx::OpIEq: {
                if (!decode_ops(ops, 3)) { res.error = "dxbc: bad ieq"; return res; }
                const uint32_t a = em.LoadUintVec4(ops[1]);
                const uint32_t b = em.LoadUintVec4(ops[2]);
                const uint32_t cmp = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpIEqual, {em.t_bvec4_, cmp, a, b});
                const uint32_t all1 = em.ConstU32(0xffffffffu);
                const uint32_t all0 = em.ConstU32(0u);
                const uint32_t t4 = em.NextId();
                const uint32_t f4 = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpCompositeConstruct, {em.t_uvec4_, t4, all1, all1, all1, all1});
                SpirvEmitter::Emit(em.body_, spv::OpCompositeConstruct, {em.t_uvec4_, f4, all0, all0, all0, all0});
                const uint32_t sel = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpSelect, {em.t_uvec4_, sel, cmp, t4, f4});
                em.StoreUintVec4Masked(ops[0], sel);
                break;
            }
            case dx::OpIAdd:
            case dx::OpAnd:
            case dx::OpIShl:
            case dx::OpUShr: {
                if (!decode_ops(ops, 3)) { res.error = "dxbc: bad int binop"; return res; }
                const uint32_t a = em.LoadUintVec4(ops[1]);
                const uint32_t b = em.LoadUintVec4(ops[2]);
                const uint32_t r = em.NextId();
                const uint32_t sop = (op == dx::OpIAdd) ? spv::OpIAdd
                                     : (op == dx::OpAnd) ? spv::OpBitwiseAnd
                                     : (op == dx::OpIShl) ? spv::OpShiftLeftLogical
                                                          : spv::OpShiftRightLogical;
                SpirvEmitter::Emit(em.body_, sop, {em.t_uvec4_, r, a, b});
                em.StoreUintVec4Masked(ops[0], r);
                break;
            }
            case dx::OpIMul: {
                if (!decode_ops(ops, 4)) { res.error = "dxbc: bad imul"; return res; }
                const uint32_t a = em.LoadIntVec4(ops[2]);
                const uint32_t b = em.LoadIntVec4(ops[3]);
                const uint32_t lo = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpIMul, {em.t_ivec4_, lo, a, b});
                em.StoreIntVec4Masked(ops[1], lo);
                if (ops[0].type != dx::OperandNull) {
                    const uint32_t z = em.ConstI32(0);
                    const uint32_t z4 = em.NextId();
                    SpirvEmitter::Emit(em.body_, spv::OpCompositeConstruct, {em.t_ivec4_, z4, z, z, z, z});
                    em.StoreIntVec4Masked(ops[0], z4);
                }
                break;
            }
            case dx::OpIMad: {
                if (!decode_ops(ops, 4)) { res.error = "dxbc: bad imad"; return res; }
                const uint32_t a = em.LoadIntVec4(ops[1]);
                const uint32_t b = em.LoadIntVec4(ops[2]);
                const uint32_t c = em.LoadIntVec4(ops[3]);
                const uint32_t p = em.NextId();
                const uint32_t s = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpIMul, {em.t_ivec4_, p, a, b});
                SpirvEmitter::Emit(em.body_, spv::OpIAdd, {em.t_ivec4_, s, p, c});
                em.StoreIntVec4Masked(ops[0], s);
                break;
            }
            case dx::OpIToF: {
                if (!decode_ops(ops, 2)) { res.error = "dxbc: bad itof"; return res; }
                const uint32_t a = em.LoadIntVec4(ops[1]);
                const uint32_t r = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpConvertSToF, {em.t_vec4_, r, a});
                em.StoreVec4Masked(ops[0], r, sat);
                break;
            }
            case dx::OpUToF: {
                if (!decode_ops(ops, 2)) { res.error = "dxbc: bad utof"; return res; }
                const uint32_t a = em.LoadUintVec4(ops[1]);
                const uint32_t r = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpConvertUToF, {em.t_vec4_, r, a});
                em.StoreVec4Masked(ops[0], r, sat);
                break;
            }
            case dx::OpFToU: {
                if (!decode_ops(ops, 2)) { res.error = "dxbc: bad ftou"; return res; }
                const uint32_t a = em.LoadFloatVec4(ops[1]);
                const uint32_t r = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpConvertFToU, {em.t_uvec4_, r, a});
                em.StoreUintVec4Masked(ops[0], r);
                break;
            }
            case dx::OpUbfe: {
                // DXBC: ubfe dst, width, offset, src
                if (!decode_ops(ops, 4)) { res.error = "dxbc: bad ubfe"; return res; }
                const uint32_t width = em.LoadUintVec4(ops[1]);
                const uint32_t offset = em.LoadUintVec4(ops[2]);
                const uint32_t src = em.LoadUintVec4(ops[3]);
                uint32_t comps[4]{};
                for (uint32_t c = 0; c < 4u; ++c) {
                    const uint32_t cs = em.NextId();
                    const uint32_t co = em.NextId();
                    const uint32_t cw = em.NextId();
                    SpirvEmitter::Emit(em.body_, spv::OpCompositeExtract, {em.t_u32_, cs, src, c});
                    SpirvEmitter::Emit(em.body_, spv::OpCompositeExtract, {em.t_u32_, co, offset, c});
                    SpirvEmitter::Emit(em.body_, spv::OpCompositeExtract, {em.t_u32_, cw, width, c});
                    comps[c] = em.NextId();
                    SpirvEmitter::Emit(em.body_, spv::OpBitFieldUExtract, {em.t_u32_, comps[c], cs, co, cw});
                }
                const uint32_t r = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpCompositeConstruct,
                                   {em.t_uvec4_, r, comps[0], comps[1], comps[2], comps[3]});
                em.StoreUintVec4Masked(ops[0], r);
                break;
            }
            case dx::OpBfi: {
                // DXBC: bfi dst, width, offset, insert, base
                if (!decode_ops(ops, 5)) { res.error = "dxbc: bad bfi"; return res; }
                const uint32_t width = em.LoadUintVec4(ops[1]);
                const uint32_t offset = em.LoadUintVec4(ops[2]);
                const uint32_t ins = em.LoadUintVec4(ops[3]);
                const uint32_t base = em.LoadUintVec4(ops[4]);
                uint32_t comps[4]{};
                for (uint32_t c = 0; c < 4u; ++c) {
                    const uint32_t cb = em.NextId();
                    const uint32_t ci = em.NextId();
                    const uint32_t co = em.NextId();
                    const uint32_t cw = em.NextId();
                    SpirvEmitter::Emit(em.body_, spv::OpCompositeExtract, {em.t_u32_, cb, base, c});
                    SpirvEmitter::Emit(em.body_, spv::OpCompositeExtract, {em.t_u32_, ci, ins, c});
                    SpirvEmitter::Emit(em.body_, spv::OpCompositeExtract, {em.t_u32_, co, offset, c});
                    SpirvEmitter::Emit(em.body_, spv::OpCompositeExtract, {em.t_u32_, cw, width, c});
                    comps[c] = em.NextId();
                    SpirvEmitter::Emit(em.body_, spv::OpBitFieldInsert, {em.t_u32_, comps[c], cb, ci, co, cw});
                }
                const uint32_t r = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpCompositeConstruct,
                                   {em.t_uvec4_, r, comps[0], comps[1], comps[2], comps[3]});
                em.StoreUintVec4Masked(ops[0], r);
                break;
            }
            case dx::OpResInfo: {
                // resinfo dst, mipLevel, t# | u#
                if (!decode_ops(ops, 3)) { res.error = "dxbc: bad resinfo"; return res; }
                em.uses_image_query_ = true;
                const uint32_t slot = ops[2].idx[0].imm;
                const uint32_t sz2 = em.NextId();
                uint32_t lvls = 0u;
                if (ops[2].type == dx::OperandUav) {
                    const uint32_t uvar = em.DeclareUav(slot);
                    const uint32_t img = em.NextId();
                    SpirvEmitter::Emit(em.body_, spv::OpLoad, {em.t_uav2d_, img, uvar});
                    SpirvEmitter::Emit(em.body_, spv::OpImageQuerySize, {em.t_ivec2_, sz2, img});
                    lvls = em.ConstI32(1);
                } else {
                    const uint32_t mip4 = em.LoadIntVec4(ops[1]);
                    const uint32_t mip = em.NextId();
                    SpirvEmitter::Emit(em.body_, spv::OpCompositeExtract, {em.t_i32_, mip, mip4, 0u});
                    const uint32_t tvar = em.DeclareSrv(slot);
                    const uint32_t img = em.NextId();
                    SpirvEmitter::Emit(em.body_, spv::OpLoad, {em.t_tex2d_, img, tvar});
                    SpirvEmitter::Emit(em.body_, spv::OpImageQuerySizeLod, {em.t_ivec2_, sz2, img, mip});
                    lvls = em.NextId();
                    SpirvEmitter::Emit(em.body_, spv::OpImageQueryLevels, {em.t_i32_, lvls, img});
                }
                const uint32_t iw = em.NextId();
                const uint32_t ih = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpCompositeExtract, {em.t_i32_, iw, sz2, 0u});
                SpirvEmitter::Emit(em.body_, spv::OpCompositeExtract, {em.t_i32_, ih, sz2, 1u});
                const uint32_t i4 = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpCompositeConstruct,
                                   {em.t_ivec4_, i4, iw, ih, em.ConstI32(0), lvls});
                const uint32_t ret_mode = (tok >> 11) & 3u;
                if (ret_mode == 2u) { // uint
                    const uint32_t u4 = em.NextId();
                    SpirvEmitter::Emit(em.body_, spv::OpBitcast, {em.t_uvec4_, u4, i4});
                    const uint32_t sw = em.NextId();
                    SpirvEmitter::Emit(em.body_, spv::OpVectorShuffle,
                                       {em.t_uvec4_, sw, u4, u4, ops[2].swiz[0], ops[2].swiz[1],
                                        ops[2].swiz[2], ops[2].swiz[3]});
                    em.StoreUintVec4Masked(ops[0], sw);
                } else {
                    const uint32_t f4 = em.NextId();
                    SpirvEmitter::Emit(em.body_, spv::OpConvertSToF, {em.t_vec4_, f4, i4});
                    uint32_t res_f4 = f4;
                    if (ret_mode == 1u) { // rcpFloat: (1/w, 1/h, 0, levels)
                        const uint32_t fw = em.NextId();
                        const uint32_t fh = em.NextId();
                        const uint32_t fl = em.NextId();
                        SpirvEmitter::Emit(em.body_, spv::OpCompositeExtract, {em.t_f32_, fw, f4, 0u});
                        SpirvEmitter::Emit(em.body_, spv::OpCompositeExtract, {em.t_f32_, fh, f4, 1u});
                        SpirvEmitter::Emit(em.body_, spv::OpCompositeExtract, {em.t_f32_, fl, f4, 3u});
                        const uint32_t rw = em.NextId();
                        const uint32_t rh = em.NextId();
                        SpirvEmitter::Emit(em.body_, spv::OpFDiv, {em.t_f32_, rw, em.ConstF32(1.0f), fw});
                        SpirvEmitter::Emit(em.body_, spv::OpFDiv, {em.t_f32_, rh, em.ConstF32(1.0f), fh});
                        res_f4 = em.NextId();
                        SpirvEmitter::Emit(em.body_, spv::OpCompositeConstruct,
                                           {em.t_vec4_, res_f4, rw, rh, em.ConstF32(0.0f), fl});
                    }
                    const uint32_t sw = em.SwizzleVec4(res_f4, ops[2].swiz);
                    em.StoreVec4Masked(ops[0], sw, false);
                }
                break;
            }
            case dx::OpSampleL: {
                // sample_l dst, coord, t#, s#, lod
                if (!decode_ops(ops, 5)) { res.error = "dxbc: bad sample_l"; return res; }
                const uint32_t coord4 = em.LoadFloatVec4(ops[1]);
                const uint32_t coord2 = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpVectorShuffle, {em.t_vec2_, coord2, coord4, coord4, 0u, 1u});
                const uint32_t lod4 = em.LoadFloatVec4(ops[4]);
                const uint32_t lod = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpCompositeExtract, {em.t_f32_, lod, lod4, 0u});
                const uint32_t tvar = em.DeclareSrv(ops[2].idx[0].imm);
                const uint32_t svar = em.DeclareSampler(ops[3].idx[0].imm);
                const uint32_t img = em.NextId();
                const uint32_t smp = em.NextId();
                const uint32_t si = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpLoad, {em.t_tex2d_, img, tvar});
                SpirvEmitter::Emit(em.body_, spv::OpLoad, {em.t_sampler_, smp, svar});
                SpirvEmitter::Emit(em.body_, spv::OpSampledImage, {em.t_sampled_tex2d_, si, img, smp});
                const uint32_t sampled = em.NextId();
                if (has_offset) {
                    const uint32_t coff = em.ConstIVec2(off_u, off_v);
                    SpirvEmitter::Emit(em.body_, spv::OpImageSampleExplicitLod,
                                       {em.t_vec4_, sampled, si, coord2,
                                        spv::ImgOpLod | spv::ImgOpConstOffset, lod, coff});
                } else {
                    SpirvEmitter::Emit(em.body_, spv::OpImageSampleExplicitLod,
                                       {em.t_vec4_, sampled, si, coord2, spv::ImgOpLod, lod});
                }
                const uint32_t sw = em.SwizzleVec4(sampled, ops[2].swiz);
                em.StoreVec4Masked(ops[0], sw, false);
                break;
            }
            case dx::OpLd: {
                // ld dst, coord_i32(x,y,z,mip), t#
                if (!decode_ops(ops, 3)) { res.error = "dxbc: bad ld"; return res; }
                const uint32_t c4 = em.LoadIntVec4(ops[1]);
                const uint32_t c2 = em.NextId();
                const uint32_t mip = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpVectorShuffle, {em.t_ivec2_, c2, c4, c4, 0u, 1u});
                SpirvEmitter::Emit(em.body_, spv::OpCompositeExtract, {em.t_i32_, mip, c4, 3u});
                const uint32_t tvar = em.DeclareSrv(ops[2].idx[0].imm);
                const uint32_t img = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpLoad, {em.t_tex2d_, img, tvar});
                const uint32_t fetched = em.NextId();
                if (has_offset) {
                    const uint32_t coff = em.ConstIVec2(off_u, off_v);
                    SpirvEmitter::Emit(em.body_, spv::OpImageFetch,
                                       {em.t_vec4_, fetched, img, c2,
                                        spv::ImgOpLod | spv::ImgOpConstOffset, mip, coff});
                } else {
                    SpirvEmitter::Emit(em.body_, spv::OpImageFetch,
                                       {em.t_vec4_, fetched, img, c2, spv::ImgOpLod, mip});
                }
                const uint32_t sw = em.SwizzleVec4(fetched, ops[2].swiz);
                em.StoreVec4Masked(ops[0], sw, false);
                break;
            }
            case dx::OpStoreUavTyped: {
                // store_uav_typed u#, coord, value
                if (!decode_ops(ops, 3)) { res.error = "dxbc: bad store_uav_typed"; return res; }
                const uint32_t uvar = em.DeclareUav(ops[0].idx[0].imm);
                const uint32_t c4 = em.LoadIntVec4(ops[1]);
                const uint32_t c2 = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpVectorShuffle, {em.t_ivec2_, c2, c4, c4, 0u, 1u});
                const uint32_t val = em.LoadFloatVec4(ops[2]);
                const uint32_t img = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpLoad, {em.t_uav2d_, img, uvar});
                SpirvEmitter::Emit(em.body_, spv::OpImageWrite, {img, c2, val});
                break;
            }
            case dx::OpStoreStructured: {
                // store_structured g0.mask, struct_idx, byte_offset, value
                if (!decode_ops(ops, 4) || !em.var_tgsm_) {
                    res.error = "dxbc: bad store_structured";
                    return res;
                }
                const uint32_t sidx4 = em.LoadUintVec4(ops[1]);
                const uint32_t sidx = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpCompositeExtract, {em.t_u32_, sidx, sidx4, 0u});
                const uint32_t boff4 = em.LoadUintVec4(ops[2]);
                const uint32_t boff = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpCompositeExtract, {em.t_u32_, boff, boff4, 0u});
                const uint32_t woff = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpShiftRightLogical, {em.t_u32_, woff, boff, em.ConstU32(2u)});
                const uint32_t row = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpIMul, {em.t_u32_, row, sidx, em.ConstU32(em.tgsm_stride_words_)});
                const uint32_t base = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpIAdd, {em.t_u32_, base, row, woff});
                const uint32_t val = em.LoadFloatVec4(ops[3]);
                uint32_t lane = 0u;
                for (uint32_t c = 0; c < 4u; ++c) {
                    if ((ops[0].mask & (1u << c)) == 0u) continue;
                    const uint32_t addr = (lane == 0u) ? base : em.NextId();
                    if (lane > 0u) {
                        SpirvEmitter::Emit(em.body_, spv::OpIAdd, {em.t_u32_, addr, base, em.ConstU32(lane)});
                    }
                    const uint32_t comp = em.NextId();
                    SpirvEmitter::Emit(em.body_, spv::OpCompositeExtract, {em.t_f32_, comp, val, c});
                    const uint32_t ptr = em.NextId();
                    SpirvEmitter::Emit(em.body_, spv::OpAccessChain, {em.t_ptr_wg_f32_, ptr, em.var_tgsm_, addr});
                    SpirvEmitter::Emit(em.body_, spv::OpStore, {ptr, comp});
                    ++lane;
                }
                break;
            }
            case dx::OpLdStructured: {
                // ld_structured dst.mask, struct_idx, byte_offset, g0.swiz
                if (!decode_ops(ops, 4) || !em.var_tgsm_) {
                    res.error = "dxbc: bad ld_structured";
                    return res;
                }
                const uint32_t sidx4 = em.LoadUintVec4(ops[1]);
                const uint32_t sidx = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpCompositeExtract, {em.t_u32_, sidx, sidx4, 0u});
                const uint32_t boff4 = em.LoadUintVec4(ops[2]);
                const uint32_t boff = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpCompositeExtract, {em.t_u32_, boff, boff4, 0u});
                const uint32_t woff = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpShiftRightLogical, {em.t_u32_, woff, boff, em.ConstU32(2u)});
                const uint32_t row = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpIMul, {em.t_u32_, row, sidx, em.ConstU32(em.tgsm_stride_words_)});
                const uint32_t base = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpIAdd, {em.t_u32_, base, row, woff});
                uint32_t loaded[4]{};
                for (uint32_t c = 0; c < 4u; ++c) {
                    if ((ops[0].mask & (1u << c)) == 0u) {
                        loaded[c] = em.ConstF32(0.0f);
                        continue;
                    }
                    const uint32_t swc = ops[3].swiz[c];
                    const uint32_t addr = (swc == 0u) ? base : em.NextId();
                    if (swc > 0u) {
                        SpirvEmitter::Emit(em.body_, spv::OpIAdd, {em.t_u32_, addr, base, em.ConstU32(swc)});
                    }
                    const uint32_t ptr = em.NextId();
                    SpirvEmitter::Emit(em.body_, spv::OpAccessChain, {em.t_ptr_wg_f32_, ptr, em.var_tgsm_, addr});
                    loaded[c] = em.NextId();
                    SpirvEmitter::Emit(em.body_, spv::OpLoad, {em.t_f32_, loaded[c], ptr});
                }
                const uint32_t vec = em.NextId();
                SpirvEmitter::Emit(em.body_, spv::OpCompositeConstruct,
                                   {em.t_vec4_, vec, loaded[0], loaded[1], loaded[2], loaded[3]});
                em.StoreVec4Masked(ops[0], vec, false);
                break;
            }
            case dx::OpSync: {
                SpirvEmitter::Emit(em.body_, spv::OpControlBarrier,
                                   {em.ConstU32(spv::ScopeWorkgroup),
                                    em.ConstU32(spv::ScopeWorkgroup),
                                    em.ConstU32(spv::SemAcquireRelease | spv::SemWorkgroupMemory)});
                break;
            }
            default: {
                char buf[64]{};
                std::snprintf(buf, sizeof(buf), "dxbc: unsupported SM5 opcode 0x%02x", op);
                res.error = buf;
                return res;
            }
        }
        idx = end;
    }

    if (!if_stack.empty()) {
        res.error = "dxbc: unclosed if block";
        return res;
    }

    em.Finalize(res.spirv, res.local_size_x, res.local_size_y, res.local_size_z);
    res.ok = true;
    return res;
}

} // namespace mariachii::gpu
