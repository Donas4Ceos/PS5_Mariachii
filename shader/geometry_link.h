// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "shader_recompiler/shader_info.h"

#include <spirv/unified1/spirv.hpp11>
#include <bit>
#include <cstdint>
#include <vector>

namespace mariachii::shader::geometry {

// Lichii omits both the output declaration and stores to a pruned generic.
// Keep whole vectors, all fixed-function outputs and the original guest indices.
inline void Prune(Shader::VaryingState& stores, const Shader::Info* consumer) {
    if (consumer && consumer->loads.Legacy()) return;
    for (uint32_t i = 0; i < Shader::IR::NUM_GENERICS; ++i) {
        if (consumer && (consumer->loads.Generic(i) || consumer->passthrough.Generic(i))) continue;
        for (uint32_t c = 0; c < 4; ++c) stores.Set(Shader::IR::Attribute::Generic0X + i * 4 + c, false);
    }
}

inline uint32_t GenericMask(const Shader::VaryingState* stores) {
    static_assert(Shader::IR::NUM_GENERICS == 32);
    uint32_t mask = 0;
    if (stores) {
        for (uint32_t i = 0; i < Shader::IR::NUM_GENERICS; ++i)
            if (stores->Generic(i)) mask |= 1u << i;
    }
    return mask;
}

// Sirit emits a Location on each generic variable. Change only the link
// decorations, after indexed attribute accesses and interpolation are lowered.
inline void Pack(std::vector<uint32_t>& code, const Shader::VaryingState* inputs,
                 const Shader::VaryingState* outputs) {
    const uint32_t in = GenericMask(inputs), out = GenericMask(outputs);
    if (!(in | out) || code.size() <= 5) return;
    std::vector<uint32_t> locations(code[3]);
    std::vector<uint8_t> is_patch(code[3], 0u);
    for (size_t i = 5; i < code.size();) {
        const auto op = static_cast<spv::Op>(code[i] & 0xffffu);
        const uint32_t size = code[i] >> 16;
        if (op == spv::Op::OpFunction || !size || size > code.size() - i) break;
        if (op == spv::Op::OpDecorate && size == 4 &&
            code[i + 2] == static_cast<uint32_t>(spv::Decoration::Location)) {
            if (code[i + 1] < locations.size()) locations[code[i + 1]] = static_cast<uint32_t>(i + 3);
        } else if (op == spv::Op::OpDecorate && size >= 3 &&
                   code[i + 2] == static_cast<uint32_t>(spv::Decoration::Patch)) {
            if (code[i + 1] < is_patch.size()) is_patch[code[i + 1]] = 1u;
        } else if (op == spv::Op::OpVariable && size >= 4) {
            const auto storage = static_cast<spv::StorageClass>(code[i + 3]);
            const uint32_t mask = storage == spv::StorageClass::Input ? in :
                                  storage == spv::StorageClass::Output ? out : 0u;
            const uint32_t id = code[i + 2];
            if (id < locations.size() && !is_patch[id]) {
                const uint32_t word = locations[id];
                if (word && code[word] < 32 && (mask & (1u << code[word])))
                    code[word] = static_cast<uint32_t>(std::popcount(mask & ((1u << code[word]) - 1u)));
            }
        }
        i += size;
    }
}

} // namespace mariachii::shader::geometry
