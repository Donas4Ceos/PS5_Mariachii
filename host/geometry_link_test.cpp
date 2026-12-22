// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/geometry_link.h"

#include <spirv-tools/libspirv.hpp>
#include <cstdio>
#include <string>

using namespace mariachii::shader::geometry;
using Shader::IR::Attribute;

int main() {
    Shader::VaryingState vs{}, gs{};
    Shader::Info geometry{}, fragment{};
    for (uint32_t i = 0; i < 32; ++i) {
        vs.Set(Attribute::Generic0X + 4 * i);
        gs.Set(Attribute::Generic0X + 4 * i);
    }
    gs.Set(Attribute::PositionX);
    geometry.loads.Set(Attribute::Generic0X + 4 * 28 + 3);
    geometry.passthrough.Set(Attribute::Generic0X + 4 * 4);
    fragment.loads.Set(Attribute::Generic0X + 4 * 28);
    Prune(vs, &geometry);
    Prune(gs, &fragment);
    if (GenericMask(&vs) != ((1u << 28) | (1u << 4)) || GenericMask(&gs) != (1u << 28) ||
        !gs[Attribute::PositionX]) return 1;

    // Location 28 is both read and written. It packs differently on each edge.
    const std::string source = R"(
        OpCapability Shader
        OpCapability Geometry
        OpMemoryModel Logical GLSL450
        OpEntryPoint Geometry %main "main" %a %b %c %pos
        OpExecutionMode %main InputPoints
        OpExecutionMode %main OutputPoints
        OpExecutionMode %main OutputVertices 1
        OpDecorate %a Location 4
        OpDecorate %b Location 28
        OpDecorate %c Location 28
        OpDecorate %pos BuiltIn Position
        %void = OpTypeVoid
        %fn = OpTypeFunction %void
        %uint = OpTypeInt 32 0
        %one = OpConstant %uint 1
        %zero = OpConstant %uint 0
        %float = OpTypeFloat 32
        %vec = OpTypeVector %float 4
        %array = OpTypeArray %vec %one
        %input = OpTypePointer Input %array
        %ptr = OpTypePointer Input %vec
        %output = OpTypePointer Output %vec
        %a = OpVariable %input Input
        %b = OpVariable %input Input
        %c = OpVariable %output Output
        %pos = OpVariable %output Output
        %main = OpFunction %void None %fn
        %label = OpLabel
        %p = OpAccessChain %ptr %b %zero
        %v = OpLoad %vec %p
        OpStore %pos %v
        OpStore %c %v
        OpEmitVertex
        OpEndPrimitive
        OpReturn
        OpFunctionEnd
    )";
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
    tools.SetMessageConsumer([](spv_message_level_t, const char*, const spv_position_t&, const char* msg) {
        std::fprintf(stderr, "%s\n", msg);
    });
    auto expected = source;
    for (const auto& [from, to] : {std::pair{"%a Location 4", "%a Location 0"},
                                   std::pair{"%b Location 28", "%b Location 1"},
                                   std::pair{"%c Location 28", "%c Location 0"}}) {
        expected.replace(expected.find(from), std::char_traits<char>::length(from), to);
    }
    std::vector<uint32_t> code, reference;
    if (!tools.Assemble(source, &code) || !tools.Assemble(expected, &reference)) return 2;
    Pack(code, &vs, &gs);
    if (!tools.Validate(code) || code != reference) return 3;
    Prune(gs, nullptr);
    if (GenericMask(&gs) || !gs[Attribute::PositionX]) return 4;
    return 0;
}
