// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#version 450

layout(set = 0, binding = 0, std140) uniform DrawUbo {
    vec4 offset_scale;
    vec4 color;
} ubo;
layout(location = 0) out vec4 v_color;

void main() {
    vec2 p[3] = vec2[](vec2(0.0, -0.5), vec2(0.5, 0.5), vec2(-0.5, 0.5));
    vec2 pos = p[gl_VertexIndex % 3] * ubo.offset_scale.zw + ubo.offset_scale.xy;
    gl_Position = vec4(pos, 0.0, 1.0);
    v_color = ubo.color;
}
