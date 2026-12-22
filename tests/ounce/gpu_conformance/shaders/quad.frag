#version 450
// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
layout(set = 0, binding = 0) uniform sampler2D u_tex2d;
layout(set = 0, binding = 1) uniform sampler2D u_offscreen_rt;

layout(location = 0) in vec2 v_uv_tex;
layout(location = 1) in vec4 v_weights;

layout(location = 0) out vec4 out_color;

void main() {
    vec3 c_tex = texture(u_tex2d, v_uv_tex).rgb;
    vec3 c_rt = texture(u_offscreen_rt, v_weights.zw).rgb;
    vec3 rgb = clamp(c_tex * v_weights.x + c_rt * v_weights.y, 0.0, 1.0);
    out_color = vec4(rgb, 1.0);
}
