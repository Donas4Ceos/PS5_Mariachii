#version 450
// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
layout(set = 0, binding = 0) uniform sampler2D u_tex;

layout(push_constant) uniform Push {
    vec4 color_scale;
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

void main() {
    vec3 tex_rgb = texture(u_tex, vec2(0.5, 0.5)).rgb;
    // Blend deterministic center texel (1.0, 1.0, 1.0) with push-constant scene color
    out_color = vec4(clamp(tex_rgb * pc.color_scale.rgb, 0.0, 1.0), 1.0);
    // Keep v_uv live without shifting center color
    if (v_uv.x < -10.0) out_color.r = 0.0;
}
