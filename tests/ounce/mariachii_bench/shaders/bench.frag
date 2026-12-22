#version 450
// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
layout(set = 0, binding = 0) uniform FrameUbo {
    mat4 mvp;
    mat4 model;
    vec4 eye_pos;
    vec4 params;
} ubo;

layout(set = 0, binding = 1) uniform sampler2D u_albedo;

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec3 v_world_nrm;
layout(location = 2) in vec2 v_uv;
layout(location = 3) in vec4 v_tint;

layout(location = 0) out vec4 out_color;

void main() {
    if (v_tint.w > 1.5) {
        float br = v_uv.x;
        float hue = v_uv.y * 6.2831853;
        vec3 col = (0.65 + 0.35 * cos(vec3(0.0, 2.1, 4.2) + hue)) * br;
        out_color = vec4(col, 1.0);
        return;
    }
    if (v_tint.w > 0.5) {
        out_color = vec4(v_tint.rgb, 1.0);
        return;
    }

    vec3 N = normalize(v_world_nrm);
    vec3 V = normalize(ubo.eye_pos.xyz - v_world_pos);
    vec3 L1 = normalize(vec3(0.7, 0.9, 0.6));
    vec3 L2 = normalize(vec3(-0.8, -0.3, 0.5));
    vec3 H1 = normalize(L1 + V);

    vec3 tex_c = texture(u_albedo, v_uv).rgb;
    vec3 base_c = mix(tex_c, v_tint.rgb, 0.55);

    float ndl1 = max(dot(N, L1), 0.0);
    float ndl2 = max(dot(N, L2), 0.0) * 0.35;
    float spec = pow(max(dot(N, H1), 0.0), 48.0) * 0.85;
    float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0) * 0.55;

    vec3 lit = base_c * (0.18 + ndl1 * 0.85 + ndl2) + vec3(spec) + v_tint.rgb * rim;
    out_color = vec4(clamp(lit, 0.0, 1.0), 1.0);
}
