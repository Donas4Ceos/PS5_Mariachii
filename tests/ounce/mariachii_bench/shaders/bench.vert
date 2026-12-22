#version 450
// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_nrm;
layout(location = 2) in vec2 in_uv;

layout(set = 0, binding = 0) uniform FrameUbo {
    mat4 mvp;
    mat4 model;
    vec4 eye_pos;
    vec4 params; // x = time, y = theme, z = fps_ratio (0..1), w = audio_active
} ubo;

layout(push_constant) uniform DrawPush {
    vec4 mode_color; // x = mode (0=3d mesh, 1=hud bar, 2=star particle), yzw = tint
    vec4 rect;       // HUD rect: x0, y0, x1, y1 in NDC
} pc;

layout(location = 0) out vec3 v_world_pos;
layout(location = 1) out vec3 v_world_nrm;
layout(location = 2) out vec2 v_uv;
layout(location = 3) out vec4 v_tint;

void main() {
    float m = pc.mode_color.x;
    float w_mesh = 1.0 - step(0.5, m);
    float w_star = step(1.5, m);
    float w_hud = (1.0 - w_mesh) * (1.0 - w_star);

    // 3D mesh clip/world transform
    vec4 wp = ubo.model * vec4(in_pos, 1.0);
    vec4 clip_mesh = ubo.mvp * vec4(in_pos, 1.0);

    // HUD quad corner from vertex index 0..5 (branchless)
    int vi = gl_VertexIndex;
    float right_x = float(vi == 1 || vi == 2 || vi == 4);
    float bot_y = float(vi == 2 || vi == 4 || vi == 5);
    vec2 hud_p = vec2(mix(pc.rect.x, pc.rect.z, right_x), mix(pc.rect.y, pc.rect.w, bot_y));
    vec4 clip_hud = vec4(hud_p, 0.01, 1.0);

    // Star particle quad from compute SSBO
    vec4 clip_star = vec4(in_pos.xy, 0.99, 1.0);

    gl_Position = clip_mesh * w_mesh + clip_hud * w_hud + clip_star * w_star;
    v_world_pos = wp.xyz * w_mesh;
    v_world_nrm = (mat3(ubo.model) * in_nrm) * w_mesh + vec3(0.0, 0.0, 1.0) * (1.0 - w_mesh);
    v_uv = in_uv * (w_mesh + w_star) + vec2(0.5) * w_hud;
    v_tint = vec4(pc.mode_color.yzw, w_hud * 1.0 + w_star * 2.0);
}
