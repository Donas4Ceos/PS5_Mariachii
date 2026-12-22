#version 450
// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

struct UiInstance {
    vec4 rect;   // x, y, w, h in virtual pixels
    vec4 uv;     // u0, v0, u1, v1
    vec4 color0; // primary RGBA
    vec4 color1; // secondary / border RGBA
    vec4 params; // x = radius, y = border_px / glyph_id, z = shadow_px / grad_dir, w = mode
};

layout(std430, set = 0, binding = 0) readonly buffer InstanceBuf {
    UiInstance insts[];
};

layout(push_constant) uniform ScreenPush {
    vec2 inv_screen; // 1.0 / width, 1.0 / height
    uint base_instance;
    uint pad0;
} pc;

layout(location = 0) out vec2 v_local;   // pixel coords relative to rect center
layout(location = 1) out vec2 v_half;    // half-size (w/2, h/2)
layout(location = 2) out vec2 v_uv;      // texture uv
layout(location = 3) out vec2 v_norm;    // normalized [0..1] inside rect
layout(location = 4) flat out vec4 v_c0;
layout(location = 5) flat out vec4 v_c1;
layout(location = 6) flat out vec4 v_params;

void main() {
    uint idx = pc.base_instance + uint(gl_InstanceIndex);
    UiInstance q = insts[idx];

    // 6 vertices per quad (two triangles)
    vec2 corners[6] = vec2[6](
        vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(0.0, 1.0),
        vec2(1.0, 0.0), vec2(1.0, 1.0), vec2(0.0, 1.0)
    );
    vec2 c = corners[gl_VertexIndex];

    // Expand quad slightly for shadow mode (mode == 2) so soft blur never clips
    float pad = (q.params.w > 1.5 && q.params.w < 2.5) ? (q.params.z * 2.2 + 2.0) : 1.0;
    vec2 pos = q.rect.xy - vec2(pad) + c * (q.rect.zw + vec2(pad * 2.0));
    vec2 drawn = pos;
    if ((q.params.w == 4.0 || q.params.w == 10.0) && q.params.y != 0.0) {
        vec2 pivot = q.rect.xy + q.rect.zw * 0.5;
        float s = sin(q.params.y), c = cos(q.params.y);
        drawn = pivot + mat2(c, s, -s, c) * (pos - pivot);
    }
    vec2 ndc = drawn * pc.inv_screen * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);

    vec2 center = q.rect.xy + q.rect.zw * 0.5;
    v_local = pos - center;
    v_half = q.rect.zw * 0.5;
    v_norm = (pos - q.rect.xy) / max(q.rect.zw, vec2(0.001));
    v_uv = mix(q.uv.xy, q.uv.zw, v_norm);
    v_c0 = q.color0;
    v_c1 = q.color1;
    v_params = q.params;
}
