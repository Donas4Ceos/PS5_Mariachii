#version 450
// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
layout(push_constant) uniform Push {
    vec4 color_scale; // xyz = RGB tint, w = fullscreen flag (1.0 = fullscreen, 0.0 = micro triangle)
} pc;

layout(location = 0) out vec2 v_uv;

void main() {
    vec2 pos;
    if (pc.color_scale.w > 0.5) {
        if (gl_VertexIndex == 0) pos = vec2(-1.0, -1.0);
        else if (gl_VertexIndex == 1) pos = vec2(3.0, -1.0);
        else pos = vec2(-1.0, 3.0);
    } else {
        if (gl_VertexIndex == 0) pos = vec2(-0.2, -0.2);
        else if (gl_VertexIndex == 1) pos = vec2(0.2, -0.2);
        else pos = vec2(-0.2, 0.2);
    }
    v_uv = pos * 0.5 + 0.5;
    gl_Position = vec4(pos, 0.0, 1.0);
}
