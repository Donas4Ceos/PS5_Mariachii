#version 450
// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
layout(location = 0) in vec4 in_pos_uv;
layout(location = 1) in vec4 in_weights;

layout(location = 0) out vec2 v_uv_tex;
layout(location = 1) out vec4 v_weights;

void main() {
    gl_Position = vec4(in_pos_uv.xy, 0.0, 1.0);
    v_uv_tex = in_pos_uv.zw;
    v_weights = in_weights;
}
