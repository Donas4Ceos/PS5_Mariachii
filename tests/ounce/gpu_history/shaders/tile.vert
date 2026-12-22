#version 450
// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
layout(push_constant) uniform Grid { vec2 origin; vec2 scale; };
layout(location = 0) out vec2 uv;
void main() {
    int index = gl_VertexIndex;
    vec2 corner = vec2(index == 1 || index == 2 || index == 4, index == 2 || index >= 4);
    uv = (origin + corner) * scale;
    gl_Position = vec4(2.0 * uv - 1.0, 0.0, 1.0);
}
