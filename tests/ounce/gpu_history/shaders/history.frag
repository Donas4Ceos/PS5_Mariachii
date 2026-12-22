#version 450
// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
void main() {
    vec3 rgb = uv.y < 0.5
        ? (uv.x < 0.5 ? vec3(48, 96, 216) : vec3(208, 88, 40))
        : (uv.x < 0.5 ? vec3(136, 56, 192) : vec3(24, 184, 136));
    color = vec4(rgb / 255.0, 1.0);
}
