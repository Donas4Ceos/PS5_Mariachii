#version 450
// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
layout(binding = 0) uniform sampler2D rendered;
layout(location = 0) in vec3 uv;
layout(location = 0) out vec4 color;
void main() {
    color = texture(rendered, uv.xy);
}
