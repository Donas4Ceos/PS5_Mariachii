#version 450
// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 coords;
layout(location = 0) out vec3 uv;
void main() {
    gl_Position = vec4(position, 1.0);
    uv = coords;
}
