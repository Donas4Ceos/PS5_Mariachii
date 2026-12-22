#version 450
// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
layout(binding = 0) uniform samplerCube rendered;
layout(location = 0) in vec3 uv;
layout(location = 0) out vec4 color;
void main() {
    // Invert the cube face projection so each face matches the 2D control.
    vec2 p = uv.xy * 2.0 - 1.0;
    vec3 dir = uv.z < 0.5 ? vec3(1, -p.y, -p.x)
             : uv.z < 1.5 ? vec3(-1, -p.y, p.x)
             : uv.z < 2.5 ? vec3(p.x, 1, p.y)
             : uv.z < 3.5 ? vec3(p.x, -1, -p.y)
             : uv.z < 4.5 ? vec3(p.x, -p.y, 1) : vec3(-p.x, -p.y, -1);
#ifdef EXPLICIT_LOD
    color = textureLod(rendered, dir, 1.0);
#else
    color = texture(rendered, dir);
#endif
}
