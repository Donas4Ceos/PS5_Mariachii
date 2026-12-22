#version 450
// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
layout(binding = 0) uniform sampler2DArray layers;
layout(location = 0) in vec3 uv;
layout(location = 0) out vec4 color;
void main() {
    vec4 a = texture(layers, vec3(uv.xy, 0.0));
    vec4 b = texture(layers, vec3(uv.xy, 1.0));
    vec4 c = texture(layers, vec3(uv.xy, 2.0));
    vec4 d = texture(layers, vec3(uv.xy, 3.0));
    vec4 lower = mix(a, b, clamp(uv.z, 0.0, 1.0));
    vec4 upper = mix(c, d, clamp(uv.z - 2.0, 0.0, 1.0));
    color = mix(lower, upper, clamp(uv.z - 1.0, 0.0, 1.0));
}
