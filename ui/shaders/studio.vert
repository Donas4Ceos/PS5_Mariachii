#version 450
// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

layout(location=0) in vec4 inPoint;
layout(location=1) in vec4 inNormal;
layout(location=2) in vec2 uv;
layout(location=0) out vec3 normal;
layout(location=1) out vec2 tex;
layout(location=2) out float occlusion;
layout(location=3) out vec3 surface;
layout(push_constant) uniform Parameters {
    vec4 rotation, offset, view, tables, tint, emission;
} pc;

vec3 spin(vec3 p) {
    vec3 w = cross(pc.rotation.xyz, p);
    return p + 2.0 * (pc.rotation.w * w + cross(pc.rotation.xyz, w));
}
void main() {
    surface = inPoint.xyz * (32767.0 / 300.0);
    vec3 pos = spin(surface) + pc.offset.xyz;
    float w = 1.0 - pos.z * pc.view.w;
    vec2 xy = vec2(pos.x, -pos.y) * pc.view.z;
    gl_Position = vec4((pc.view.xy + xy / w) * vec2(1./960., 1./540.) * w - vec2(w), 0.5*w-pos.z/260., w);
    normal = spin(inNormal.xyz);
    occlusion = inPoint.w;
    tex = uv;
}
