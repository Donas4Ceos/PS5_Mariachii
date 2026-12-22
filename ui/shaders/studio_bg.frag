#version 450
// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
layout(location=0) in vec2 uv;
layout(location=0) out vec4 result;
layout(push_constant) uniform Parameters {
    vec4 ground;
    vec4 tone;
} pc;
void main() {
    float distance = length((uv - vec2(.5,.61))*vec2(1.50,1.48));
    vec3 lit = mix(vec3(.995,.995,1.),vec3(.852,.873,.912), smoothstep(0.,1.32,distance));
    vec3 night = mix(vec3(.207,.244,.31),vec3(.056,.072,.11),smoothstep(.1,1.17,distance));
    vec2 p = (uv - pc.ground.xy) / pc.ground.zw;
    float shade = exp(-dot(p,p)*3.25);
    vec3 col = mix(lit,night,pc.tone.x);
    result = vec4(col*(1.-shade*mix(.205,.69,pc.tone.x)),1.);
}
