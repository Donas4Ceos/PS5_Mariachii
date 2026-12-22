#version 450
// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
layout(location=0) in vec3 normal;
layout(location=1) in vec2 tex;
layout(location=2) in float occlusion;
layout(location=3) in vec3 surface;
layout(location=0) out vec4 result;
layout(set=0,binding=1) uniform sampler2D atlas;
layout(push_constant) uniform Parameters {
    vec4 rotation, offset, view, tables, tint, emission;
} pc;
vec4 tile(float index, vec2 p) {
    vec2 cell = vec2(mod(index, 10.0), floor(index / 10.));
    vec2 px = cell * 192. + clamp(p * 192., vec2(0.5), vec2(191.5));
    return textureLod(atlas, px / vec2(textureSize(atlas, 0)), 0.);
}
vec3 decode(vec3 a) {
    return mix(a/12.92, pow((a+.055)/1.055, vec3(2.4)), greaterThan(a,vec3(.04045)));
}
vec3 encode(vec3 a) {
    return mix(a*12.92, 1.055*pow(max(a, vec3(0.)), vec3(1./2.4))-.055, greaterThan(a,vec3(.0031308)));
}
void main() {
    vec4 albedo = pc.tables.y < 0. ? vec4(1.0) : tile(pc.tables.y,tex);
    if (albedo.a < .006) discard;
    vec3 base = decode(albedo.rgb) * pc.tint.rgb;
    if (pc.tables.z > .5) {
        result = vec4(encode(base), albedo.a * pc.tint.a);
        return;
    }
    vec3 n = normalize(normal);
    vec2 p = n.xy * (.5/1.015) + .5;
    vec3 bright = tile(pc.tables.x,p).rgb;
    vec3 dark = tile(pc.tables.x+1.,p).rgb;
    vec3 seed = fract(surface * vec3(117.29,63.81,79.97));
    seed += dot(seed,seed.yzx+33.33);
    float grit = fract((seed.x+seed.y)*seed.z)-.5;
    // The finish follows the shell in object space. Only its sheen follows the view.
    float coating = pc.emission.w;
    if (coating > .5) {
        float edge = pow(1. - clamp(n.z, 0., 1.), 2.);
        float fade = smoothstep(-56., 56., surface.x - .44 * surface.y + 23. * n.x);
        vec3 paint = coating < 1.5 ? mix(vec3(.98,.48,.055), vec3(.97,.72,.32), edge) :
            mix(vec3(.018,.87,.71), vec3(.38,.087,.88), fade);
        base *= paint * (1.0 + grit * .05);
    }
    base *= occlusion * (1.+pc.tables.w*grit);
    vec3 light = mix(dark*dark,bright*bright,base) / .22;
    if (coating > .5) {
        float key = pow(max(0., dot(n, normalize(vec3(-.19,.43,1.)))), 29.);
        float rim = pow(max(0., dot(n, normalize(vec3(.56,-.22,1.)))), 48.);
        vec3 glint = coating < 1.5 ? vec3(1.,.81,.43) : vec3(.65,.88,1.);
        light += glint * (.48 * key + .27 * rim) * occlusion;
    }
    light += pc.emission.rgb * decode(albedo.rgb) + pc.offset.w * vec3(.04,.24,1.);
    light *= .23+.77*pow(max(.0,occlusion),.46);
    vec3 high = max(light-.545,vec3(0));
    light = min(light,vec3(.545))+.455*(1.-exp(-high/.455));
    result = vec4(encode(light), albedo.a*pc.tint.a);
}
