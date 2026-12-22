#version 450
// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

layout(push_constant) uniform BgPush {
    vec4 accent_a; // rgb = primary ambient glow (e.g. Mariachii coral), w = time_sec
    vec4 accent_b; // rgb = secondary ambient glow (e.g. sunset tangerine / selected game tint), w = intensity
} pc;

void main() {
    float t = pc.accent_a.w;
    vec2 p = v_uv;
    // Aspect-corrected coords in [0..1.777, 0..1]
    vec2 asp = vec2(p.x * 1.77778, p.y);

    // Deep obsidian Mariachii base gradient
    vec3 base_top = vec3(0.055, 0.058, 0.088);
    vec3 base_bot = vec3(0.032, 0.034, 0.052);
    vec3 col = mix(base_top, base_bot, clamp(p.y * 1.15, 0.0, 1.0));

    // Gently drifting ambient aurora orbs
    vec2 orb1 = vec2(0.32 + 0.10 * sin(t * 0.27), 0.22 + 0.07 * cos(t * 0.21));
    vec2 orb2 = vec2(1.42 + 0.12 * cos(t * 0.23), 0.30 + 0.09 * sin(t * 0.19));
    vec2 orb3 = vec2(0.88 + 0.14 * sin(t * 0.17 + 1.3), 0.86 + 0.06 * cos(t * 0.25));

    float d1 = length(asp - orb1);
    float d2 = length(asp - orb2);
    float d3 = length(asp - orb3);

    float g1 = exp(-d1 * d1 * 2.4) * 0.24 * pc.accent_b.w;
    float g2 = exp(-d2 * d2 * 2.0) * 0.22 * pc.accent_b.w;
    float g3 = exp(-d3 * d3 * 2.6) * 0.12 * pc.accent_b.w;

    col += pc.accent_a.rgb * g1;
    col += pc.accent_b.rgb * g2;
    col += mix(pc.accent_a.rgb, vec3(0.22, 0.34, 0.95), 0.55) * g3;

    // Subtle diagonal architectural sheen bands
    float diag = sin((asp.x * 0.85 - asp.y * 0.55) * 6.28318 + t * 0.12) * 0.5 + 0.5;
    col += vec3(0.012, 0.013, 0.020) * smoothstep(0.65, 1.0, diag) * (1.0 - p.y * 0.6);

    // Subtle micro-dot grid in the mid-backdrop for modern console dashboard depth
    vec2 grid = fract(p * vec2(60.0, 33.75)) - 0.5;
    float dot_mask = 1.0 - smoothstep(0.035, 0.065, length(grid));
    float center_fade = smoothstep(0.05, 0.35, p.y) * (1.0 - smoothstep(0.75, 0.98, p.y));
    col += vec3(0.025, 0.028, 0.042) * dot_mask * center_fade * 0.45;

    // Soft cinema vignette
    vec2 vc = p - 0.5;
    float vig = 1.0 - dot(vc, vc) * 0.58;
    col *= clamp(vig, 0.55, 1.0);

    out_color = vec4(col, 1.0);
}
