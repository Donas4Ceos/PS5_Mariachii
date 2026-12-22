#version 450
// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

layout(set = 0, binding = 1) uniform sampler2D u_tex;

layout(location = 0) in vec2 v_local;
layout(location = 1) in vec2 v_half;
layout(location = 2) in vec2 v_uv;
layout(location = 3) in vec2 v_norm;
layout(location = 4) flat in vec4 v_c0;
layout(location = 5) flat in vec4 v_c1;
layout(location = 6) flat in vec4 v_params;

layout(location = 0) out vec4 out_color;

float sdRoundBox(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + vec2(r);
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
}

float sdSegment(vec2 p, vec2 a, vec2 b) {
    vec2 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-5), 0.0, 1.0);
    return length(pa - ba * h);
}

vec4 logoSample(vec2 uv) {
    if (any(lessThan(uv, vec2(0))) || any(greaterThan(uv, vec2(1)))) return vec4(0);
    return textureLod(u_tex, uv, 0.0);
}

void main() {
    int mode = int(v_params.w + 0.5);
    float r = min(v_params.x, min(v_half.x, v_half.y));

    if (mode == 0) {
        // Gradient rounded rect (z == 0 -> vertical, z == 1 -> horizontal, z == 2 -> diagonal)
        float d = sdRoundBox(v_local, v_half, r);
        float a = 1.0 - smoothstep(-0.75, 0.75, d);
        float g = (v_params.z < 0.5) ? v_norm.y :
                  ((v_params.z < 1.5) ? v_norm.x : clamp((v_norm.x + v_norm.y) * 0.5, 0.0, 1.0));
        vec4 col = mix(v_c0, v_c1, clamp(g * max(1.0, v_params.y), 0.0, 1.0));
        out_color = vec4(col.rgb, col.a * a);
        return;
    }

    if (mode == 1) {
        // Solid rounded rect with analytic AA border (v_c0 = fill, v_c1 = border, y = border_px)
        float d = sdRoundBox(v_local, v_half, r);
        float bw = v_params.y;
        float outer_a = 1.0 - smoothstep(-0.75, 0.75, d);
        float inner_a = 1.0 - smoothstep(-0.75, 0.75, d + bw);
        vec4 fill_c = v_c0;
        vec4 bord_c = v_c1;
        // Blend border over fill cleanly
        float bord_cov = clamp(outer_a - inner_a, 0.0, 1.0);
        vec3 rgb = mix(fill_c.rgb, bord_c.rgb, clamp(bord_cov * bord_c.a / max(outer_a, 1e-4), 0.0, 1.0));
        float alpha = clamp(inner_a * fill_c.a + bord_cov * bord_c.a, 0.0, 1.0);
        // If fill is transparent (outline-only ring), keep crisp border color
        if (fill_c.a < 0.01) {
            rgb = bord_c.rgb;
            alpha = bord_cov * bord_c.a;
        }
        out_color = vec4(rgb, alpha);
        return;
    }

    if (mode == 2) {
        // Analytic soft drop shadow / outer glow
        float d = sdRoundBox(v_local, v_half, r);
        float blur = max(v_params.z, 1.0);
        float s = 1.0 - smoothstep(-blur * 0.4, blur * 1.8, d);
        s = s * s;
        out_color = vec4(v_c0.rgb, v_c0.a * s);
        return;
    }

    if (mode == 3) {
        // Anti-aliased font glyph (R8 alpha atlas)
        if (v_norm.x < 0.0 || v_norm.x > 1.0 || v_norm.y < 0.0 || v_norm.y > 1.0) discard;
        float cov = texture(u_tex, v_uv).r;
        out_color = vec4(v_c0.rgb, v_c0.a * cov);
        return;
    }

    if (mode == 4) {
        // Rounded textured image (game cover / Mariachii logo)
        float d = sdRoundBox(v_local, v_half, r);
        float a = 1.0 - smoothstep(-0.75, 0.75, d);
        if (a <= 0.001) discard;
        vec4 texel = texture(u_tex, clamp(v_uv, vec2(0.0), vec2(1.0)));
        out_color = vec4(texel.rgb * v_c0.rgb, texel.a * v_c0.a * a);
        return;
    }

    if (mode == 9) {
        // Draw an eyelid over each eye, following its own centre and arch.
        float clip = 1.0 - smoothstep(-.75, .75, length(v_local) - v_half.x);
        if (clip < .001) discard;
        vec4 src = textureLod(u_tex, v_uv, 0.0);
        float radius = v_params.y;
        float closed = abs(v_params.z);
        if (radius > 0.0 && closed > 0.0) {
            vec2 eye = v_norm.x < .5 ? v_c1.xy : v_c1.zw;
            vec2 p = (v_norm - eye) / radius;
            float edge = 1.0 - smoothstep(1.0, 1.35, length(p));
            if (edge > 0.0) {
                float arch = (p.x * p.x - .4) * (v_params.z < 0.0 ? .52 : -.38);
                float lid = smoothstep(1.0 - closed, 1.15 - closed, abs(p.y - arch) * .83 + .15);
                vec2 above = v_uv + vec2(0.0, (-1.4 - p.y) * radius * .249);
                vec2 below = v_uv + vec2(0.0, (1.4 - p.y) * radius * .249);
                vec3 fur = mix(textureLod(u_tex, above, 0.0).rgb, textureLod(u_tex, below, 0.0).rgb,
                               smoothstep(-.48,.58,p.y));
                float line = (1.0 - smoothstep(.09,.30,abs(p.y - arch))) * (1.0 - smoothstep(.67,1.0,abs(p.x)));
                src.rgb = mix(src.rgb, mix(fur,vec3(.17,.105,.12),line),edge * lid * min(1.0,closed*2.0));
            }
        }
        out_color = vec4(src.rgb, src.a * clip * v_c0.a);
        return;
    }

    if (mode == 10) {
        vec2 p = v_norm * 2.0 - 1.0;
        float width = (v_params.x > .5) ? (.59 * (1.0 - p.y*p.y)) :
                       (.53 * sqrt(max(0.0, 1.0 - p.y*p.y)) * (1.0 + .32*p.y));
        float aa = 1.0 / v_half.x;
        float d = max(abs(p.y)-.94, abs(p.x) - width);
        float vein = 1.0 - smoothstep(.0, .09, abs(p.x));
        out_color = vec4(mix(v_c0.rgb,vec3(1.0,.95,.81),vein*.38),
                         v_c0.a * (1.0 - smoothstep(-aa,aa,d)));
        return;
    }

    if (mode == 11) {
        float x = v_norm.x;
        float farEdge = .60 + .11 * sin(5.0*x) + .04*cos(14.0*x);
        float nearEdge = .78 + .10 * sin(5.0*x+3.0) + .04*cos(13.0*x);
        float aa = 0.5 / v_half.y;
        float clip = 1.0 - smoothstep(-.75,.75,sdRoundBox(v_local,v_half,r));
        vec4 hill = mix(v_c0, v_c1, smoothstep(nearEdge-aa,nearEdge+aa,v_norm.y));
        out_color = vec4(hill.rgb, hill.a * clip * smoothstep(min(nearEdge,farEdge)-aa,min(nearEdge,farEdge)+aa,v_norm.y));
        return;
    }

    if (mode == 8) {
        // Follow transparent contours with a soft keyline, leaving the original ink untouched.
        vec4 fg = logoSample(v_uv);
        vec2 stepUV = v_params.yz;
        float edge = 0.0, penumbra = 0.0;
        const vec2 offsets[8] = vec2[8](vec2(1,0), vec2(.707,.707), vec2(0,1), vec2(-.707,.707),
                                       vec2(-1,0), vec2(-.707,-.707), vec2(0,-1), vec2(.707,-.707));
        for (int i = 0; i < 8; ++i) {
            vec2 d = offsets[i] * stepUV;
            edge += logoSample(v_uv + d * 1.8).a;
            penumbra += logoSample(v_uv + d * 4.0 - stepUV * vec2(0,2.6)).a;
        }
        float coverage = clamp(edge * .205 + penumbra * .090, 0.0, 1.0);
        float outline = coverage * v_c0.a * (1.0 - fg.a);
        float alpha = fg.a + outline;
        out_color = vec4((fg.rgb * fg.a + v_c0.rgb * outline) / max(.0001, alpha), alpha * v_params.x);
        return;
    }

    if (mode == 7) {
        // Place the complete square artwork in the open space above the shelf.
        // Blend only the outside margin into a wash of the original edge colors.
        vec2 dist = min(v_uv, 1.0 - v_uv);
        vec2 edge = smoothstep(vec2(0.0), vec2(0.14, 0.10), dist);
        vec4 color = textureLod(u_tex, v_uv, 0.0);
        vec4 ambient = mix(v_c0, v_c1, smoothstep(0.0, 1.0, v_uv.x));
        ambient.a *= 0.64;
        vec4 layer = mix(ambient, color, edge.x * edge.y);
        layer.a *= smoothstep(0.20, 0.59, v_norm.x) * v_params.x;
        out_color = layer;
        return;
    }

    if (mode == 6) {
        int pass = int(v_params.y + 0.5);
        vec2 texel = 1.0 / vec2(textureSize(u_tex, 0));
        if (pass == 0) {
            // Integrate every pixel in a 4x4 source footprint with four bilinear samples.
            vec2 d = texel * vec2(1.0, -1.0);
            vec3 sum = textureLod(u_tex, v_uv - texel, 0.0).rgb + textureLod(u_tex, v_uv + texel, 0.0).rgb
                     + textureLod(u_tex, v_uv - d, 0.0).rgb + textureLod(u_tex, v_uv + d, 0.0).rgb;
            out_color = vec4(sum * 0.25, 1.0);
        } else if (pass == 3) {
            out_color = vec4(textureLod(u_tex, v_uv, 0.0).rgb, 1.0);
        } else {
            // Separable 25-tap Gaussian, sigma 4 at quarter resolution. Each paired
            // sample is placed at the weighted center of two adjacent texels.
            vec2 axis = pass == 1 ? vec2(texel.x, 0.0) : vec2(0.0, texel.y);
            const float weight[6] = float[6](.18500332, .13601227, .07817687, .03512782, .01233833, .00338721);
            const float offset_px[6] = float[6](1.476580, 3.445530, 5.414899, 7.384912, 9.355775, 11.327668);
            vec3 sum = textureLod(u_tex, v_uv, 0.0).rgb * .09990836;
            for (int i = 0; i < 6; ++i) {
                vec2 d = axis * offset_px[i];
                sum += (textureLod(u_tex, v_uv - d, 0.0).rgb + textureLod(u_tex, v_uv + d, 0.0).rgb) * weight[i];
            }
            out_color = vec4(sum, 1.0);
        }
        return;
    }

    if (mode == 5) {
        // Vector SDF PlayStation / UI Icons in normalized [-1..1] box
        // y = glyph_id: 0=Cross, 1=Circle, 2=Square, 3=Triangle, 4=Star, 5=Play, 6=Check, 7=Ring
        float R = min(v_half.x, v_half.y);
        vec2 p = v_local / max(R, 1.0);
        int gid = int(v_params.y + 0.5);
        float px = 1.35 / max(R, 1.0);
        float stroke = 0.14;

        // Optional circular badge backdrop from v_c1
        float bg_d = length(p) - 0.96;
        float bg_a = (1.0 - smoothstep(-px, px, bg_d)) * v_c1.a;
        float fg_d = 10.0;

        if (gid == 0) { // Cross X
            float d1 = sdSegment(p, vec2(-0.42, -0.42), vec2(0.42, 0.42)) - stroke;
            float d2 = sdSegment(p, vec2(-0.42,  0.42), vec2(0.42, -0.42)) - stroke;
            fg_d = min(d1, d2);
        } else if (gid == 1) { // Circle O
            fg_d = abs(length(p) - 0.46) - stroke * 0.92;
        } else if (gid == 2) { // Square
            float box = sdRoundBox(p, vec2(0.42, 0.42), 0.06);
            fg_d = abs(box) - stroke * 0.85;
        } else if (gid == 3) { // Triangle
            vec2 a = vec2(0.0, -0.48), b = vec2(0.46, 0.38), c = vec2(-0.46, 0.38);
            float e1 = sdSegment(p, a, b);
            float e2 = sdSegment(p, b, c);
            float e3 = sdSegment(p, c, a);
            fg_d = min(e1, min(e2, e3)) - stroke * 0.85;
        } else if (gid == 4) { // 5-point Star
            vec2 q = vec2(abs(p.x), -p.y);
            const vec2 k1 = vec2(0.809016994, -0.587785252);
            const vec2 k2 = vec2(-k1.x, k1.y);
            q -= 2.0 * max(dot(k1, q), 0.0) * k1;
            q -= 2.0 * max(dot(k2, q), 0.0) * k2;
            q.x = abs(q.x);
            q.y -= 0.72;
            vec2 ba = 0.42 * vec2(-k1.y, k1.x) - vec2(0.0, 1.0);
            float h = clamp(dot(q, ba) / dot(ba, ba), 0.0, 0.72);
            fg_d = length(q - ba * h) * sign(q.y * ba.x - q.x * ba.y);
        } else if (gid == 5) { // Filled Play Arrow
            vec2 q = p;
            float d1 = -(q.x + 0.34);
            float d2 = dot(q - vec2(0.48, 0.0), normalize(vec2(0.55, 0.85)));
            float d3 = dot(q - vec2(0.48, 0.0), normalize(vec2(0.55, -0.85)));
            fg_d = max(d1, max(d2, d3)) - 0.04;
        } else if (gid == 6) { // Checkmark
            float d1 = sdSegment(p, vec2(-0.44, 0.04), vec2(-0.12, 0.38)) - stroke;
            float d2 = sdSegment(p, vec2(-0.12, 0.38), vec2(0.48, -0.34)) - stroke;
            fg_d = min(d1, d2);
        } else { // Animated Spinner / Ring arc
            float ang = atan(p.y, p.x) + v_params.z;
            float arc = fract(ang / 6.2831853);
            float ring = abs(length(p) - 0.68) - 0.12;
            fg_d = ring;
            float fg_a = (1.0 - smoothstep(-px, px, fg_d)) * smoothstep(0.15, 0.95, arc) * v_c0.a;
            out_color = vec4(v_c0.rgb, fg_a);
            return;
        }

        float fg_a = (1.0 - smoothstep(-px, px, fg_d)) * v_c0.a;
        vec3 rgb = mix(v_c1.rgb, v_c0.rgb, clamp(fg_a / max(bg_a + fg_a * (1.0 - bg_a), 1e-4), 0.0, 1.0));
        float out_a = clamp(bg_a + fg_a * (1.0 - bg_a), 0.0, 1.0);
        out_color = vec4(rgb, out_a);
        return;
    }

    out_color = v_c0;
}
