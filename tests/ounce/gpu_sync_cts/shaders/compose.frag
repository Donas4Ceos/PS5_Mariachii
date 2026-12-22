#version 450
// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
layout(set = 0, binding = 0) uniform usampler2DArray u_array;
layout(std430, set = 0, binding = 1) readonly buffer GpuOnlyBuf {
    vec4 badge_color;
    uint frame_tag;
    uint checksum;
    uint status_word;
    uint pad0;
} gpu_buf;

layout(push_constant) uniform ComposePush {
    uint frame_idx;
    uint salt;
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

void main() {
    bool in_center = (abs(v_uv.x - 0.5) < 0.08) && (abs(v_uv.y - 0.5) < 0.10);
    if (in_center) {
        uint want_tag = 0xA5000000u | (pc.frame_idx + 1u);
        uint want_chk = (pc.frame_idx + 1u) * 29u + pc.salt;
        if (gpu_buf.frame_tag == want_tag && gpu_buf.checksum == want_chk) {
            out_color = vec4(gpu_buf.badge_color.rgb, 1.0);
        } else {
            out_color = vec4(220.0 / 255.0, 20.0 / 255.0, 20.0 / 255.0, 1.0);
        }
        return;
    }

    int qx = (v_uv.x >= 0.5) ? 1 : 0;
    int qy = (v_uv.y >= 0.5) ? 1 : 0;
    int slice = qy * 2 + qx;
    vec2 local_uv = fract(v_uv * 2.0);
    ivec3 tc = ivec3(clamp(int(local_uv.x * 64.0), 0, 63),
                     clamp(int(local_uv.y * 64.0), 0, 63),
                     slice);
    uint packed = texelFetch(u_array, tc, 0).r;
    vec3 sampled = unpackUnorm4x8(packed).rgb;
    out_color = vec4(sampled, 1.0);
}
