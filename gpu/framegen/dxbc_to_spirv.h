// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mariachii::gpu {

// Binding convention emitted into SPIR-V descriptor set 0 by TranslateDxbcComputeToSpirv:
//  - Uniform Buffer cb0 (if declared):        binding 0
//  - Samplers s0..s3:                         bindings 1..4  (1 + slot)
//  - Sampled 2D Textures t0..t15:             bindings 8..23 (8 + slot)
//  - Storage 2D Images u0..u7 (write-only):   bindings 24..31 (24 + slot)
struct DxbcBindingMap {
    static constexpr uint32_t kCbBindingBase = 0u;
    static constexpr uint32_t kSamplerBindingBase = 1u;
    static constexpr uint32_t kSrvBindingBase = 8u;
    static constexpr uint32_t kUavBindingBase = 24u;
    static constexpr uint32_t kMaxSamplers = 4u;
    static constexpr uint32_t kMaxSrvs = 16u;
    static constexpr uint32_t kMaxUavs = 8u;
};

struct DxbcSpirvResult {
    bool ok = false;
    std::string error;
    std::vector<uint32_t> spirv;
    uint32_t local_size_x = 1u;
    uint32_t local_size_y = 1u;
    uint32_t local_size_z = 1u;
    bool uses_cb0 = false;
    uint32_t cb0_vec4_count = 0u;
    uint32_t sampler_mask = 0u; // bit i set if s[i] declared
    uint32_t srv_mask = 0u;     // bit i set if t[i] declared
    uint32_t uav_mask = 0u;     // bit i set if u[i] declared
};

// Self-contained SM 5.0 DXBC compute shader (cs_5_0) -> SPIR-V 1.5 binary translator.
// Used at runtime to translate shaders extracted from a user-provided Lossless.dll (LSFG 4).
DxbcSpirvResult TranslateDxbcComputeToSpirv(const uint8_t* dxbc, size_t size);

} // namespace mariachii::gpu
