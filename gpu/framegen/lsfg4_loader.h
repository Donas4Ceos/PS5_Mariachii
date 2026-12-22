// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mariachii::gpu {

// Runtime discovery, PE resource validation, and DXBC extraction for a user-supplied
// Lossless Scaling 3.3+ (LSFG 4) DLL placed on console storage (/data/mariachii/framegen/Lossless.dll).
// No proprietary shaders, weights, or binaries are bundled with Mariachii.

enum class Lsfg4Status : uint32_t {
    Missing = 0,
    ReadError = 1,
    InvalidPe = 2,
    OlderVersionLsfg3Only = 3, // Has LSFG 3 resources (255..302) but lacks LSFG 4 (401..432)
    IncompleteShaders = 4,     // Some LSFG 4 DXBC resources are missing or corrupt
    Ready = 5,                 // All 32 LSFG 4 cs_5_0 DXBC compute shaders verified
};

struct Lsfg4Inspection {
    static constexpr uint32_t kFirstShaderId = 401u;
    static constexpr uint32_t kLastShaderId = 432u;
    static constexpr uint32_t kExpectedShaderCount = kLastShaderId - kFirstShaderId + 1u; // 32

    Lsfg4Status status = Lsfg4Status::Missing;
    std::string resolved_path;
    std::string file_version;    // e.g. "3.3.0.0" from PE RT_VERSION if present
    std::string product_name;    // e.g. "Lossless Scaling"
    std::string detail;          // Human-readable diagnostic summary
    uint32_t lsfg4_shader_count = 0;
    uint32_t lsfg3_shader_count = 0;
    uint64_t file_size_bytes = 0;

    bool IsReady() const { return status == Lsfg4Status::Ready; }
};

struct Lsfg4ShaderBundle {
    Lsfg4Inspection info{};
    // Indexed by (resource_id - kFirstShaderId), i.e. 0..31 for IDs 401..432.
    std::array<std::vector<uint8_t>, Lsfg4Inspection::kExpectedShaderCount> dxbc{};

    const std::vector<uint8_t>& ShaderById(uint32_t res_id) const {
        return dxbc[res_id - Lsfg4Inspection::kFirstShaderId];
    }
};

// Default console path for the user-provided DLL.
std::string DefaultLsfg4Directory(const std::string& data_root = "/data/mariachii");
std::string DefaultLsfg4DllPath(const std::string& data_root = "/data/mariachii");

// Inspects a specific DLL file path or searches <data_root>/framegen/{Lossless.dll,lossless.dll}.
Lsfg4Inspection InspectLsfg4DllFile(const std::string& dll_path);
Lsfg4Inspection InspectLsfg4Directory(const std::string& data_root = "/data/mariachii");

// Parses an in-memory PE buffer (used by both runtime loader and unit tests).
Lsfg4Inspection ParseLsfg4PeBuffer(const uint8_t* data, size_t size,
                                   Lsfg4ShaderBundle* out_bundle = nullptr);

// Loads and validates all 32 LSFG 4 DXBC compute shaders from a user-provided DLL.
bool LoadLsfg4ShadersFromFile(const std::string& dll_path, Lsfg4ShaderBundle& out_bundle);
bool LoadLsfg4ShadersFromDirectory(const std::string& data_root, Lsfg4ShaderBundle& out_bundle);

// Short status tag for UI rows ("Ready", "Missing DLL", "Update to 3.3+", "Invalid DLL").
const char* Lsfg4StatusShortName(Lsfg4Status st);

} // namespace mariachii::gpu
