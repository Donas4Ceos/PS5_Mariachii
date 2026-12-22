// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

// Only the shader compiler uses these values. Keep native scaling and the
// upstream safety defaults without linking the desktop settings registry.
namespace Settings {
inline constexpr struct ShaderDefaults {
    struct {
        unsigned up_scale = 1;
        unsigned down_shift = 0;
        float up_factor = 1.0f;
        float down_factor = 1.0f;
        bool active = false;
    } resolution_info{};
    struct {
        constexpr bool GetValue() const { return false; }
    } fix_bloom_effects{};
    bool renderer_debug = false;
    bool disable_shader_loop_safety_checks = false;
} values{};
} // namespace Settings
