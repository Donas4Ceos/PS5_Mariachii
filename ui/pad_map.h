// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <utility>

namespace mariachii::ui {

// Index order follows the controller models. Keep the physical shortcuts independent.
struct PadMap {
    inline static constexpr uint32_t masks[16]{0x4000, 0x2000, 0x8000, 0x1000, 0x0400, 0x0800, 0x0100, 0x0200,
                                               0x0001, 0x0008, 0x0002, 0x0004, 0x0010, 0x0040, 0x0080, 0x0020};
    inline static constexpr uint8_t guest_bits[16]{1, 0, 3, 2, 6, 7, 8, 9, 11, 10, 4, 5, 13, 15, 12, 14};
    inline static constexpr uint32_t touch = 0x100000;
    inline static constexpr const char* physical[16]{
        "Cross",   "Circle", "Square", "Triangle", "L1",   "R1",   "L2",   "R2", "Create / Touchpad",
        "Options", "L3",     "R3",     "Up",       "Down", "Left", "Right"};
    inline static constexpr const char* actions[16]{"B",  "A",    "Y",     "X",    "L",          "R",
                                                    "ZL", "ZR",   "Minus", "Plus", "Left stick", "Right stick",
                                                    "Up", "Down", "Left",  "Right"};

    std::array<uint8_t, 16> target{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};

    static constexpr PadMap Default(bool circle_is_a = true) {
        PadMap map{};
        if (!circle_is_a) {
            map.target[0] = 1;
            map.target[1] = 0;
        }
        return map;
    }
    uint32_t Source(uint32_t action) const {
        for (uint32_t i = 0; i < target.size(); ++i)
            if (target[i] == action) return i;
        return target.size();
    }
    bool Assign(uint32_t source, uint32_t action) {
        const uint32_t old = Source(action);
        if (source >= target.size() || old >= target.size() || old == source) return false;
        std::swap(target[old], target[source]);
        return true;
    }
    std::string Encode() const {
        std::string s;
        for (uint8_t i : target) s += "0123456789abcdef"[i];
        return s;
    }
    bool Decode(const std::string& s) {
        if (s.size() != target.size()) return false;
        PadMap trial{};
        uint32_t used = 0;
        for (size_t i = 0; i < s.size(); ++i) {
            const char c = s[i];
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
            const uint32_t n = c <= '9' ? c - '0' : c - 'a' + 10;
            if (used & (1u << n)) return false;
            used |= 1u << n;
            trial.target[i] = static_cast<uint8_t>(n);
        }
        *this = trial;
        return true;
    }
    static uint32_t WithTriggers(uint32_t held, uint8_t l2, uint8_t r2) {
        if (l2 > 64) held |= masks[6];
        if (r2 > 64) held |= masks[7];
        return held;
    }
    uint64_t GuestButtons(uint32_t held, uint8_t l2, uint8_t r2) const {
        held = WithTriggers(held, l2, r2);
        if (held & touch) held |= masks[8];
        uint64_t out = 0;
        for (uint32_t i = 0; i < 16; ++i)
            if (held & masks[i]) out |= 1ull << guest_bits[target[i]];
        return out;
    }
};

} // namespace mariachii::ui
