// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "ui/menu_sounds.h"

#include <algorithm>
#include <cmath>

namespace mariachii::ui {
namespace {
constexpr unsigned kPerMs = 48;
constexpr float kRadian = 6.28318530718f / 48000.f;
struct Frame {
    float l = 0, r = 0;
};

// Synthesize the small shared palette before the audio thread starts. All
// pitches settle onto the same pentatonic scale. Durations are in ms.
class Chime {
    std::vector<Frame> frames_;

public:
    void Pluck(unsigned at, unsigned length, float hz, float volume, float pan = 0, float start = 1.03f) {
        const auto count = length * kPerMs;
        const auto offset = at * kPerMs;
        if (frames_.size() < offset + count) frames_.resize(offset + count);
        const float decay = std::exp(-5.f / count);
        const float l = std::sqrt(1.f - pan), r = std::sqrt(1.f + pan);
        float phase = 0, strength = 1, bend = start - 1;
        for (unsigned i = 0; i < count; ++i) {
            phase += hz * kRadian * (1 + bend);
            bend *= .9981f;
            // The glass overtone disappears before the soft fundamental.
            const float base = std::sin(phase);
            const float bell = .245f * std::sin(phase * 2.007f) + .121f * std::sin(phase * 3.951f);
            const float edge = std::min(1.f, std::min(i, count - i) / 79.f);
            const float y = volume * edge * strength * (base + bell * strength * strength);
            frames_[offset + i].l += y * l;
            frames_[offset + i].r += y * r;
            strength *= decay;
        }
    }

    void Brush(unsigned length, float direction) {
        const auto n = length * kPerMs;
        if (frames_.size() < n) frames_.resize(n);
        uint32_t seed = 0x614f;
        float fast = 0, slow = 0;
        for (unsigned i = 0; i < n; ++i) {
            seed = seed * 1664525u + 1013904223u;
            const float white = float(seed >> 8) / 8388608.f - 1.f;
            fast += .42f * (white - fast);
            slow += .145f * (fast - slow);
            const float p = float(i) / n, pan = (1.6f * p - .8f) * direction;
            const float y = .37f * p * (1 - p) * (1 - p) * (fast - slow);
            frames_[i].l += y * (1 - pan);
            frames_[i].r += y * (1 + pan);
        }
    }

    std::vector<int16_t> Finish() const {
        if (frames_.empty()) return {};
        constexpr unsigned left = 19 * kPerMs, right = 26 * kPerMs;
        std::vector<int16_t> pcm((frames_.size() + right) * 2);
        // A tiny stereo reflection makes isolated taps sound less dry.
        for (size_t i = 0; i < pcm.size() / 2; ++i) {
            Frame x = i < frames_.size() ? frames_[i] : Frame{};
            if (i >= left && i - left < frames_.size()) x.l += .094f * frames_[i - left].r;
            if (i >= right) x.r += .086f * frames_[i - right].l;
            pcm[2 * i] = int16_t(32767 * std::clamp(x.l, -1.f, 1.f));
            pcm[2 * i + 1] = int16_t(32767 * std::clamp(x.r, -1.f, 1.f));
        }
        return pcm;
    }
};
} // namespace

float NavigationPitch(unsigned song, unsigned step) {
    // Major pentatonics for Window Seat, Star Quilt, Rainy Arcade and Tiny Tram.
    constexpr float root[]{587.3295f, 391.9954f, 493.8833f, 622.2540f};
    constexpr float ratio[]{1.f, 1.122462f, 1.259921f, 1.498307f, 1.681793f};
    return root[song % 4] * ratio[step % 5];
}

std::vector<int16_t> MakeMenuSound(MenuSound cue, float tonic) {
    Chime c;
    switch (cue) {
        case MenuSound::Startup:
            c.Pluck(0, 172, 587.33f, .173f, -.19f);
            c.Pluck(70, 185, 739.99f, .182f, -.08f);
            c.Pluck(137, 202, 880.f, .142f, .18f);
            c.Pluck(216, 245, 1318.51f, .114f, .26f);
            c.Pluck(216, 250, 587.33f, .151f, 0.f);
            break;
        case MenuSound::Move:
            c.Pluck(0, 53, 659, .225f, 0, 1.36f);
            c.Pluck(5, 44, 1319, .071f, .21f);
            break;
        case MenuSound::TileLeft:
        case MenuSound::TileRight: {
            const float dir = cue == MenuSound::TileRight ? 1.f : -1.f;
            c.Brush(78, dir);
            c.Pluck(0, 87, tonic, .209f, -.19f * dir, 1.14f);
            c.Pluck(13, 91, tonic * 2.f, .113f, .38f * dir, .974f);
            c.Pluck(28, 55, tonic * 1.5f, .064f, .46f * dir);
            break;
        }
        case MenuSound::Tab:
            c.Brush(136, 1);
            c.Pluck(0, 102, 392, .251f, -.23f, .84f);
            c.Pluck(31, 127, 587, .193f, .02f);
            c.Pluck(64, 107, 880, .119f, .33f, .93f);
            break;
        case MenuSound::Open:
            c.Pluck(0, 94, 440, .277f, -.15f, .86f);
            c.Pluck(51, 165, 659, .231f, .11f);
            c.Pluck(56, 116, 1319, .064f, .34f);
            break;
        case MenuSound::Back:
            c.Pluck(0, 86, 659, .227f, .14f);
            c.Pluck(43, 118, 392, .242f, -.14f, 1.24f);
            break;
        case MenuSound::Confirm:
            c.Pluck(0, 142, 587, .259f, -.12f);
            c.Pluck(43, 137, 880, .204f, .18f);
            c.Pluck(90, 204, 1175, .172f, .06f);
            c.Pluck(92, 182, 587, .125f, -.1f);
            break;
        case MenuSound::Favorite:
            c.Pluck(0, 136, 659, .23f, -.29f);
            c.Pluck(46, 144, 880, .21f, -.13f);
            c.Pluck(88, 196, 1175, .181f, .14f);
            c.Pluck(138, 223, 1319, .134f, .32f);
            c.Pluck(178, 202, 1760, .081f, -.12f);
            break;
        case MenuSound::Enable:
            c.Pluck(0, 77, 587, .232f, -.106f, .81f);
            c.Pluck(36, 112, 988, .19f, .14f, .91f);
            break;
        case MenuSound::Disable:
            c.Pluck(0, 72, 784, .193f, .13f);
            c.Pluck(32, 103, 494, .204f, -.13f, 1.13f);
            break;
        case MenuSound::Adjust:
            c.Pluck(0, 46, 988, .204f, 0, 1.12f);
            c.Pluck(0, 36, 494, .128f, 0);
            break;
        case MenuSound::Notice:
            c.Pluck(0, 108, 330, .218f, 0, 1.17f);
            c.Pluck(87, 131, 294, .222f, 0, 1.16f);
            break;
        default:
            break;
    }
    return c.Finish();
}
} // namespace mariachii::ui
