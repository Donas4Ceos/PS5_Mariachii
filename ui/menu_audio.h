// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once
#include "platform/ps5/audio_out.h"
#include "ui/config.h"
#include "ui/menu_sounds.h"

#include <array>
#include <atomic>
#include <vector>

struct OpusDecoder;

namespace mariachii::ui {

class MenuAudio {
public:
    MenuAudio();
    ~MenuAudio();
    bool Start(const MariachiiConfig& cfg);
    void Update(const MariachiiConfig& cfg, MenuSound sound = MenuSound::None,
                uint32_t preview = kMenuSongs.size());
    // Load before starting the output. Mix also runs in the headless tests.
    bool Load();
    bool Available(uint32_t i) const { return i < songs_.size() && songs_[i].decoder; }
    bool WasMixed(uint32_t i) const {
        return i < songs_.size() && songs_[i].mixed.load(std::memory_order_relaxed);
    }
    void Mix(int16_t* interleaved, uint32_t frames);

private:
    struct Song {
        ~Song();
        bool Load(const char* file);
        bool NextPacket();
        void Mix(float* dst, uint32_t frames, bool selected);
        OpusDecoder* decoder = nullptr;
        std::vector<uint8_t> packets;
        std::vector<size_t> ends;
        size_t next = 0;
        int16_t pcm[960 * 2]{};
        int cursor = 0, decoded = 0, skip = 0, pre_skip = 0;
        uint32_t length = 0, left = 0;
        float weight = 0;
        std::atomic<bool> mixed{false};
    };

    struct Voice {
        const std::vector<int16_t>* sound = nullptr;
        size_t pos = 0;
    };

    static void Pump(uint32_t frames, void* user);
    platform::Ps5AudioOut output_;
    std::array<Song, kMenuSongs.size()> songs_;
    std::array<std::vector<int16_t>, static_cast<size_t>(MenuSound::Count)> sounds_;
    std::array<std::array<std::vector<int16_t>, 10>, kMenuSongs.size()> navigation_;
    unsigned note_ = 0;
    std::atomic<uint32_t> volume_{0}, selected_{0}, sound_volume_{0};
    std::atomic<MenuSound> cue_{MenuSound::None};
    // Cursors and envelopes below belong only to the audio callback.
    std::array<Voice, 4> voices_{};
    size_t next_voice_ = 0;
    float gain_ = 0, sound_gain_ = 0;
};

} // namespace mariachii::ui
