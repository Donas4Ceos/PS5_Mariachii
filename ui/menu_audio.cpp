// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "ui/menu_audio.h"
#include "ui/assets.h"
#include "platform/ps5/log.h"

#include <opus.h>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace mariachii::ui {

MenuAudio::MenuAudio() {
    for (size_t i = 1; i < sounds_.size(); ++i) sounds_[i] = MakeMenuSound(static_cast<MenuSound>(i));
    for (unsigned track = 0; track < navigation_.size(); ++track)
        for (unsigned i = 0; i < 10; ++i)
            navigation_[track][i] = MakeMenuSound(i < 5 ? MenuSound::TileLeft : MenuSound::TileRight,
                                                  NavigationPitch(track, i));
}

MenuAudio::~MenuAudio() {
    output_.Shutdown();
    if (output_.TotalFramesOutput())
        platform::Log("ui_music: played=%llu underruns=%llu",
                      static_cast<unsigned long long>(output_.TotalFramesOutput()),
                      static_cast<unsigned long long>(output_.UnderrunGrains()));
}

MenuAudio::Song::~Song() {
    if (decoder) opus_decoder_destroy(decoder);
}

bool MenuAudio::Load() {
    bool any = false;
    for (size_t i = 0; i < songs_.size(); ++i) {
        if (songs_[i].Load(kMenuSongs[i].file))
            any = true;
        else
            platform::Log("ui_music: unavailable track %zu", i);
    }
    return any;
}

// Keep just the compressed packets and one decoder frame per song. File reads
// and allocations finish before playback, even when switching songs rapidly.
bool MenuAudio::Song::Load(const char* file) {
    if (decoder) return true;
    std::vector<uint8_t> ogg;
    if (!ReadAsset(file, ogg)) return false;
    ends.clear();
    packets.clear();
    packets.reserve(ogg.size());
    uint64_t granule = 0;
    for (size_t p = 0; p < ogg.size();) {
        if (ogg.size() - p < 27 || std::memcmp(&ogg[p], "OggS", 4) || ogg[p + 4] != 0) return false;
        std::memcpy(&granule, &ogg[p + 6], sizeof(granule));
        const size_t n = ogg[p + 26], table = p + 27;
        if (n > ogg.size() - table) return false;
        p = table + n;
        for (size_t i = 0; i < n; ++i) {
            const uint8_t bytes = ogg[table + i];
            if (bytes > ogg.size() - p) return false;
            packets.insert(packets.end(), ogg.begin() + p, ogg.begin() + p + bytes);
            p += bytes;
            if (bytes != 255) ends.push_back(packets.size());
        }
    }
    if (ends.size() < 3 || ends[0] < 19 || std::memcmp(packets.data(), "OpusHead", 8) || packets[9] != 2 ||
        packets[18] != 0 || ends.back() != packets.size())
        return false;
    pre_skip = packets[10] + 256 * packets[11];
    if (granule <= static_cast<uint64_t>(pre_skip) || granule > (ends.size() - 2) * 960ull ||
        granule > 48000ull * 600)
        return false;
    length = static_cast<uint32_t>(granule) - pre_skip;
    for (size_t i = 2; i < ends.size(); ++i) {
        const auto n = ends[i] - ends[i - 1];
        if (!n || n > 1275 ||
            opus_packet_get_nb_samples(&packets[ends[i - 1]], static_cast<int>(n), 48000) != 960)
            return false;
    }
    int error = 0;
    decoder = opus_decoder_create(48000, 2, &error);
    if (!decoder) return false;
    return true;
}

bool MenuAudio::Song::NextPacket() {
    if (!decoder) return false;
    if (!left) {
        opus_decoder_ctl(decoder, OPUS_RESET_STATE);
        next = 2;
        skip = pre_skip;
        left = length;
    }
    while (next < ends.size()) {
        const size_t begin = ends[next - 1], end = ends[next++];
        const int got =
            opus_decode(decoder, packets.data() + begin, static_cast<int>(end - begin), pcm, 960, 0);
        if (got <= 0) break;
        cursor = std::min(skip, got);
        skip -= cursor;
        if (got == cursor) continue;
        decoded = std::min(got, cursor + static_cast<int>(left));
        left -= decoded - cursor;
        return true;
    }
    return false;
}

void MenuAudio::Song::Mix(float* dst, uint32_t frames, bool selected) {
    if (!decoder || (!selected && weight == 0)) return;
    constexpr float fade = 1.f / (48000.f * .14f);
    for (uint32_t i = 0; i < frames; ++i) {
        weight = std::clamp(weight + (selected ? fade : -fade), 0.f, 1.f);
        if (!weight) {
            left = cursor = decoded = 0;
            return;
        }
        if (cursor >= decoded && !NextPacket()) return;
        dst[2 * i] += weight * pcm[2 * cursor];
        dst[2 * i + 1] += weight * pcm[2 * cursor + 1];
        ++cursor;
    }
    if (weight == 1.f) mixed.store(true, std::memory_order_relaxed);
}

void MenuAudio::Mix(int16_t* dst, uint32_t frames) {
    const auto cue = static_cast<size_t>(cue_.exchange(MenuSound::None, std::memory_order_acquire));
    const float volume = volume_.load(std::memory_order_relaxed) * .01f;
    const float level = sound_volume_.load(std::memory_order_relaxed) * .01f;
    const auto selected = selected_.load(std::memory_order_relaxed);
    if (level && cue && cue < sounds_.size()) {
        const auto* samples = &sounds_[cue];
        const auto event = static_cast<MenuSound>(cue);
        if (event == MenuSound::TileLeft || event == MenuSound::TileRight) {
            const bool right = event == MenuSound::TileRight;
            note_ = (note_ + (right ? 1u : 4u)) % 5;
            samples = &navigation_[selected][(right ? 5 : 0) + note_];
        }
        voices_[next_voice_] = {samples, 0};
        next_voice_ = (next_voice_ + 1) % voices_.size();
    }

    constexpr uint32_t grain = platform::Ps5AudioOut::kGrainFrames;
    while (frames) {
        const uint32_t count = std::min(frames, grain);
        float music[grain * 2]{};
        if (volume || gain_) {
            for (size_t j = 0; j < songs_.size(); ++j) songs_[j].Mix(music, count, selected == j);
        }
        for (uint32_t i = 0; i < count; ++i) {
            gain_ += std::clamp(volume - gain_, -.0009f, .0009f);
            sound_gain_ += std::clamp(level - sound_gain_, -.007f, .007f);
            int left = 0, right = 0;
            for (auto& v : voices_) {
                if (!v.sound) continue;
                left += (*v.sound)[v.pos++];
                right += (*v.sound)[v.pos++];
                if (v.pos == v.sound->size() || !sound_gain_) v.sound = nullptr;
            }
            const auto mix = [&](float sample, int effects) {
                const float value = sample * gain_ + effects * sound_gain_;
                return static_cast<int16_t>(std::clamp(value, -32768.f, 32767.f));
            };
            *dst++ = mix(music[i * 2], left);
            *dst++ = mix(music[i * 2 + 1], right);
        }
        frames -= count;
    }
}

void MenuAudio::Pump(uint32_t frames, void* user) {
    auto& self = *static_cast<MenuAudio*>(user);
    int16_t samples[platform::Ps5AudioOut::kGrainFrames * 2];
    self.Mix(samples, frames);
    self.output_.PushStereoS16(samples, frames);
}

bool MenuAudio::Start(const MariachiiConfig& cfg) {
    Load();
    Update(cfg);
    // Navigation sounds have no dependency on the music decoder.
    return output_.Init(Pump, this) && Available(SongIndex(cfg.music_track));
}

void MenuAudio::Update(const MariachiiConfig& cfg, MenuSound sound, uint32_t preview) {
    const auto song = preview < songs_.size() ? preview : SongIndex(cfg.music_track);
    selected_.store(song, std::memory_order_relaxed);
    volume_.store(cfg.music ? cfg.volume : 0u, std::memory_order_relaxed);
    sound_volume_.store(cfg.sounds ? cfg.sound_volume : 0u, std::memory_order_relaxed);
    if (!cfg.sounds || !cfg.sound_volume)
        cue_.store(MenuSound::None, std::memory_order_release);
    else if (sound != MenuSound::None)
        cue_.store(sound, std::memory_order_release);
}

} // namespace mariachii::ui
