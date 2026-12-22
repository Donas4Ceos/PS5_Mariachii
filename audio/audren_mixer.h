// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mariachii::audio {

// Software Nintendo Switch / Switch 2 audren:u real-time DSP mixer (48 kHz, 240 samples/tick = 5 ms)
// supporting PCM8/16/24/32/Float32 + Nintendo DSP-ADPCM, pitch resampling, voice biquad filters,
// voice channel resources, splitters (REV1..REV15+ auto-stride), submix routing, and 6ch->2ch downmix.
class AudrenMixer {
public:
    static constexpr uint32_t kSampleRate = 48000u;
    static constexpr uint32_t kFrameSamples = 240u;
    static constexpr uint32_t kMaxVoices = 256u;
    static constexpr uint32_t kMaxMixes = 32u;
    static constexpr uint32_t kMaxMixBuffers = 24u;
    static constexpr uint32_t kMaxSplitters = 128u;
    static constexpr uint32_t kMaxSplitterDests = 1024u;
    static constexpr uint32_t kMaxEffects = 64u;
    static constexpr uint32_t kMaxSinks = 16u;

    struct UpdateStats {
        uint32_t total_voices = 0;
        uint32_t active_voices = 0;
        uint32_t adpcm_voices = 0;
        uint32_t pcm_voices = 0;
        uint32_t peak_abs_s16 = 0;
        uint32_t mem_pools = 0;
        uint32_t effects = 0;
        uint32_t sinks = 0;
        uint64_t frames_elapsed = 0;
    };

    AudrenMixer();
    void Reset();
    void SetStarted(bool started) { started_ = started; }
    bool IsStarted() const { return started_; }

    // Processes one RequestUpdate(a_addr, a_sz, b_addr, b_sz) IPC call:
    // - Updates voice/channel/splitter/mix/mempool state from guest input buffer
    // - Renders 240 stereo S16LE samples at 48 kHz into out_stereo_240[480]
    // - Writes accurate UpdateDataHeader, MemoryPoolOutStatus, VoiceOutStatus, and RenderInfo to b_addr.
    bool ProcessUpdate(const uint8_t* fastmem_base, uint64_t a_addr, uint64_t a_sz,
                       uint64_t b_addr, uint64_t b_sz,
                       int16_t out_stereo_240[kFrameSamples * 2u],
                       UpdateStats* out_stats = nullptr);

private:
    struct WaveBuf {
        uint64_t address = 0;
        uint64_t size = 0;
        int32_t start_offset = 0;
        int32_t end_offset = 0;
        uint32_t loop_start = 0;
        uint32_t loop_end = 0;
        int32_t loop_count = 0;
        bool loop = false;
        bool stream_ended = false;
        uint64_t context_address = 0;
        uint64_t context_size = 0;
    };

    struct AdpcmContext {
        uint16_t header = 0;
        int16_t yn0 = 0;
        int16_t yn1 = 0;
    };

    struct BiquadState {
        double x1 = 0.0;
        double x2 = 0.0;
        double y1 = 0.0;
        double y2 = 0.0;
    };

    struct BiquadParam {
        bool enabled = false;
        float b[3]{1.0f, 0.0f, 0.0f};
        float a[2]{0.0f, 0.0f};
    };

    struct VoiceSlot {
        bool in_use = false;
        uint8_t play_state = 1; // 0=Started, 1=Stopped, 2=Paused
        uint8_t sample_format = 0; // 1=Pcm8, 2=Pcm16, 3=Pcm24, 4=Pcm32, 5=Float32, 6=Adpcm
        uint32_t sample_rate = 48000u;
        uint32_t channel_count = 1u;
        float pitch = 1.0f;
        float volume = 1.0f;
        uint64_t src_data_address = 0;
        uint64_t src_data_size = 0;
        int32_t mix_id = 0x7FFFFFFF;
        int32_t splitter_id = -1;
        uint32_t channel_resource_ids[6]{};
        BiquadParam biquads[2]{};
        bool reset_played_on_loop = false;

        WaveBuf wbufs[4]{};
        bool wbuf_valid[4]{};
        uint32_t wave_buffer_index = 0;
        uint32_t offset = 0;
        double fraction = 0.0;
        int32_t loop_count = 0;
        uint64_t played_sample_count = 0;
        uint32_t wave_buffers_consumed = 0;
        AdpcmContext adpcm_ctx{};
        int16_t adpcm_coefs[16]{};
        bool adpcm_coefs_loaded = false;
        float last_sample[6]{};
        BiquadState bq_state[6][2]{};
    };

    struct ChannelResSlot {
        bool in_use = false;
        float mix_volumes[kMaxMixBuffers]{};
    };

    struct SplitterDest {
        bool in_use = false;
        uint32_t mix_id = 0x7FFFFFFFu;
        float mix_volumes[kMaxMixBuffers]{};
    };

    struct SplitterSlot {
        std::vector<uint32_t> dest_ids;
    };

    struct MixSlot {
        bool in_use = false;
        float volume = 1.0f;
        uint32_t buffer_count = 2u;
        int32_t mix_id = 0x7FFFFFFF;
        int32_t dest_mix_id = 0x7FFFFFFF;
        int32_t dest_splitter_id = -1;
        float mix_volumes[kMaxMixBuffers][kMaxMixBuffers]{};
    };

    static bool ValidGuestRange(uint64_t va, uint64_t sz);
    void RenderVoice(VoiceSlot& v, const uint8_t* fastmem_base,
                     float voice_ch_buf[6][kFrameSamples]);
    uint32_t DecodeAdpcmChunk(const uint8_t* fastmem_base, const WaveBuf& wb,
                              const int16_t coefs[16], AdpcmContext& ctx,
                              uint32_t start_off, uint32_t end_off, uint32_t offset,
                              float* out, uint32_t want);
    uint32_t DecodePcmChunk(const uint8_t* fastmem_base, const WaveBuf& wb,
                            uint8_t fmt, uint32_t ch_count,
                            uint32_t start_off, uint32_t end_off, uint32_t offset,
                            float out_ch[6][512], uint32_t want);

    struct EffectSlot {
        uint8_t type = 0;
        bool is_new = false;
        bool enabled = false;
    };

    struct SinkSlot {
        uint8_t type = 0;
        bool in_use = false;
        uint32_t size = 0;
        uint32_t input_count = 0;
        uint32_t sample_count = 0;
        uint32_t current_pos = 0;
        uint32_t last_pos = 0;
    };

    std::vector<VoiceSlot> voices_;
    std::vector<ChannelResSlot> ch_res_;
    std::vector<SplitterSlot> splitters_;
    std::vector<SplitterDest> splitter_dests_;
    std::vector<MixSlot> mixes_;
    std::vector<EffectSlot> effects_;
    std::vector<SinkSlot> sinks_;
    bool started_ = false;
    // Heap-allocated mix buffers: [kMaxMixes][kMaxMixBuffers][kFrameSamples]
    std::vector<float> mix_bufs_;
    uint64_t frames_elapsed_ = 0;
};

// Real libopus decoder pool for Switch/Switch 2 hwopus CMIF service (single-stream & multistream).
class HwOpusPool {
public:
    HwOpusPool() = default;
    ~HwOpusPool() { Shutdown(); }

    HwOpusPool(const HwOpusPool&) = delete;
    HwOpusPool& operator=(const HwOpusPool&) = delete;

    void Shutdown();

    // Creates/replaces a decoder keyed by session_key (domain object id or sub-handle).
    bool OpenSingle(uint64_t session_key, uint32_t sample_rate, uint32_t channel_count);
    bool OpenMultiStream(uint64_t session_key, uint32_t sample_rate, uint32_t channel_count,
                         uint32_t streams, uint32_t coupled_streams, const uint8_t* mapping);
    void Close(uint64_t session_key);

    // Decodes one Nintendo-framed Opus packet (8-byte BE {size, final_range} + Opus bytes)
    // into interleaved S16LE PCM. Returns true on success.
    bool DecodePacket(uint64_t session_key, const uint8_t* in_data, size_t in_size,
                      uint8_t* out_pcm, size_t out_cap, bool reset,
                      uint32_t* out_bytes_consumed, uint32_t* out_samples_per_ch);

    uint64_t TotalPacketsDecoded() const { return total_packets_; }

private:
    struct Entry {
        uint64_t key = 0;
        bool is_multistream = false;
        uint32_t sample_rate = 48000u;
        uint32_t channel_count = 2u;
        void* handle = nullptr;
    };
    std::vector<Entry> entries_;
    uint64_t total_packets_ = 0;
};

} // namespace mariachii::audio
