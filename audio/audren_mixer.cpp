// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "audio/audren_mixer.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#ifndef MARIACHII_HOST_BUILD
#include <opus.h>
#include <opus_multistream.h>
#endif

namespace mariachii::audio {

namespace {

constexpr uint32_t kMagicSndh = 0x48444E53u; // 'SNDH'
constexpr uint32_t kMagicSndi = 0x49444E53u; // 'SNDI'
constexpr uint32_t kMagicSndd = 0x44444E53u; // 'SNDD'
constexpr int32_t kUnusedMixId = 0x7FFFFFFF;

inline uint32_t ReadU32(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}
inline int32_t ReadS32(const uint8_t* p) {
    int32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}
inline uint64_t ReadU64(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, 8);
    return v;
}
inline float ReadF32(const uint8_t* p) {
    float v = 0.0f;
    std::memcpy(&v, p, 4);
    return v;
}
inline int16_t ReadS16(const uint8_t* p) {
    int16_t v = 0;
    std::memcpy(&v, p, 2);
    return v;
}

inline int16_t SoftClipS16(float x) {
    // Gentle soft-clipping above +-0.92 full-scale prevents harsh digital clipping on loud scenes.
    const float scaled = x * (1.0f / 32768.0f);
    float y = scaled;
    if (scaled > 0.92f) {
        y = 0.92f + 0.08f * std::tanh((scaled - 0.92f) * 12.5f);
    } else if (scaled < -0.92f) {
        y = -0.92f + 0.08f * std::tanh((scaled + 0.92f) * 12.5f);
    }
    const int32_t iv = static_cast<int32_t>(y * 32767.0f);
    return static_cast<int16_t>(std::clamp(iv, -32768, 32767));
}

} // namespace

AudrenMixer::AudrenMixer() {
    voices_.resize(kMaxVoices);
    ch_res_.resize(kMaxVoices);
    splitters_.resize(kMaxSplitters);
    splitter_dests_.resize(kMaxSplitterDests);
    mixes_.resize(kMaxMixes);
    mix_bufs_.resize(static_cast<size_t>(kMaxMixes) * kMaxMixBuffers * kFrameSamples, 0.0f);
    Reset();
}

void AudrenMixer::Reset() {
    for (auto& v : voices_) v = VoiceSlot{};
    for (auto& c : ch_res_) c = ChannelResSlot{};
    for (auto& s : splitters_) s.dest_ids.clear();
    for (auto& d : splitter_dests_) d = SplitterDest{};
    for (auto& m : mixes_) m = MixSlot{};
    mixes_[0].in_use = true;
    mixes_[0].mix_id = 0;
    mixes_[0].buffer_count = 6u;
    mixes_[0].volume = 1.0f;
    frames_elapsed_ = 0;
}

bool AudrenMixer::ValidGuestRange(uint64_t va, uint64_t sz) {
    return va >= 0x1000000ull && va < 0x3F00000000ull && sz > 0 && sz <= 0x40000000ull &&
           (va + sz) < 0x3F80000000ull;
}

uint32_t AudrenMixer::DecodeAdpcmChunk(const uint8_t* fastmem_base, const WaveBuf& wb,
                                       const int16_t coefs[16], AdpcmContext& ctx,
                                       uint32_t start_off, uint32_t end_off, uint32_t offset,
                                       float* out, uint32_t want) {
    constexpr uint32_t kSamplesPerFrame = 14u;
    constexpr uint32_t kNibblesPerFrame = 16u;
    if (!ValidGuestRange(wb.address, wb.size) || end_off <= start_off) return 0u;
    const uint32_t start_pos = start_off + offset;
    if (start_pos >= end_off) return 0u;
    const uint32_t avail = end_off - start_pos;
    const uint32_t to_decode = std::min(want, avail);
    if (to_decode == 0u) return 0u;

    uint32_t rem_in_frame = start_pos % kSamplesPerFrame;
    uint32_t pos_nib = (start_pos / kSamplesPerFrame) * kNibblesPerFrame + rem_in_frame;
    if (rem_in_frame != 0u) pos_nib += 2u;

    const uint64_t byte_start = pos_nib / 2u;
    if (byte_start >= wb.size) return 0u;
    const uint8_t* src = fastmem_base + wb.address + byte_start;
    const uint64_t src_max = wb.size - byte_start;

    uint16_t header = ctx.header;
    uint8_t scale = static_cast<uint8_t>(header & 0xFu);
    uint8_t coef_idx = static_cast<uint8_t>((header >> 4u) & 0x7u);
    int32_t c0 = coefs[coef_idx * 2u + 0u];
    int32_t c1 = coefs[coef_idx * 2u + 1u];
    int32_t yn0 = ctx.yn0;
    int32_t yn1 = ctx.yn1;

    static constexpr int8_t kNibbleTable[16] = {
        0, 1, 2, 3, 4, 5, 6, 7, -8, -7, -6, -5, -4, -3, -2, -1
    };
    auto step_sample = [&](int32_t code) -> float {
        const int32_t xn = code * (1 << scale);
        const int32_t pred = c0 * yn0 + c1 * yn1;
        const int32_t s = ((xn << 11) + 0x400 + pred) >> 11;
        const int32_t sat = std::clamp(s, -32768, 32767);
        yn1 = yn0;
        yn0 = sat;
        return static_cast<float>(sat);
    };

    uint64_t ridx = 0;
    uint32_t widx = 0;
    uint32_t left = to_decode;
    while (left > 0u) {
        if ((pos_nib % kNibblesPerFrame) == 0u) {
            if (ridx >= src_max) break;
            header = src[ridx++];
            scale = static_cast<uint8_t>(header & 0xFu);
            coef_idx = static_cast<uint8_t>((header >> 4u) & 0x7u);
            c0 = coefs[coef_idx * 2u + 0u];
            c1 = coefs[coef_idx * 2u + 1u];
            pos_nib += 2u;
            if (left >= kSamplesPerFrame && ridx + 7u <= src_max) {
                for (uint32_t i = 0; i < 7u; ++i) {
                    const uint8_t b = src[ridx + i];
                    out[widx++] = step_sample(kNibbleTable[(b >> 4) & 0xFu]);
                    out[widx++] = step_sample(kNibbleTable[b & 0xFu]);
                }
                ridx += 7u;
                pos_nib += kSamplesPerFrame;
                left -= kSamplesPerFrame;
                continue;
            }
        }
        if (ridx >= src_max) break;
        uint8_t b = src[ridx];
        uint32_t nib;
        if (pos_nib & 1u) {
            nib = b & 0xFu;
            ++ridx;
        } else {
            nib = (b >> 4) & 0xFu;
        }
        out[widx++] = step_sample(kNibbleTable[nib]);
        ++pos_nib;
        --left;
    }

    ctx.header = header;
    ctx.yn0 = static_cast<int16_t>(yn0);
    ctx.yn1 = static_cast<int16_t>(yn1);
    return widx;
}

uint32_t AudrenMixer::DecodePcmChunk(const uint8_t* fastmem_base, const WaveBuf& wb,
                                     uint8_t fmt, uint32_t ch_count,
                                     uint32_t start_off, uint32_t end_off, uint32_t offset,
                                     float out_ch[6][512], uint32_t want) {
    if (!ValidGuestRange(wb.address, wb.size) || end_off <= start_off || ch_count == 0 || ch_count > 6u) {
        return 0u;
    }
    const uint32_t start_pos = start_off + offset;
    if (start_pos >= end_off) return 0u;
    const uint32_t bps = (fmt == 1u) ? 1u : ((fmt == 2u) ? 2u : ((fmt == 3u) ? 3u : 4u));
    const uint64_t frame_bytes = static_cast<uint64_t>(ch_count) * bps;
    const uint64_t byte_off = static_cast<uint64_t>(start_pos) * frame_bytes;
    if (byte_off >= wb.size) return 0u;
    const uint32_t max_by_buf = static_cast<uint32_t>((wb.size - byte_off) / frame_bytes);
    const uint32_t n = std::min(std::min(want, end_off - start_pos), max_by_buf);
    if (n == 0u) return 0u;

    const uint8_t* src = fastmem_base + wb.address + byte_off;
    if (fmt == 2u) { // PcmInt16 (99% of PCM voices)
        const auto* s16 = reinterpret_cast<const int16_t*>(src);
        if (ch_count == 1u) {
            for (uint32_t i = 0; i < n; ++i) out_ch[0][i] = static_cast<float>(s16[i]);
        } else if (ch_count == 2u) {
            for (uint32_t i = 0; i < n; ++i) {
                out_ch[0][i] = static_cast<float>(s16[i * 2u + 0u]);
                out_ch[1][i] = static_cast<float>(s16[i * 2u + 1u]);
            }
        } else {
            for (uint32_t i = 0; i < n; ++i) {
                for (uint32_t c = 0; c < ch_count; ++c) {
                    out_ch[c][i] = static_cast<float>(s16[i * ch_count + c]);
                }
            }
        }
    } else if (fmt == 5u) { // PcmFloat
        const auto* f32 = reinterpret_cast<const float*>(src);
        for (uint32_t i = 0; i < n; ++i) {
            for (uint32_t c = 0; c < ch_count; ++c) {
                out_ch[c][i] = std::clamp(f32[i * ch_count + c], -1.0f, 1.0f) * 32767.0f;
            }
        }
    } else if (fmt == 1u) { // PcmInt8
        const auto* s8 = reinterpret_cast<const int8_t*>(src);
        for (uint32_t i = 0; i < n; ++i) {
            for (uint32_t c = 0; c < ch_count; ++c) {
                out_ch[c][i] = static_cast<float>(s8[i * ch_count + c]) * 256.0f;
            }
        }
    } else if (fmt == 4u) { // PcmInt32
        const auto* s32 = reinterpret_cast<const int32_t*>(src);
        for (uint32_t i = 0; i < n; ++i) {
            for (uint32_t c = 0; c < ch_count; ++c) {
                out_ch[c][i] = static_cast<float>(s32[i * ch_count + c] >> 16);
            }
        }
    } else { // PcmInt24
        for (uint32_t i = 0; i < n; ++i) {
            for (uint32_t c = 0; c < ch_count; ++c) {
                const uint8_t* p = src + (i * ch_count + c) * 3u;
                int32_t v = (static_cast<int32_t>(p[0]) << 8) | (static_cast<int32_t>(p[1]) << 16) |
                            (static_cast<int32_t>(p[2]) << 24);
                out_ch[c][i] = static_cast<float>(v >> 16);
            }
        }
    }
    return n;
}

void AudrenMixer::RenderVoice(VoiceSlot& v, const uint8_t* fastmem_base,
                              float voice_ch_buf[6][kFrameSamples]) {
    const uint32_t ch_cnt = (v.channel_count >= 1u && v.channel_count <= 6u) ? v.channel_count : 1u;
    for (uint32_t c = 0; c < ch_cnt; ++c) {
        std::memset(voice_ch_buf[c], 0, kFrameSamples * sizeof(float));
    }
    if (v.sample_rate == 0u || v.pitch <= 0.0f) return;

    const double rate_ratio = std::clamp(
        (static_cast<double>(v.sample_rate) / static_cast<double>(kSampleRate)) * static_cast<double>(v.pitch),
        0.001, 8.0);
    const uint32_t need_src = static_cast<uint32_t>(std::floor(v.fraction + static_cast<double>(kFrameSamples) * rate_ratio)) + 2u;
    const uint32_t max_src = 2048u;
    const uint32_t req_src = std::min(need_src, max_src - 1u);

    // Scratch decode buffer: index 0 holds previous tail sample for linear interpolation.
    float src_ch[6][2048];
    for (uint32_t c = 0; c < ch_cnt; ++c) src_ch[c][0] = v.last_sample[c];
    uint32_t got = 0;
    bool starved = false;

    while (got < req_src) {
        if (v.wave_buffer_index >= 4u) v.wave_buffer_index = 0u;
        if (!v.wbuf_valid[v.wave_buffer_index]) {
            starved = true;
            break;
        }
        const WaveBuf& wb = v.wbufs[v.wave_buffer_index];
        if (v.offset == 0u && v.sample_format == 6u) {
            if (wb.context_address != 0 && wb.context_size >= 6u &&
                ValidGuestRange(wb.context_address, 6u)) {
                std::memcpy(&v.adpcm_ctx, fastmem_base + wb.context_address, sizeof(AdpcmContext));
            } else {
                v.adpcm_ctx = AdpcmContext{};
            }
            if (!v.adpcm_coefs_loaded && v.src_data_address != 0 && v.src_data_size >= 32u &&
                ValidGuestRange(v.src_data_address, 32u)) {
                std::memcpy(v.adpcm_coefs, fastmem_base + v.src_data_address, sizeof(v.adpcm_coefs));
                v.adpcm_coefs_loaded = true;
            }
        }

        uint32_t s_off = (wb.start_offset > 0) ? static_cast<uint32_t>(wb.start_offset) : 0u;
        uint32_t e_off = (wb.end_offset > 0) ? static_cast<uint32_t>(wb.end_offset) : 0u;
        if (wb.loop && v.loop_count > 0 && wb.loop_end > wb.loop_start) {
            s_off = wb.loop_start;
            e_off = wb.loop_end;
        }

        const uint32_t want = std::min(req_src - got, 512u);
        uint32_t decoded = 0u;
        if (v.sample_format == 6u) { // Nintendo DSP-ADPCM (mono)
            decoded = DecodeAdpcmChunk(fastmem_base, wb, v.adpcm_coefs, v.adpcm_ctx,
                                       s_off, e_off, v.offset, &src_ch[0][1u + got], want);
            for (uint32_t c = 1; c < ch_cnt; ++c) {
                std::memcpy(&src_ch[c][1u + got], &src_ch[0][1u + got], decoded * sizeof(float));
            }
        } else if (v.sample_format >= 1u && v.sample_format <= 5u) {
            float tmp[6][512];
            decoded = DecodePcmChunk(fastmem_base, wb, v.sample_format, ch_cnt,
                                     s_off, e_off, v.offset, tmp, want);
            for (uint32_t c = 0; c < ch_cnt; ++c) {
                if (decoded > 0u) {
                    std::memcpy(&src_ch[c][1u + got], tmp[c], decoded * sizeof(float));
                }
            }
        }

        v.played_sample_count += decoded;
        v.offset += decoded;
        got += decoded;

        const uint32_t span = (e_off > s_off) ? (e_off - s_off) : 0u;
        if (decoded > 0u && v.offset < span) {
            continue;
        }

        // Reached end of wavebuffer
        v.offset = 0u;
        if (wb.loop) {
            ++v.loop_count;
            if (v.reset_played_on_loop) v.played_sample_count = 0;
            if (wb.loop_count >= 0 && (v.loop_count > wb.loop_count || decoded == 0u)) {
                v.wbuf_valid[v.wave_buffer_index] = false;
                v.loop_count = 0;
                if (wb.stream_ended) v.played_sample_count = 0;
                v.wave_buffer_index = (v.wave_buffer_index + 1u) & 3u;
                ++v.wave_buffers_consumed;
                if (decoded == 0u) { starved = true; break; }
            } else if (decoded == 0u) {
                starved = true;
                break;
            }
        } else {
            v.wbuf_valid[v.wave_buffer_index] = false;
            v.loop_count = 0;
            if (wb.stream_ended) v.played_sample_count = 0;
            v.wave_buffer_index = (v.wave_buffer_index + 1u) & 3u;
            ++v.wave_buffers_consumed;
            if (decoded == 0u) { starved = true; break; }
        }
    }

    // Zero-pad tail if starved
    for (uint32_t c = 0; c < ch_cnt; ++c) {
        if (1u + got < max_src) {
            const uint32_t pad = std::min(req_src + 2u, max_src) - (1u + got);
            std::memset(&src_ch[c][1u + got], 0, pad * sizeof(float));
        }
    }

    // Linear resampling into 240 output samples
    double pos = v.fraction;
    for (uint32_t i = 0; i < kFrameSamples; ++i) {
        const uint32_t idx = static_cast<uint32_t>(pos);
        const float frac = static_cast<float>(pos - static_cast<double>(idx));
        const uint32_t i0 = std::min(idx, got);
        const uint32_t i1 = std::min(idx + 1u, got);
        for (uint32_t c = 0; c < ch_cnt; ++c) {
            voice_ch_buf[c][i] = src_ch[c][i0] + (src_ch[c][i1] - src_ch[c][i0]) * frac;
        }
        pos += rate_ratio;
    }
    if (starved && got == 0u) {
        v.fraction = 0.0;
        for (uint32_t c = 0; c < ch_cnt; ++c) v.last_sample[c] = 0.0f;
    } else {
        const uint32_t consumed_int = static_cast<uint32_t>(pos);
        v.fraction = pos - static_cast<double>(consumed_int);
        const uint32_t tail_idx = std::min(consumed_int, got);
        for (uint32_t c = 0; c < ch_cnt; ++c) v.last_sample[c] = src_ch[c][tail_idx];
    }

    // Apply optional voice biquads (Switch sign convention: y = x*b0 + x1*b1 + x2*b2 + y1*a0 + y2*a1)
    for (uint32_t bq = 0; bq < 2u; ++bq) {
        if (!v.biquads[bq].enabled) continue;
        const double b0 = v.biquads[bq].b[0];
        const double b1 = v.biquads[bq].b[1];
        const double b2 = v.biquads[bq].b[2];
        const double a0 = v.biquads[bq].a[0];
        const double a1 = v.biquads[bq].a[1];
        // Stability guard: skip corrupt/NaN biquad params
        if (!std::isfinite(b0) || !std::isfinite(a0) || !std::isfinite(a1) ||
            std::fabs(a0) > 4.0 || std::fabs(a1) > 2.0) {
            continue;
        }
        for (uint32_t c = 0; c < ch_cnt; ++c) {
            auto& st = v.bq_state[c][bq];
            for (uint32_t i = 0; i < kFrameSamples; ++i) {
                const double x = static_cast<double>(voice_ch_buf[c][i]);
                double y = x * b0 + st.x1 * b1 + st.x2 * b2 + st.y1 * a0 + st.y2 * a1;
                y = std::clamp(y, -131072.0, 131072.0);
                st.x2 = st.x1;
                st.x1 = x;
                st.y2 = st.y1;
                st.y1 = y;
                voice_ch_buf[c][i] = static_cast<float>(y);
            }
        }
    }
}

bool AudrenMixer::ProcessUpdate(const uint8_t* fastmem_base, uint64_t a_addr, uint64_t a_sz,
                                uint64_t b_addr, uint64_t b_sz,
                                int16_t out_stereo_240[kFrameSamples * 2u],
                                UpdateStats* out_stats) {
    std::memset(out_stereo_240, 0, kFrameSamples * 2u * sizeof(int16_t));
    if (!fastmem_base || b_addr == 0 || b_sz < 0x40) return false;

    uint32_t in_hdr[16]{};
    in_hdr[0] = 0x3f764552u;
    const uint8_t* in_base = nullptr;
    if (a_addr != 0 && a_sz >= 0x40) {
        in_base = fastmem_base + a_addr;
        std::memcpy(in_hdr, in_base, 0x40);
    }

    const uint32_t mem_pools = in_hdr[2] / 0x20u;
    const bool voice_v2 = (in_hdr[3] > 0u && (in_hdr[3] % 0x188u) == 0u);
    const uint32_t voice_stride = voice_v2 ? 0x188u : 0x170u;
    const uint32_t voice_cnt = in_hdr[3] / voice_stride;
    const uint32_t ch_res_cnt = in_hdr[4] / 0x70u;
    const uint32_t effects = in_hdr[5] / 0xC0u;
    const uint32_t sinks = in_hdr[7] / 0x140u;

    // 1. Parse input buffer sections in exact Horizon AudioRenderer System::Update order:
    // Header(0x40) -> Behavior(in_hdr[1]) -> MemPools(in_hdr[2]) -> VoiceRes(in_hdr[4]) ->
    // Voices(in_hdr[3]) -> Effects(in_hdr[5]) -> Splitter(in_hdr[9]) -> Mixes(in_hdr[6]) -> Sinks(in_hdr[7])
    const uint64_t off_mp = 0x40ull + in_hdr[1];
    const uint64_t off_vres = off_mp + in_hdr[2];
    const uint64_t off_voices = off_vres + in_hdr[4];
    const uint64_t off_effects = off_voices + in_hdr[3];
    const uint64_t off_splitter = off_effects + in_hdr[5];
    const uint64_t off_mixes = off_splitter + in_hdr[9];
    const uint64_t off_sinks = off_mixes + in_hdr[6];
    if (effects_.size() < kMaxEffects) effects_.resize(kMaxEffects);
    if (sinks_.size() < kMaxSinks) sinks_.resize(kMaxSinks);

    if (in_base != nullptr) {
        // 1a. VoiceChannelResources (0x70 bytes each)
        if (off_vres + in_hdr[4] <= a_sz) {
            const uint32_t nres = std::min(ch_res_cnt, kMaxVoices);
            for (uint32_t i = 0; i < nres; ++i) {
                const uint8_t* p = in_base + off_vres + static_cast<size_t>(i) * 0x70u;
                const uint32_t rid = ReadU32(p + 0x00);
                const uint32_t slot = (rid < kMaxVoices) ? rid : i;
                ch_res_[slot].in_use = (p[0x64] != 0);
                if (ch_res_[slot].in_use) {
                    std::memcpy(ch_res_[slot].mix_volumes, p + 0x04, sizeof(float) * kMaxMixBuffers);
                }
            }
        }

        // 1b. Splitters ('SNDH' 0x20 header -> 'SNDI' -> 'SNDD', auto-detecting dest stride 0x70/0x90/0xA8)
        if (in_hdr[9] >= 0x20u && off_splitter + in_hdr[9] <= a_sz) {
            const uint8_t* sp = in_base + off_splitter;
            const uint32_t sp_sz = in_hdr[9];
            if (ReadU32(sp + 0) == kMagicSndh) {
                const uint32_t info_cnt = ReadU32(sp + 4);
                const uint32_t dest_cnt = ReadU32(sp + 8);
                uint32_t off = 0x20u;
                for (uint32_t si = 0; si < info_cnt && off + 0x10u <= sp_sz; ++si) {
                    if (ReadU32(sp + off) != kMagicSndi) break;
                    const int32_t sid = ReadS32(sp + off + 4);
                    const uint32_t dcnt = ReadU32(sp + off + 12);
                    off += 0x10u;
                    if (off + dcnt * 4u > sp_sz) break;
                    if (sid >= 0 && static_cast<uint32_t>(sid) < kMaxSplitters) {
                        auto& sl = splitters_[static_cast<uint32_t>(sid)];
                        sl.dest_ids.resize(dcnt);
                        for (uint32_t k = 0; k < dcnt; ++k) {
                            sl.dest_ids[k] = ReadU32(sp + off + k * 4u);
                        }
                    }
                    // Horizon SplitterInfo::Update advances by sizeof(InParameter)(0x10) + 3*sizeof(s32)(0x0C) + dcnt*4.
                    off += dcnt * 4u + 12u;
                }
                if (dest_cnt > 0u && off < sp_sz) {
                    // Align/seek forward to first 'SNDD' magic in case of padding differences across SDK revisions
                    while (off + 4u <= sp_sz && ReadU32(sp + off) != kMagicSndd) off += 4u;
                    const uint32_t rem = (off < sp_sz) ? (sp_sz - off) : 0u;
                    uint32_t dstride = 0x70u;
                    if (rem >= dest_cnt * 0xA8u &&
                        (dest_cnt == 1u || (off + 0xA8u + 4u <= sp_sz && ReadU32(sp + off + 0xA8u) == kMagicSndd))) {
                        dstride = 0xA8u;
                    } else if (rem >= dest_cnt * 0x90u &&
                               (dest_cnt == 1u || (off + 0x90u + 4u <= sp_sz && ReadU32(sp + off + 0x90u) == kMagicSndd))) {
                        dstride = 0x90u;
                    }
                    const uint32_t in_use_off = (dstride == 0xA8u) ? 0x9Cu : ((dstride == 0x90u) ? 0x84u : 0x6Cu);
                    for (uint32_t di = 0; di < dest_cnt && off + dstride <= sp_sz; ++di) {
                        if (ReadU32(sp + off) != kMagicSndd) break;
                        const int32_t did = ReadS32(sp + off + 4);
                        if (did >= 0 && static_cast<uint32_t>(did) < kMaxSplitterDests) {
                            auto& dst = splitter_dests_[static_cast<uint32_t>(did)];
                            std::memcpy(dst.mix_volumes, sp + off + 8, sizeof(float) * kMaxMixBuffers);
                            dst.mix_id = ReadU32(sp + off + 0x68u);
                            dst.in_use = (sp[off + in_use_off] != 0);
                        }
                        off += dstride;
                    }
                }
            }
        }

        // 1c. Mixes (0x20 InDirtyParameter header + N * 0x930 MixInfo::InParameter)
        if (in_hdr[6] >= 0x20u && off_mixes + in_hdr[6] <= a_sz) {
            const uint8_t* mp = in_base + off_mixes;
            const uint32_t mix_bytes = in_hdr[6];
            uint32_t m_off = 0u;
            uint32_t m_cnt = 0u;
            if ((mix_bytes - 0x20u) % 0x930u == 0u) {
                m_off = 0x20u;
                m_cnt = (mix_bytes - 0x20u) / 0x930u;
                const int32_t dirty_cnt = ReadS32(mp + 4);
                if (dirty_cnt > 0 && static_cast<uint32_t>(dirty_cnt) < m_cnt) {
                    m_cnt = static_cast<uint32_t>(dirty_cnt);
                }
            } else if (mix_bytes % 0x930u == 0u) {
                m_cnt = mix_bytes / 0x930u;
            }
            for (uint32_t i = 0; i < m_cnt && m_off + 0x930u <= mix_bytes; ++i) {
                const uint8_t* p = mp + m_off;
                m_off += 0x930u;
                const int32_t mid = ReadS32(p + 0x10);
                if (mid < 0 || static_cast<uint32_t>(mid) >= kMaxMixes) continue;
                auto& mx = mixes_[static_cast<uint32_t>(mid)];
                mx.volume = ReadF32(p + 0x00);
                mx.buffer_count = std::min(ReadU32(p + 0x08), kMaxMixBuffers);
                mx.in_use = (p[0x0C] != 0);
                mx.mix_id = mid;
                std::memcpy(mx.mix_volumes, p + 0x24, sizeof(mx.mix_volumes));
                mx.dest_mix_id = ReadS32(p + 0x924);
                mx.dest_splitter_id = ReadS32(p + 0x928);
            }
        }

        // 1c2. Effects (0xC0 bytes each: type[0x00], is_new[0x01], enabled[0x02])
        if (in_hdr[5] >= 0xC0u && off_effects + in_hdr[5] <= a_sz) {
            const uint32_t ne = std::min(effects, kMaxEffects);
            for (uint32_t i = 0; i < ne; ++i) {
                const uint8_t* ep = in_base + off_effects + static_cast<size_t>(i) * 0xC0u;
                effects_[i].type = ep[0x00];
                effects_[i].is_new = (ep[0x01] != 0);
                effects_[i].enabled = (ep[0x02] != 0);
            }
        }

        // 1c3. Sinks (0x140 bytes each: type[0x00], in_use[0x01], CircularBufferInParameter at +0x20)
        if (in_hdr[7] >= 0x140u && off_sinks + in_hdr[7] <= a_sz) {
            const uint32_t ns = std::min(sinks, kMaxSinks);
            for (uint32_t i = 0; i < ns; ++i) {
                const uint8_t* sp_in = in_base + off_sinks + static_cast<size_t>(i) * 0x140u;
                auto& sk = sinks_[i];
                const uint8_t stype = sp_in[0x00];
                const bool sin_use = (sp_in[0x01] != 0);
                if (stype == 2u) { // CircularBufferSink
                    const uint32_t cb_size = ReadU32(sp_in + 0x28);
                    const uint32_t cb_in_cnt = ReadU32(sp_in + 0x2C);
                    const uint32_t cb_samp = ReadU32(sp_in + 0x30);
                    const bool cb_use = (sp_in[0x42] != 0) || sin_use;
                    if (sk.type != 2u || sk.in_use != cb_use) {
                        sk.current_pos = 0;
                        sk.last_pos = 0;
                    }
                    sk.type = 2u;
                    sk.in_use = cb_use;
                    sk.size = cb_size;
                    sk.input_count = cb_in_cnt;
                    sk.sample_count = cb_samp;
                } else {
                    sk.type = stype;
                    sk.in_use = sin_use;
                }
            }
        }

        // 1d. Voices (0x170 v1 or 0x188 v2)
        if (off_voices + in_hdr[3] <= a_sz) {
            const uint32_t nv = std::min(voice_cnt, kMaxVoices);
            for (uint32_t i = 0; i < nv; ++i) {
                const uint8_t* p = in_base + off_voices + static_cast<size_t>(i) * voice_stride;
                auto& v = voices_[i];
                const bool is_new = (p[0x08] != 0);
                v.in_use = (p[0x09] != 0);
                v.play_state = p[0x0A];
                v.sample_format = p[0x0B];
                v.sample_rate = ReadU32(p + 0x0C);
                v.channel_count = ReadU32(p + 0x18);
                v.pitch = ReadF32(p + 0x1C);
                v.volume = ReadF32(p + 0x20);

                uint32_t wb_idx_in = 0;
                uint64_t src_addr = 0, src_sz = 0;
                uint32_t wb_off = 0;
                uint32_t cres_off = 0;
                uint8_t flush_cnt = 0;
                uint8_t flags = 0;
                if (voice_v2) {
                    for (uint32_t bq = 0; bq < 2u; ++bq) {
                        const uint8_t* bp = p + 0x24 + bq * 0x18u;
                        v.biquads[bq].enabled = (bp[0] != 0);
                        v.biquads[bq].b[0] = ReadF32(bp + 0x04);
                        v.biquads[bq].b[1] = ReadF32(bp + 0x08);
                        v.biquads[bq].b[2] = ReadF32(bp + 0x0C);
                        v.biquads[bq].a[0] = ReadF32(bp + 0x10);
                        v.biquads[bq].a[1] = ReadF32(bp + 0x14);
                    }
                    wb_idx_in = ReadU32(p + 0x58);
                    src_addr = ReadU64(p + 0x60);
                    src_sz = ReadU64(p + 0x68);
                    v.mix_id = ReadS32(p + 0x70);
                    v.splitter_id = ReadS32(p + 0x74);
                    wb_off = 0x78u;
                    cres_off = 0x158u;
                    flush_cnt = p[0x171];
                    flags = p[0x174];
                } else {
                    for (uint32_t bq = 0; bq < 2u; ++bq) {
                        const uint8_t* bp = p + 0x24 + bq * 0x0Cu;
                        v.biquads[bq].enabled = (bp[0] != 0);
                        v.biquads[bq].b[0] = static_cast<float>(ReadS16(bp + 0x02)) / 16384.0f;
                        v.biquads[bq].b[1] = static_cast<float>(ReadS16(bp + 0x04)) / 16384.0f;
                        v.biquads[bq].b[2] = static_cast<float>(ReadS16(bp + 0x06)) / 16384.0f;
                        v.biquads[bq].a[0] = static_cast<float>(ReadS16(bp + 0x08)) / 16384.0f;
                        v.biquads[bq].a[1] = static_cast<float>(ReadS16(bp + 0x0A)) / 16384.0f;
                    }
                    uint16_t wbi16 = 0;
                    std::memcpy(&wbi16, p + 0x40, 2);
                    wb_idx_in = wbi16;
                    src_addr = ReadU64(p + 0x48);
                    src_sz = ReadU64(p + 0x50);
                    v.mix_id = ReadS32(p + 0x58);
                    v.splitter_id = ReadS32(p + 0x5C);
                    wb_off = 0x60u;
                    cres_off = 0x140u;
                    flush_cnt = p[0x159];
                    flags = p[0x15C];
                }
                v.reset_played_on_loop = (flags & 1u) != 0;
                for (uint32_t c = 0; c < 6u; ++c) {
                    v.channel_resource_ids[c] = ReadU32(p + cres_off + c * 4u);
                }

                if (src_addr != v.src_data_address || src_sz != v.src_data_size) {
                    v.src_data_address = src_addr;
                    v.src_data_size = src_sz;
                    v.adpcm_coefs_loaded = false;
                }

                if (is_new) {
                    v.wave_buffer_index = wb_idx_in & 3u;
                    v.offset = 0u;
                    v.fraction = 0.0;
                    v.loop_count = 0;
                    v.played_sample_count = 0;
                    v.wave_buffers_consumed = 0;
                    v.adpcm_ctx = AdpcmContext{};
                    v.adpcm_coefs_loaded = false;
                    for (uint32_t w = 0; w < 4u; ++w) v.wbuf_valid[w] = false;
                    for (uint32_t c = 0; c < 6u; ++c) {
                        v.last_sample[c] = 0.0f;
                        v.bq_state[c][0] = BiquadState{};
                        v.bq_state[c][1] = BiquadState{};
                    }
                }

                if (flush_cnt > 0u) {
                    const uint32_t fc = std::min<uint32_t>(flush_cnt, 4u);
                    for (uint32_t f = 0; f < fc; ++f) {
                        const uint32_t idx = v.wave_buffer_index & 3u;
                        v.wbuf_valid[idx] = false;
                        v.wave_buffer_index = (idx + 1u) & 3u;
                        ++v.wave_buffers_consumed;
                    }
                    v.offset = 0u;
                    v.loop_count = 0;
                }

                for (uint32_t w = 0; w < 4u; ++w) {
                    const uint8_t* wp = p + wb_off + w * 0x38u;
                    const bool sent_to_dsp = (wp[0x1A] != 0);
                    if (!sent_to_dsp) {
                        WaveBuf wb{};
                        wb.address = ReadU64(wp + 0x00);
                        wb.size = ReadU64(wp + 0x08);
                        wb.start_offset = ReadS32(wp + 0x10);
                        wb.end_offset = ReadS32(wp + 0x14);
                        wb.loop = (wp[0x18] != 0);
                        wb.stream_ended = (wp[0x19] != 0);
                        wb.loop_count = ReadS32(wp + 0x1C);
                        wb.context_address = ReadU64(wp + 0x20);
                        wb.context_size = ReadU64(wp + 0x28);
                        wb.loop_start = ReadU32(wp + 0x30);
                        wb.loop_end = ReadU32(wp + 0x34);
                        v.wbufs[w] = wb;
                        v.wbuf_valid[w] = (wb.address != 0 && wb.size > 0 && wb.end_offset > wb.start_offset);
                    }
                }
            }
        }
    }

    // 2. Render & mix all Started voices into mix_bufs_
    std::fill(mix_bufs_.begin(), mix_bufs_.end(), 0.0f);
    auto mix_ptr = [&](uint32_t mid, uint32_t buf) -> float* {
        return mix_bufs_.data() + (static_cast<size_t>(mid) * kMaxMixBuffers + buf) * kFrameSamples;
    };

    UpdateStats stats{};
    stats.total_voices = std::min(voice_cnt, kMaxVoices);
    float voice_ch_buf[6][kFrameSamples];

    for (uint32_t i = 0; i < stats.total_voices; ++i) {
        auto& v = voices_[i];
        if (!v.in_use || v.play_state != 0u) continue; // 0 = Started
        if (!v.wbuf_valid[0] && !v.wbuf_valid[1] && !v.wbuf_valid[2] && !v.wbuf_valid[3]) continue;

        ++stats.active_voices;
        if (v.sample_format == 6u) ++stats.adpcm_voices;
        else ++stats.pcm_voices;

        RenderVoice(v, fastmem_base, voice_ch_buf);
        const uint32_t ch_cnt = (v.channel_count >= 1u && v.channel_count <= 6u) ? v.channel_count : 1u;
        const float vvol = std::isfinite(v.volume) ? std::clamp(v.volume, -8.0f, 8.0f) : 0.0f;
        if (std::fabs(vvol) < 1e-6f) continue;

        for (uint32_t c = 0; c < ch_cnt; ++c) {
            const float* src = voice_ch_buf[c];
            if (v.mix_id != kUnusedMixId && v.mix_id >= 0 && static_cast<uint32_t>(v.mix_id) < kMaxMixes) {
                const uint32_t mid = static_cast<uint32_t>(v.mix_id);
                const uint32_t rid = v.channel_resource_ids[c];
                const uint32_t bcnt = std::max(1u, std::min(mixes_[mid].buffer_count, kMaxMixBuffers));
                if (rid < kMaxVoices && ch_res_[rid].in_use) {
                    for (uint32_t dst = 0; dst < bcnt; ++dst) {
                        const float g = vvol * ch_res_[rid].mix_volumes[dst];
                        if (std::fabs(g) < 1e-6f) continue;
                        float* out = mix_ptr(mid, dst);
                        for (uint32_t s = 0; s < kFrameSamples; ++s) out[s] += src[s] * g;
                    }
                } else {
                    const uint32_t dst = (c < bcnt) ? c : 0u;
                    float* out = mix_ptr(mid, dst);
                    for (uint32_t s = 0; s < kFrameSamples; ++s) out[s] += src[s] * vvol;
                }
            } else if (v.splitter_id >= 0 && static_cast<uint32_t>(v.splitter_id) < kMaxSplitters) {
                const auto& sp = splitters_[static_cast<uint32_t>(v.splitter_id)];
                for (size_t di = c; di < sp.dest_ids.size(); di += ch_cnt) {
                    const uint32_t did = sp.dest_ids[di];
                    if (did >= kMaxSplitterDests) continue;
                    const auto& d = splitter_dests_[did];
                    if (!d.in_use || d.mix_id >= kMaxMixes) continue;
                    const uint32_t bcnt = std::max(1u, std::min(mixes_[d.mix_id].buffer_count, kMaxMixBuffers));
                    for (uint32_t dst = 0; dst < bcnt; ++dst) {
                        const float g = vvol * d.mix_volumes[dst];
                        if (std::fabs(g) < 1e-6f) continue;
                        float* out = mix_ptr(d.mix_id, dst);
                        for (uint32_t s = 0; s < kFrameSamples; ++s) out[s] += src[s] * g;
                    }
                }
            }
        }
    }

    // 3. Propagate submixes into parent mixes -> FinalMix (mix_id == 0).
    // Sort active non-final mixes by descending distance from FinalMix so arbitrary submix chains
    // (including m_low -> m_high -> 0) propagate cleanly in one pass without double-adding.
    uint32_t mix_dist[kMaxMixes]{};
    for (uint32_t m = 1u; m < kMaxMixes; ++m) {
        int32_t cur = static_cast<int32_t>(m);
        uint32_t d = 0;
        while (cur > 0 && static_cast<uint32_t>(cur) < kMaxMixes && d < kMaxMixes) {
            const auto& cm = mixes_[static_cast<uint32_t>(cur)];
            int32_t nxt = cm.dest_mix_id;
            if ((nxt == kUnusedMixId || nxt < 0) && cm.dest_splitter_id >= 0 &&
                static_cast<uint32_t>(cm.dest_splitter_id) < kMaxSplitters) {
                const auto& sp = splitters_[static_cast<uint32_t>(cm.dest_splitter_id)];
                nxt = kUnusedMixId;
                for (uint32_t did : sp.dest_ids) {
                    if (did < kMaxSplitterDests && splitter_dests_[did].in_use &&
                        splitter_dests_[did].mix_id < kMaxMixes) {
                        nxt = static_cast<int32_t>(splitter_dests_[did].mix_id);
                        break;
                    }
                }
            }
            cur = nxt;
            ++d;
        }
        mix_dist[m] = (cur == 0) ? d : 0u;
    }
    uint32_t order[kMaxMixes]{};
    uint32_t order_n = 0;
    for (uint32_t m = 1u; m < kMaxMixes; ++m) {
        if (mixes_[m].in_use && mixes_[m].buffer_count > 0u && mix_dist[m] > 0u) {
            order[order_n++] = m;
        }
    }
    std::sort(order, order + order_n, [&](uint32_t a, uint32_t b) { return mix_dist[a] > mix_dist[b]; });
    for (uint32_t oi = 0; oi < order_n; ++oi) {
        const uint32_t m = order[oi];
        const auto& mx = mixes_[m];
        const float mvol = std::isfinite(mx.volume) ? std::clamp(mx.volume, -8.0f, 8.0f) : 0.0f;
        if (std::fabs(mvol) < 1e-6f) continue;
        const uint32_t scnt = std::min(mx.buffer_count, kMaxMixBuffers);
        if (mx.dest_mix_id != kUnusedMixId && mx.dest_mix_id >= 0 &&
            static_cast<uint32_t>(mx.dest_mix_id) < kMaxMixes && mx.dest_mix_id != static_cast<int32_t>(m)) {
            const uint32_t dmid = static_cast<uint32_t>(mx.dest_mix_id);
            const uint32_t dcnt = std::max(1u, std::min(mixes_[dmid].buffer_count, kMaxMixBuffers));
            for (uint32_t sb = 0; sb < scnt; ++sb) {
                const float* src = mix_ptr(m, sb);
                for (uint32_t db = 0; db < dcnt; ++db) {
                    const float g = mvol * mx.mix_volumes[sb][db];
                    if (std::fabs(g) < 1e-6f) continue;
                    float* dst = mix_ptr(dmid, db);
                    for (uint32_t s = 0; s < kFrameSamples; ++s) dst[s] += src[s] * g;
                }
            }
        } else if (mx.dest_splitter_id >= 0 && static_cast<uint32_t>(mx.dest_splitter_id) < kMaxSplitters) {
            const auto& sp = splitters_[static_cast<uint32_t>(mx.dest_splitter_id)];
            for (uint32_t sb = 0; sb < scnt; ++sb) {
                const float* src = mix_ptr(m, sb);
                for (size_t di = sb; di < sp.dest_ids.size(); di += scnt) {
                    const uint32_t did = sp.dest_ids[di];
                    if (did >= kMaxSplitterDests) continue;
                    const auto& d = splitter_dests_[did];
                    if (!d.in_use || d.mix_id >= kMaxMixes || d.mix_id == m) continue;
                    const uint32_t dcnt = std::max(1u, std::min(mixes_[d.mix_id].buffer_count, kMaxMixBuffers));
                    for (uint32_t db = 0; db < dcnt; ++db) {
                        const float g = mvol * d.mix_volumes[db];
                        if (std::fabs(g) < 1e-6f) continue;
                        float* dst = mix_ptr(d.mix_id, db);
                        for (uint32_t s = 0; s < kFrameSamples; ++s) dst[s] += src[s] * g;
                    }
                }
            }
        }
    }

    // 4. Downmix FinalMix (0) to stereo S16LE (supports 2ch & 6ch surround ITU downmix)
    const float fvol = (mixes_[0].in_use && std::isfinite(mixes_[0].volume))
                           ? std::clamp(mixes_[0].volume, 0.0f, 4.0f) : 1.0f;
    const uint32_t fbufs = std::max(2u, std::min(mixes_[0].buffer_count, kMaxMixBuffers));
    const float* fl = mix_ptr(0, 0);
    const float* fr = mix_ptr(0, 1);
    const float* fc = (fbufs >= 3u) ? mix_ptr(0, 2) : nullptr;
    const float* bl = (fbufs >= 6u) ? mix_ptr(0, 4) : nullptr;
    const float* br = (fbufs >= 6u) ? mix_ptr(0, 5) : nullptr;
    uint32_t peak = 0;
    for (uint32_t s = 0; s < kFrameSamples; ++s) {
        float l = fl[s];
        float r = fr[s];
        if (fc) {
            const float c = fc[s] * 0.70710678f;
            l += c;
            r += c;
        }
        if (bl && br) {
            l += bl[s] * 0.70710678f;
            r += br[s] * 0.70710678f;
        }
        const int16_t sl = SoftClipS16(l * fvol);
        const int16_t sr = SoftClipS16(r * fvol);
        out_stereo_240[s * 2u + 0u] = sl;
        out_stereo_240[s * 2u + 1u] = sr;
        const uint32_t al = static_cast<uint32_t>(sl < 0 ? -static_cast<int32_t>(sl) : sl);
        const uint32_t ar = static_cast<uint32_t>(sr < 0 ? -static_cast<int32_t>(sr) : sr);
        if (al > peak) peak = al;
        if (ar > peak) peak = ar;
    }

    // 5. Write output buffer in exact Horizon AudioRenderer System::Update order:
    // Header(0x40) -> MemPools(mp*0x10) -> Voices(v*0x10) -> Effects -> Sinks -> Perf -> Behavior(0xB0) -> RenderInfo(0x10)
    uint8_t* out_base = const_cast<uint8_t*>(fastmem_base) + b_addr;
    std::memset(out_base, 0, static_cast<size_t>(b_sz));

    uint32_t hdr[16]{};
    hdr[0] = in_hdr[0];
    hdr[1] = 0xB0u;
    hdr[2] = mem_pools * 0x10u;
    hdr[3] = voice_cnt * 0x10u;
    hdr[5] = effects * 0x90u;
    hdr[7] = sinks * 0x20u;
    hdr[8] = in_hdr[8] ? 0x10u : 0u;
    hdr[10] = 0x10u;
    hdr[15] = 0x40u + hdr[1] + hdr[2] + hdr[3] + hdr[5] + hdr[7] + hdr[8] + hdr[10];
    uint32_t eff_out_stride = 0x90u;
    if (hdr[15] > b_sz) {
        eff_out_stride = 0x10u;
        hdr[5] = effects * eff_out_stride;
        hdr[15] = 0x40u + hdr[1] + hdr[2] + hdr[3] + hdr[5] + hdr[7] + hdr[8] + hdr[10];
    }
    std::memcpy(out_base, hdr, sizeof(hdr));

    // MemoryPoolOutStatus: Horizon MemoryPoolInfo::State enum:
    // Invalid=0, Acquired=1, RequestDetach=2 -> Detached=3, RequestAttach=4 -> Attached=5, Released=6.
    if (in_base != nullptr && off_mp + static_cast<uint64_t>(mem_pools) * 0x20ull <= a_sz &&
        0x40ull + hdr[2] <= b_sz) {
        for (uint32_t m = 0; m < mem_pools; ++m) {
            const uint8_t* mp_in = in_base + off_mp + m * 0x20ull;
            const uint64_t mp_addr = ReadU64(mp_in + 0x00ull);
            const uint64_t mp_size = ReadU64(mp_in + 0x08ull);
            const uint32_t req_state = ReadU32(mp_in + 0x10ull);
            uint32_t out_state = 0u;
            if ((req_state == 4u || req_state == 2u) &&
                mp_addr != 0 && mp_size != 0 &&
                (mp_addr & 0xFFFull) == 0 && (mp_size & 0xFFFull) == 0) {
                out_state = (req_state == 4u) ? 5u : 3u;
            }
            std::memcpy(out_base + 0x40ull + m * 0x10ull, &out_state, 4);
        }
    }

    // VoiceOutStatus (starts immediately after MemoryPoolOutStatus!)
    const uint64_t out_v_off = 0x40ull + hdr[2];
    if (out_v_off + static_cast<uint64_t>(voice_cnt) * 0x10ull <= b_sz) {
        const uint32_t nv = std::min(voice_cnt, kMaxVoices);
        for (uint32_t i = 0; i < nv; ++i) {
            uint8_t* vp = out_base + out_v_off + static_cast<size_t>(i) * 0x10u;
            std::memcpy(vp + 0x00, &voices_[i].played_sample_count, 8);
            std::memcpy(vp + 0x08, &voices_[i].wave_buffers_consumed, 4);
            vp[0x0C] = 0u; // voice_dropped = false
        }
    }

    // EffectOutStatus (matches Horizon EffectInfoBase::StoreStatus: Used=3, Removed=4)
    const uint64_t out_e_off = out_v_off + hdr[3];
    if (effects > 0u && out_e_off + hdr[5] <= b_sz) {
        const uint32_t ne = std::min(effects, kMaxEffects);
        for (uint32_t i = 0; i < ne; ++i) {
            uint8_t* ep = out_base + out_e_off + static_cast<size_t>(i) * eff_out_stride;
            const auto& ef = effects_[i];
            uint8_t st = 4u; // Removed
            if (ef.type != 0u) {
                if (started_) {
                    st = (ef.is_new || ef.enabled) ? 3u : 4u;
                } else {
                    st = ef.is_new ? 3u : 4u;
                }
            }
            ep[0x00] = st;
        }
    }

    // SinkOutStatus (0x20 bytes each; CircularBufferSink advances writeOffset at +0x00)
    const uint64_t out_s_off = out_e_off + hdr[5];
    if (sinks > 0u && out_s_off + hdr[7] <= b_sz) {
        const uint32_t ns = std::min(sinks, kMaxSinks);
        for (uint32_t i = 0; i < ns; ++i) {
            auto& sk = sinks_[i];
            if (sk.type == 2u && sk.in_use) {
                uint8_t* sp_out = out_base + out_s_off + static_cast<size_t>(i) * 0x20u;
                std::memcpy(sp_out + 0x00, &sk.last_pos, 4);
                const uint32_t step = sk.input_count * sk.sample_count * 2u;
                sk.last_pos = sk.current_pos;
                if (sk.size > 0u && step > 0u) {
                    sk.current_pos = (sk.current_pos + step) % sk.size;
                }
            }
        }
    }

    ++frames_elapsed_;
    if (hdr[15] <= b_sz && hdr[15] >= 0x50u) {
        std::memcpy(out_base + hdr[15] - 0x10u, &frames_elapsed_, 8);
    }

    stats.peak_abs_s16 = peak;
    stats.mem_pools = mem_pools;
    stats.effects = effects;
    stats.sinks = sinks;
    stats.frames_elapsed = frames_elapsed_;
    if (out_stats) *out_stats = stats;
    return true;
}

// --- HwOpusPool (real libopus single-stream & multistream decoding) ---

void HwOpusPool::Shutdown() {
#ifndef MARIACHII_HOST_BUILD
    for (auto& e : entries_) {
        if (!e.handle) continue;
        if (e.is_multistream) {
            opus_multistream_decoder_destroy(static_cast<OpusMSDecoder*>(e.handle));
        } else {
            opus_decoder_destroy(static_cast<OpusDecoder*>(e.handle));
        }
        e.handle = nullptr;
    }
#endif
    entries_.clear();
}

void HwOpusPool::Close(uint64_t session_key) {
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        if (it->key == session_key) {
#ifndef MARIACHII_HOST_BUILD
            if (it->handle) {
                if (it->is_multistream) {
                    opus_multistream_decoder_destroy(static_cast<OpusMSDecoder*>(it->handle));
                } else {
                    opus_decoder_destroy(static_cast<OpusDecoder*>(it->handle));
                }
            }
#endif
            entries_.erase(it);
            return;
        }
    }
}

bool HwOpusPool::OpenSingle(uint64_t session_key, uint32_t sample_rate, uint32_t channel_count) {
    Close(session_key);
    if (sample_rate == 0u) sample_rate = 48000u;
    if (channel_count == 0u || channel_count > 2u) channel_count = 2u;
    void* h = nullptr;
#ifndef MARIACHII_HOST_BUILD
    int err = OPUS_OK;
    h = opus_decoder_create(static_cast<opus_int32>(sample_rate), static_cast<int>(channel_count), &err);
    if (err != OPUS_OK || h == nullptr) {
        platform::Log("hwopus: opus_decoder_create(%u Hz, %u ch) failed: %d", sample_rate, channel_count, err);
        return false;
    }
#endif
    entries_.push_back({session_key, false, sample_rate, channel_count, h});
    return true;
}

bool HwOpusPool::OpenMultiStream(uint64_t session_key, uint32_t sample_rate, uint32_t channel_count,
                                 uint32_t streams, uint32_t coupled_streams, const uint8_t* mapping) {
    Close(session_key);
    if (sample_rate == 0u) sample_rate = 48000u;
    if (channel_count == 0u || channel_count > 8u) channel_count = 2u;
    if (streams == 0u) streams = 1u;
    void* h = nullptr;
#ifndef MARIACHII_HOST_BUILD
    int err = OPUS_OK;
    uint8_t def_map[8]{0, 1, 2, 3, 4, 5, 6, 7};
    h = opus_multistream_decoder_create(static_cast<opus_int32>(sample_rate),
                                        static_cast<int>(channel_count),
                                        static_cast<int>(streams),
                                        static_cast<int>(coupled_streams),
                                        mapping ? mapping : def_map, &err);
    if (err != OPUS_OK || h == nullptr) {
        platform::Log("hwopus: opus_multistream_decoder_create(%u Hz, %u ch, %u/%u) failed: %d",
                      sample_rate, channel_count, streams, coupled_streams, err);
        return false;
    }
#else
    (void)coupled_streams;
    (void)mapping;
#endif
    entries_.push_back({session_key, true, sample_rate, channel_count, h});
    return true;
}

bool HwOpusPool::DecodePacket(uint64_t session_key, const uint8_t* in_data, size_t in_size,
                              uint8_t* out_pcm, size_t out_cap, bool reset,
                              uint32_t* out_bytes_consumed, uint32_t* out_samples_per_ch) {
    if (out_bytes_consumed) *out_bytes_consumed = 0u;
    if (out_samples_per_ch) *out_samples_per_ch = 0u;
    if (!in_data || in_size < 1u || !out_pcm || out_cap < 4u) return false;

    Entry* ent = nullptr;
    for (auto& e : entries_) {
        if (e.key == session_key) { ent = &e; break; }
    }
    if (!ent) {
        if (!OpenSingle(session_key, 48000u, 2u)) return false;
        ent = &entries_.back();
    }

    // Nintendo Opus packet header: 4-byte big-endian payload size + 4-byte big-endian final_range.
    // Some hwacod streams pass raw Opus frames without the 8-byte header; try headered first and
    // fall back to raw Opus framing if the header does not match or fails libopus decode.
    uint32_t pkt_sz = 0u;
    bool has_nx_hdr = false;
    if (in_size >= 8u) {
        pkt_sz = (static_cast<uint32_t>(in_data[0]) << 24) |
                 (static_cast<uint32_t>(in_data[1]) << 16) |
                 (static_cast<uint32_t>(in_data[2]) << 8) |
                 static_cast<uint32_t>(in_data[3]);
        has_nx_hdr = (pkt_sz > 0u && static_cast<size_t>(pkt_sz) + 8u <= in_size);
    }

    const int max_frame = static_cast<int>(out_cap / (static_cast<size_t>(ent->channel_count) * sizeof(int16_t)));
    if (max_frame <= 0) return false;

#ifndef MARIACHII_HOST_BUILD
    auto run_decode = [&](const uint8_t* payload, size_t sz, bool do_reset) -> int {
        if (ent->is_multistream) {
            auto* dec = static_cast<OpusMSDecoder*>(ent->handle);
            if (do_reset) (void)opus_multistream_decoder_ctl(dec, OPUS_RESET_STATE);
            return opus_multistream_decode(dec, payload, static_cast<opus_int32>(sz),
                                           reinterpret_cast<opus_int16*>(out_pcm), max_frame, 0);
        }
        auto* dec = static_cast<OpusDecoder*>(ent->handle);
        if (do_reset) (void)opus_decoder_ctl(dec, OPUS_RESET_STATE);
        return opus_decode(dec, payload, static_cast<opus_int32>(sz),
                           reinterpret_cast<opus_int16*>(out_pcm), max_frame, 0);
    };
    int decoded = -1;
    uint32_t consumed = 0u;
    if (has_nx_hdr) {
        decoded = run_decode(in_data + 8, pkt_sz, reset);
        if (decoded >= 0) consumed = pkt_sz + 8u;
    }
    if (decoded < 0) {
        decoded = run_decode(in_data, in_size, reset);
        if (decoded >= 0) consumed = static_cast<uint32_t>(in_size);
    }
    if (decoded < 0) return false;
    if (out_bytes_consumed) *out_bytes_consumed = consumed;
    if (out_samples_per_ch) *out_samples_per_ch = static_cast<uint32_t>(decoded);
    ++total_packets_;
    return true;
#else
    (void)reset;
    const uint32_t fake_samples = std::min<uint32_t>(960u, static_cast<uint32_t>(max_frame));
    std::memset(out_pcm, 0, static_cast<size_t>(fake_samples) * ent->channel_count * sizeof(int16_t));
    if (out_bytes_consumed) *out_bytes_consumed = has_nx_hdr ? (pkt_sz + 8u) : static_cast<uint32_t>(in_size);
    if (out_samples_per_ch) *out_samples_per_ch = fake_samples;
    ++total_packets_;
    return true;
#endif
}

} // namespace mariachii::audio
