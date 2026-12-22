// Adapted for Mariachii on 2026-12-22 from PS5_Lichii e1965a8, host1x/codecs/{vp9,h264}.cpp.
// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project (VP9)
// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project (H.264)
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// Earlier yuzu contributions are GPL-2.0-or-later. See NOTICE.md.

#include "video/host1x_nvdec.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <bit>
#include <cstring>

#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_HOST_FFMPEG)
#define MARIACHII_HOST1X_HAS_FFMPEG 1
extern "C" {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#include <libavcodec/avcodec.h>
#include <libavutil/frame.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#pragma GCC diagnostic pop
}
#else
#define MARIACHII_HOST1X_HAS_FFMPEG 0
#endif

namespace mariachii::video {

namespace {

constexpr uint32_t kVp9DiffUpdateProb = 252u;
constexpr uint32_t kVp9FrameSyncCode = 0x498342u;
constexpr size_t kMaxBitstreamBytes = 64u * 1024u * 1024u;

// Default VP9 compressed header probabilities upon keyframe context reset (VP9 spec / Lichii).
constexpr Vp9EntropyProbs kVp9DefaultProbs{
    // y_mode_prob
    {
        65,  32, 18, 144, 162, 194, 41, 51, 98, 132, 68,  18, 165, 217, 196, 45, 40, 78,
        173, 80, 19, 176, 240, 193, 64, 35, 46, 221, 135, 38, 194, 248, 121, 96, 85, 29,
    },
    // partition_prob
    {
        199, 122, 141, 0, 147, 63, 159, 0, 148, 133, 118, 0, 121, 104, 114, 0,
        174, 73,  87,  0, 92,  41, 83,  0, 82,  99,  50,  0, 53,  39,  39,  0,
        177, 58,  59,  0, 68,  26, 63,  0, 52,  79,  25,  0, 17,  14,  12,  0,
        222, 34,  30,  0, 72,  16, 44,  0, 58,  32,  12,  0, 10,  7,   6,   0,
    },
    // coef_probs
    {
        195, 29,  183, 84,  49,  136, 8,   42,  71,  0,   0,   0,   0,  0,   0,   0,  0,  0,
        31,  107, 169, 35,  99,  159, 17,  82,  140, 8,   66,  114, 2,  44,  76,  1,  19, 32,
        40,  132, 201, 29,  114, 187, 13,  91,  157, 7,   75,  127, 3,  58,  95,  1,  28, 47,
        69,  142, 221, 42,  122, 201, 15,  91,  159, 6,   67,  121, 1,  42,  77,  1,  17, 31,
        102, 148, 228, 67,  117, 204, 17,  82,  154, 6,   59,  114, 2,  39,  75,  1,  15, 29,
        156, 57,  233, 119, 57,  212, 58,  48,  163, 29,  40,  124, 12, 30,  81,  3,  12, 31,
        191, 107, 226, 124, 117, 204, 25,  99,  155, 0,   0,   0,   0,  0,   0,   0,  0,  0,
        29,  148, 210, 37,  126, 194, 8,   93,  157, 2,   68,  118, 1,  39,  69,  1,  17, 33,
        41,  151, 213, 27,  123, 193, 3,   82,  144, 1,   58,  105, 1,  32,  60,  1,  13, 26,
        59,  159, 220, 23,  126, 198, 4,   88,  151, 1,   66,  114, 1,  38,  71,  1,  18, 34,
        114, 136, 232, 51,  114, 207, 11,  83,  155, 3,   56,  105, 1,  33,  65,  1,  17, 34,
        149, 65,  234, 121, 57,  215, 61,  49,  166, 28,  36,  114, 12, 25,  76,  3,  16, 42,
        214, 49,  220, 132, 63,  188, 42,  65,  137, 0,   0,   0,   0,  0,   0,   0,  0,  0,
        85,  137, 221, 104, 131, 216, 49,  111, 192, 21,  87,  155, 2,  49,  87,  1,  16, 28,
        89,  163, 230, 90,  137, 220, 29,  100, 183, 10,  70,  135, 2,  42,  81,  1,  17, 33,
        108, 167, 237, 55,  133, 222, 15,  97,  179, 4,   72,  135, 1,  45,  85,  1,  19, 38,
        124, 146, 240, 66,  124, 224, 17,  88,  175, 4,   58,  122, 1,  36,  75,  1,  18, 37,
        141, 79,  241, 126, 70,  227, 66,  58,  182, 30,  44,  136, 12, 34,  96,  2,  20, 47,
        229, 99,  249, 143, 111, 235, 46,  109, 192, 0,   0,   0,   0,  0,   0,   0,  0,  0,
        82,  158, 236, 94,  146, 224, 25,  117, 191, 9,   87,  149, 3,  56,  99,  1,  33, 57,
        83,  167, 237, 68,  145, 222, 10,  103, 177, 2,   72,  131, 1,  41,  79,  1,  20, 39,
        99,  167, 239, 47,  141, 224, 10,  104, 178, 2,   73,  133, 1,  44,  85,  1,  22, 47,
        127, 145, 243, 71,  129, 228, 17,  93,  177, 3,   61,  124, 1,  41,  84,  1,  21, 52,
        157, 78,  244, 140, 72,  231, 69,  58,  184, 31,  44,  137, 14, 38,  105, 8,  23, 61,
        125, 34,  187, 52,  41,  133, 6,   31,  56,  0,   0,   0,   0,  0,   0,   0,  0,  0,
        37,  109, 153, 51,  102, 147, 23,  87,  128, 8,   67,  101, 1,  41,  63,  1,  19, 29,
        31,  154, 185, 17,  127, 175, 6,   96,  145, 2,   73,  114, 1,  51,  82,  1,  28, 45,
        23,  163, 200, 10,  131, 185, 2,   93,  148, 1,   67,  111, 1,  41,  69,  1,  14, 24,
        29,  176, 217, 12,  145, 201, 3,   101, 156, 1,   69,  111, 1,  39,  63,  1,  14, 23,
        57,  192, 233, 25,  154, 215, 6,   109, 167, 3,   78,  118, 1,  48,  69,  1,  21, 29,
        202, 105, 245, 108, 106, 216, 18,  90,  144, 0,   0,   0,   0,  0,   0,   0,  0,  0,
        33,  172, 219, 64,  149, 206, 14,  117, 177, 5,   90,  141, 2,  61,  95,  1,  37, 57,
        33,  179, 220, 11,  140, 198, 1,   89,  148, 1,   60,  104, 1,  33,  57,  1,  12, 21,
        30,  181, 221, 8,   141, 198, 1,   87,  145, 1,   58,  100, 1,  31,  55,  1,  12, 20,
        32,  186, 224, 7,   142, 198, 1,   86,  143, 1,   58,  100, 1,  31,  55,  1,  12, 22,
        57,  192, 227, 20,  143, 204, 3,   96,  154, 1,   68,  112, 1,  42,  69,  1,  19, 32,
        212, 35,  215, 113, 47,  169, 29,  48,  105, 0,   0,   0,   0,  0,   0,   0,  0,  0,
        74,  129, 203, 106, 120, 203, 49,  107, 178, 19,  84,  144, 4,  50,  84,  1,  15, 25,
        71,  172, 217, 44,  141, 209, 15,  102, 173, 6,   76,  133, 2,  51,  89,  1,  24, 42,
        64,  185, 231, 31,  148, 216, 8,   103, 175, 3,   74,  131, 1,  46,  81,  1,  18, 30,
        65,  196, 235, 25,  157, 221, 5,   105, 174, 1,   67,  120, 1,  38,  69,  1,  15, 30,
        65,  204, 238, 30,  156, 224, 7,   107, 177, 2,   70,  124, 1,  42,  73,  1,  18, 34,
        225, 86,  251, 144, 104, 235, 42,  99,  181, 0,   0,   0,   0,  0,   0,   0,  0,  0,
        85,  175, 239, 112, 165, 229, 29,  136, 200, 12,  103, 162, 6,  77,  123, 2,  53, 84,
        75,  183, 239, 30,  155, 221, 3,   106, 171, 1,   74,  128, 1,  44,  76,  1,  17, 28,
        73,  185, 240, 27,  159, 222, 2,   107, 172, 1,   75,  127, 1,  42,  73,  1,  17, 29,
        62,  190, 238, 21,  159, 222, 2,   107, 172, 1,   72,  122, 1,  40,  71,  1,  18, 32,
        61,  199, 240, 27,  161, 226, 4,   113, 180, 1,   76,  129, 1,  46,  80,  1,  23, 41,
        7,   27,  153, 5,   30,  95,  1,   16,  30,  0,   0,   0,   0,  0,   0,   0,  0,  0,
        50,  75,  127, 57,  75,  124, 27,  67,  108, 10,  54,  86,  1,  33,  52,  1,  12, 18,
        43,  125, 151, 26,  108, 148, 7,   83,  122, 2,   59,  89,  1,  38,  60,  1,  17, 27,
        23,  144, 163, 13,  112, 154, 2,   75,  117, 1,   50,  81,  1,  31,  51,  1,  14, 23,
        18,  162, 185, 6,   123, 171, 1,   78,  125, 1,   51,  86,  1,  31,  54,  1,  14, 23,
        15,  199, 227, 3,   150, 204, 1,   91,  146, 1,   55,  95,  1,  30,  53,  1,  11, 20,
        19,  55,  240, 19,  59,  196, 3,   52,  105, 0,   0,   0,   0,  0,   0,   0,  0,  0,
        41,  166, 207, 104, 153, 199, 31,  123, 181, 14,  101, 152, 5,  72,  106, 1,  36, 52,
        35,  176, 211, 12,  131, 190, 2,   88,  144, 1,   60,  101, 1,  36,  60,  1,  16, 28,
        28,  183, 213, 8,   134, 191, 1,   86,  142, 1,   56,  96,  1,  30,  53,  1,  12, 20,
        20,  190, 215, 4,   135, 192, 1,   84,  139, 1,   53,  91,  1,  28,  49,  1,  11, 20,
        13,  196, 216, 2,   137, 192, 1,   86,  143, 1,   57,  99,  1,  32,  56,  1,  13, 24,
        211, 29,  217, 96,  47,  156, 22,  43,  87,  0,   0,   0,   0,  0,   0,   0,  0,  0,
        78,  120, 193, 111, 116, 186, 46,  102, 164, 15,  80,  128, 2,  49,  76,  1,  18, 28,
        71,  161, 203, 42,  132, 192, 10,  98,  150, 3,   69,  109, 1,  44,  70,  1,  18, 29,
        57,  186, 211, 30,  140, 196, 4,   93,  146, 1,   62,  102, 1,  38,  65,  1,  16, 27,
        47,  199, 217, 14,  145, 196, 1,   88,  142, 1,   57,  98,  1,  36,  62,  1,  15, 26,
        26,  219, 229, 5,   155, 207, 1,   94,  151, 1,   60,  104, 1,  36,  62,  1,  16, 28,
        233, 29,  248, 146, 47,  220, 43,  52,  140, 0,   0,   0,   0,  0,   0,   0,  0,  0,
        100, 163, 232, 179, 161, 222, 63,  142, 204, 37,  113, 174, 26, 89,  137, 18, 68, 97,
        85,  181, 230, 32,  146, 209, 7,   100, 164, 3,   71,  121, 1,  45,  77,  1,  18, 30,
        65,  187, 230, 20,  148, 207, 2,   97,  159, 1,   68,  116, 1,  40,  70,  1,  14, 29,
        40,  194, 227, 8,   147, 204, 1,   94,  155, 1,   65,  112, 1,  39,  66,  1,  14, 26,
        16,  208, 228, 3,   151, 207, 1,   98,  160, 1,   67,  117, 1,  41,  74,  1,  17, 31,
        17,  38,  140, 7,   34,  80,  1,   17,  29,  0,   0,   0,   0,  0,   0,   0,  0,  0,
        37,  75,  128, 41,  76,  128, 26,  66,  116, 12,  52,  94,  2,  32,  55,  1,  10, 16,
        50,  127, 154, 37,  109, 152, 16,  82,  121, 5,   59,  85,  1,  35,  54,  1,  13, 20,
        40,  142, 167, 17,  110, 157, 2,   71,  112, 1,   44,  72,  1,  27,  45,  1,  11, 17,
        30,  175, 188, 9,   124, 169, 1,   74,  116, 1,   48,  78,  1,  30,  49,  1,  11, 18,
        10,  222, 223, 2,   150, 194, 1,   83,  128, 1,   48,  79,  1,  27,  45,  1,  11, 17,
        36,  41,  235, 29,  36,  193, 10,  27,  111, 0,   0,   0,   0,  0,   0,   0,  0,  0,
        85,  165, 222, 177, 162, 215, 110, 135, 195, 57,  113, 168, 23, 83,  120, 10, 49, 61,
        85,  190, 223, 36,  139, 200, 5,   90,  146, 1,   60,  103, 1,  38,  65,  1,  18, 30,
        72,  202, 223, 23,  141, 199, 2,   86,  140, 1,   56,  97,  1,  36,  61,  1,  16, 27,
        55,  218, 225, 13,  145, 200, 1,   86,  141, 1,   57,  99,  1,  35,  61,  1,  13, 22,
        15,  235, 212, 1,   132, 184, 1,   84,  139, 1,   57,  97,  1,  34,  56,  1,  14, 23,
        181, 21,  201, 61,  37,  123, 10,  38,  71,  0,   0,   0,   0,  0,   0,   0,  0,  0,
        47,  106, 172, 95,  104, 173, 42,  93,  159, 18,  77,  131, 4,  50,  81,  1,  17, 23,
        62,  147, 199, 44,  130, 189, 28,  102, 154, 18,  75,  115, 2,  44,  65,  1,  12, 19,
        55,  153, 210, 24,  130, 194, 3,   93,  146, 1,   61,  97,  1,  31,  50,  1,  10, 16,
        49,  186, 223, 17,  148, 204, 1,   96,  142, 1,   53,  83,  1,  26,  44,  1,  11, 17,
        13,  217, 212, 2,   136, 180, 1,   78,  124, 1,   50,  83,  1,  29,  49,  1,  14, 23,
        197, 13,  247, 82,  17,  222, 25,  17,  162, 0,   0,   0,   0,  0,   0,   0,  0,  0,
        126, 186, 247, 234, 191, 243, 176, 177, 234, 104, 158, 220, 66, 128, 186, 55, 90, 137,
        111, 197, 242, 46,  158, 219, 9,   104, 171, 2,   65,  125, 1,  44,  80,  1,  17, 91,
        104, 208, 245, 39,  168, 224, 3,   109, 162, 1,   79,  124, 1,  50,  102, 1,  43, 102,
        84,  220, 246, 31,  177, 231, 2,   115, 180, 1,   79,  134, 1,  55,  77,  1,  60, 79,
        43,  243, 240, 8,   180, 217, 1,   115, 166, 1,   84,  121, 1,  51,  67,  1,  16, 6,
    },
    // switchable_interp_prob
    {235, 162, 36, 255, 34, 3, 149, 144},
    // inter_mode_prob
    {
        2, 173, 34, 0, 7, 145, 85, 0, 7,  166, 63, 0, 7,  94,
        66, 0,  8,  64, 46, 0, 17, 81, 31, 0,  25, 29, 30, 0,
    },
    // intra_inter_prob
    {9, 102, 187, 225},
    // comp_inter_prob
    {9, 102, 187, 225, 0},
    // single_ref_prob
    {33, 16, 77, 74, 142, 142, 172, 170, 238, 247},
    // comp_ref_prob
    {50, 126, 123, 221, 226},
    // tx_32x32_prob
    {3, 136, 37, 5, 52, 13},
    // tx_16x16_prob
    {20, 152, 15, 101},
    // tx_8x8_prob
    {100, 66},
    // skip_probs
    {192, 128, 64},
    // joints
    {32, 64, 96},
    // sign
    {128, 128},
    // classes
    {
        224, 144, 192, 168, 192, 176, 192, 198, 198, 245,
        216, 128, 176, 160, 176, 176, 192, 198, 198, 208,
    },
    // class_0
    {216, 208},
    // prob_bits
    {
        136, 140, 148, 160, 176, 192, 224, 234, 234, 240,
        136, 140, 148, 160, 176, 192, 224, 234, 234, 240,
    },
    // class_0_fr
    {128, 128, 64, 96, 112, 64, 128, 128, 64, 96, 112, 64},
    // fr
    {64, 96, 64, 64, 96, 64},
    // class_0_hp
    {160, 160},
    // high_precision
    {128, 128},
};

constexpr int32_t CalcMinLog2TileCols(int32_t frame_width) noexcept {
    const int32_t sb64_cols = (frame_width + 63) / 64;
    int32_t min_log2 = 0;
    while ((64 << min_log2) < sb64_cols) {
        ++min_log2;
    }
    return min_log2;
}

constexpr int32_t CalcMaxLog2TileCols(int32_t frame_width) noexcept {
    const int32_t sb64_cols = (frame_width + 63) / 64;
    int32_t max_log2 = 1;
    while ((sb64_cols >> max_log2) >= 4) {
        ++max_log2;
    }
    return max_log2 - 1;
}

constexpr int32_t RecenterNonNeg(int32_t new_prob, int32_t old_prob) noexcept {
    if (new_prob > old_prob * 2) return new_prob;
    if (new_prob >= old_prob) return (new_prob - old_prob) * 2;
    return (old_prob - new_prob) * 2 - 1;
}

constexpr int32_t RemapProbability(int32_t new_prob, int32_t old_prob) noexcept {
    --new_prob;
    --old_prob;
    const uint8_t i =
        (old_prob * 2 <= 0xFF)
            ? static_cast<uint8_t>(std::max(0, RecenterNonNeg(new_prob, old_prob) - 1))
            : static_cast<uint8_t>(std::max(0, RecenterNonNeg(0xFF - 1 - new_prob, 0xFF - 1 - old_prob) - 1));
    return static_cast<int32_t>(((i + 7) % 13 == 0) ? ((i + 7) / 13 - 1) : (i + 20 - (i + 7) / 13));
}

bool WriteLessThan(VpxRangeEncoder& writer, int32_t value, int32_t test) {
    const bool is_lt = value < test;
    writer.Write(!is_lt);
    return is_lt;
}

void EncodeTermSubExp(VpxRangeEncoder& writer, int32_t value) {
    if (WriteLessThan(writer, value, 16)) {
        writer.Write(value, 4);
    } else if (WriteLessThan(writer, value, 32)) {
        writer.Write(value - 16, 4);
    } else if (WriteLessThan(writer, value, 64)) {
        writer.Write(value - 32, 5);
    } else {
        value -= 64;
        constexpr int32_t size = 8;
        const int32_t mask = (1 << size) - 191;
        const int32_t delta = value - mask;
        if (delta < 0) {
            writer.Write(value, size - 1);
        } else {
            writer.Write(delta / 2 + mask, size - 1);
            writer.Write(delta & 1, 1);
        }
    }
}

void WriteProbUpdate(VpxRangeEncoder& writer, uint8_t new_prob, uint8_t old_prob) {
    const bool update = (new_prob != old_prob);
    writer.Write(update, static_cast<int32_t>(kVp9DiffUpdateProb));
    if (update) {
        EncodeTermSubExp(writer, RemapProbability(new_prob, old_prob));
    }
}

template <size_t N>
void WriteProbArrayUpdate(VpxRangeEncoder& writer, const std::array<uint8_t, N>& new_prob,
                          const std::array<uint8_t, N>& old_prob) {
    for (size_t i = 0; i < N; ++i) {
        WriteProbUpdate(writer, new_prob[i], old_prob[i]);
    }
}

template <size_t N>
void WriteProbArrayUpdateAligned4(VpxRangeEncoder& writer, const std::array<uint8_t, N>& new_prob,
                                  const std::array<uint8_t, N>& old_prob) {
    for (size_t i = 0; i < N; i += 4u) {
        WriteProbUpdate(writer, new_prob[i + 0u], old_prob[i + 0u]);
        WriteProbUpdate(writer, new_prob[i + 1u], old_prob[i + 1u]);
        WriteProbUpdate(writer, new_prob[i + 2u], old_prob[i + 2u]);
    }
}

void WriteMvProbUpdate(VpxRangeEncoder& writer, uint8_t new_prob, uint8_t old_prob) {
    const bool update = (new_prob != old_prob);
    writer.Write(update, static_cast<int32_t>(kVp9DiffUpdateProb));
    if (update) {
        writer.Write(new_prob >> 1, 7);
    }
}

void WriteCoefProbUpdate(VpxRangeEncoder& writer, int32_t tx_mode,
                         const std::array<uint8_t, 1728>& new_prob,
                         const std::array<uint8_t, 1728>& old_prob) {
    constexpr uint32_t kBlockBytes = 2u * 2u * 6u * 6u * 3u;
    for (uint32_t blk = 0; blk < 4u; ++blk) {
        const uint32_t base = blk * kBlockBytes;
        const bool update = !std::equal(new_prob.begin() + base,
                                        new_prob.begin() + base + kBlockBytes,
                                        old_prob.begin() + base);
        writer.Write(update);
        if (update) {
            uint32_t idx = base;
            for (int32_t i = 0; i < 2; ++i) {
                for (int32_t j = 0; j < 2; ++j) {
                    for (int32_t k = 0; k < 6; ++k) {
                        for (int32_t l = 0; l < 6; ++l) {
                            if (k != 0 || l < 3) {
                                WriteProbUpdate(writer, new_prob[idx + 0u], old_prob[idx + 0u]);
                                WriteProbUpdate(writer, new_prob[idx + 1u], old_prob[idx + 1u]);
                                WriteProbUpdate(writer, new_prob[idx + 2u], old_prob[idx + 2u]);
                            }
                            idx += 3u;
                        }
                    }
                }
            }
        }
        if (static_cast<int32_t>(blk) == tx_mode) {
            break;
        }
    }
}

void ConvertEntropyProbsRaw(const Vp9EntropyProbsRaw& raw, Vp9EntropyProbs& dst) {
    dst.inter_mode_prob = raw.inter_mode_prob;
    dst.intra_inter_prob = raw.intra_inter_prob;
    dst.tx_8x8_prob = raw.tx_8x8_prob;
    dst.tx_16x16_prob = raw.tx_16x16_prob;
    dst.tx_32x32_prob = raw.tx_32x32_prob;
    for (size_t i = 0; i < 4u; ++i) {
        for (size_t j = 0; j < 9u; ++j) {
            dst.y_mode_prob[j + 9u * i] = (j < 8u) ? raw.y_mode_prob_e0e7[i][j] : raw.y_mode_prob_e8[i];
        }
    }
    dst.partition_prob = raw.partition_prob;
    dst.switchable_interp_prob = raw.switchable_interp_prob;
    dst.comp_inter_prob = raw.comp_inter_prob;
    dst.skip_probs = raw.skip_probs;
    dst.joints = raw.joints;
    dst.sign = raw.sign;
    dst.class_0 = raw.class_0;
    dst.fr = raw.fr;
    dst.class_0_hp = raw.class_0_hp;
    dst.high_precision = raw.high_precision;
    dst.classes = raw.classes;
    dst.class_0_fr = raw.class_0_fr;
    dst.prob_bits = raw.pred_bits;
    dst.single_ref_prob = raw.single_ref_prob;
    dst.comp_ref_prob = raw.comp_ref_prob;
    for (size_t i = 0; i < raw.coef_probs.size(); i += 4u) {
        const size_t j = i - i / 4u;
        dst.coef_probs[j + 0u] = raw.coef_probs[i + 0u];
        dst.coef_probs[j + 1u] = raw.coef_probs[i + 1u];
        dst.coef_probs[j + 2u] = raw.coef_probs[i + 2u];
    }
}

} // namespace

// ---------------------------------------------------------------------------
// H264BitWriter
// ---------------------------------------------------------------------------

void H264BitWriter::WriteU(int32_t value, int32_t value_sz) {
    WriteBits(value, value_sz);
}

void H264BitWriter::WriteSe(int32_t value) {
    WriteExpGolombS(value);
}

void H264BitWriter::WriteUe(uint32_t value) {
    WriteExpGolombU(value);
}

void H264BitWriter::WriteBit(bool state) {
    WriteBits(state ? 1 : 0, 1);
}

void H264BitWriter::End() {
    WriteBit(true);
    Flush();
}

void H264BitWriter::WriteScalingList(const uint8_t* list, size_t start, size_t count) {
    if (count == 16u) {
        uint8_t last_scale = 8u;
        for (size_t idx = 0; idx < 16u; ++idx) {
            const uint8_t val = list[start + ((0xFEB7ADC963258410ull >> (idx * 4u)) & 0xFu)];
            const int32_t delta = static_cast<int32_t>(val) - static_cast<int32_t>(last_scale);
            WriteSe(delta);
            last_scale = val;
        }
    } else {
        static constexpr std::array<uint8_t, 64> kScan{
            0,  1,  8,  16, 9,  2,  3,  10,
            17, 24, 32, 25, 18, 11, 4,  5,
            12, 19, 26, 33, 40, 48, 41, 34,
            27, 20, 13, 6,  7,  14, 21, 28,
            35, 42, 49, 56, 57, 50, 43, 36,
            29, 22, 15, 23, 30, 37, 44, 51,
            58, 59, 52, 45, 38, 31, 39, 46,
            53, 60, 61, 54, 47, 55, 62, 63,
        };
        uint8_t last_scale = 8u;
        for (size_t idx = 0; idx < count && idx < kScan.size(); ++idx) {
            const uint8_t val = list[start + kScan[idx]];
            const int32_t delta = static_cast<int32_t>(val) - static_cast<int32_t>(last_scale);
            WriteSe(delta);
            last_scale = val;
        }
    }
}

void H264BitWriter::WriteBits(int32_t value, int32_t bit_count) {
    int32_t value_pos = 0;
    int32_t remaining = bit_count;
    while (remaining > 0) {
        const int32_t free_bits = GetFreeBits();
        const int32_t copy_size = (remaining > free_bits) ? free_bits : remaining;
        const uint32_t mask = (1u << copy_size) - 1u;
        const int32_t src_shift = (bit_count - value_pos) - copy_size;
        const int32_t dst_shift = (8 - buffer_pos_) - copy_size;
        buffer_ |= static_cast<int32_t>(((static_cast<uint32_t>(value) >> src_shift) & mask) << dst_shift);
        value_pos += copy_size;
        buffer_pos_ += copy_size;
        remaining -= copy_size;
    }
}

void H264BitWriter::WriteExpGolombS(int32_t value) {
    const uint32_t sign = (value <= 0) ? 0u : 1u;
    const uint32_t mag = (value < 0) ? static_cast<uint32_t>(-value) : static_cast<uint32_t>(value);
    WriteExpGolombU((mag << 1) - sign);
}

void H264BitWriter::WriteExpGolombU(uint32_t value) {
    const int32_t size = 32 - std::countl_zero(value + 1u);
    WriteBits(1, size);
    value -= (1u << (size - 1)) - 1u;
    WriteBits(static_cast<int32_t>(value), size - 1);
}

int32_t H264BitWriter::GetFreeBits() {
    if (buffer_pos_ == 8) {
        Flush();
    }
    return 8 - buffer_pos_;
}

void H264BitWriter::Flush() {
    if (buffer_pos_ == 0) return;
    byte_array_.push_back(static_cast<uint8_t>(buffer_));
    buffer_ = 0;
    buffer_pos_ = 0;
}

// ---------------------------------------------------------------------------
// VpxBitStreamWriter & VpxRangeEncoder
// ---------------------------------------------------------------------------

void VpxBitStreamWriter::WriteU(uint32_t value, uint32_t value_size) {
    WriteBits(value, value_size);
}

void VpxBitStreamWriter::WriteS(int32_t value, uint32_t value_size) {
    const bool sign = value < 0;
    const uint32_t mag = sign ? static_cast<uint32_t>(-value) : static_cast<uint32_t>(value);
    WriteBits((mag << 1) | (sign ? 1u : 0u), value_size + 1u);
}

void VpxBitStreamWriter::WriteDeltaQ(uint32_t value) {
    const bool delta_coded = (value != 0u);
    WriteBit(delta_coded);
    if (delta_coded) {
        WriteBits(value, 4u);
    }
}

void VpxBitStreamWriter::WriteBit(bool state) {
    WriteBits(state ? 1u : 0u, 1u);
}

void VpxBitStreamWriter::WriteBits(uint32_t value, uint32_t bit_count) {
    uint32_t value_pos = 0;
    uint32_t remaining = bit_count;
    while (remaining > 0u) {
        const uint32_t free_bits = static_cast<uint32_t>(GetFreeBits());
        const uint32_t copy_size = (remaining > free_bits) ? free_bits : remaining;
        const uint32_t mask = (1u << copy_size) - 1u;
        const uint32_t src_shift = (bit_count - value_pos) - copy_size;
        const uint32_t dst_shift = static_cast<uint32_t>(8 - buffer_pos_) - copy_size;
        buffer_ |= static_cast<int32_t>(((value >> src_shift) & mask) << dst_shift);
        value_pos += copy_size;
        buffer_pos_ += static_cast<int32_t>(copy_size);
        remaining -= copy_size;
    }
}

int32_t VpxBitStreamWriter::GetFreeBits() {
    if (buffer_pos_ == 8) {
        Flush();
    }
    return 8 - buffer_pos_;
}

void VpxBitStreamWriter::Flush() {
    if (buffer_pos_ == 0) return;
    byte_array_.push_back(static_cast<uint8_t>(buffer_));
    buffer_ = 0;
    buffer_pos_ = 0;
}

VpxRangeEncoder::VpxRangeEncoder() {
    Write(false);
}

void VpxRangeEncoder::Write(int32_t value, int32_t value_size) {
    for (int32_t bit = value_size - 1; bit >= 0; --bit) {
        Write(((value >> bit) & 1) != 0);
    }
}

void VpxRangeEncoder::Write(bool bit) {
    Write(bit, 128);
}

void VpxRangeEncoder::Write(bool bit, int32_t probability) {
    uint32_t local_range = range_;
    const uint32_t split = 1u + (((local_range - 1u) * static_cast<uint32_t>(probability)) >> 8);
    local_range = split;
    if (bit) {
        low_value_ += split;
        local_range = range_ - split;
    }

    int32_t shift = (local_range == 0u) ? 0 : (static_cast<int32_t>(std::countl_zero(local_range)) - 24);
    local_range <<= shift;
    count_ += shift;

    if (count_ >= 0) {
        const int32_t offset = shift - count_;
        if (offset > 0 && ((low_value_ << (offset - 1)) >> 31) != 0u && !buffer_.empty()) {
            size_t idx = buffer_.size() - 1u;
            while (buffer_[idx] == 0xFFu && idx > 0u) {
                buffer_[idx--] = 0u;
            }
            ++buffer_[idx];
        }
        buffer_.push_back(static_cast<uint8_t>(low_value_ >> (24 - offset)));
        low_value_ <<= offset;
        shift = count_;
        low_value_ &= 0xFFFFFFu;
        count_ -= 8;
    }

    low_value_ <<= shift;
    range_ = local_range;
}

void VpxRangeEncoder::End() {
    for (size_t i = 0; i < 32u; ++i) {
        Write(false);
    }
}

// ---------------------------------------------------------------------------
// Host1xNvdec
// ---------------------------------------------------------------------------

Host1xNvdec::Host1xNvdec(uint32_t ch_id, const uint8_t* fastmem_base,
                         const Host1xIovaTable* iova_table, Host1xFrameQueue* frame_queue,
                         std::atomic<uint64_t>* decoded_counter)
    : ch_id_(ch_id),
      fastmem_base_(fastmem_base),
      iova_table_(iova_table),
      frame_queue_(frame_queue),
      decoded_counter_(decoded_counter) {
    if (frame_queue_ != nullptr) {
        frame_queue_->Open(ch_id_);
    }
    vp9_frame_ctxs_.fill(kVp9DefaultProbs);
    vp9_prev_probs_ = kVp9DefaultProbs;
}

Host1xNvdec::~Host1xNvdec() {
    CloseFfmpeg();
    if (frame_queue_ != nullptr) {
        frame_queue_->Close(ch_id_);
    }
}

void Host1xNvdec::CloseFfmpeg() {
#if MARIACHII_HOST1X_HAS_FFMPEG
    if (av_ctx_ != nullptr) {
        AVCodecContext* ctx = static_cast<AVCodecContext*>(av_ctx_);
        avcodec_free_context(&ctx);
        av_ctx_ = nullptr;
    }
    if (av_pkt_ != nullptr) {
        AVPacket* pkt = static_cast<AVPacket*>(av_pkt_);
        av_packet_free(&pkt);
        av_pkt_ = nullptr;
    }
#else
    av_ctx_ = nullptr;
    av_pkt_ = nullptr;
#endif
    pending_offsets_.clear();
}

void Host1xNvdec::SelectCodec(NvdecCodecId codec) {
    if (codec == NvdecCodecId::None || codec == active_codec_) {
        return;
    }
    CloseFfmpeg();
    active_codec_ = codec;
    h264_first_frame_ = true;
    vp9_next_frame_ = {};
    vp9_frame_ctxs_.fill(kVp9DefaultProbs);
    vp9_prev_probs_ = kVp9DefaultProbs;
    vp9_lf_ref_deltas_.fill(0);
    vp9_lf_mode_deltas_.fill(0);
    vp9_swap_ref_indices_ = false;
    vp9_last_segmentation_ = {};
    next_pts_ = 0;

#if MARIACHII_HOST1X_HAS_FFMPEG
    AVCodecID cid = AV_CODEC_ID_NONE;
    switch (codec) {
    case NvdecCodecId::H264: cid = AV_CODEC_ID_H264; break;
    case NvdecCodecId::VP8:  cid = AV_CODEC_ID_VP8; break;
    case NvdecCodecId::VP9:  cid = AV_CODEC_ID_VP9; break;
    case NvdecCodecId::H265: cid = AV_CODEC_ID_HEVC; break;
    case NvdecCodecId::AV1:  cid = AV_CODEC_ID_AV1; break;
    default: break;
    }
    if (cid == AV_CODEC_ID_NONE) {
        platform::Log("host1x-nvdec[%u]: unsupported codec id=%llu",
                      ch_id_, static_cast<unsigned long long>(codec));
        return;
    }
    const AVCodec* dec = (cid == AV_CODEC_ID_AV1)
                             ? avcodec_find_decoder_by_name("libdav1d")
                             : avcodec_find_decoder(cid);
    if (dec == nullptr) {
        dec = avcodec_find_decoder(cid);
    }
    if (dec == nullptr) {
        platform::Log("host1x-nvdec[%u]: FFmpeg decoder not found for codec=%llu",
                      ch_id_, static_cast<unsigned long long>(codec));
        return;
    }
    AVCodecContext* ctx = avcodec_alloc_context3(dec);
    if (ctx == nullptr) return;
    (void)av_opt_set(ctx->priv_data, "tune", "zerolatency", 0);
    // Use slice threading only (no FF_THREAD_FRAME delay) so VIC receives each frame immediately.
    ctx->thread_count = 2;
    ctx->thread_type &= ~FF_THREAD_FRAME;
    if (avcodec_open2(ctx, dec, nullptr) < 0) {
        platform::Log("host1x-nvdec[%u]: avcodec_open2 failed for %s", ch_id_, dec->name);
        avcodec_free_context(&ctx);
        return;
    }
    av_ctx_ = ctx;
    av_pkt_ = av_packet_alloc();
    platform::Log("host1x-nvdec[%u]: opened FFmpeg decoder %s (codec=%llu)",
                  ch_id_, dec->name, static_cast<unsigned long long>(codec));
#else
    platform::Log("host1x-nvdec[%u]: selected codec=%llu (host build, no FFmpeg)",
                  ch_id_, static_cast<unsigned long long>(codec));
#endif
}

void Host1xNvdec::ProcessMethod(uint32_t method, uint32_t arg) {
    if (method < NvdecRegIndex::kNumRegs) {
        regs_[method] = static_cast<uint64_t>(arg);
    }
    if (method == NvdecRegIndex::kSetCodecId) {
        SelectCodec(static_cast<NvdecCodecId>(arg));
    } else if (method == NvdecRegIndex::kExecute) {
        Execute();
    }
}

void Host1xNvdec::Execute() {
    if (iova_table_ == nullptr || fastmem_base_ == nullptr) return;
    FrameOffsets offsets{};
    bool ok = false;
    switch (active_codec_) {
    case NvdecCodecId::H264:
        ok = ComposeH264(pkt_scratch_, &offsets);
        break;
    case NvdecCodecId::VP8:
        ok = ComposeVp8(pkt_scratch_, &offsets);
        break;
    case NvdecCodecId::VP9:
        ok = ComposeVp9(pkt_scratch_, &offsets);
        break;
    default:
        return;
    }
    if (!ok || pkt_scratch_.empty()) {
        return;
    }
    DecodePacket(pkt_scratch_.data(), pkt_scratch_.size(), offsets);
}

bool Host1xNvdec::ComposeH264(std::vector<uint8_t>& out, FrameOffsets* out_offsets) {
    H264DecoderContext ctx{};
    if (!iova_table_->ReadGuest(fastmem_base_, RegAddr(NvdecRegIndex::kPictureInfoOffset),
                                &ctx, sizeof(ctx))) {
        return false;
    }
    if (ctx.stream_len == 0u || ctx.stream_len > kMaxBitstreamBytes) {
        return false;
    }

    const auto& p = ctx.h264_parameter_set;
    uint32_t pic_idx = p.CurrPicIdx();
    if (pic_idx >= NvdecRegIndex::kNumSurfaceOffsets) {
        pic_idx = 0u;
    }
    const uint64_t base_luma = RegAddr(NvdecRegIndex::kSurfaceLumaOffsetsBase + pic_idx);
    out_offsets->hidden = false;
    out_offsets->interlaced = (p.luma_top_offset.Address() != 0ull || p.luma_bot_offset.Address() != 0ull);
    if (out_offsets->interlaced) {
        out_offsets->luma = base_luma + p.luma_top_offset.Address();
        out_offsets->luma_bottom = base_luma + p.luma_bot_offset.Address();
    } else {
        out_offsets->luma = base_luma + p.luma_frame_offset.Address();
        out_offsets->luma_bottom = 0ull;
    }

    const uint64_t bs_addr = RegAddr(NvdecRegIndex::kFrameBitstreamOffset);
    const uint32_t frame_num = p.FrameNumber();
    if (!h264_first_frame_ && frame_num != 0u) {
        out.resize(ctx.stream_len);
        return iova_table_->ReadGuest(fastmem_base_, bs_addr, out.data(), ctx.stream_len);
    }

    h264_first_frame_ = false;

    // Synthesize H.264 Annex-B SPS + PPS from Tegra NVDEC context (exact H.264 spec / Lichii).
    H264BitWriter w{};
    // SPS NAL header
    w.WriteU(1, 24);
    w.WriteU(0, 1);
    w.WriteU(3, 2);
    w.WriteU(7, 5);
    w.WriteU(100, 8); // High profile
    w.WriteU(0, 8);
    w.WriteU(31, 8);  // Level 3.1
    w.WriteUe(0u);    // seq_parameter_set_id

    const uint32_t chroma_fmt = p.ChromaFormatIdc();
    w.WriteUe(chroma_fmt);
    if (chroma_fmt == 3u) {
        w.WriteBit(false);
    }
    w.WriteUe(0u); // bit_depth_luma_minus8
    w.WriteUe(0u); // bit_depth_chroma_minus8
    w.WriteBit(ctx.QpPrimeYZeroTransformBypass());
    w.WriteBit(false); // seq_scaling_matrix_present_flag

    w.WriteUe(p.Log2MaxFrameNumMinus4());
    const uint32_t poc_type = p.PicOrderCntType();
    w.WriteUe(poc_type);
    if (poc_type == 0u) {
        w.WriteUe(static_cast<uint32_t>(std::max<int32_t>(p.log2_max_pic_order_cnt_lsb_minus4, 0)));
    } else if (poc_type == 1u) {
        w.WriteBit(p.delta_pic_order_always_zero_flag != 0);
        w.WriteSe(0);
        w.WriteSe(0);
        w.WriteUe(0u);
    }

    const uint32_t mb_w = std::max<uint32_t>(p.pic_width_in_mbs, 1u);
    const uint32_t mb_h_raw = std::max<uint32_t>(p.frame_height_in_mbs, 1u);
    const uint32_t pic_h = std::max<uint32_t>(mb_h_raw / (p.frame_mbs_only_flag ? 1u : 2u), 1u);

    const int32_t max_ref = std::max(
        std::max(p.num_refidx_l0_default_active, p.num_refidx_l1_default_active) + 1, 4);
    w.WriteUe(static_cast<uint32_t>(max_ref));
    w.WriteBit(false); // gaps_in_frame_num_value_allowed_flag
    w.WriteUe(mb_w - 1u);
    w.WriteUe(pic_h - 1u);
    w.WriteBit(p.frame_mbs_only_flag != 0);
    if (p.frame_mbs_only_flag == 0) {
        w.WriteBit(p.MbaffFrame());
    }
    w.WriteBit(p.Direct8x8Inference());
    w.WriteBit(false); // frame_cropping_flag
    w.WriteBit(false); // vui_parameters_present_flag
    w.End();

    // PPS NAL header
    w.WriteU(1, 24);
    w.WriteU(0, 1);
    w.WriteU(3, 2);
    w.WriteU(8, 5);
    w.WriteUe(0u); // pic_parameter_set_id
    w.WriteUe(0u); // seq_parameter_set_id
    w.WriteBit(p.entropy_coding_mode_flag != 0u);
    w.WriteBit(p.pic_order_present_flag != 0);
    w.WriteUe(0u); // num_slice_groups_minus1
    w.WriteUe(static_cast<uint32_t>(std::max<int32_t>(p.num_refidx_l0_default_active, 0)));
    w.WriteUe(static_cast<uint32_t>(std::max<int32_t>(p.num_refidx_l1_default_active, 0)));
    w.WriteBit(p.WeightedPred());
    w.WriteU(static_cast<int32_t>(p.WeightedBipredIdc()), 2);
    w.WriteSe(p.PicInitQpMinus26());
    w.WriteSe(0);
    w.WriteSe(p.ChromaQpIndexOffset());
    w.WriteBit(p.deblocking_filter_control_present != 0);
    w.WriteBit(p.ConstrainedIntraPred());
    w.WriteBit(p.redundant_pic_cnt_present_flag != 0);
    w.WriteBit(p.transform_8x8_mode_flag != 0u);
    w.WriteBit(true); // pic_scaling_matrix_present_flag
    for (size_t idx = 0; idx < 6u; ++idx) {
        w.WriteBit(true);
        w.WriteScalingList(ctx.weight_scale_4x4, idx * 16u, 16u);
    }
    if (p.transform_8x8_mode_flag != 0u) {
        for (size_t idx = 0; idx < 2u; ++idx) {
            w.WriteBit(true);
            w.WriteScalingList(ctx.weight_scale_8x8, idx * 64u, 64u);
        }
    }
    w.WriteSe(p.SecondChromaQpIndexOffset());
    w.End();

    const auto& hdr = w.Bytes();
    out.resize(hdr.size() + ctx.stream_len);
    std::memcpy(out.data(), hdr.data(), hdr.size());
    return iova_table_->ReadGuest(fastmem_base_, bs_addr, out.data() + hdr.size(), ctx.stream_len);
}

bool Host1xNvdec::ComposeVp8(std::vector<uint8_t>& out, FrameOffsets* out_offsets) {
    Vp8PictureInfo info{};
    if (!iova_table_->ReadGuest(fastmem_base_, RegAddr(NvdecRegIndex::kPictureInfoOffset),
                                &info, sizeof(info))) {
        return false;
    }
    if (info.vld_buffer_size == 0u || info.vld_buffer_size > kMaxBitstreamBytes) {
        return false;
    }

    // VP8 surface index 3 == Current.
    out_offsets->hidden = false;
    out_offsets->interlaced = false;
    out_offsets->luma = RegAddr(NvdecRegIndex::kSurfaceLumaOffsetsBase + 3u);
    out_offsets->luma_bottom = 0ull;

    const bool is_key = (info.key_frame == 1u);
    const size_t hdr_sz = is_key ? 10u : 3u;
    out.resize(hdr_sz + info.vld_buffer_size);

    out[0] = is_key ? 0u : 1u;
    out[0] |= static_cast<uint8_t>((info.version & 7u) << 1);
    out[0] |= static_cast<uint8_t>(1u << 4); // show_frame
    out[0] |= static_cast<uint8_t>((info.first_part_size & 7u) << 5);
    out[1] = static_cast<uint8_t>((info.first_part_size >> 3) & 0xFFu);
    out[2] = static_cast<uint8_t>((info.first_part_size >> 11) & 0xFFu);
    if (is_key) {
        out[3] = 0x9Du;
        out[4] = 0x01u;
        out[5] = 0x2Au;
        out[6] = static_cast<uint8_t>(info.frame_width & 0xFFu);
        out[7] = static_cast<uint8_t>((info.frame_width >> 8) & 0x3Fu);
        out[8] = static_cast<uint8_t>(info.frame_height & 0xFFu);
        out[9] = static_cast<uint8_t>((info.frame_height >> 8) & 0x3Fu);
    }

    return iova_table_->ReadGuest(fastmem_base_, RegAddr(NvdecRegIndex::kFrameBitstreamOffset),
                                  out.data() + hdr_sz, info.vld_buffer_size);
}

Host1xNvdec::Vp9FrameInfo Host1xNvdec::ReadVp9PictureInfo() {
    Vp9PictureInfoRaw raw{};
    (void)iova_table_->ReadGuest(fastmem_base_, RegAddr(NvdecRegIndex::kPictureInfoOffset),
                                 &raw, sizeof(raw));

    Vp9FrameInfo info{};
    info.bitstream_size = raw.bitstream_size;
    info.ref_frame_sign_bias = raw.ref_frame_sign_bias;
    info.base_q_index = raw.base_q_index;
    info.y_dc_delta_q = raw.y_dc_delta_q;
    info.uv_dc_delta_q = raw.uv_dc_delta_q;
    info.uv_ac_delta_q = raw.uv_ac_delta_q;
    info.transform_mode = raw.tx_mode;
    info.interp_filter = raw.interp_filter;
    info.reference_mode = raw.reference_mode;
    info.log2_tile_cols = raw.log2_tile_cols;
    info.log2_tile_rows = raw.log2_tile_rows;
    info.ref_deltas = raw.loop_filter.ref_deltas;
    info.mode_deltas = raw.loop_filter.mode_deltas;
    info.frame_size = raw.current_frame_size;
    info.first_level = raw.first_level;
    info.sharpness_level = raw.sharpness_level;
    info.is_key_frame = (raw.vp9_flags & (1u << 0)) != 0u;
    info.last_frame_was_key = (raw.vp9_flags & (1u << 1)) != 0u;
    info.error_resilient_mode = (raw.vp9_flags & (1u << 3)) != 0u;
    info.last_frame_shown = (raw.vp9_flags & (1u << 4)) != 0u;
    info.intra_only = (raw.vp9_flags & (1u << 5)) != 0u;
    info.show_frame = true;
    info.lossless = raw.lossless != 0u;
    info.allow_high_precision_mv = raw.allow_high_precision_mv != 0u;
    info.segment_enabled = raw.segmentation.enabled != 0u;
    info.mode_ref_delta_enabled = raw.loop_filter.mode_ref_delta_enabled != 0u;
    info.segmentation = raw.segmentation;

    Vp9EntropyProbsRaw ep_raw{};
    (void)iova_table_->ReadGuest(fastmem_base_, RegAddr(NvdecRegIndex::kVp9ProbTabBufferOffset),
                                 &ep_raw, sizeof(ep_raw));
    ConvertEntropyProbsRaw(ep_raw, info.entropy);
    info.seg_tree_probs = ep_raw.mb_segment_tree_probs;
    info.seg_pred_probs = ep_raw.segment_pred_probs;

    for (uint32_t i = 0; i < 4u; ++i) {
        info.frame_offsets[i] = RegAddr(NvdecRegIndex::kSurfaceLumaOffsetsBase + i);
    }
    return info;
}

Host1xNvdec::Vp9FrameContainer Host1xNvdec::PopVp9CurrentFrame() {
    Vp9FrameContainer curr{};
    curr.info = ReadVp9PictureInfo();
    if (curr.info.bitstream_size > 0u && curr.info.bitstream_size <= kMaxBitstreamBytes) {
        curr.bit_stream.resize(curr.info.bitstream_size);
        (void)iova_table_->ReadGuest(fastmem_base_, RegAddr(NvdecRegIndex::kFrameBitstreamOffset),
                                     curr.bit_stream.data(), curr.info.bitstream_size);
    }
    if (!vp9_next_frame_.bit_stream.empty()) {
        Vp9FrameContainer temp{curr.info, std::move(curr.bit_stream)};
        vp9_next_frame_.info.show_frame = curr.info.last_frame_shown;
        curr.info = vp9_next_frame_.info;
        curr.bit_stream = std::move(vp9_next_frame_.bit_stream);
        vp9_next_frame_ = std::move(temp);
    } else {
        vp9_next_frame_.info = curr.info;
        vp9_next_frame_.bit_stream = curr.bit_stream;
    }
    return curr;
}

void Host1xNvdec::WriteVp9Segmentation(VpxBitStreamWriter& w) {
    const bool enabled = vp9_curr_info_.segmentation.enabled != 0u;
    w.WriteBit(enabled);
    if (!enabled) return;

    const bool update_map = vp9_curr_info_.segmentation.update_map != 0u;
    w.WriteBit(update_map);
    if (update_map) {
        auto write_prob = [&](uint8_t prob) {
            const bool coded = (prob != 255u);
            w.WriteBit(coded);
            if (coded) w.WriteU(prob, 8u);
        };
        for (uint8_t p : vp9_curr_info_.seg_tree_probs) write_prob(p);
        const bool temporal = vp9_curr_info_.segmentation.temporal_update != 0u;
        w.WriteBit(temporal);
        if (temporal) {
            for (uint8_t p : vp9_curr_info_.seg_pred_probs) write_prob(p);
        }
    }

    if (vp9_last_segmentation_ == vp9_curr_info_.segmentation) {
        w.WriteBit(false);
        return;
    }
    vp9_last_segmentation_ = vp9_curr_info_.segmentation;
    w.WriteBit(true);
    w.WriteBit(vp9_curr_info_.segmentation.abs_delta != 0u);

    for (size_t i = 0; i < 8u; ++i) {
        const bool q_en = vp9_curr_info_.segmentation.feature_enabled[i][0] != 0u;
        w.WriteBit(q_en);
        if (q_en) w.WriteS(vp9_curr_info_.segmentation.feature_data[i][0], 8u);

        const bool lf_en = vp9_curr_info_.segmentation.feature_enabled[i][1] != 0u;
        w.WriteBit(lf_en);
        if (lf_en) w.WriteS(vp9_curr_info_.segmentation.feature_data[i][1], 6u);

        const bool ref_en = vp9_curr_info_.segmentation.feature_enabled[i][2] != 0u;
        w.WriteBit(ref_en);
        if (ref_en) w.WriteU(static_cast<uint32_t>(vp9_curr_info_.segmentation.feature_data[i][2]), 2u);

        const bool skip_en = vp9_curr_info_.segmentation.feature_enabled[i][3] != 0u;
        w.WriteBit(skip_en);
    }
}

VpxBitStreamWriter Host1xNvdec::ComposeVp9UncompressedHeader() {
    VpxBitStreamWriter w{};
    w.WriteU(2u, 2u); // Frame marker
    w.WriteU(0u, 2u); // Profile 0
    w.WriteBit(false); // show_existing_frame
    w.WriteBit(!vp9_curr_info_.is_key_frame);
    w.WriteBit(vp9_curr_info_.show_frame);
    w.WriteBit(vp9_curr_info_.error_resilient_mode);

    const uint32_t fw = static_cast<uint32_t>(std::max<int16_t>(vp9_curr_info_.frame_size.width, 1));
    const uint32_t fh = static_cast<uint32_t>(std::max<int16_t>(vp9_curr_info_.frame_size.height, 1));

    if (vp9_curr_info_.is_key_frame) {
        w.WriteU(kVp9FrameSyncCode, 24u);
        w.WriteU(0u, 3u); // color_space
        w.WriteU(0u, 1u); // color_range
        w.WriteU(fw - 1u, 16u);
        w.WriteU(fh - 1u, 16u);
        w.WriteBit(false); // render_and_frame_size_different

        vp9_prev_probs_ = kVp9DefaultProbs;
        vp9_swap_ref_indices_ = false;
        vp9_lf_ref_deltas_.fill(0);
        vp9_lf_mode_deltas_.fill(0);
        vp9_frame_ctxs_.fill(kVp9DefaultProbs);
        vp9_curr_info_.intra_only = true;
    } else {
        if (!vp9_curr_info_.show_frame) {
            w.WriteBit(vp9_curr_info_.intra_only);
        } else {
            vp9_curr_info_.intra_only = false;
        }
        if (!vp9_curr_info_.error_resilient_mode) {
            w.WriteU(0u, 2u); // reset_frame_context
        }
        const auto& curr_off = vp9_curr_info_.frame_offsets;
        const auto& next_off = vp9_next_frame_.info.frame_offsets;
        const bool ref_diff = curr_off[1] != curr_off[2];
        const bool next_swap = (next_off[1] == curr_off[2]) || (next_off[2] == curr_off[1]);
        const bool needs_swap = ref_diff && next_swap;
        if (needs_swap) {
            vp9_swap_ref_indices_ = !vp9_swap_ref_indices_;
        }

        uint32_t refresh_flags = 0u;
        for (uint32_t idx = 0; idx < 3u; ++idx) {
            if (curr_off[3] == next_off[idx]) {
                refresh_flags |= (1u << idx);
            }
        }
        if (vp9_swap_ref_indices_) {
            const uint32_t b1 = (refresh_flags >> 1) & 1u;
            const uint32_t b2 = (refresh_flags >> 2) & 1u;
            refresh_flags = (refresh_flags & ~6u) | (b2 << 1) | (b1 << 2);
        }

        if (vp9_curr_info_.intra_only) {
            w.WriteU(kVp9FrameSyncCode, 24u);
            w.WriteU(refresh_flags, 8u);
            w.WriteU(fw - 1u, 16u);
            w.WriteU(fh - 1u, 16u);
            w.WriteBit(false);
        } else {
            const bool swap_idx = needs_swap ^ vp9_swap_ref_indices_;
            const std::array<uint32_t, 3> ref_idx = swap_idx ? std::array<uint32_t, 3>{0u, 2u, 1u}
                                                             : std::array<uint32_t, 3>{0u, 1u, 2u};
            w.WriteU(refresh_flags, 8u);
            for (size_t idx = 1u; idx < 4u; ++idx) {
                w.WriteU(ref_idx[idx - 1u], 3u);
                w.WriteU(static_cast<uint32_t>(vp9_curr_info_.ref_frame_sign_bias[idx] & 1), 1u);
            }
            w.WriteBit(true);  // frame_size_with_refs
            w.WriteBit(false); // render_and_frame_size_different
            w.WriteBit(vp9_curr_info_.allow_high_precision_mv);
            w.WriteBit(vp9_curr_info_.interp_filter == 4);
            if (vp9_curr_info_.interp_filter != 4) {
                w.WriteU(static_cast<uint32_t>(vp9_curr_info_.interp_filter), 2u);
            }
        }
    }

    if (!vp9_curr_info_.error_resilient_mode) {
        w.WriteBit(true); // refresh_frame_context
        w.WriteBit(true); // frame_parallel_decoding_mode
    }

    const uint32_t frame_ctx_idx = vp9_curr_info_.show_frame ? 0u : 1u;
    w.WriteU(frame_ctx_idx, 2u);
    vp9_prev_probs_ = vp9_frame_ctxs_[frame_ctx_idx];
    vp9_frame_ctxs_[frame_ctx_idx] = vp9_curr_info_.entropy;

    w.WriteU(vp9_curr_info_.first_level, 6u);
    w.WriteU(vp9_curr_info_.sharpness_level, 3u);
    w.WriteBit(vp9_curr_info_.mode_ref_delta_enabled);

    if (vp9_curr_info_.mode_ref_delta_enabled) {
        std::array<bool, 4> upd_ref{};
        std::array<bool, 2> upd_mode{};
        bool any_upd = false;
        for (size_t i = 0; i < 4u; ++i) {
            upd_ref[i] = (vp9_lf_ref_deltas_[i] != vp9_curr_info_.ref_deltas[i]);
            any_upd |= upd_ref[i];
        }
        for (size_t i = 0; i < 2u; ++i) {
            upd_mode[i] = (vp9_lf_mode_deltas_[i] != vp9_curr_info_.mode_deltas[i]);
            any_upd |= upd_mode[i];
        }
        w.WriteBit(any_upd);
        if (any_upd) {
            for (size_t i = 0; i < 4u; ++i) {
                w.WriteBit(upd_ref[i]);
                if (upd_ref[i]) w.WriteS(vp9_curr_info_.ref_deltas[i], 6u);
            }
            for (size_t i = 0; i < 2u; ++i) {
                w.WriteBit(upd_mode[i]);
                if (upd_mode[i]) w.WriteS(vp9_curr_info_.mode_deltas[i], 6u);
            }
            vp9_lf_ref_deltas_ = vp9_curr_info_.ref_deltas;
            vp9_lf_mode_deltas_ = vp9_curr_info_.mode_deltas;
        }
    }

    w.WriteU(static_cast<uint32_t>(vp9_curr_info_.base_q_index), 8u);
    w.WriteDeltaQ(static_cast<uint32_t>(vp9_curr_info_.y_dc_delta_q));
    w.WriteDeltaQ(static_cast<uint32_t>(vp9_curr_info_.uv_dc_delta_q));
    w.WriteDeltaQ(static_cast<uint32_t>(vp9_curr_info_.uv_ac_delta_q));

    WriteVp9Segmentation(w);

    const int32_t min_cols = CalcMinLog2TileCols(vp9_curr_info_.frame_size.width);
    const int32_t max_cols = CalcMaxLog2TileCols(vp9_curr_info_.frame_size.width);
    const int32_t diff = std::max<int32_t>(vp9_curr_info_.log2_tile_cols - min_cols, 0);
    const uint32_t inc_mask = (1u << diff) - 1u;
    if (vp9_curr_info_.log2_tile_cols < max_cols) {
        w.WriteU(inc_mask << 1, static_cast<uint32_t>(diff + 1));
    } else if (diff > 0) {
        w.WriteU(inc_mask, static_cast<uint32_t>(diff));
    }

    const bool rows_nz = (vp9_curr_info_.log2_tile_rows != 0);
    w.WriteBit(rows_nz);
    if (rows_nz) {
        w.WriteBit(vp9_curr_info_.log2_tile_rows > 1);
    }
    return w;
}

std::vector<uint8_t> Host1xNvdec::ComposeVp9CompressedHeader() {
    VpxRangeEncoder w{};
    const bool update_probs = !vp9_curr_info_.is_key_frame && vp9_curr_info_.show_frame;
    if (!vp9_curr_info_.lossless) {
        if (vp9_curr_info_.transform_mode >= 3) {
            w.Write(3, 2);
            w.Write(vp9_curr_info_.transform_mode == 4);
        } else {
            w.Write(vp9_curr_info_.transform_mode, 2);
        }
    }

    if (vp9_curr_info_.transform_mode == 4) {
        WriteProbArrayUpdate(w, vp9_curr_info_.entropy.tx_8x8_prob, vp9_prev_probs_.tx_8x8_prob);
        WriteProbArrayUpdate(w, vp9_curr_info_.entropy.tx_16x16_prob, vp9_prev_probs_.tx_16x16_prob);
        WriteProbArrayUpdate(w, vp9_curr_info_.entropy.tx_32x32_prob, vp9_prev_probs_.tx_32x32_prob);
        if (update_probs) {
            vp9_prev_probs_.tx_8x8_prob = vp9_curr_info_.entropy.tx_8x8_prob;
            vp9_prev_probs_.tx_16x16_prob = vp9_curr_info_.entropy.tx_16x16_prob;
            vp9_prev_probs_.tx_32x32_prob = vp9_curr_info_.entropy.tx_32x32_prob;
        }
    }

    WriteCoefProbUpdate(w, vp9_curr_info_.transform_mode,
                        vp9_curr_info_.entropy.coef_probs, vp9_prev_probs_.coef_probs);
    WriteProbArrayUpdate(w, vp9_curr_info_.entropy.skip_probs, vp9_prev_probs_.skip_probs);
    if (update_probs) {
        vp9_prev_probs_.coef_probs = vp9_curr_info_.entropy.coef_probs;
        vp9_prev_probs_.skip_probs = vp9_curr_info_.entropy.skip_probs;
    }

    if (!vp9_curr_info_.intra_only) {
        WriteProbArrayUpdateAligned4(w, vp9_curr_info_.entropy.inter_mode_prob,
                                     vp9_prev_probs_.inter_mode_prob);
        if (vp9_curr_info_.interp_filter == 4) {
            WriteProbArrayUpdate(w, vp9_curr_info_.entropy.switchable_interp_prob,
                                 vp9_prev_probs_.switchable_interp_prob);
            if (update_probs) {
                vp9_prev_probs_.switchable_interp_prob = vp9_curr_info_.entropy.switchable_interp_prob;
            }
        }
        WriteProbArrayUpdate(w, vp9_curr_info_.entropy.intra_inter_prob,
                             vp9_prev_probs_.intra_inter_prob);

        if ((vp9_curr_info_.ref_frame_sign_bias[1] & 1) != (vp9_curr_info_.ref_frame_sign_bias[2] & 1) ||
            (vp9_curr_info_.ref_frame_sign_bias[1] & 1) != (vp9_curr_info_.ref_frame_sign_bias[3] & 1)) {
            if (vp9_curr_info_.reference_mode >= 1) {
                w.Write(1, 1);
                w.Write(vp9_curr_info_.reference_mode == 2);
            } else {
                w.Write(0, 1);
            }
        }

        if (vp9_curr_info_.reference_mode == 2) {
            WriteProbArrayUpdate(w, vp9_curr_info_.entropy.comp_inter_prob,
                                 vp9_prev_probs_.comp_inter_prob);
            if (update_probs) vp9_prev_probs_.comp_inter_prob = vp9_curr_info_.entropy.comp_inter_prob;
        }
        if (vp9_curr_info_.reference_mode != 1) {
            WriteProbArrayUpdate(w, vp9_curr_info_.entropy.single_ref_prob,
                                 vp9_prev_probs_.single_ref_prob);
            if (update_probs) vp9_prev_probs_.single_ref_prob = vp9_curr_info_.entropy.single_ref_prob;
        }
        if (vp9_curr_info_.reference_mode != 0) {
            WriteProbArrayUpdate(w, vp9_curr_info_.entropy.comp_ref_prob,
                                 vp9_prev_probs_.comp_ref_prob);
            if (update_probs) vp9_prev_probs_.comp_ref_prob = vp9_curr_info_.entropy.comp_ref_prob;
        }

        WriteProbArrayUpdate(w, vp9_curr_info_.entropy.y_mode_prob, vp9_prev_probs_.y_mode_prob);
        WriteProbArrayUpdateAligned4(w, vp9_curr_info_.entropy.partition_prob,
                                     vp9_prev_probs_.partition_prob);

        for (size_t i = 0; i < 3u; ++i) {
            WriteMvProbUpdate(w, vp9_curr_info_.entropy.joints[i], vp9_prev_probs_.joints[i]);
        }
        if (update_probs) {
            vp9_prev_probs_.inter_mode_prob = vp9_curr_info_.entropy.inter_mode_prob;
            vp9_prev_probs_.intra_inter_prob = vp9_curr_info_.entropy.intra_inter_prob;
            vp9_prev_probs_.y_mode_prob = vp9_curr_info_.entropy.y_mode_prob;
            vp9_prev_probs_.partition_prob = vp9_curr_info_.entropy.partition_prob;
            vp9_prev_probs_.joints = vp9_curr_info_.entropy.joints;
        }

        for (size_t i = 0; i < 2u; ++i) {
            WriteMvProbUpdate(w, vp9_curr_info_.entropy.sign[i], vp9_prev_probs_.sign[i]);
            for (size_t j = 0; j < 10u; ++j) {
                const size_t idx = i * 10u + j;
                WriteMvProbUpdate(w, vp9_curr_info_.entropy.classes[idx], vp9_prev_probs_.classes[idx]);
            }
            WriteMvProbUpdate(w, vp9_curr_info_.entropy.class_0[i], vp9_prev_probs_.class_0[i]);
            for (size_t j = 0; j < 10u; ++j) {
                const size_t idx = i * 10u + j;
                WriteMvProbUpdate(w, vp9_curr_info_.entropy.prob_bits[idx], vp9_prev_probs_.prob_bits[idx]);
            }
        }

        for (size_t i = 0; i < 2u; ++i) {
            for (size_t j = 0; j < 2u; ++j) {
                for (size_t k = 0; k < 3u; ++k) {
                    const size_t idx = i * 6u + j * 3u + k;
                    WriteMvProbUpdate(w, vp9_curr_info_.entropy.class_0_fr[idx],
                                      vp9_prev_probs_.class_0_fr[idx]);
                }
            }
            for (size_t j = 0; j < 3u; ++j) {
                const size_t idx = i * 3u + j;
                WriteMvProbUpdate(w, vp9_curr_info_.entropy.fr[idx], vp9_prev_probs_.fr[idx]);
            }
        }

        if (vp9_curr_info_.allow_high_precision_mv) {
            for (size_t i = 0; i < 2u; ++i) {
                WriteMvProbUpdate(w, vp9_curr_info_.entropy.class_0_hp[i],
                                  vp9_prev_probs_.class_0_hp[i]);
                WriteMvProbUpdate(w, vp9_curr_info_.entropy.high_precision[i],
                                  vp9_prev_probs_.high_precision[i]);
            }
        }

        if (update_probs) {
            vp9_prev_probs_.sign = vp9_curr_info_.entropy.sign;
            vp9_prev_probs_.classes = vp9_curr_info_.entropy.classes;
            vp9_prev_probs_.class_0 = vp9_curr_info_.entropy.class_0;
            vp9_prev_probs_.prob_bits = vp9_curr_info_.entropy.prob_bits;
            vp9_prev_probs_.class_0_fr = vp9_curr_info_.entropy.class_0_fr;
            vp9_prev_probs_.fr = vp9_curr_info_.entropy.fr;
            vp9_prev_probs_.class_0_hp = vp9_curr_info_.entropy.class_0_hp;
            vp9_prev_probs_.high_precision = vp9_curr_info_.entropy.high_precision;
        }
    }
    w.End();
    return std::move(w.Bytes());
}

bool Host1xNvdec::ComposeVp9(std::vector<uint8_t>& out, FrameOffsets* out_offsets) {
    Vp9FrameContainer curr = PopVp9CurrentFrame();
    vp9_curr_info_ = curr.info;
    if (curr.bit_stream.empty()) {
        return false;
    }

    VpxBitStreamWriter uncomp = ComposeVp9UncompressedHeader();
    const std::vector<uint8_t> comp = ComposeVp9CompressedHeader();
    uncomp.WriteU(static_cast<uint32_t>(comp.size()), 16u);
    uncomp.Flush();
    const auto& uncomp_bytes = uncomp.Bytes();

    out.resize(uncomp_bytes.size() + comp.size() + curr.bit_stream.size());
    std::memcpy(out.data(), uncomp_bytes.data(), uncomp_bytes.size());
    std::memcpy(out.data() + uncomp_bytes.size(), comp.data(), comp.size());
    std::memcpy(out.data() + uncomp_bytes.size() + comp.size(),
                curr.bit_stream.data(), curr.bit_stream.size());

    out_offsets->hidden = !vp9_curr_info_.show_frame;
    out_offsets->interlaced = false;
    out_offsets->luma = RegAddr(NvdecRegIndex::kSurfaceLumaOffsetsBase + 3u);
    out_offsets->luma_bottom = 0ull;
    return true;
}

void Host1xNvdec::DecodePacket(const uint8_t* data, size_t size, const FrameOffsets& offsets) {
#if MARIACHII_HOST1X_HAS_FFMPEG
    if (av_ctx_ == nullptr || av_pkt_ == nullptr || frame_queue_ == nullptr) return;
    AVCodecContext* ctx = static_cast<AVCodecContext*>(av_ctx_);
    AVPacket* pkt = static_cast<AVPacket*>(av_pkt_);

    if (!offsets.hidden) {
        if (pending_offsets_.size() >= 64u) pending_offsets_.pop_front();
        pending_offsets_.push_back(offsets);
    }

    // Pad with AV_INPUT_BUFFER_PADDING_SIZE zero bytes required by FFmpeg SIMD parsers.
    std::vector<uint8_t> padded(size + AV_INPUT_BUFFER_PADDING_SIZE, 0u);
    std::memcpy(padded.data(), data, size);

    av_packet_unref(pkt);
    pkt->data = padded.data();
    pkt->size = static_cast<int>(size);
    pkt->pts = next_pts_;
    pkt->dts = next_pts_;
    ++next_pts_;

    const int send_ret = avcodec_send_packet(ctx, pkt);
    if (send_ret < 0 && send_ret != AVERROR_EOF && send_ret != AVERROR(EAGAIN)) {
        return;
    }

    for (;;) {
        AVFrame* fr = av_frame_alloc();
        if (fr == nullptr) break;
        const int r = avcodec_receive_frame(ctx, fr);
        if (r < 0) {
            av_frame_free(&fr);
            break;
        }

        FrameOffsets foff{};
        if (!pending_offsets_.empty()) {
            foff = pending_offsets_.front();
            pending_offsets_.pop_front();
        } else {
            foff = offsets;
        }

        auto wrapped = std::make_shared<Host1xFrame>();
        wrapped->width = static_cast<uint32_t>(std::max(fr->width, 0));
        wrapped->height = static_cast<uint32_t>(std::max(fr->height, 0));
        wrapped->av_pix_fmt = fr->format;
        wrapped->colorspace = static_cast<int>(fr->colorspace);
        wrapped->full_range = (fr->color_range == AVCOL_RANGE_JPEG ||
                               fr->format == AV_PIX_FMT_YUVJ420P ||
                               fr->format == AV_PIX_FMT_YUVJ422P ||
                               fr->format == AV_PIX_FMT_YUVJ444P);
        wrapped->interlaced = foff.interlaced;
        if (fr->format == AV_PIX_FMT_YUV420P || fr->format == AV_PIX_FMT_YUVJ420P) {
            wrapped->format = Host1xFrameFormat::Yuv420p;
        } else if (fr->format == AV_PIX_FMT_NV12) {
            wrapped->format = Host1xFrameFormat::Nv12;
        } else {
            wrapped->format = Host1xFrameFormat::OtherAvFrame;
        }
        for (int p = 0; p < 3; ++p) {
            wrapped->plane[p] = fr->data[p];
            wrapped->stride[p] = fr->linesize[p];
        }
        wrapped->av_frame = fr;

        if (foff.interlaced) {
            auto copy_ref = wrapped;
            frame_queue_->PushPresentOrder(ch_id_, foff.luma, std::move(wrapped));
            frame_queue_->PushPresentOrder(ch_id_, foff.luma_bottom, std::move(copy_ref));
        } else {
            frame_queue_->PushPresentOrder(ch_id_, foff.luma, std::move(wrapped));
        }

        if (decoded_counter_ != nullptr) {
            decoded_counter_->fetch_add(1u, std::memory_order_relaxed);
        }
    }
#else
    (void)data;
    (void)size;
    (void)offsets;
    (void)decoded_counter_;
#endif
}

} // namespace mariachii::video
