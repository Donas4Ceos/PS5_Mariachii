// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "ui/ui_renderer.h"

namespace mariachii::ui {

// Display credits only. No browser or account integration on the console.
inline constexpr char kGitHubProfile[] = "github.com/mihawk-99";
inline constexpr char kXHandle[] = "@Mihawk9_9";
inline constexpr char kXMark[] = "x-mark.png";
inline constexpr char kFFmpegCredit[] = "© 2000–2026 the FFmpeg developers";

inline float XCreditWidth(const UiRenderer& renderer, float size) {
    return size * 2.f + renderer.MeasureText(kXHandle, size, true);
}

inline void DrawXCredit(UiRenderer& renderer, float x, float cy, float size, Color ink) {
    const float side = size * 1.45f;
    renderer.DrawImage(UiRenderer::kXMarkTexId, x, cy - side * .5f, side, side, 0, ink);
    renderer.DrawText(x + size * 2, cy - size * .704f, kXHandle, size, ink, true);
}

} // namespace mariachii::ui
