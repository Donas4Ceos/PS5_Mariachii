// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "platform/ps5/video_out.h"

namespace mariachii::platform {

bool VideoOut::Init() {
    initialized_ = false;
    return false;
}

void VideoOut::Shutdown() {
    initialized_ = false;
}

bool VideoOut::PresentLinearRgba(const uint32_t*, uint32_t, uint32_t) {
    return false;
}

} // namespace mariachii::platform
