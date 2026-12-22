// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/vk_context.h"
#include "memory/guest_memory.h"
#include "ui/config.h"
#include "ui/frontend.h"
#include "ui/ui_renderer.h"

namespace mariachii {

// Boots a real Switch / Switch 2 ExeFS (rtld + main + subsdk* + sdk) on PS5 Pro,
// driving the animated Game Loader on the shared VkContext/UiRenderer and wiring
// live settings + the GPU-composited Performance Overlay into gameplay.
bool RunLiveTitleBringUp(memory::GuestMemory& mem, const char* title_name, const char* exefs_dir,
                         gpu::VkContext* shared_vk_ctx = nullptr,
                         ui::UiRenderer* ui_ren = nullptr,
                         const ui::MariachiiConfig* ui_cfg = nullptr,
                         const ui::LaunchSelection* launch_sel = nullptr,
                         bool* out_return_to_menu = nullptr, uint64_t* out_played_id = nullptr,
                         ui::LibraryIssue* out_issue = nullptr,
                         bool* out_soft_restart = nullptr);

} // namespace mariachii
