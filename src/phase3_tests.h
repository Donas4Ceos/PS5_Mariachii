// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

namespace mariachii {

// Runs Phase 3 PS5-native GPU prototype verification & benchmarks:
// 1. VK_EXT_descriptor_buffer + VK_KHR_dynamic_rendering + UBO Bump Ring
// 2. 1-thread primary CB vs 4-worker CCX-1 parallel Secondary-CB (Workload-A-scale 2,500 draws / 12 passes)
// 3. Real .lxtrace stream parser & replay if a trace exists on /data
bool RunPhase3GpuPrototype();

} // namespace mariachii
