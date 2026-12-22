// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

namespace mariachii::platform {

// Verifies CLOCK_MONOTONIC and CLOCK_REALTIME accuracy, monotonicity, and rdtsc latency.
// Returns true if all checks pass.
bool ClockSelfCheck();

} // namespace mariachii::platform
