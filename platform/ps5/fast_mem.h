// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

namespace mariachii::platform {

// Verifies AVX2 memcmp correctness across alignments/sizes and reports throughput.
bool FastMemSelfCheck();

} // namespace mariachii::platform
