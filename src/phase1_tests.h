// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "memory/guest_memory.h"

namespace mariachii {

// Runs all Phase 1 verification checks & benchmarks (shared-cache A64 JIT, NEON/FMA,
// inline CNTVCT_EL0, 4-core CCX-0 execution, and lock-free WaitForAddress/SignalToAddress SVCs).
bool RunPhase1Tests(memory::GuestMemory& mem);

} // namespace mariachii
