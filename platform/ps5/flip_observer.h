// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstdint>

namespace mariachii::platform {

#ifdef MARIACHII_HOST_BUILD
inline void SetFlipCadence(uint32_t, uint32_t) {}
inline void UpdateFlipDivisor(uint32_t) {}
inline void StartFlipObserver() {}
inline void StopFlipObserver() {}
inline void ExpectFlip(uint64_t, uint32_t) {}
inline void CancelFlip(uint64_t, uint32_t) {}
inline bool GetLastHardwareVblank(uint64_t*, uint64_t*) { return false; }
#else
void SetFlipCadence(uint32_t refresh_millihz, uint32_t divisor);
void UpdateFlipDivisor(uint32_t divisor);
void StartFlipObserver();
void StopFlipObserver();
void ExpectFlip(uint64_t seq, uint32_t image);
void CancelFlip(uint64_t seq, uint32_t image);
bool GetLastHardwareVblank(uint64_t* out_vblank_ns, uint64_t* out_period_ns);
#endif

} // namespace mariachii::platform
