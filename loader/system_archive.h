// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "loader/virtual_romfs.h"

#include <cstdint>
#include <memory>

namespace mariachii::loader {

// Clean-room synthetic system data archive builder (no external firmware dumps).
// Normalizes Switch 2 (0x04...) system data IDs to their canonical 0x01... IDs.
// Returns a mounted empty VirtualRomFs for unrecognized 0x01/0x04...08xx system data IDs,
// and nullptr for non-system data IDs.
std::unique_ptr<VirtualRomFs> SynthesizeSystemArchive(uint64_t data_id);

} // namespace mariachii::loader
