// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: MIT
#pragma once

// No browser, allocation, filesystem, or renderer dependencies.
namespace mariachii::ui::browse {
constexpr int Clamp(int x, int lo, int hi) {
    return x < lo ? lo : x > hi ? hi : x;
}

constexpr int Step(int index, int delta, int count) {
    if (count <= 0) return -1;
    return ((index % count + delta % count) % count + count) % count;
}

constexpr int Move(int index, int dx, int dy, int count, int columns) {
    if (count <= 0 || columns <= 0) return -1;
    if (dx != 0) return Step(index, dx, count);
    if (dy == 0 || (dy < 0 && index < columns)) return index;
    if (dy > 0 && (index / columns + 1) * columns >= count) return index;
    return Clamp(index + dy * columns, 0, count - 1);
}

// Scroll the least possible distance and keep the current tile fully in view.
constexpr int FirstVisible(int index, int first, int count, int visible) {
    if (count <= visible || visible < 1) return 0;
    return Clamp(Clamp(first, index - visible + 1, index), 0, count - visible);
}
} // namespace mariachii::ui::browse
