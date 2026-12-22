// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "platform/ps5/pad_state.h"
#include "ui/pad_map.h"

#include <atomic>
#include <cstdint>
#include <string>
#include <string_view>

namespace mariachii::ui {

class UiRenderer;

// Both applet modes count UTF-16 code units, even when returning a UTF-8 string.
std::string KeyboardUtf8(std::u16string_view text);
struct JardinKeyboard {
    enum class Action { None, Changed, Moved, Submit, Cancel, Confirm };
    enum class Prompt { Editing, Checking, Error, Confirm };
    enum class Shift { Off, Once, Locked };
    // In PadMap action order. B goes back and A selects.
    enum class Shortcut : uint8_t {
        Back, Select, Delete, Space, Previous, Next, Shift, Done, Options = 9,
        NewLine = 11, Up, Down, Left, Right, Cursor
    };

    static constexpr int ShiftKey = 40, PageKey = 41, SpaceKey = 42, DeleteKey = 43, DoneKey = 44;
    static constexpr int ReturnShortcut = -2;
    static constexpr int Pages = 4;
    std::u16string text, hint, message, submit_label;
    size_t cursor = 0;
    size_t minimum = 0, maximum = 500;
    size_t utf8_capacity = 0; // Includes the terminator. Zero for a UTF-16 reply.
    uint32_t disabled = 0;
    bool numeric = false, password = false, allow_cancel = true, allow_delete = true, allow_return = false;
    char16_t left_symbol = 0, right_symbol = 0;
    Prompt prompt = Prompt::Editing;
    bool confirm = true;
    Shift shift = Shift::Off;
    int page = 0, focus = 10, pressed = -1, bloom = -1;
    uint64_t opened_ns = 0, pressed_ns = 0, bloom_ns = 0, warning_ns = 0, page_ns = 0;

    void Bind(const PadMap& map);
    unsigned Source(Shortcut shortcut) const;
    void Open(uint64_t now);
    void SetText(std::u16string_view value, size_t pos);
    void SetCursor(size_t pos);
    void ShowPrompt(Prompt kind, std::u16string question = {});
    bool CanSubmit() const { return text.size() >= minimum && text.size() <= maximum; }
    bool Enabled(int key) const;
    char16_t Character(int key) const;
    Action Update(const platform::PadSample& pad, uint64_t now);
    static bool Released(const platform::PadSample& pad);

private:
    PadMap shortcuts_;
    bool ready_ = false;
    uint32_t previous_ = 0, repeat_ = 0;
    uint64_t next_repeat_ns_ = 0;
    void Navigate(int dx, int dy);
    Action Activate(int key, uint64_t now);
};

// The renderer copies a snapshot before recording. It never holds an applet
// lock while waiting for a Vulkan fence or touching the presentation queue.
class KeyboardSource {
public:
    bool Visible() const { return visible_.load(std::memory_order_acquire); }
    virtual bool Snapshot(JardinKeyboard& out) const = 0;
protected:
    ~KeyboardSource() = default;
    std::atomic<bool> visible_{false};
};

void DrawJardinKeyboard(UiRenderer& renderer, const JardinKeyboard& kb, uint64_t now, unsigned language);
} // namespace mariachii::ui
