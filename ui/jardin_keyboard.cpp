// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "ui/jardin_keyboard.h"

#include <algorithm>
#include <utility>

namespace mariachii::ui {
namespace {
constexpr std::u16string_view kLower[]{
    u"1234567890qwertyuiopasdfghjkl@zxcvbnm,.-",
    u"1234567890!@#$%^&*()-_=+[]{};:'\"/\\?<>|~\x60",
    u"àáâäãåæçèéêëìíîïñòóôõöøœßùúûüýÿąćęłńśźż€",
    u"йцукенгшщзхфывапролджэячсмитьбюъё.,-!?:;"};
constexpr std::u16string_view kUpper[]{
    u"1234567890QWERTYUIOPASDFGHJKL@ZXCVBNM,.-",
    kLower[1],
    u"ÀÁÂÄÃÅÆÇÈÉÊËÌÍÎÏÑÒÓÔÕÖØŒẞÙÚÛÜÝŸĄĆĘŁŃŚŹŻ€",
    u"ЙЦУКЕНГШЩЗХФЫВАПРОЛДЖЭЯЧСМИТЬБЮЪЁ.,-!?:;"};
static_assert([] {
    for (int p = 0; p < JardinKeyboard::Pages; ++p)
        if (kLower[p].size() != 40 || kUpper[p].size() != 40) return false;
    return true;
}());

constexpr bool High(char16_t c) { return c >= 0xd800 && c <= 0xdbff; }
constexpr bool Low(char16_t c) { return c >= 0xdc00 && c <= 0xdfff; }
constexpr size_t Bytes(uint32_t c) { return c < 128 ? 1 : c < 2048 ? 2 : c < 65536 ? 3 : 4; }
uint32_t Next(std::u16string_view s, size_t& pos) {
    const char16_t c = s[pos++];
    if (High(c) && pos < s.size() && Low(s[pos]))
        return 0x10000 + ((c - 0xd800u) << 10) + s[pos++] - 0xdc00u;
    return High(c) || Low(c) ? 0xfffd : c;
}

using Shortcut = JardinKeyboard::Shortcut;
constexpr uint32_t Bit(Shortcut action) {
    return 1u << PadMap::guest_bits[static_cast<unsigned>(action)];
}
constexpr uint32_t kLeft = Bit(Shortcut::Left), kRight = Bit(Shortcut::Right);
constexpr uint32_t kUp = Bit(Shortcut::Up), kDown = Bit(Shortcut::Down);
constexpr uint32_t kCaretLeft = 1u << 27, kCaretRight = 1u << 28;
constexpr uint32_t kSelect = Bit(Shortcut::Select), kCancel = Bit(Shortcut::Back);
constexpr uint32_t kDelete = Bit(Shortcut::Delete), kSpace = Bit(Shortcut::Space);
constexpr uint32_t kPrevious = Bit(Shortcut::Previous), kNext = Bit(Shortcut::Next);
constexpr uint32_t kSubmit = Bit(Shortcut::Done) | Bit(Shortcut::Options);
constexpr uint32_t kRepeat = kLeft | kRight | kUp | kDown | kCaretLeft | kCaretRight | kDelete;

uint32_t Buttons(const platform::PadSample& pad, const PadMap& shortcuts = {}) {
    // A directional button may select or cancel. Stick movement always navigates.
    uint32_t b = static_cast<uint32_t>(shortcuts.GuestButtons(pad.buttons, pad.l2, pad.r2));
    if (pad.left_x < 56) b |= kLeft;
    if (pad.left_x > 200) b |= kRight;
    if (pad.left_y < 56) b |= kUp;
    if (pad.left_y > 200) b |= kDown;
    if (pad.right_x < 56) b |= kCaretLeft;
    if (pad.right_x > 200) b |= kCaretRight;
    return b;
}

bool Allowed(char16_t c, uint32_t mask) {
    if (!c || High(c) || Low(c)) return false;
    if ((mask & 0x80) && !((c >= u'A' && c <= u'Z' && c != u'I' && c != u'O' && c != u'Z')
                           || (c >= u'0' && c <= u'9'))) return false;
    if (c >= u'0' && c <= u'9') return !(mask & 0x40);
    switch (c) {
    case u' ': return !(mask & 0x02);
    case u'@': return !(mask & 0x104);
    case u'%': return !(mask & 0x108);
    case u'/': return !(mask & 0x10);
    case u'\\': return !(mask & 0x120);
    default: return true;
    }
}
} // namespace

// Adapted from Donas4Ceos' keyboard encoding in PR #17. Validate pairs before
// conversion so a truncated transfer buffer cannot produce malformed UTF-8.
std::string KeyboardUtf8(std::u16string_view text) {
    std::string out;
    out.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        uint32_t c = Next(text, i);
        const size_t n = Bytes(c);
        if (n == 1) {
            out.push_back(static_cast<char>(c));
        } else {
            char b[4];
            for (size_t k = n - 1; k > 0; --k, c >>= 6) b[k] = static_cast<char>(0x80 | (c & 63));
            b[0] = static_cast<char>((0xf00u >> n) | c);
            out.append(b, n);
        }
    }
    return out;
}

void JardinKeyboard::SetCursor(size_t pos) {
    cursor = std::min(pos, text.size());
    if (cursor && cursor < text.size() && Low(text[cursor])) --cursor;
}

void JardinKeyboard::SetText(std::u16string_view value, size_t pos) {
    std::u16string clean;
    size_t bytes = 0;
    for (size_t i = 0; i < value.size() && value[i];) {
        const size_t begin = i;
        const uint32_t c = Next(value, i);
        bytes += Bytes(c);
        if (i > maximum || (utf8_capacity && bytes >= utf8_capacity)) break;
        if (c <= 0xffff) clean.push_back(static_cast<char16_t>(c));
        else clean.append(value.substr(begin, 2));
    }
    text = std::move(clean);
    SetCursor(pos);
}

void JardinKeyboard::Bind(const PadMap& map) {
    // Only A and B follow gameplay. Assign swaps any displaced shortcuts
    // onto the freed buttons, keeping every action reachable exactly once.
    shortcuts_ = {};
    for (const auto action : {Shortcut::Select, Shortcut::Back}) {
        const auto slot = static_cast<unsigned>(action);
        shortcuts_.Assign(map.Source(slot), slot);
    }
}

unsigned JardinKeyboard::Source(Shortcut shortcut) const {
    const auto slot = static_cast<unsigned>(shortcut);
    return shortcut == Shortcut::Cursor ? slot : shortcuts_.Source(slot);
}

void JardinKeyboard::Open(uint64_t now) {
    opened_ns = now;
    page = 0;
    focus = numeric ? 0 : 10;
    shift = Shift::Off;
    pressed = bloom = -1;
    pressed_ns = bloom_ns = warning_ns = page_ns = 0;
    ShowPrompt(Prompt::Editing);
}

void JardinKeyboard::ShowPrompt(Prompt kind, std::u16string question) {
    prompt = kind;
    message = std::move(question);
    confirm = true;
    ready_ = false;
    previous_ = repeat_ = 0;
}

char16_t JardinKeyboard::Character(int key) const {
    if (key == SpaceKey) return u' ';
    if (key < 0 || key >= ShiftKey) return 0;
    if (numeric) {
        if (key == 9) return left_symbol;
        if (key == 11) return right_symbol;
        return key < 9 ? static_cast<char16_t>(u'1' + key) : key == 10 ? u'0' : 0;
    }
    return ((shift == Shift::Off && !(disabled & 0x80)) ? kLower : kUpper)[page][key];
}

bool JardinKeyboard::Enabled(int key) const {
    if (key == DoneKey) return CanSubmit();
    if (key == DeleteKey) return allow_delete && cursor > 0;
    if (key == ShiftKey || key == PageKey) return !numeric && !(disabled & 0x80);
    if (key == SpaceKey && numeric) return false;
    return Allowed(Character(key), disabled);
}

void JardinKeyboard::Navigate(int dx, int dy) {
    const int cols = numeric ? 3 : 10, first = numeric ? DeleteKey : ShiftKey;
    int row = focus >= ShiftKey ? 4 : focus / cols;
    int col = row == 4 ? focus - first : focus % cols;
    if (dy) {
        const int next = (row + dy + 5) % 5;
        if (row == 4) {
            constexpr int centres[]{0, 2, 5, 7, 9};
            col = numeric ? col * 2 : centres[col];
        } else if (next == 4) {
            constexpr int groups[]{0, 0, 1, 2, 2, 2, 2, 3, 4, 4};
            col = numeric ? (col == 2 ? 1 : 0) : groups[col];
        }
        row = next;
    }
    const int width = row == 4 ? DoneKey - first + 1 : cols;
    col = (col + dx + width) % width;
    if (numeric && row == 3 && !Character(9 + col)) {
        if (!dx) col = 1;
        else for (int n = 0; n < 2 && !Character(9 + col); ++n) col = (col + dx + 3) % 3;
    }
    focus = (row == 4 ? first : row * cols) + col;
}

JardinKeyboard::Action JardinKeyboard::Activate(int key, uint64_t now) {
    const bool newline = key == ReturnShortcut;
    if (newline ? (!allow_return || numeric || (disabled & 0x80)) : !Enabled(key)) {
        warning_ns = now;
        return Action::None;
    }
    pressed = key;
    pressed_ns = now;
    warning_ns = 0;
    if (key == DoneKey) return Action::Submit;
    if (key == ShiftKey) {
        shift = shift == Shift::Off ? Shift::Once : shift == Shift::Once ? Shift::Locked : Shift::Off;
        return Action::None;
    }
    if (key == PageKey) {
        page = (page + 1) % Pages;
        page_ns = now;
        return Action::None;
    }
    if (key == DeleteKey) {
        const auto end = cursor;
        SetCursor(cursor - 1);
        text.erase(cursor, end - cursor);
        return Action::Changed;
    }
    const char16_t ch = newline ? u'\n' : Character(key);
    if (text.size() >= maximum || (utf8_capacity && KeyboardUtf8(text).size() + Bytes(ch) >= utf8_capacity)) {
        warning_ns = now;
        return Action::None;
    }
    text.insert(cursor++, 1, ch);
    if (key >= 0 && key < ShiftKey && shift == Shift::Once && kLower[page][key] != kUpper[page][key])
        shift = Shift::Off;
    bloom = key;
    bloom_ns = now;
    return Action::Changed;
}

bool JardinKeyboard::Released(const platform::PadSample& pad) {
    return Buttons(pad) == 0;
}

JardinKeyboard::Action JardinKeyboard::Update(const platform::PadSample& pad, uint64_t now) {
    const uint32_t held = Buttons(pad, shortcuts_);
    if (!ready_) {
        ready_ = !held; // opening the applet or a prompt must not activate the first key
        return Action::None;
    }
    uint32_t down = held & ~previous_;
    previous_ = held;
    const uint32_t repeating = held & kRepeat;
    if (repeating != repeat_) {
        repeat_ = repeating;
        next_repeat_ns_ = now + 400'000'000;
    } else if (repeat_ && now >= next_repeat_ns_) {
        down |= repeat_;
        next_repeat_ns_ = now + 140'000'000;
    }
    if (!down || prompt == Prompt::Checking) return Action::None;
    if (prompt != Prompt::Editing) {
        if (prompt == Prompt::Confirm && (down & (kLeft | kRight))) confirm = !confirm;
        if (down & kCancel) ShowPrompt(Prompt::Editing);
        else if (down & (kSelect | kSubmit)) {
            if (prompt == Prompt::Confirm && confirm) return Action::Confirm;
            ShowPrompt(Prompt::Editing);
        }
        return Action::None;
    }
    if (down & kCancel) {
        if (allow_cancel) return Action::Cancel;
        warning_ns = now;
    } else if (down & kSubmit) return Activate(DoneKey, now);
    else if (down & kDelete) return Activate(DeleteKey, now);
    else if (down & kSpace) return Activate(SpaceKey, now);
    else if (down & Bit(Shortcut::Shift)) return Activate(ShiftKey, now);
    else if (down & Bit(Shortcut::NewLine)) return Activate(ReturnShortcut, now);
    else if (down & (kPrevious | kNext)) {
        if (Enabled(PageKey)) {
            page = (page + ((down & kNext) ? 1 : Pages - 1)) % Pages;
            page_ns = now;
        }
    } else if (down & (kCaretLeft | kCaretRight)) {
        const auto before = cursor;
        if ((down & kCaretLeft) && cursor) SetCursor(cursor - 1);
        if ((down & kCaretRight) && cursor < text.size()) cursor += High(text[cursor]) ? 2 : 1;
        if (before != cursor) return Action::Moved;
    } else if (down & (kLeft | kRight)) Navigate(down & kLeft ? -1 : 1, 0);
    else if (down & (kUp | kDown)) Navigate(0, down & kUp ? -1 : 1);
    else if (down & kSelect) return Activate(focus, now);
    return Action::None;
}
} // namespace mariachii::ui
