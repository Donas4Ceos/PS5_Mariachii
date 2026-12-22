// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// Full-screen applet parsing and result handling adapted from Donas4Ceos,
// PS5_Mariachii PR #17 (896a2f5). Wire format reference: switchbrew/libnx swkbd.
#include "kernel/software_keyboard.h"

#include <algorithm>
#include <cstring>
#include <deque>
#include <span>

namespace mariachii::kernel {
namespace {
using Bytes = std::span<const uint8_t>;
using Buffer = std::vector<uint8_t>;
using Keypad = ui::JardinKeyboard;
constexpr size_t kTextBytes = 0x7d4, kInlineWideBytes = 0x3ec;
constexpr uint32_t kEmpty = 0x480;
constexpr size_t kMaxReplies = 256;

struct Lock {
    pthread_mutex_t& mutex;
    explicit Lock(pthread_mutex_t& m) : mutex(m) { pthread_mutex_lock(&mutex); }
    ~Lock() { pthread_mutex_unlock(&mutex); }
};

template<class T = uint32_t>
T Read(Bytes b, size_t offset) {
    T v{};
    if (offset <= b.size() && b.size() - offset >= sizeof(T))
        std::memcpy(&v, b.data() + offset, sizeof(T));
    return v;
}

void Put(Buffer& b, size_t offset, uint32_t word) {
    std::memcpy(b.data() + offset, &word, sizeof(word));
}

std::u16string ReadText(Bytes b, size_t offset, size_t units) {
    if (offset >= b.size()) return {};
    units = std::min(units, (b.size() - offset) / 2);
    std::u16string s(units, 0);
    std::memcpy(s.data(), b.data() + offset, units * 2);
    s.resize(std::min(s.find(u'\0'), units));
    return s;
}

std::u16string ReadMessage(Bytes bytes, bool utf8) {
    if (!utf8) return ReadText(bytes, 0, kTextBytes / 2);
    std::u16string out;
    for (size_t i = 0; i < bytes.size() && bytes[i];) {
        uint32_t c = bytes[i++];
        if (c >= 0x80) {
            const unsigned n = c < 0xc2 || c > 0xf4 ? 0 : c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3;
            c &= 0x3fu >> n;
            unsigned k = 0;
            while (k < n && i < bytes.size() && (bytes[i] & 0xc0) == 0x80) {
                c = (c << 6) | (bytes[i++] & 63);
                ++k;
            }
            if (!n || k != n || (n == 2 && c < 0x800) || (n == 3 && c < 0x10000) ||
                (c >= 0xd800 && c <= 0xdfff) || c > 0x10ffff) c = 0xfffd;
        }
        if (c >= 0x10000) {
            c -= 0x10000;
            out.push_back(static_cast<char16_t>(0xd800 + (c >> 10)));
            c = 0xdc00 + (c & 1023);
        }
        out.push_back(static_cast<char16_t>(c));
    }
    return out;
}

void SetLimits(Keypad& kb, Bytes b, size_t offset, bool utf8, bool is_inline) {
    const auto max = Read<int32_t>(b, offset);
    const auto min = Read<int32_t>(b, offset + 4);
    const size_t capacity = is_inline ? 500 : kTextBytes / 2 - 1;
    kb.maximum = max <= 0 ? 500 : std::min<size_t>(max, capacity);
    kb.minimum = min <= 0 ? 0 : std::min<size_t>(min, kb.maximum);
    kb.utf8_capacity = utf8 ? kTextBytes : 0;
}

void SetKeys(Keypad& kb, Bytes b) {
    kb.numeric = Read(b, 0) == 1;
    kb.submit_label = ReadText(b, 4, 9);
    kb.left_symbol = Read<char16_t>(b, 0x16);
    kb.right_symbol = Read<char16_t>(b, 0x18);
    kb.disabled = Read(b, 0x1c);
}

enum State : uint32_t { Inactive, Hidden, Appearing, Shown, Disappearing };
enum Reply : uint32_t {
    Initialized = 0, Status = 1, Changed = 2, Moved = 3, Enter = 5, Cancel = 6,
    Changed8 = 7, Moved8 = 8, Enter8 = 9, UnsetDictionary = 10, ReleasedWords = 11,
    UnsetDictionaries = 12, ChangedV2 = 13, MovedV2 = 14, Changed8V2 = 15, Moved8V2 = 16
};
} // namespace

struct SoftwareKeyboard::Session {
    explicit Session(uint32_t mode, Events ev) : is_inline(mode == 1 || mode == 3), events(ev) {}
    bool is_inline, started = false, completed = false;
    bool utf8 = false, check = false, changed_v2 = false, moved_v2 = false;
    State state = Inactive;
    Events events;
    Keypad kb;
    std::vector<Storage> inputs;
    std::deque<Storage> replies;
    Storage output;

    void Signal(uint32_t event) const {
        if (events.signal && event) events.signal(events.context, event);
    }
    void Clear(uint32_t event) const {
        if (events.clear && event) events.clear(events.context, event);
    }
    void Queue(Storage data) {
        replies.push_back(std::move(data));
        Signal(events.interactive);
    }
    void ReplyState(Reply type = Status) {
        auto data = std::make_shared<Buffer>(type == Initialized ? 9 : 8);
        Put(*data, 0, state);
        Put(*data, 4, type);
        Queue(std::move(data));
    }
    void Transition(State next) {
        state = next;
        ReplyState();
    }

    // All reply buffers are value-initialized. SetText and Activate enforce both
    // the code-unit budget and space for the terminator before any text is shown.
    size_t WriteText(Buffer& dest, size_t offset) const {
        if (utf8) {
            const std::string s = ui::KeyboardUtf8(kb.text);
            std::memcpy(dest.data() + offset, s.data(), s.size());
            return s.size() + 1;
        }
        std::memcpy(dest.data() + offset, kb.text.data(), kb.text.size() * 2);
        return (kb.text.size() + 1) * 2;
    }

    void ReplyText(Keypad::Action action) {
        const bool changed = action == Keypad::Action::Changed;
        const bool moved = action == Keypad::Action::Moved;
        const bool v2 = (changed && changed_v2) || (moved && moved_v2);
        const auto type = changed ? (utf8 ? (v2 ? Changed8V2 : Changed8) : (v2 ? ChangedV2 : Changed))
                        : moved   ? (utf8 ? (v2 ? Moved8V2 : Moved8) : (v2 ? MovedV2 : Moved))
                                  : (utf8 ? Enter8 : Enter);
        const size_t end = 8 + (utf8 ? kTextBytes : kInlineWideBytes);
        auto data = std::make_shared<Buffer>(end + (changed ? 16 : moved ? 8 : 4) + (v2 ? 1 : 0));
        Put(*data, 0, state);
        Put(*data, 4, type);
        WriteText(*data, 8);
        Put(*data, end, static_cast<uint32_t>(kb.text.size()));
        if (changed) {
            Put(*data, end + 4, UINT32_MAX); // no composing dictionary word
            Put(*data, end + 8, UINT32_MAX);
        }
        if (changed || moved) Put(*data, end + (changed ? 12 : 4), static_cast<uint32_t>(kb.cursor));
        Queue(std::move(data));
    }

    void Finish(bool accepted) {
        if (completed) return;
        state = Inactive;
        completed = true;
        replies.clear();
        Clear(events.interactive);
        if (!is_inline) {
            output = std::make_shared<Buffer>(4 + kTextBytes);
            if (accepted) WriteText(*output, 4);
            else Put(*output, 0, 1);
            Signal(events.output);
            if (events.focus_sent) events.focus_sent->store(false, std::memory_order_release);
            Signal(0x50000);
        }
        Signal(events.state);
        kb = {};
        inputs.clear();
    }

    bool ParseFullScreen() {
        if (inputs.size() < 2 || !inputs[1]) return false;
        const Bytes d(*inputs[1]);
        const bool nx2 = d.size() == 0x530;
        if (!nx2 && d.size() < 0x3d4) return false;
        SetKeys(kb, d);
        kb.hint = ReadText(d, 0x24, 65);
        if (kb.hint.empty()) kb.hint = ReadText(d, 0xa6, 129);
        if (kb.hint.empty()) kb.hint = ReadText(d, 0x1a8, 257);
        utf8 = d[nx2 ? 0x3aa : 0x3bd] != 0;
        check = d[nx2 ? 0x48d : 0x3d0] != 0;
        const size_t no_cancel = nx2 ? 0x48e : 0x4b5;
        kb.allow_cancel = d.size() <= no_cancel || !d[no_cancel];
        kb.password = Read(d, 0x3b4) == 1;
        kb.allow_return = !nx2 && d[0x3bc];
        SetLimits(kb, d, 0x3ac, utf8, false);
        const size_t offset = Read(d, nx2 ? 0x3bc : 0x3c0);
        const size_t length = Read(d, nx2 ? 0x3c0 : 0x3c4);
        if (inputs.size() >= 3 && inputs[2] && offset <= inputs[2]->size() &&
            length <= (inputs[2]->size() - offset) / 2) {
            // Include the next unit when truncating so an astral character
            // straddling the limit is dropped whole instead of becoming U+FFFD.
            const size_t units = std::min(length, kb.maximum + 1);
            kb.SetText(ReadText(*inputs[2], offset, units), Read(d, 0x20) == 1 ? length : 0);
        }
        return true;
    }

    void Start(uint64_t now) {
        if (started || completed) return;
        started = true;
        if (!is_inline) {
            if (!ParseFullScreen()) return Finish(false);
            kb.Open(now);
            state = Shown;
        }
        inputs.clear();
    }

    void Verdict(Bytes d) {
        if (kb.prompt != Keypad::Prompt::Checking || !replies.empty() || d.size() < 4) return;
        const auto code = Read(d, 0);
        if (code == 0) return Finish(true);
        if (code == 1 || code == 2) {
            const auto message = d.subspan(4, std::min(d.size() - 4, kTextBytes));
            kb.ShowPrompt(code == 1 ? Keypad::Prompt::Error : Keypad::Prompt::Confirm,
                          ReadMessage(message, utf8));
        } else {
            kb.ShowPrompt(Keypad::Prompt::Editing);
        }
    }

    void Hide() {
        Transition(Disappearing);
        Transition(Hidden);
    }

    void Calc(Bytes d, uint64_t now) {
        const auto size = Read<uint16_t>(d, 4);
        if (size > d.size() || (size != 0x4a0 && size != 0x4e8)) return;
        const bool modern = size == 0x4e8;
        const size_t appear = modern ? 0x18 : 0x20;
        const size_t text = modern ? 0x90 : 0x68;
        const size_t cursor = modern ? 0x8c : 0x1c;
        const auto flags = Read<uint64_t>(d, 8);
        if (flags & 0x20) utf8 = d[text + 0x3f4] != 0;
        kb.utf8_capacity = utf8 ? kTextBytes : 0;
        if (flags & 0x8000) kb.allow_delete = d[text + 0x3f6] != 0;
        if (flags & 0x40) ReplyState(UnsetDictionary);
        if (flags & 0x400) ReplyState(ReleasedWords);
        if ((flags & 1) && state == Inactive) {
            Transition(Hidden);
            ReplyState(Initialized);
        }
        if (flags & 4) {
            SetKeys(kb, d.subspan(appear));
            SetLimits(kb, d, appear + 0x20, utf8, true);
            kb.allow_cancel = !d[appear + 0x1b];
            kb.allow_return = d[appear + 0x28] != 0;
        }
        const size_t old_size = kb.text.size();
        if (flags & 8) kb.SetText(ReadText(d, text, 0x1fa), SIZE_MAX);
        else if (flags & 4) kb.SetText(kb.text, kb.cursor);
        if (flags & 0x10) kb.SetCursor(Read(d, cursor));
        if (flags & 0x80) {
            if (state == Shown) Hide();
            return;
        }
        if (flags & 4) {
            if (state != Shown) Transition(Appearing);
            kb.Open(now);
            Transition(Shown);
        }
        if ((flags & 8) || old_size != kb.text.size()) ReplyText(Keypad::Action::Changed);
        else if (flags & 0x10) ReplyText(Keypad::Action::Moved);
    }

    void Interactive(Bytes d, uint64_t now) {
        if (!started || completed || d.size() < 4) return;
        if (!is_inline) return Verdict(d);
        switch (Read(d, 0)) {
        case 4: Finish(false); break;
        case 10: Calc(d.subspan(4), now); break;
        case 12: ReplyState(UnsetDictionaries); break;
        case 13: changed_v2 = d.size() > 4 && d[4]; break;
        case 14: moved_v2 = d.size() > 4 && d[4]; break;
        default: break;
        }
    }

    void Input(const platform::PadSample& pad, uint64_t now) {
        if (state != Shown || replies.size() > kMaxReplies - 4) return;
        const auto action = kb.Update(pad, now);
        if (action == Keypad::Action::None) return;
        if (is_inline) {
            if (action == Keypad::Action::Cancel) ReplyState(Cancel);
            else ReplyText(action);
            if (action == Keypad::Action::Cancel || action == Keypad::Action::Submit) Hide();
        } else if (action == Keypad::Action::Submit && check) {
            auto data = std::make_shared<Buffer>(8 + kTextBytes);
            const uint64_t size = WriteText(*data, 8);
            std::memcpy(data->data(), &size, sizeof(size));
            kb.ShowPrompt(Keypad::Prompt::Checking);
            Queue(std::move(data));
        } else if (action == Keypad::Action::Submit || action == Keypad::Action::Confirm) {
            Finish(true);
        } else if (action == Keypad::Action::Cancel) Finish(false);
    }
};

SoftwareKeyboard::SoftwareKeyboard() {
    pthread_mutexattr_t attr;
    pthread_mutexattr_init(&attr);
    pthread_mutexattr_setprotocol(&attr, PTHREAD_PRIO_INHERIT);
    pthread_mutex_init(&mutex_, &attr);
    pthread_mutexattr_destroy(&attr);
}

SoftwareKeyboard::~SoftwareKeyboard() {
    pthread_mutex_destroy(&mutex_);
}

SoftwareKeyboard::Channel SoftwareKeyboard::Create(uint32_t mode, Events events, const ui::PadMap& buttons) {
    auto session = std::make_shared<Session>(mode, events);
    session->kb.Bind(buttons);
    return session;
}

void SoftwareKeyboard::Publish(const Channel& channel) {
    if (channel->state == Shown) {
        active_ = channel;
        visible_.store(true, std::memory_order_release);
    } else if (channel == active_) {
        wait_release_.store(true, std::memory_order_release);
        visible_.store(false, std::memory_order_release);
        active_.reset();
    }
}

SoftwareKeyboard::Response SoftwareKeyboard::Command(const Channel& channel, uint32_t command,
                                                     const Storage& input, uint64_t now) {
    Lock lock(mutex_);
    auto& s = *channel;
    Response out{};
    switch (command) {
    case 1: out.value = s.completed; break;
    case 10:
        if (!s.is_inline && active_ && active_ != channel) s.Finish(false);
        else s.Start(now);
        break;
    case 20:
    case 25: s.Finish(false); break;
    case 30: // GetResult is a query, never an implicit exit.
        if (!s.completed) out.result = kEmpty;
        break;
    case 100:
        if (!s.started && !s.completed && input && s.inputs.size() < 3) s.inputs.push_back(input);
        break;
    case 101:
        if (!s.output) out.result = kEmpty;
        else {
            out.storage = std::move(s.output);
            s.Clear(s.events.output);
        }
        break;
    case 103:
        if (!input) break;
        if (s.is_inline && Read(*input, 0) != 4 &&
            (s.replies.size() > kMaxReplies - 8 ||
             (active_ && active_ != channel && Read(*input, 0) == 10 && (Read(*input, 12) & 4)))) {
            out.result = kEmpty;
            break;
        }
        s.Interactive(*input, now);
        break;
    case 104:
        if (s.replies.empty()) out.result = kEmpty;
        else {
            out.storage = std::move(s.replies.front());
            s.replies.pop_front();
            if (s.replies.empty()) s.Clear(s.events.interactive);
            else s.Signal(s.events.interactive);
        }
        break;
    }
    Publish(channel);
    return out;
}

void SoftwareKeyboard::Close(const Channel& channel) {
    Lock lock(mutex_);
    channel->state = Inactive;
    Publish(channel);
}

void SoftwareKeyboard::Reset() {
    Lock lock(mutex_);
    active_.reset();
    visible_.store(false, std::memory_order_release);
    wait_release_.store(false, std::memory_order_release);
}

bool SoftwareKeyboard::Snapshot(ui::JardinKeyboard& out) const {
    Lock lock(mutex_);
    if (!active_) return false;
    out = active_->kb;
    if (out.password) out.text.assign(out.text.size(), u'*');
    return true;
}

bool SoftwareKeyboard::Capture(const platform::PadSample& pad, uint64_t now) {
    if (!Visible() && !wait_release_.load(std::memory_order_acquire)) return false;
    Lock lock(mutex_);
    if (active_) {
        const auto channel = active_;
        channel->Input(pad, now);
        Publish(channel);
    } else if (Keypad::Released(pad)) {
        wait_release_.store(false, std::memory_order_release);
    }
    return true;
}
} // namespace mariachii::kernel
