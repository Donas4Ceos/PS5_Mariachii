// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/software_keyboard.h"
#include "ui/pad_map.h"

#include <cstdio>
#include <cstring>

using namespace mariachii;
using Keys = ui::JardinKeyboard;
using Action = Keys::Action;
using Applet = kernel::SoftwareKeyboard;

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "keyboard:%d: %s\n", __LINE__, #cond); return 1; } } while (0)

int main() {
    constexpr uint32_t cross = 0x4000, shift = 0x100, done = 0x200, circle = 0x2000, erase = 0x8000;
    auto pad = platform::NeutralPadSample();
    uint64_t now = 0;
    Keys k;
    auto input = [&](uint32_t buttons) {
        pad.buttons = buttons;
        return k.Update(pad, now += 16'666'667);
    };
    auto key = [&](uint32_t buttons) {
        auto action = input(buttons);
        input(0);
        return action;
    };
    k.Open(now);
    CHECK(key(circle) == Action::None && k.text.empty()); // held on open
    key(shift);
    CHECK(k.shift == Keys::Shift::Once);
    CHECK(key(circle) == Action::Changed && k.text == u"Q" && k.shift == Keys::Shift::Off);
    key(shift);
    key(shift);
    key(circle);
    key(circle);
    CHECK(k.text == u"QQQ" && k.shift == Keys::Shift::Locked);
    key(shift);
    key(circle);
    CHECK(k.text == u"QQQq" && k.shift == Keys::Shift::Off);
    k.disabled = 0x142; // user name, numbers and spaces
    CHECK(!k.Enabled(0) && !k.Enabled(29) && !k.Enabled(Keys::SpaceKey) && k.Enabled(10));
    k.disabled = 0;
    CHECK(key(4) == Action::None);
    k.allow_return = true;
    CHECK(key(4) == Action::Changed && k.text.back() == u'\n');
    k.allow_delete = false;
    CHECK(key(erase) == Action::None && k.text.back() == u'\n');
    k.allow_delete = true;
    k.minimum = 2;
    k.maximum = 3;
    k.SetText(u"A🌸B", SIZE_MAX);
    CHECK(k.text == u"A🌸" && k.cursor == 3 && ui::KeyboardUtf8(k.text) == "A🌸");
    k.SetCursor(2);
    CHECK(k.cursor == 1);
    k.SetCursor(SIZE_MAX);
    CHECK(key(circle) == Action::None && key(erase) == Action::Changed && k.text == u"A");
    CHECK(key(done) == Action::None);
    k.utf8_capacity = 4;
    k.SetText(u"éñ", SIZE_MAX);
    CHECK(k.text == u"é");
    CHECK(key(circle) == Action::Changed && key(circle) == Action::None && k.text == u"éq");
    CHECK(key(done) == Action::Submit);
    k.utf8_capacity = 0;
    k.maximum = 500;
    k.SetText(std::u16string(501, u'À'), SIZE_MAX);
    CHECK(k.text.size() == 500 && k.cursor == 500 && key(circle) == Action::None);
    k.SetText({}, 0);
    k.numeric = true;
    k.Open(now);
    input(0);
    CHECK(!k.Enabled(9) && !k.Enabled(11) && !k.Enabled(Keys::PageKey));
    key(0x10); // wrap to functions
    key(0x10); // optional symbol absent, select zero
    CHECK(k.focus == 10 && key(circle) == Action::Changed && k.text == u"0");
    k.left_symbol = u'+';
    key(0x80);
    CHECK(key(circle) == Action::Changed && k.text == u"0+");

    // A and B can be assigned independently, including to repeatable keys.
    using Map = ui::PadMap;
    using Shortcut = Keys::Shortcut;
    for (unsigned a = 0; a < 16; ++a) {
        for (unsigned b = 0; b < 16; ++b) {
            if (a == b) continue;
            Map bindings;
            bindings.Assign(a, 1);
            bindings.Assign(b, 0);
            k = {};
            k.Bind(bindings);
            k.Open(now);
            CHECK(k.Source(Shortcut::Select) == a && k.Source(Shortcut::Back) == b);
            CHECK(key(Map::masks[a]) == Action::None && k.text.empty()); // held on entry
            CHECK(input(Map::masks[a]) == Action::Changed && k.text == u"q");
            now += 500'000'000;
            CHECK(input(Map::masks[a]) == Action::None && k.text == u"q" && k.focus == 10);
            input(0);
            CHECK(key(Map::masks[b]) == Action::Cancel && k.text == u"q");
            k.allow_cancel = false;
            CHECK(key(Map::masks[b]) == Action::None && k.warning_ns && k.text == u"q");
            k.ShowPrompt(Keys::Prompt::Confirm, u"OK?");
            input(0);
            CHECK(key(Map::masks[b]) == Action::None && k.prompt == Keys::Prompt::Editing);
            k.ShowPrompt(Keys::Prompt::Confirm, u"OK?");
            input(0);
            CHECK(key(Map::masks[a]) == Action::Confirm);
            k.ShowPrompt(Keys::Prompt::Error, u"Retry");
            input(0);
            CHECK(key(Map::masks[a]) == Action::None && k.prompt == Keys::Prompt::Editing);
            // The controls shown in the shortcut strip must still work.
            CHECK(key(Map::masks[k.Source(Shortcut::Delete)]) == Action::Changed && k.text.empty());
            CHECK(key(Map::masks[k.Source(Shortcut::Space)]) == Action::Changed && k.text == u" ");
            CHECK(key(Map::masks[k.Source(Shortcut::Shift)]) == Action::None && k.shift == Keys::Shift::Once);
            CHECK(key(Map::masks[k.Source(Shortcut::Done)]) == Action::Submit);
        }
    }
    for (unsigned i : {6u, 7u, 8u, 12u, 13u, 14u, 15u}) {
        for (unsigned action : {0u, 1u}) {
            Map bindings;
            bindings.Assign(i, action);
            k = {};
            k.Bind(bindings);
            k.Open(now);
            input(0);
            const auto expected = action == 1 ? Action::Changed : Action::Cancel;
            if (i >= 12) {
                pad.left_x = 255;
                CHECK(input(0) == Action::None && k.focus == 11 && k.text.empty());
                pad.left_x = 128;
                input(0);
            } else if (i == 8) {
                CHECK(key(Map::touch) == expected);
            } else {
                auto& trigger = i == 6 ? pad.l2 : pad.r2;
                trigger = 65;
                CHECK(input(0) == expected);
                CHECK(input(Map::masks[i]) == Action::None);
                trigger = 0;
                input(0);
            }
        }
    }

    Applet applet;
    auto storage = [](size_t n) { return std::make_shared<std::vector<uint8_t>>(n); };
    auto call = [&](const Applet::Channel& session, unsigned command, Applet::Storage data = {}) {
        return applet.Command(session, command, data, ++now);
    };
    auto full = applet.Create(0, {}, {});
    auto settings = storage(0x4c8);
    (*settings)[0x3ac] = 2;
    (*settings)[0x3b4] = 1; // password field
    (*settings)[0x3c4] = 3;
    (*settings)[0x3d0] = 1;
    (*settings)[0x4b5] = 1;
    auto initial = storage(6);
    std::memcpy(initial->data(), u"A🌸", 6);
    call(full, 100, storage(0x20));
    call(full, 100, settings);
    call(full, 100, initial);
    call(full, 10);
    CHECK(applet.Snapshot(k) && k.password && k.text == u"*" && !k.allow_cancel);
    auto tap = [&](uint32_t b) {
        pad.buttons = b;
        applet.Capture(pad, ++now);
        pad.buttons = 0;
        applet.Capture(pad, ++now);
    };
    tap(0);
    tap(cross);
    CHECK(applet.Visible());
    tap(done);
    const auto pending = call(full, 104).storage;
    CHECK(pending && (*pending)[8] == 'A' && (*pending)[10] == 0);
    auto silent = storage(4);
    (*silent)[0] = 3;
    call(full, 103, silent);
    CHECK(applet.Snapshot(k) && k.text == u"*" && k.prompt == Keys::Prompt::Editing);
    auto second = applet.Create(0, {}, {});
    call(second, 10);
    auto cancelled = call(second, 101).storage;
    CHECK(cancelled && cancelled->front() == 1 && applet.Visible());
    applet.Close(full);
    CHECK(!applet.Visible() && !applet.Snapshot(k));
    tap(0);
    CHECK(!applet.HasFocus());
    auto truncated = applet.Create(0, {}, {});
    call(truncated, 100, storage(0x20));
    call(truncated, 100, storage(0x22));
    call(truncated, 10);
    auto result = call(truncated, 101).storage;
    CHECK(result && result->size() == 0x7d8 && result->front() && !call(truncated, 101).storage);
    std::puts("Jardin keyboard limits, controller and applet lifetime OK");
}
