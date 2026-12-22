// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/debug_server.h"
#include "ui/jardin_keyboard.h"

// Input for tests/ounce/keyboard. Only use the same virtual controller that a
// developer can drive on the console. Never edit the applet or its replies.
struct KeyboardPlayback {
    using Keyboard = mariachii::ui::JardinKeyboard;
    using Prompt = Keyboard::Prompt;
    using Shift = Keyboard::Shift;
    unsigned step = 0;
    bool release = true;

    void Tick(const mariachii::ui::KeyboardSource& source, mariachii::gpu::DebugControlState& debug) {
        auto& pad = debug.remote_pads[0];
        pad.until_ns.store(0);
        Keyboard k;
        if (!source.Snapshot(k)) {
            release = true;
            return;
        }
        if (release) {
            release = false;
            return;
        }
        constexpr unsigned guest_a = 0, guest_b = 1, shift = 8, done = 9;
        auto press = [&](bool ready, unsigned bit) {
            if (!ready) return;
            ++step;
            release = true;
            pad.btns.store(1u << bit);
            pad.until_ns.store(UINT64_MAX);
        };
        const bool mapped = k.Source(Keyboard::Shortcut::Select) == 0 &&
                            k.Source(Keyboard::Shortcut::Back) == 1;
        switch (step) {
        case 0: press(mapped && k.maximum == 12 && k.text == u"Mihawk", shift); break;
        case 1: press(k.shift == Shift::Once, shift); break;
        case 2: press(k.shift == Shift::Locked, guest_a); break;
        case 3: press(k.text == u"MihawkQ", guest_a); break;
        case 4: press(k.text == u"MihawkQQ", guest_a); break;
        case 5: press(k.text == u"MihawkQQQ", done); break;
        case 6: press(mapped && k.maximum == 4 && k.text == u"Hi", guest_a); break;
        case 7: press(k.text == u"Hiq", done); break;
        case 8: press(k.prompt == Prompt::Confirm && k.message == u"Keep this name?", guest_b); break;
        case 9: press(k.prompt == Prompt::Editing && k.text == u"Hiq", guest_a); break;
        case 10: press(k.text == u"Hiqq", guest_a); break;
        case 11: press(k.text == u"Hiqq" && k.warning_ns != 0, done); break;
        case 12: press(k.prompt == Prompt::Confirm && k.message == u"Keep this name?", guest_a); break;
        }
    }
};
