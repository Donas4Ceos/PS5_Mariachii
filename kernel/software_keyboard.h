// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "ui/jardin_keyboard.h"

#include <memory>
#include <pthread.h>
#include <vector>

namespace mariachii::kernel {

// One channel per library applet. Only the visible channel owns the controller.
// The HID ticker and presentation worker never take the global IPC mutex.
class SoftwareKeyboard final : public ui::KeyboardSource {
public:
    struct Session;
    using Channel = std::shared_ptr<Session>;
    using Storage = std::shared_ptr<std::vector<uint8_t>>;
    struct Events {
        uint32_t state, output, interactive;
        void* context;
        void (*signal)(void*, uint32_t);
        void (*clear)(void*, uint32_t);
        std::atomic<bool>* focus_sent;
    };
    struct Response {
        uint32_t result = 0;
        uint32_t value = 0;
        Storage storage{};
    };

    SoftwareKeyboard();
    ~SoftwareKeyboard();
    Channel Create(uint32_t mode, Events events, const ui::PadMap& buttons);
    Response Command(const Channel& channel, uint32_t command, const Storage& input, uint64_t now);
    void Close(const Channel& channel);
    void Reset();
    bool Snapshot(ui::JardinKeyboard& out) const override;
    bool HasFocus() const { return Visible() || wait_release_.load(std::memory_order_acquire); }
    bool Capture(const platform::PadSample& pad, uint64_t now);

private:
    void Publish(const Channel& channel);
    mutable pthread_mutex_t mutex_{};
    Channel active_;
    std::atomic<bool> wait_release_{false};
};
} // namespace mariachii::kernel
