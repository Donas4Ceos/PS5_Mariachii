#pragma once

#include <atomic>
#include <cstdint>
#include <string>

namespace mariachii::platform {

struct KeyboardRequest {
    std::u16string title;
    std::u16string text;
    uint32_t max_length = 0;
    bool numbers = false;
    bool password = false;
};

enum class KeyboardResult { Accepted, Cancelled, Failed };

// Shows the system keyboard and blocks until the player closes it or `cancel` is set.
// `request.text` is the starting text and receives the typed one.
#ifdef MARIACHII_HOST_BUILD
inline KeyboardResult (*host_keyboard)(KeyboardRequest& request) = nullptr;
inline KeyboardResult AskKeyboard(KeyboardRequest& request, const std::atomic<bool>&) {
    return host_keyboard ? host_keyboard(request) : KeyboardResult::Failed;
}
#else
KeyboardResult AskKeyboard(KeyboardRequest& request, const std::atomic<bool>& cancel);
#endif

} // namespace mariachii::platform
