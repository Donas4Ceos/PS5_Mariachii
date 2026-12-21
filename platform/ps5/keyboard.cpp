// SPDX-License-Identifier: GPL-3.0-or-later
// The dialog's parameter block follows PS5_MihawkOS native/pw_osk_ps5.c (GPL-3.0-or-later).
#include "platform/ps5/keyboard.h"

#include "platform/ps5/log.h"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace mariachii::platform {
namespace {

struct ImeParam {
    int32_t user_id, type;
    uint64_t supported_languages;
    int32_t enter_label, input_method;
    void* filter;
    uint32_t option, max_text_length;
    char16_t* input_text_buffer;
    float pos_x, pos_y;
    int32_t horizontal_alignment, vertical_alignment;
    const char16_t* placeholder;
    const char16_t* title;
    int8_t reserved[16];
};
static_assert(sizeof(ImeParam) == 96);

struct ImeResult {
    int32_t outcome;
    int8_t reserved[12];
};
static_assert(sizeof(ImeResult) == 16);

constexpr uint16_t kModule = 0x0096u;
constexpr int32_t kTypeLatin = 1, kTypeNumber = 4, kAlignCenter = 1;
constexpr uint32_t kOptionPassword = 4u, kPollUs = 50'000u;
constexpr int kStatusRunning = 1, kStatusFinished = 2;

} // namespace

extern "C" {
int sceCommonDialogInitialize();
int sceImeDialogAbort();
int sceImeDialogGetResult(ImeResult* result);
int sceImeDialogGetStatus();
int sceImeDialogInit(const ImeParam* param, const void* extended);
int sceImeDialogTerm();
int sceKernelUsleep(uint32_t microseconds);
int sceSysmoduleLoadModule(uint16_t id);
int sceUserServiceGetForegroundUser(int32_t* user_id);
int sceUserServiceGetInitialUser(int32_t* user_id);
}

namespace {

// The dialog's imports are bound only once its module is loaded: calling one before that jumps to address 0.
// They are linked, not looked up: a title's sceKernelDlsym does not find them.
bool LoadIme() {
    const int common = sceCommonDialogInitialize();
    const int loaded = sceSysmoduleLoadModule(kModule);
    Log("keyboard: module load=0x%x common dialog=0x%x", static_cast<uint32_t>(loaded),
        static_cast<uint32_t>(common));
    return loaded == 0;
}

} // namespace

KeyboardResult AskKeyboard(KeyboardRequest& request, const std::atomic<bool>& cancel) {
    static bool ready = false;
    if (!ready && !(ready = LoadIme())) return KeyboardResult::Failed;

    ImeParam param{};
    if (sceUserServiceGetForegroundUser(&param.user_id) < 0 && sceUserServiceGetInitialUser(&param.user_id) < 0) {
        Log("keyboard: no user");
        return KeyboardResult::Failed;
    }
    std::vector<char16_t> text(request.max_length + 1u);
    std::copy_n(request.text.begin(), std::min<size_t>(request.text.size(), request.max_length), text.begin());
    // Masking is refused with the default multilingual type.
    param.type = request.numbers ? kTypeNumber : request.password ? kTypeLatin : 0;
    param.option = request.password ? kOptionPassword : 0u;
    param.max_text_length = request.max_length;
    param.input_text_buffer = text.data();
    param.horizontal_alignment = param.vertical_alignment = kAlignCenter;
    param.title = request.title.c_str();
    if (const int rc = sceImeDialogInit(&param, nullptr); rc != 0) {
        Log("keyboard: init=0x%x", static_cast<uint32_t>(rc));
        return KeyboardResult::Failed;
    }

    KeyboardResult answer = KeyboardResult::Failed;
    int status = 0;
    for (uint32_t polls = 0;; ++polls) {
        sceKernelUsleep(kPollUs);
        if (cancel.load(std::memory_order_acquire)) {
            (void)sceImeDialogAbort();
            answer = KeyboardResult::Cancelled;
            break;
        }
        status = sceImeDialogGetStatus();
        // The status reads "none" for a moment after the dialog was asked for.
        if (status == kStatusRunning || (status != kStatusFinished && polls < 20u)) continue;
        ImeResult result{};
        if (status == kStatusFinished && sceImeDialogGetResult(&result) >= 0) {
            answer = result.outcome == 0 ? KeyboardResult::Accepted : KeyboardResult::Cancelled;
        }
        break;
    }
    // The system still writes to `text` until it lets go of the dialog.
    int term = sceImeDialogTerm();
    for (uint32_t tries = 0; term < 0 && tries < 100u; ++tries) {
        sceKernelUsleep(kPollUs);
        term = sceImeDialogTerm();
    }
    if (answer == KeyboardResult::Accepted) request.text = text.data();
    Log("keyboard: closed status=%d answer=%d term=0x%x", status, static_cast<int>(answer),
        static_cast<uint32_t>(term));
    return answer;
}

} // namespace mariachii::platform
