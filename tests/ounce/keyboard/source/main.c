// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: MIT
// Exercise the actual libounce applet client, including indirect IPC buffers.
// No synthetic player input or game framebuffer is required for the self-test.
#include <switch.h>
#include <EGL/egl.h>
#include <GLES3/gl3.h>
#include <stdio.h>
#include <string.h>

static int initialized, changes, moves;
static char last[32];
static int cursor;
static void ready(void) { ++initialized; }
static void changed(const char *text, SwkbdChangedStringArg *arg) {
    ++changes;
    snprintf(last, sizeof(last), "%s", text);
    cursor = arg->cursorPos;
}
static void moved(const char *text, SwkbdMovedCursorArg *arg) {
    (void)text;
    ++moves;
    cursor = arg->cursorPos;
}

static int fail(int line, Result rc) {
    char msg[128];
    snprintf(msg, sizeof(msg), "keyboard FAIL line %d result %x init %d changes %d moves %d cursor %d",
             line, rc, initialized, changes, moves, cursor);
    svcOutputDebugString(msg, strlen(msg));
    return 1;
}
#define CHECK(call) do { Result rc = (call); if (R_FAILED(rc)) return fail(__LINE__, rc); } while (0)
#define REQUIRE(test) do { if (!(test)) return fail(__LINE__, 0); } while (0)

static int self_test(void) {
    SwkbdInline s;
    SwkbdState state;
    SwkbdAppearArg arg;
    CHECK(swkbdInlineCreate(&s));
    CHECK(swkbdInlineLaunch(&s));
    swkbdInlineSetFinishedInitializeCallback(&s, ready);
    swkbdInlineSetChangedStringCallback(&s, changed);
    swkbdInlineSetMovedCursorCallback(&s, moved);
    CHECK(swkbdInlineUpdate(&s, &state));
    REQUIRE(initialized == 1 && state == SwkbdState_Initialized);
    swkbdInlineMakeAppearArg(&arg, SwkbdType_QWERTY);
    swkbdInlineAppearArgSetStringLenMax(&arg, 3);
    swkbdInlineAppear(&s, &arg);
    swkbdInlineSetInputText(&s, "aébc");
    swkbdInlineSetCursorPos(&s, 2);
    CHECK(swkbdInlineUpdate(&s, &state));
    REQUIRE(state == SwkbdState_Shown && changes == 1 && !strcmp(last, "aéb") && cursor == 2);
    swkbdInlineSetCursorPos(&s, 1);
    CHECK(swkbdInlineUpdate(&s, &state));
    REQUIRE(moves == 1 && cursor == 1);
    swkbdInlineDisappear(&s);
    CHECK(swkbdInlineUpdate(&s, &state));
    REQUIRE(state == SwkbdState_Initialized);
    swkbdInlineAppearArgSetStringLenMax(&arg, 14);
    swkbdInlineAppear(&s, &arg);
    swkbdInlineSetInputText(&s, "longer than 8");
    CHECK(swkbdInlineUpdate(&s, &state));
    REQUIRE(state == SwkbdState_Shown && changes == 2 && !strcmp(last, "longer than 8"));
    CHECK(swkbdInlineClose(&s));
    const char success[] = "keyboard PASS libounce";
    svcOutputDebugString(success, sizeof(success) - 1);
    return 0;
}

// Interactive regression. A row of lights is drawn by the guest, one per
// character delivered through ChangedString. It must update *before* Enter.
static int done, length, checks;
static void report(const char *event) {
    char buf[128];
    snprintf(buf, sizeof(buf), "keyboard %s length=%d cursor=%d changes=%d checks=%d",
             event, length, cursor, changes, checks);
    svcOutputDebugString(buf, strlen(buf));
}
static void live_changed(const char *text, SwkbdChangedStringArg *arg) {
    changed(text, arg);
    length = arg->stringLen;
    report("changed");
}
static void enter(const char *text, SwkbdDecidedEnterArg *arg) {
    (void)text;
    length = arg->stringLen;
    done = 1;
    report("enter");
}
static void cancel(void) {
    done = -1;
    report("cancel");
}
static SwkbdTextCheckResult confirm(char *message, size_t size) {
    ++checks;
    report("confirm");
    snprintf(message, size, "Keep this name?");
    return SwkbdTextCheckResult_Prompt;
}
static int interactive(void) {
    EGLDisplay display = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    REQUIRE(eglInitialize(display, NULL, NULL) && eglBindAPI(EGL_OPENGL_ES_API));
    const EGLint attributes[] = {EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
                                  EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_NONE};
    const EGLint version[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_NONE};
    EGLConfig config;
    EGLint count, width, height;
    REQUIRE(eglChooseConfig(display, attributes, &config, 1, &count) && count);
    EGLSurface surface = eglCreateWindowSurface(display, config, nwindowGetDefault(), NULL);
    EGLContext context = eglCreateContext(display, config, EGL_NO_CONTEXT, version);
    REQUIRE(surface && context && eglMakeCurrent(display, surface, surface, context));
    REQUIRE(eglQuerySurface(display, surface, EGL_WIDTH, &width));
    REQUIRE(eglQuerySurface(display, surface, EGL_HEIGHT, &height));

    SwkbdInline s;
    SwkbdAppearArg arg;
    SwkbdState state;
    CHECK(swkbdInlineCreate(&s));
    CHECK(swkbdInlineLaunch(&s));
    swkbdInlineSetChangedStringCallback(&s, live_changed);
    swkbdInlineSetMovedCursorCallback(&s, moved);
    swkbdInlineSetDecidedEnterCallback(&s, enter);
    swkbdInlineSetDecidedCancelCallback(&s, cancel);
    CHECK(swkbdInlineUpdate(&s, &state));
    swkbdInlineMakeAppearArg(&arg, SwkbdType_QWERTY);
    swkbdInlineAppearArgSetStringLenMax(&arg, 12);
    for (unsigned frame = 0; appletMainLoop() && !done; ++frame) {
        if (frame == 30) {
            swkbdInlineAppear(&s, &arg);
            swkbdInlineSetInputText(&s, "Mihawk");
            swkbdInlineSetCursorPos(&s, 6);
        }
        CHECK(swkbdInlineUpdate(&s, &state));
        REQUIRE(length <= 12);
        glDisable(GL_SCISSOR_TEST);
        glClearColor(0.06f, 0.16f, 0.19f, 1.f);
        glClear(GL_COLOR_BUFFER_BIT);
        glEnable(GL_SCISSOR_TEST);
        for (int i = 0; i < 12; ++i) {
            glScissor((i + 4) * width / 20, height * 3 / 4, width / 26, height / 16);
            if (i < length) glClearColor(.38f, .88f, .61f, 1.f);
            else glClearColor(.14f, .29f, .31f, 1.f);
            glClear(GL_COLOR_BUFFER_BIT);
        }
        REQUIRE(eglSwapBuffers(display, surface));
    }
    CHECK(swkbdInlineClose(&s));
    if (done > 0) {
        // The guest now stops presenting. The keyboard must keep animating
        // over the frozen lights, including during validation and retry.
        SwkbdConfig full;
        char result[64] = {0};
        CHECK(swkbdCreate(&full, 0));
        swkbdConfigMakePresetDefault(&full);
        swkbdConfigSetStringLenMax(&full, 4);
        swkbdConfigSetStringLenMin(&full, 1);
        swkbdConfigSetInitialText(&full, "Hi");
        swkbdConfigSetInitialCursorPos(&full, 1);
        swkbdConfigSetTextCheckCallback(&full, confirm);
        Result rc = swkbdShow(&full, result, sizeof(result));
        swkbdClose(&full);
        if (R_SUCCEEDED(rc)) {
            REQUIRE(checks && result[0] && strlen(result) <= 16);
            report("PASS interactive");
        } else {
            REQUIRE(rc == MAKERESULT(Module_Libnx, LibnxError_LibAppletBadExit));
            report("cancel full");
        }
    }
    eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroyContext(display, context);
    eglDestroySurface(display, surface);
    eglTerminate(display);
    return 0;
}

int main(int argc, char **argv) {
    for (int i = 1; i < argc; ++i)
        if (!strcmp(argv[i], "--ctest")) return self_test();
    return interactive();
}
