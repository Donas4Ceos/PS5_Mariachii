// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/ubo_ring.h"
#include "ui/studio.h"
#include "ui/avatars.h"
#include "ui/title_font.h"
#include "gpu/vk_context.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mariachii::ui {

class GameLibrary;

// Borrowed only between guest submissions. The caller owns the image and
// retains it until the standalone fence has signaled.
struct GameBackdrop {
    VkImage image = VK_NULL_HANDLE;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    uint32_t width = 0, height = 0;
    bool flip = false;
};

struct UiBitmap {
    uint32_t w = 0, h = 0;
    std::vector<uint8_t> rgba;
};

struct Color {
    float r = 1.0f, g = 1.0f, b = 1.0f, a = 1.0f;

    static constexpr Color Rgba(uint8_t rr, uint8_t gg, uint8_t bb, uint8_t aa = 255) {
        return {rr / 255.0f, gg / 255.0f, bb / 255.0f, aa / 255.0f};
    }
    static constexpr Color Hex(uint32_t rgb, float alpha = 1.0f) {
        return {((rgb >> 16) & 0xFFu) / 255.0f,
                ((rgb >> 8) & 0xFFu) / 255.0f,
                (rgb & 0xFFu) / 255.0f,
                alpha};
    }
    constexpr Color WithAlpha(float aa) const { return {r, g, b, aa}; }
};

enum class TextAlign : uint8_t { Left = 0, Center = 1, Right = 2 };

enum class UiIcon : uint32_t {
    Cross = 0,
    Circle = 1,
    Square = 2,
    Triangle = 3,
    Star = 4,
    Play = 5,
    Check = 6,
    Spinner = 7,
};

struct UiInstance {
    float rect[4];   // x, y, w, h in 1920x1080 virtual coords
    float uv[4];     // u0, v0, u1, v1
    float color0[4]; // primary RGBA
    float color1[4]; // secondary / border RGBA
    float params[4]; // radius, border_px/glyph, shadow_px/grad_dir, mode
};
static_assert(sizeof(UiInstance) == 80, "UiInstance must match std430 layout");

// Native PS5 RADV 1.4 GPU-accelerated 2D SDF UI renderer.
// Drives both the 60 FPS standalone Mariachii Frontend / Game Loader AND
// the zero-overhead in-game Performance Overlay on the shared VkContext.
class UiRenderer {
public:
    static constexpr uint32_t kVirtualW = 1920;
    static constexpr uint32_t kVirtualH = 1080;
    static constexpr uint32_t kFrameSlots = 2;
    // Extra dedicated instance-buffer slots (index 2 for FrameGen Slot 0, index 3 for follow-ups)
    // so concurrent primary / Slot 0 / follow-up overlay draws never alias GPU vertex buffers.
    static constexpr uint32_t kOverlaySlots = kFrameSlots + 2u;
    static constexpr uint32_t kMaxInstances = 4096;
    // Keep two adjacent shelves warm through rapid reversals. Each has seven
    // visible tiles and two neighbors at each end. Pin both sides of a dissolve.
    static constexpr int32_t kArtWindow = 11;
    static constexpr int32_t kArtPairs = 2 * kArtWindow + 2;
    static constexpr int32_t kFontTexId = 0;
    static constexpr int32_t kLogoTexId = 1;
    static constexpr int32_t kTitleFontTexId = 2;
    static constexpr int32_t kXMarkTexId = 3;
    static constexpr int32_t kOverlayTexId = 4;
    static constexpr uint32_t kFirstDynamic = kOverlayTexId + 1;
    static constexpr int32_t kFirstArt = kFirstDynamic + 76; // Preserve the menu image budget.
    static constexpr int32_t kChristmas = kFirstArt - 1;
    static constexpr int32_t kFriends = kChristmas - int(kFriendsList.size());
    static constexpr int32_t kBackdrop = kFirstArt + 2 * kArtPairs;
    static constexpr int32_t kWheel = kBackdrop - 1;
    static constexpr int32_t kHero = kBackdrop - 2;
    // Scene, area downsample, horizontal and vertical Gaussian. The last slot is the studio atlas.
    static constexpr uint32_t kBlurPasses = 4;
    static constexpr uint32_t kMaxTextures = kBackdrop + kBlurPasses * kFrameSlots + 1;

    UiRenderer() = default;
    ~UiRenderer() { Shutdown(); }

    bool Init(gpu::VkContext* ctx);
    void Shutdown();
    bool IsReady() const { return initialized_; }

    // Load a cover image (PNG, JPEG, TGA, BMP) from disk or memory into a GPU texture slot.
    // Results are deduplicated by path/cache_key so repeated returns to the launcher never leak slots.
    int32_t LoadImageTexture(const char* path);
    int32_t LoadImageFromMemory(const uint8_t* bytes, size_t size, const char* cache_key = nullptr);
    int32_t LoadTgaTexture(const char* path) { return LoadImageTexture(path); }
    void ClearDynamicTextures(int32_t keep = -1, int32_t wheel = -1, int32_t background = -1);
    void ClearCovers();
    int32_t LoadAsset(const char* name);
    bool UploadEvent(int32_t slot, const UiBitmap& image);
    bool SetArtwork(int32_t slot, const std::vector<uint8_t>& bytes);
    bool UploadArtwork(int32_t slot, const UiBitmap& bitmap);
    float Aspect(int32_t id) const;
    void DrawRegion(int32_t id, float x, float y, float w, float h, float radius,
                    float u, float v, float u2, float v2, Color tint = {}, float rotation = 0);
    Color Dominant(int32_t id) const;
    void DrawPetal(float x, float y, float size, float angle, Color color, bool leaf);
    void DrawGardenEdges(float time, float first_y, int count, Color leaf, Color bud, Color gold);
    void DrawHills(float x, float y, float w, float h, Color far, Color near);
    void DrawPortrait(int texture, unsigned index, float cx, float cy, float size, float expression);
    size_t Mark() const { return queued_.size(); }
    void TransformFrom(size_t mark, float alpha, float dx = 0, float dy = 0, float scale = 1.f,
                       float cx = 960, float cy = 540);
    void DrawCoverBackground(int32_t id, float center_x);
    void DrawGameLogo(int32_t id, float x, float y, float w, float h, bool dark);
    void BlurBackdrop();
    void RecordMenu(VkCommandBuffer cb, VkImageView target, uint32_t slot);
    bool DrawStudio(const StudioView& view);
    const StudioRenderer& Studio() const { return studio_; }
    void CloseStudio();

    // Begin queuing draw commands for the next frame (either standalone or overlay).
    void BeginBuild(bool rtl = false);
    bool RightToLeft() const { return rtl_; }
    // Also converts an absolute screen coordinate back to a layout coordinate.
    float LayoutX(float x) const { return rtl_ ? kVirtualW - x : x; }

    // Animated ambient obsidian/Mariachii background (standalone frames).
    void SetBackground(float time_sec, const float accent_a[3], const float accent_b[3], float intensity = 1.0f);

    // Primitives (virtual 1920x1080 coordinates)
    void DrawRect(float x, float y, float w, float h, float radius, Color fill,
                  Color border = {0, 0, 0, 0}, float border_px = 0.0f);
    void DrawGradientRect(float x, float y, float w, float h, float radius,
                          Color c0, Color c1, float dir = 0.0f, float stop = 1.f); // 0=vert, 1=horiz, 2=diag
    void DrawShadow(float x, float y, float w, float h, float radius, Color color, float blur_px);
    void DrawImage(int32_t tex_id, float x, float y, float w, float h, float radius,
                   Color tint = {1, 1, 1, 1});
    void DrawIcon(UiIcon icon, float cx, float cy, float size, Color fg, Color bg = {0, 0, 0, 0},
                  float extra = 0.0f);
    void DrawLine(float x0, float y0, float x1, float y1, float thickness, Color color);

    // Noto Sans in medium, bold and large display sizes.
    void PrepareTitles(const GameLibrary& lib, unsigned interface_language,
                       bool show_language_picker = false, unsigned game_language = 0);
    bool HasTitleGlyph(uint32_t codepoint) const;
    bool HasGlyphs(const char* text) const;
    float MeasureText(const char* text, float px_size, bool bold = false) const;
    void DrawText(float x, float y, const char* text, float px_size, Color color,
                  bool bold = false, TextAlign align = TextAlign::Left, float max_w = 0.0f);

    // Standalone 60 FPS swapchain submit + present (Frontend & Game Loader).
    // If capture_ppm_path != nullptr, reads back the presented frame to a 960x540 PPM screenshot.
    bool PresentStandaloneFrame(const char* capture_ppm_path = nullptr, const GameBackdrop* backdrop = nullptr,
                                std::vector<uint8_t>* capture = nullptr, uint32_t scale = 2);
    void RecordGameBackdrop(VkCommandBuffer cb, VkImage target, const GameBackdrop& backdrop);

    // Zero-overhead in-game overlay pass (called from ParallelRecorder on primary_cb_ right before present).
    void RecordOverlayPass(VkCommandBuffer cb, VkImageView target_view,
                           uint32_t target_w, uint32_t target_h, uint32_t frame_slot);

    // Wait for any in-flight standalone UI frames before handing swapchain over to ParallelRecorder.
    void WaitIdle();

    uint32_t LogoWidth() const { return logo_w_; }
    uint32_t LogoHeight() const { return logo_h_; }

private:
    friend class StudioRenderer;
    void ReleaseImage(int32_t slot);
    bool CreateTexture(int32_t id, uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage);
    StudioRenderer studio_{};
    bool draw_studio_ = false, studio_loaded_ = false;
    struct GpuTex {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        uint32_t w = 0, h = 0;
        Color left{}, right{}, dominant{0, 0, 0, 0};
        float logo_luma = .5f;
    };
    struct BatchItem {
        int32_t tex_id = 0;
        UiInstance inst{};
    };

    bool UploadTexture(int32_t slot_id, const uint8_t* pixels, uint32_t w, uint32_t h, VkFormat fmt);
    int32_t DecodeAndUpload(const uint8_t* bytes, size_t size, const char* cache_key,
                            uint32_t max_dim = 512u, int32_t slot = -1);
    void SetEdgeColors(int32_t id, const uint8_t* pixels, uint32_t w, uint32_t h);
    void UpdateDescriptorForTex(int32_t tex_id);
    void FlushInstancesToSlot(uint32_t slot, std::vector<std::pair<int32_t, std::pair<uint32_t, uint32_t>>>& runs);
    void PushQuad(int32_t tex_id, const UiInstance& inst, bool glyph = false);
    bool rtl_ = false;

    gpu::VkContext* ctx_ = nullptr;
    bool initialized_ = false;
    bool flip_thread_pinned_ = false;

    VkSampler sampler_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_ = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkDescriptorSet desc_sets_[kOverlaySlots][kMaxTextures]{};

    VkPipelineLayout bg_layout_ = VK_NULL_HANDLE;
    VkPipeline bg_pipe_ = VK_NULL_HANDLE;
    VkPipelineLayout quad_layout_ = VK_NULL_HANDLE;
    VkPipeline quad_pipe_ = VK_NULL_HANDLE;

    gpu::DeviceBumpBuffer inst_buf_[kOverlaySlots]{};
    GpuTex textures_[kMaxTextures]{};
    TitleFont title_font_;
    uint32_t next_free_tex_ = kFirstDynamic, first_cover_ = kFirstDynamic;
    std::unordered_map<std::string, int32_t> tex_cache_;
    uint32_t logo_w_ = 256;
    uint32_t logo_h_ = 161;

    // Standalone WSI command pools/buffers/sync
    VkCommandPool cmd_pools_[kFrameSlots]{};
    VkCommandBuffer cmd_bufs_[kFrameSlots]{};
    VkFence fences_[kFrameSlots]{};
    bool fence_submitted_[kFrameSlots]{};
    VkSemaphore img_avail_sems_[kFrameSlots]{};
    VkSemaphore render_done_sems_[gpu::VkContext::kMaxSwapchainImages]{};
    uint32_t standalone_slot_ = 0;

    // Background push state
    bool draw_bg_ = false;
    bool blur_ = false;
    float bg_push_[8]{};

    std::vector<BatchItem> queued_;
};

} // namespace mariachii::ui
