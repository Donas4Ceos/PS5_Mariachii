// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: MIT
//
// MariachiiBench.nro — 100% Open-Source Switch 2 1080p60 3D + Compute + DualSense + Audio Benchmark
// Distributable alongside Mariachii releases with zero proprietary assets or keys.
//
// Controls (DualSense / Switch Pad):
//   Left Stick  : Orbit 3D camera
//   Right Stick : Zoom camera distance
//   A / Cross   : Cycle lighting / color theme (4 themes)
//   B / Circle  : Toggle turbo spin speed
//   X / Triangle: Toggle 48 kHz stereo harmonic audio chord
//   + / Options : Exit benchmark cleanly

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <switch.h>

#define VK_USE_PLATFORM_VI_NN 1
#include <vulkan/vulkan.h>

#include "bench_comp_spv.h"
#include "bench_frag_spv.h"
#include "bench_vert_spv.h"

#define MAX_IMAGES 8
#define TORUS_U 48
#define TORUS_V 24
#define AUDIO_BUFS 3
#define AUDIO_FRAMES 800
#define AUDIO_RATE 48000

typedef struct {
    float pos[3];
    float nrm[3];
    float uv[2];
} MeshVert;

typedef struct {
    float mvp[16];
    float model[16];
    float eye_pos[4];
    float params[4];
} FrameUbo;

typedef struct {
    float mode_color[4];
    float rect[4];
} DrawPush;

typedef struct {
    float time_sec;
    float theme;
    float speed;
    float pad;
} CompPush;

typedef struct {
    VkInstance instance;
    VkSurfaceKHR surface;
    VkPhysicalDevice phys;
    VkPhysicalDeviceMemoryProperties mem_props;
    VkDevice dev;
    VkQueue queue;

    VkSwapchainKHR swapchain;
    VkFormat swap_fmt;
    VkExtent2D swap_ext;
    uint32_t image_count;
    VkImage images[MAX_IMAGES];
    VkImageView views[MAX_IMAGES];
    VkFramebuffer framebuffers[MAX_IMAGES];

    VkImage depth_img;
    VkDeviceMemory depth_mem;
    VkImageView depth_view;

    VkImage tex_img;
    VkDeviceMemory tex_mem;
    VkImageView tex_view;
    VkSampler sampler;

    VkBuffer mesh_vb;
    VkDeviceMemory mesh_mem;
    uint32_t torus_verts;
    uint32_t crystal_offset_verts;
    uint32_t crystal_verts;

    VkBuffer star_ssbo;
    VkDeviceMemory star_mem;

    VkBuffer ubo_buf;
    VkDeviceMemory ubo_mem;
    void *ubo_map;

    VkRenderPass rp;
    VkDescriptorSetLayout comp_dsl;
    VkPipelineLayout comp_pl;
    VkPipeline comp_pipe;

    VkDescriptorSetLayout gfx_dsl;
    VkPipelineLayout gfx_pl;
    VkPipeline gfx_pipe;

    VkDescriptorPool desc_pool;
    VkDescriptorSet comp_ds;
    VkDescriptorSet gfx_ds;

    VkCommandPool cmd_pool;
    VkCommandBuffer cmd;
    VkSemaphore sem_acq;
    VkSemaphore sem_ren;
    VkFence fence;
} BenchVk;

typedef struct {
    bool active;
    bool muted;
    AudioOutBuffer bufs[AUDIO_BUFS];
    int16_t *pcm_pages[AUDIO_BUFS];
    double phase_a;
    double phase_b;
    uint64_t queued_total;
} BenchAudio;

static void check_vk(VkResult r, const char *what) {
    if (r != VK_SUCCESS) {
        printf("MariachiiBench: %s failed (%d)\n", what, (int)r);
        exit(1);
    }
}

static void mat4_identity(float *m) {
    memset(m, 0, 16 * sizeof(float));
    m[0] = m[5] = m[10] = m[15] = 1.0f;
}

static void mat4_mul(float *out, const float *a, const float *b) {
    float r[16];
    for (int c = 0; c < 4; ++c) {
        for (int row = 0; row < 4; ++row) {
            r[c * 4 + row] = a[0 * 4 + row] * b[c * 4 + 0] + a[1 * 4 + row] * b[c * 4 + 1] +
                             a[2 * 4 + row] * b[c * 4 + 2] + a[3 * 4 + row] * b[c * 4 + 3];
        }
    }
    memcpy(out, r, sizeof(r));
}

static void mat4_perspective_vk(float *m, float fovy_rad, float aspect, float zn, float zf) {
    memset(m, 0, 16 * sizeof(float));
    const float f = 1.0f / tanf(fovy_rad * 0.5f);
    m[0] = f / aspect;
    m[5] = -f; // Vulkan Y-down clip space
    m[10] = zf / (zn - zf);
    m[11] = -1.0f;
    m[14] = (zn * zf) / (zn - zf);
}

static void mat4_look_at(float *m, const float *eye, const float *center, const float *up) {
    float fx = center[0] - eye[0], fy = center[1] - eye[1], fz = center[2] - eye[2];
    float fl = sqrtf(fx * fx + fy * fy + fz * fz);
    fx /= fl; fy /= fl; fz /= fl;

    float sx = fy * up[2] - fz * up[1];
    float sy = fz * up[0] - fx * up[2];
    float sz = fx * up[1] - fy * up[0];
    float sl = sqrtf(sx * sx + sy * sy + sz * sz);
    sx /= sl; sy /= sl; sz /= sl;

    float ux = sy * fz - sz * fy;
    float uy = sz * fx - sx * fz;
    float uz = sx * fy - sy * fx;

    mat4_identity(m);
    m[0] = sx;  m[4] = sy;  m[8] = sz;
    m[1] = ux;  m[5] = uy;  m[9] = uz;
    m[2] = -fx; m[6] = -fy; m[10] = -fz;
    m[12] = -(sx * eye[0] + sy * eye[1] + sz * eye[2]);
    m[13] = -(ux * eye[0] + uy * eye[1] + uz * eye[2]);
    m[14] = (fx * eye[0] + fy * eye[1] + fz * eye[2]);
}

static void mat4_rot_yx_translate_scale(float *m, float ry, float rx, float tx, float ty, float tz,
                                        float sc) {
    const float cy = cosf(ry), sy = sinf(ry);
    const float cx = cosf(rx), sx = sinf(rx);
    m[0] = cy * sc;          m[1] = sy * sx * sc;     m[2] = -sy * cx * sc;    m[3] = 0.0f;
    m[4] = 0.0f;             m[5] = cx * sc;          m[6] = sx * sc;          m[7] = 0.0f;
    m[8] = sy * sc;          m[9] = -cy * sx * sc;    m[10] = cy * cx * sc;    m[11] = 0.0f;
    m[12] = tx;              m[13] = ty;              m[14] = tz;              m[15] = 1.0f;
}

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits,
                              VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && (mp->memoryTypes[i].propertyFlags & req) == req) {
            return i;
        }
    }
    exit(1);
}

static VkShaderModule make_shader(VkDevice dev, const uint32_t *code, size_t bytes) {
    const VkShaderModuleCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = bytes,
        .pCode = code,
    };
    VkShaderModule mod = VK_NULL_HANDLE;
    check_vk(vkCreateShaderModule(dev, &ci, NULL, &mod), "vkCreateShaderModule");
    return mod;
}

static void create_buf(BenchVk *v, VkDeviceSize sz, VkBufferUsageFlags usage,
                       VkMemoryPropertyFlags props, VkBuffer *b, VkDeviceMemory *m) {
    const VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = sz,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    check_vk(vkCreateBuffer(v->dev, &bci, NULL, b), "vkCreateBuffer");
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(v->dev, *b, &mr);
    const VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = find_mem_type(&v->mem_props, mr.memoryTypeBits, props),
    };
    check_vk(vkAllocateMemory(v->dev, &mai, NULL, m), "vkAllocateMemory");
    check_vk(vkBindBufferMemory(v->dev, *b, *m, 0), "vkBindBufferMemory");
}

static void build_procedural_meshes(BenchVk *v) {
    const uint32_t torus_tris = TORUS_U * TORUS_V * 2u;
    v->torus_verts = torus_tris * 3u;
    v->crystal_offset_verts = v->torus_verts;
    v->crystal_verts = 8u * 3u; // Octahedron (8 triangles = 24 verts)
    const uint32_t total_verts = v->torus_verts + v->crystal_verts;
    const VkDeviceSize vb_bytes = (VkDeviceSize)total_verts * sizeof(MeshVert);

    create_buf(v, vb_bytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
               &v->mesh_vb, &v->mesh_mem);

    MeshVert *dst = NULL;
    check_vk(vkMapMemory(v->dev, v->mesh_mem, 0, vb_bytes, 0, (void **)&dst), "vkMapMemory(vb)");

    const float R = 1.25f, r = 0.45f;
    uint32_t idx = 0;
    for (uint32_t iu = 0; iu < TORUS_U; ++iu) {
        const float u0 = (float)iu / (float)TORUS_U;
        const float u1 = (float)(iu + 1u) / (float)TORUS_U;
        for (uint32_t iv = 0; iv < TORUS_V; ++iv) {
            const float v0 = (float)iv / (float)TORUS_V;
            const float v1 = (float)(iv + 1u) / (float)TORUS_V;
            const float us[4] = {u0, u1, u1, u0};
            const float vs[4] = {v0, v0, v1, v1};
            MeshVert q[4];
            for (int k = 0; k < 4; ++k) {
                const float phi = us[k] * 6.2831853f;
                const float th = vs[k] * 6.2831853f;
                const float cp = cosf(phi), sp = sinf(phi);
                const float ct = cosf(th), st = sinf(th);
                q[k].pos[0] = (R + r * ct) * cp;
                q[k].pos[1] = r * st;
                q[k].pos[2] = (R + r * ct) * sp;
                q[k].nrm[0] = ct * cp;
                q[k].nrm[1] = st;
                q[k].nrm[2] = ct * sp;
                q[k].uv[0] = us[k] * 6.0f;
                q[k].uv[1] = vs[k] * 3.0f;
            }
            dst[idx++] = q[0]; dst[idx++] = q[1]; dst[idx++] = q[2];
            dst[idx++] = q[0]; dst[idx++] = q[2]; dst[idx++] = q[3];
        }
    }

    // Procedural octahedron crystal
    const float oct_p[6][3] = {
        {0.0f, 1.0f, 0.0f},  {0.0f, -1.0f, 0.0f}, {0.75f, 0.0f, 0.0f},
        {-0.75f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.75f}, {0.0f, 0.0f, -0.75f},
    };
    const int oct_f[8][3] = {
        {0, 4, 2}, {0, 2, 5}, {0, 5, 3}, {0, 3, 4},
        {1, 2, 4}, {1, 5, 2}, {1, 3, 5}, {1, 4, 3},
    };
    for (int f = 0; f < 8; ++f) {
        const float *a = oct_p[oct_f[f][0]];
        const float *b = oct_p[oct_f[f][1]];
        const float *c = oct_p[oct_f[f][2]];
        float e1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
        float e2[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
        float nx = e1[1] * e2[2] - e1[2] * e2[1];
        float ny = e1[2] * e2[0] - e1[0] * e2[2];
        float nz = e1[0] * e2[1] - e1[1] * e2[0];
        float nl = sqrtf(nx * nx + ny * ny + nz * nz);
        nx /= nl; ny /= nl; nz /= nl;
        const float *pts[3] = {a, b, c};
        const float uvs[3][2] = {{0.5f, 0.0f}, {0.0f, 1.0f}, {1.0f, 1.0f}};
        for (int k = 0; k < 3; ++k) {
            memcpy(dst[idx].pos, pts[k], 12);
            dst[idx].nrm[0] = nx; dst[idx].nrm[1] = ny; dst[idx].nrm[2] = nz;
            dst[idx].uv[0] = uvs[k][0]; dst[idx].uv[1] = uvs[k][1];
            ++idx;
        }
    }
    vkUnmapMemory(v->dev, v->mesh_mem);
}

static void init_bench_vk(BenchVk *v) {
    NWindow *win = nwindowGetDefault();
    nwindowSetDimensions(win, 1920, 1080);

    const char *inst_exts[] = {
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_NN_VI_SURFACE_EXTENSION_NAME,
    };
    const VkApplicationInfo app_info = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "MariachiiBench",
        .apiVersion = VK_API_VERSION_1_3,
    };
    const VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app_info,
        .enabledExtensionCount = 2,
        .ppEnabledExtensionNames = inst_exts,
    };
    check_vk(vkCreateInstance(&ici, NULL, &v->instance), "vkCreateInstance");

    const VkViSurfaceCreateInfoNN sci = {
        .sType = VK_STRUCTURE_TYPE_VI_SURFACE_CREATE_INFO_NN,
        .window = win,
    };
    check_vk(vkCreateViSurfaceNN(v->instance, &sci, NULL, &v->surface), "vkCreateViSurfaceNN");

    uint32_t pcnt = 1;
    check_vk(vkEnumeratePhysicalDevices(v->instance, &pcnt, &v->phys), "vkEnumeratePhysicalDevices");
    vkGetPhysicalDeviceMemoryProperties(v->phys, &v->mem_props);

    const float prio = 1.0f;
    const VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    const char *dev_exts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    const VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 1,
        .ppEnabledExtensionNames = dev_exts,
    };
    check_vk(vkCreateDevice(v->phys, &dci, NULL, &v->dev), "vkCreateDevice");
    vkGetDeviceQueue(v->dev, 0, 0, &v->queue);

    VkSurfaceCapabilitiesKHR caps;
    check_vk(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(v->phys, v->surface, &caps),
             "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
    uint32_t fcnt = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(v->phys, v->surface, &fcnt, NULL);
    VkSurfaceFormatKHR fmts[16];
    if (fcnt > 16) fcnt = 16;
    vkGetPhysicalDeviceSurfaceFormatsKHR(v->phys, v->surface, &fcnt, fmts);
    VkSurfaceFormatKHR chosen = fmts[0];
    for (uint32_t i = 0; i < fcnt; ++i) {
        if (fmts[i].format == VK_FORMAT_R8G8B8A8_UNORM ||
            fmts[i].format == VK_FORMAT_B8G8R8A8_UNORM) {
            chosen = fmts[i];
            break;
        }
    }
    v->swap_fmt = chosen.format;
    v->swap_ext = caps.currentExtent;

    const VkSwapchainCreateInfoKHR swci = {
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .surface = v->surface,
        .minImageCount = caps.minImageCount,
        .imageFormat = chosen.format,
        .imageColorSpace = chosen.colorSpace,
        .imageExtent = caps.currentExtent,
        .imageArrayLayers = 1,
        .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
        .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
        .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
        .presentMode = VK_PRESENT_MODE_FIFO_KHR,
        .clipped = VK_TRUE,
    };
    check_vk(vkCreateSwapchainKHR(v->dev, &swci, NULL, &v->swapchain), "vkCreateSwapchainKHR");
    v->image_count = MAX_IMAGES;
    check_vk(vkGetSwapchainImagesKHR(v->dev, v->swapchain, &v->image_count, v->images),
             "vkGetSwapchainImagesKHR");

    const VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = 0,
    };
    check_vk(vkCreateCommandPool(v->dev, &cpci, NULL, &v->cmd_pool), "vkCreateCommandPool");
    const VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = v->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    check_vk(vkAllocateCommandBuffers(v->dev, &cbai, &v->cmd), "vkAllocateCommandBuffers");

    const VkSemaphoreCreateInfo semci = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    check_vk(vkCreateSemaphore(v->dev, &semci, NULL, &v->sem_acq), "vkCreateSemaphore");
    check_vk(vkCreateSemaphore(v->dev, &semci, NULL, &v->sem_ren), "vkCreateSemaphore");
    const VkFenceCreateInfo fci = {
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        .flags = VK_FENCE_CREATE_SIGNALED_BIT,
    };
    check_vk(vkCreateFence(v->dev, &fci, NULL, &v->fence), "vkCreateFence");

    // Depth attachment (D32_SFLOAT)
    const VkImageCreateInfo dici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_D32_SFLOAT,
        .extent = {v->swap_ext.width, v->swap_ext.height, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    check_vk(vkCreateImage(v->dev, &dici, NULL, &v->depth_img), "vkCreateImage(depth)");
    VkMemoryRequirements dmr;
    vkGetImageMemoryRequirements(v->dev, v->depth_img, &dmr);
    const VkMemoryAllocateInfo dmai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = dmr.size,
        .memoryTypeIndex =
            find_mem_type(&v->mem_props, dmr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
    };
    check_vk(vkAllocateMemory(v->dev, &dmai, NULL, &v->depth_mem), "vkAllocateMemory(depth)");
    check_vk(vkBindImageMemory(v->dev, v->depth_img, v->depth_mem, 0), "vkBindImageMemory(depth)");
    const VkImageViewCreateInfo dvci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = v->depth_img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = VK_FORMAT_D32_SFLOAT,
        .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
    };
    check_vk(vkCreateImageView(v->dev, &dvci, NULL, &v->depth_view), "vkCreateImageView(depth)");

    // Procedural 128x128 faceted grid texture
    const uint32_t TW = 128, TH = 128;
    const VkImageCreateInfo tici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .extent = {TW, TH, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    check_vk(vkCreateImage(v->dev, &tici, NULL, &v->tex_img), "vkCreateImage(tex)");
    VkMemoryRequirements tmr;
    vkGetImageMemoryRequirements(v->dev, v->tex_img, &tmr);
    const VkMemoryAllocateInfo tmai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = tmr.size,
        .memoryTypeIndex =
            find_mem_type(&v->mem_props, tmr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
    };
    check_vk(vkAllocateMemory(v->dev, &tmai, NULL, &v->tex_mem), "vkAllocateMemory(tex)");
    check_vk(vkBindImageMemory(v->dev, v->tex_img, v->tex_mem, 0), "vkBindImageMemory(tex)");
    const VkImageViewCreateInfo tvci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = v->tex_img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    check_vk(vkCreateImageView(v->dev, &tvci, NULL, &v->tex_view), "vkCreateImageView(tex)");

    VkBuffer st_buf = VK_NULL_HANDLE;
    VkDeviceMemory st_mem = VK_NULL_HANDLE;
    create_buf(v, TW * TH * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &st_buf,
               &st_mem);
    uint8_t *tpx = NULL;
    check_vk(vkMapMemory(v->dev, st_mem, 0, TW * TH * 4, 0, (void **)&tpx), "vkMapMemory(tex)");
    for (uint32_t y = 0; y < TH; ++y) {
        for (uint32_t x = 0; x < TW; ++x) {
            const bool edge = ((x & 15u) == 0u) || ((y & 15u) == 0u);
            const bool checker = (((x >> 4) ^ (y >> 4)) & 1u) != 0u;
            uint8_t *p = tpx + (y * TW + x) * 4;
            if (edge) {
                p[0] = 240; p[1] = 245; p[2] = 255; p[3] = 255;
            } else if (checker) {
                p[0] = 195; p[1] = 210; p[2] = 235; p[3] = 255;
            } else {
                p[0] = 120; p[1] = 145; p[2] = 185; p[3] = 255;
            }
        }
    }
    vkUnmapMemory(v->dev, st_mem);

    const VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkBeginCommandBuffer(v->cmd, &cbbi);
    const VkImageMemoryBarrier tb0 = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = v->tex_img,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    vkCmdPipelineBarrier(v->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, NULL, 0, NULL, 1, &tb0);
    const VkBufferImageCopy bic = {
        .bufferOffset = 0,
        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .imageExtent = {TW, TH, 1},
    };
    vkCmdCopyBufferToImage(v->cmd, st_buf, v->tex_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                           &bic);
    const VkImageMemoryBarrier tb1 = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = v->tex_img,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    vkCmdPipelineBarrier(v->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, NULL, 0, NULL, 1, &tb1);
    vkEndCommandBuffer(v->cmd);
    const VkSubmitInfo usub = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &v->cmd,
    };
    vkQueueSubmit(v->queue, 1, &usub, VK_NULL_HANDLE);
    vkQueueWaitIdle(v->queue);
    vkDestroyBuffer(v->dev, st_buf, NULL);
    vkFreeMemory(v->dev, st_mem, NULL);

    const VkSamplerCreateInfo samp_ci = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
    };
    check_vk(vkCreateSampler(v->dev, &samp_ci, NULL, &v->sampler), "vkCreateSampler");

    build_procedural_meshes(v);

    // Star particle SSBO (64 quads x 6 verts x 32 B = 12288 B, laid out to match MeshVert stride 32 B!)
    create_buf(v, 64 * 6 * 32,
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
               VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &v->star_ssbo, &v->star_mem);

    create_buf(v, sizeof(FrameUbo) * 16, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
               &v->ubo_buf, &v->ubo_mem);
    check_vk(vkMapMemory(v->dev, v->ubo_mem, 0, sizeof(FrameUbo) * 16, 0, &v->ubo_map),
             "vkMapMemory(ubo)");

    // Render pass (Color + D32_SFLOAT Depth)
    const VkAttachmentDescription atts[2] = {
        {
            .format = v->swap_fmt,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
        },
        {
            .format = VK_FORMAT_D32_SFLOAT,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        },
    };
    const VkAttachmentReference cref = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    const VkAttachmentReference dref = {1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    const VkSubpassDescription subp = {
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = 1,
        .pColorAttachments = &cref,
        .pDepthStencilAttachment = &dref,
    };
    const VkSubpassDependency dep = {
        .srcSubpass = VK_SUBPASS_EXTERNAL,
        .dstSubpass = 0,
        .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                         VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
    };
    const VkRenderPassCreateInfo rpci = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 2,
        .pAttachments = atts,
        .subpassCount = 1,
        .pSubpasses = &subp,
        .dependencyCount = 1,
        .pDependencies = &dep,
    };
    check_vk(vkCreateRenderPass(v->dev, &rpci, NULL, &v->rp), "vkCreateRenderPass");

    for (uint32_t i = 0; i < v->image_count; ++i) {
        const VkImageViewCreateInfo ivci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = v->images[i],
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = v->swap_fmt,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        check_vk(vkCreateImageView(v->dev, &ivci, NULL, &v->views[i]), "vkCreateImageView(swap)");
        const VkImageView fb_atts[2] = {v->views[i], v->depth_view};
        const VkFramebufferCreateInfo fbci = {
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            .renderPass = v->rp,
            .attachmentCount = 2,
            .pAttachments = fb_atts,
            .width = v->swap_ext.width,
            .height = v->swap_ext.height,
            .layers = 1,
        };
        check_vk(vkCreateFramebuffer(v->dev, &fbci, NULL, &v->framebuffers[i]),
                 "vkCreateFramebuffer");
    }

    // Compute pipeline
    const VkDescriptorSetLayoutBinding cbind = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                                VK_SHADER_STAGE_COMPUTE_BIT, NULL};
    const VkDescriptorSetLayoutCreateInfo cdslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &cbind,
    };
    check_vk(vkCreateDescriptorSetLayout(v->dev, &cdslci, NULL, &v->comp_dsl),
             "vkCreateDescriptorSetLayout(comp)");
    const VkPushConstantRange cpcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(CompPush)};
    const VkPipelineLayoutCreateInfo cplci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &v->comp_dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &cpcr,
    };
    check_vk(vkCreatePipelineLayout(v->dev, &cplci, NULL, &v->comp_pl),
             "vkCreatePipelineLayout(comp)");
    VkShaderModule cmod = make_shader(v->dev, bench_comp_spv, sizeof(bench_comp_spv));
    const VkComputePipelineCreateInfo cmpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
                  VK_SHADER_STAGE_COMPUTE_BIT, cmod, "main", NULL},
        .layout = v->comp_pl,
    };
    check_vk(vkCreateComputePipelines(v->dev, VK_NULL_HANDLE, 1, &cmpci, NULL, &v->comp_pipe),
             "vkCreateComputePipelines");
    vkDestroyShaderModule(v->dev, cmod, NULL);

    // Graphics pipeline
    const VkDescriptorSetLayoutBinding gbinds[2] = {
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1,
         VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
    };
    const VkDescriptorSetLayoutCreateInfo gdslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 2,
        .pBindings = gbinds,
    };
    check_vk(vkCreateDescriptorSetLayout(v->dev, &gdslci, NULL, &v->gfx_dsl),
             "vkCreateDescriptorSetLayout(gfx)");
    const VkPushConstantRange gpcr = {
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(DrawPush)};
    const VkPipelineLayoutCreateInfo gplci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &v->gfx_dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &gpcr,
    };
    check_vk(vkCreatePipelineLayout(v->dev, &gplci, NULL, &v->gfx_pl),
             "vkCreatePipelineLayout(gfx)");

    VkShaderModule vs = make_shader(v->dev, bench_vert_spv, sizeof(bench_vert_spv));
    VkShaderModule fs = make_shader(v->dev, bench_frag_spv, sizeof(bench_frag_spv));
    const VkPipelineShaderStageCreateInfo gstages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_VERTEX_BIT,
         vs, "main", NULL},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_FRAGMENT_BIT,
         fs, "main", NULL},
    };
    const VkVertexInputBindingDescription vbd = {0, 32, VK_VERTEX_INPUT_RATE_VERTEX};
    const VkVertexInputAttributeDescription vads[3] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 12},
        {2, 0, VK_FORMAT_R32G32_SFLOAT, 24},
    };
    const VkPipelineVertexInputStateCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = &vbd,
        .vertexAttributeDescriptionCount = 3,
        .pVertexAttributeDescriptions = vads,
    };
    const VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    const VkViewport vp = {0.0f, 0.0f, (float)v->swap_ext.width, (float)v->swap_ext.height, 0.0f,
                           1.0f};
    const VkRect2D sc = {{0, 0}, v->swap_ext};
    const VkPipelineViewportStateCreateInfo vpst = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .pViewports = &vp,
        .scissorCount = 1,
        .pScissors = &sc,
    };
    const VkPipelineRasterizationStateCreateInfo rs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE,
        .lineWidth = 1.0f,
    };
    const VkPipelineMultisampleStateCreateInfo ms = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    const VkPipelineDepthStencilStateCreateInfo ds = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE,
        .depthWriteEnable = VK_TRUE,
        .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
    };
    const VkPipelineColorBlendAttachmentState cba = {
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };
    const VkPipelineColorBlendStateCreateInfo cb = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &cba,
    };
    const VkGraphicsPipelineCreateInfo gpci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2,
        .pStages = gstages,
        .pVertexInputState = &vi,
        .pInputAssemblyState = &ia,
        .pViewportState = &vpst,
        .pRasterizationState = &rs,
        .pMultisampleState = &ms,
        .pDepthStencilState = &ds,
        .pColorBlendState = &cb,
        .layout = v->gfx_pl,
        .renderPass = v->rp,
        .subpass = 0,
    };
    check_vk(vkCreateGraphicsPipelines(v->dev, VK_NULL_HANDLE, 1, &gpci, NULL, &v->gfx_pipe),
             "vkCreateGraphicsPipelines");
    vkDestroyShaderModule(v->dev, vs, NULL);
    vkDestroyShaderModule(v->dev, fs, NULL);

    // Descriptor sets
    const VkDescriptorPoolSize psizes[3] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
    };
    const VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 2,
        .poolSizeCount = 3,
        .pPoolSizes = psizes,
    };
    check_vk(vkCreateDescriptorPool(v->dev, &dpci, NULL, &v->desc_pool), "vkCreateDescriptorPool");
    const VkDescriptorSetLayout dsls[2] = {v->comp_dsl, v->gfx_dsl};
    VkDescriptorSet sets[2];
    const VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = v->desc_pool,
        .descriptorSetCount = 2,
        .pSetLayouts = dsls,
    };
    check_vk(vkAllocateDescriptorSets(v->dev, &dsai, sets), "vkAllocateDescriptorSets");
    v->comp_ds = sets[0];
    v->gfx_ds = sets[1];

    const VkDescriptorBufferInfo sdbi = {v->star_ssbo, 0, 64 * 6 * 32};
    const VkDescriptorBufferInfo udbi = {v->ubo_buf, 0, sizeof(FrameUbo)};
    const VkDescriptorImageInfo tdii = {v->sampler, v->tex_view,
                                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkWriteDescriptorSet writes[3] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->comp_ds, 0, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &sdbi, NULL},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->gfx_ds, 0, 0, 1,
         VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, NULL, &udbi, NULL},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->gfx_ds, 1, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &tdii, NULL, NULL},
    };
    vkUpdateDescriptorSets(v->dev, 3, writes, 0, NULL);
}

static void fill_audio_buffer(BenchAudio *au, int idx, uint32_t theme) {
    static const double base_freqs[4] = {220.0, 246.94, 261.63, 293.66};
    const double fa = base_freqs[theme & 3u];
    const double fb = fa * 1.5; // Pure harmonic fifth
    const double step_a = 6.283185307179586 * fa / (double)AUDIO_RATE;
    const double step_b = 6.283185307179586 * fb / (double)AUDIO_RATE;
    int16_t *pcm = au->pcm_pages[idx];
    for (uint32_t i = 0; i < AUDIO_FRAMES; ++i) {
        int16_t s_l = 0, s_r = 0;
        if (!au->muted) {
            s_l = (int16_t)(sin(au->phase_a) * 1800.0 + sin(au->phase_b) * 900.0);
            s_r = (int16_t)(sin(au->phase_a) * 900.0 + sin(au->phase_b) * 1800.0);
        }
        pcm[i * 2 + 0] = s_l;
        pcm[i * 2 + 1] = s_r;
        au->phase_a += step_a;
        au->phase_b += step_b;
        if (au->phase_a > 6.283185307179586) au->phase_a -= 6.283185307179586;
        if (au->phase_b > 6.283185307179586) au->phase_b -= 6.283185307179586;
    }
}

static void init_audio(BenchAudio *au) {
    memset(au, 0, sizeof(*au));
    if (R_FAILED(audoutInitialize())) return;
    if (R_FAILED(audoutStartAudioOut())) {
        audoutExit();
        return;
    }
    au->active = true;
    const size_t data_bytes = AUDIO_FRAMES * 2 * sizeof(int16_t);
    const size_t alloc_bytes = (data_bytes + 0xFFFull) & ~0xFFFull;
    for (int i = 0; i < AUDIO_BUFS; ++i) {
        au->pcm_pages[i] = (int16_t *)aligned_alloc(0x1000, alloc_bytes);
        memset(au->pcm_pages[i], 0, alloc_bytes);
        au->bufs[i].next = NULL;
        au->bufs[i].buffer = au->pcm_pages[i];
        au->bufs[i].buffer_size = alloc_bytes;
        au->bufs[i].data_size = data_bytes;
        au->bufs[i].data_offset = 0;
        fill_audio_buffer(au, i, 0);
        if (R_SUCCEEDED(audoutAppendAudioOutBuffer(&au->bufs[i]))) {
            au->queued_total++;
        }
    }
}

static void pump_audio(BenchAudio *au, uint32_t theme) {
    if (!au->active) return;
    AudioOutBuffer *rel = NULL;
    u32 rel_cnt = 0;
    if (R_SUCCEEDED(audoutGetReleasedAudioOutBuffer(&rel, &rel_cnt)) && rel_cnt > 0 &&
        rel != NULL) {
        for (int i = 0; i < AUDIO_BUFS; ++i) {
            if (rel == &au->bufs[i]) {
                fill_audio_buffer(au, i, theme);
                if (R_SUCCEEDED(audoutAppendAudioOutBuffer(&au->bufs[i]))) {
                    au->queued_total++;
                }
                break;
            }
        }
    }
}

static void shutdown_audio(BenchAudio *au) {
    if (!au->active) return;
    audoutStopAudioOut();
    audoutExit();
    for (int i = 0; i < AUDIO_BUFS; ++i) {
        free(au->pcm_pages[i]);
    }
    memset(au, 0, sizeof(*au));
}

static void shutdown_bench_vk(BenchVk *v) {
    vkDeviceWaitIdle(v->dev);
    vkUnmapMemory(v->dev, v->ubo_mem);
    vkDestroyDescriptorPool(v->dev, v->desc_pool, NULL);
    vkDestroyPipeline(v->dev, v->gfx_pipe, NULL);
    vkDestroyPipelineLayout(v->dev, v->gfx_pl, NULL);
    vkDestroyDescriptorSetLayout(v->dev, v->gfx_dsl, NULL);
    vkDestroyPipeline(v->dev, v->comp_pipe, NULL);
    vkDestroyPipelineLayout(v->dev, v->comp_pl, NULL);
    vkDestroyDescriptorSetLayout(v->dev, v->comp_dsl, NULL);
    for (uint32_t i = 0; i < v->image_count; ++i) {
        vkDestroyFramebuffer(v->dev, v->framebuffers[i], NULL);
        vkDestroyImageView(v->dev, v->views[i], NULL);
    }
    vkDestroyRenderPass(v->dev, v->rp, NULL);
    vkDestroyBuffer(v->dev, v->ubo_buf, NULL);
    vkFreeMemory(v->dev, v->ubo_mem, NULL);
    vkDestroyBuffer(v->dev, v->star_ssbo, NULL);
    vkFreeMemory(v->dev, v->star_mem, NULL);
    vkDestroyBuffer(v->dev, v->mesh_vb, NULL);
    vkFreeMemory(v->dev, v->mesh_mem, NULL);
    vkDestroySampler(v->dev, v->sampler, NULL);
    vkDestroyImageView(v->dev, v->tex_view, NULL);
    vkDestroyImage(v->dev, v->tex_img, NULL);
    vkFreeMemory(v->dev, v->tex_mem, NULL);
    vkDestroyImageView(v->dev, v->depth_view, NULL);
    vkDestroyImage(v->dev, v->depth_img, NULL);
    vkFreeMemory(v->dev, v->depth_mem, NULL);
    vkDestroyFence(v->dev, v->fence, NULL);
    vkDestroySemaphore(v->dev, v->sem_ren, NULL);
    vkDestroySemaphore(v->dev, v->sem_acq, NULL);
    vkDestroyCommandPool(v->dev, v->cmd_pool, NULL);
    vkDestroySwapchainKHR(v->dev, v->swapchain, NULL);
    vkDestroyDevice(v->dev, NULL);
    vkDestroySurfaceKHR(v->instance, v->surface, NULL);
    vkDestroyInstance(v->instance, NULL);
}

int main(int argc, char *argv[]) {
    bool ctest_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--ctest") == 0) {
            ctest_mode = true;
        }
    }

    padConfigureInput(1, HidNpadStyleSet_NpadStandard);
    PadState pad;
    padInitializeDefault(&pad);

    BenchVk vk;
    memset(&vk, 0, sizeof(vk));
    init_bench_vk(&vk);

    BenchAudio audio;
    init_audio(&audio);

    static const float themes[4][3] = {
        {0.15f, 0.72f, 0.98f}, // Electric Sapphire
        {0.96f, 0.42f, 0.18f}, // Solar Ember
        {0.20f, 0.90f, 0.55f}, // Emerald Jade
        {0.78f, 0.35f, 0.96f}, // Amethyst Pulse
    };

    uint32_t theme_idx = 0;
    bool turbo = false;
    float cam_yaw = 0.35f;
    float cam_pitch = 0.32f;
    float cam_dist = 4.4f;

    const uint64_t tick_hz = armGetSystemTickFreq();
    uint64_t prev_tick = armGetSystemTick();
    float smooth_fps = 60.0f;

    for (uint32_t frame = 0; appletMainLoop(); ++frame) {
        padUpdate(&pad);
        const u64 down = padGetButtonsDown(&pad);
        if (down & HidNpadButton_Plus) break;
        if (down & HidNpadButton_A) theme_idx = (theme_idx + 1u) & 3u;
        if (down & HidNpadButton_B) turbo = !turbo;
        if (down & HidNpadButton_X) audio.muted = !audio.muted;

        const HidAnalogStickState ls = padGetStickPos(&pad, 0);
        const HidAnalogStickState rs = padGetStickPos(&pad, 1);
        if (abs(ls.x) > 3500) cam_yaw += ((float)ls.x / 32768.0f) * 0.045f;
        if (abs(ls.y) > 3500) cam_pitch += ((float)ls.y / 32768.0f) * 0.035f;
        if (cam_pitch > 1.25f) cam_pitch = 1.25f;
        if (cam_pitch < -1.25f) cam_pitch = -1.25f;
        if (abs(rs.y) > 3500) cam_dist -= ((float)rs.y / 32768.0f) * 0.08f;
        if (cam_dist < 2.5f) cam_dist = 2.5f;
        if (cam_dist > 8.0f) cam_dist = 8.0f;

        pump_audio(&audio, theme_idx);

        const uint64_t now_tick = armGetSystemTick();
        const double dt_s =
            (now_tick > prev_tick) ? ((double)(now_tick - prev_tick) / (double)tick_hz) : 0.016667;
        prev_tick = now_tick;
        const float inst_fps = (dt_s > 0.0005) ? (float)(1.0 / dt_s) : 60.0f;
        smooth_fps = smooth_fps * 0.88f + (inst_fps > 120.0f ? 60.0f : inst_fps) * 0.12f;
        float fps_ratio = smooth_fps / 60.0f;
        if (fps_ratio > 1.0f) fps_ratio = 1.0f;
        if (fps_ratio < 0.05f) fps_ratio = 0.05f;

        const float t = (float)frame * (turbo ? 0.045f : 0.020f);
        const float eye[3] = {
            cosf(cam_pitch) * sinf(cam_yaw) * cam_dist,
            sinf(cam_pitch) * cam_dist,
            cosf(cam_pitch) * cosf(cam_yaw) * cam_dist,
        };
        const float center[3] = {0.0f, 0.0f, 0.0f};
        const float up[3] = {0.0f, 1.0f, 0.0f};
        float proj[16], view[16], vp_mat[16];
        mat4_perspective_vk(proj, 0.95f,
                            (float)vk.swap_ext.width / (float)vk.swap_ext.height, 0.1f, 50.0f);
        mat4_look_at(view, eye, center, up);
        mat4_mul(vp_mat, proj, view);

        // Slot 0 = Torus UBO, Slots 1..6 = 6 Orbiting Crystal UBOs
        FrameUbo *ubos = (FrameUbo *)vk.ubo_map;
        mat4_rot_yx_translate_scale(ubos[0].model, t * 0.9f, t * 0.55f, 0.0f, 0.0f, 0.0f, 1.0f);
        mat4_mul(ubos[0].mvp, vp_mat, ubos[0].model);
        ubos[0].eye_pos[0] = eye[0];
        ubos[0].eye_pos[1] = eye[1];
        ubos[0].eye_pos[2] = eye[2];
        ubos[0].eye_pos[3] = 1.0f;
        ubos[0].params[0] = t;
        ubos[0].params[1] = (float)theme_idx;
        ubos[0].params[2] = fps_ratio;
        ubos[0].params[3] = (audio.active && !audio.muted) ? 1.0f : 0.0f;

        for (uint32_t c = 0; c < 6; ++c) {
            const float ang = t * 1.1f + (float)c * 1.04719755f;
            const float ox = cosf(ang) * 2.35f;
            const float oy = sinf(t * 2.0f + (float)c) * 0.42f;
            const float oz = sinf(ang) * 2.35f;
            FrameUbo *cu = &ubos[1 + c];
            mat4_rot_yx_translate_scale(cu->model, -ang * 1.8f, t * 1.3f, ox, oy, oz, 0.38f);
            mat4_mul(cu->mvp, vp_mat, cu->model);
            memcpy(cu->eye_pos, ubos[0].eye_pos, 16);
            memcpy(cu->params, ubos[0].params, 16);
        }

        check_vk(vkWaitForFences(vk.dev, 1, &vk.fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
        check_vk(vkResetFences(vk.dev, 1, &vk.fence), "vkResetFences");

        uint32_t img_idx = 0;
        vkAcquireNextImageKHR(vk.dev, vk.swapchain, UINT64_MAX, vk.sem_acq, VK_NULL_HANDLE,
                              &img_idx);

        const VkCommandBufferBeginInfo cbbi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        vkResetCommandBuffer(vk.cmd, 0);
        vkBeginCommandBuffer(vk.cmd, &cbbi);

        // Compute pass: animate starfield SSBO
        vkCmdBindPipeline(vk.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk.comp_pipe);
        vkCmdBindDescriptorSets(vk.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk.comp_pl, 0, 1,
                                &vk.comp_ds, 0, NULL);
        const CompPush cpush = {t, (float)theme_idx, turbo ? 2.2f : 1.0f, 0.0f};
        vkCmdPushConstants(vk.cmd, vk.comp_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cpush),
                           &cpush);
        vkCmdDispatch(vk.cmd, 2, 1, 1);

        const VkBufferMemoryBarrier sbar = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = vk.star_ssbo,
            .offset = 0,
            .size = 64 * 6 * 32,
        };
        vkCmdPipelineBarrier(vk.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, 0, NULL, 1, &sbar, 0, NULL);

        const VkClearValue clears[2] = {
            {.color = {{0.04f, 0.06f, 0.11f, 1.0f}}},
            {.depthStencil = {1.0f, 0}},
        };
        const VkRenderPassBeginInfo rpbi = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = vk.rp,
            .framebuffer = vk.framebuffers[img_idx],
            .renderArea = {{0, 0}, vk.swap_ext},
            .clearValueCount = 2,
            .pClearValues = clears,
        };
        vkCmdBeginRenderPass(vk.cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, vk.gfx_pipe);

        // 1. Starfield particles from compute SSBO
        uint32_t dyn_off = 0;
        vkCmdBindDescriptorSets(vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, vk.gfx_pl, 0, 1,
                                &vk.gfx_ds, 1, &dyn_off);
        VkDeviceSize zero_off = 0;
        vkCmdBindVertexBuffers(vk.cmd, 0, 1, &vk.star_ssbo, &zero_off);
        const DrawPush star_push = {{2.0f, 1.0f, 1.0f, 1.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        vkCmdPushConstants(vk.cmd, vk.gfx_pl,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                           sizeof(star_push), &star_push);
        vkCmdDraw(vk.cmd, 64 * 6, 1, 0, 0);

        // 2. Central 3D Torus
        vkCmdBindVertexBuffers(vk.cmd, 0, 1, &vk.mesh_vb, &zero_off);
        const float *tc = themes[theme_idx];
        const DrawPush torus_push = {{0.0f, tc[0], tc[1], tc[2]}, {0.0f, 0.0f, 0.0f, 0.0f}};
        vkCmdPushConstants(vk.cmd, vk.gfx_pl,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                           sizeof(torus_push), &torus_push);
        vkCmdDraw(vk.cmd, vk.torus_verts, 1, 0, 0);

        // 3. 6 Orbiting Crystal Octahedra
        for (uint32_t c = 0; c < 6; ++c) {
            dyn_off = (1u + c) * sizeof(FrameUbo);
            vkCmdBindDescriptorSets(vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, vk.gfx_pl, 0, 1,
                                    &vk.gfx_ds, 1, &dyn_off);
            const float *cc = themes[(theme_idx + 1u + (c & 1u)) & 3u];
            const DrawPush cry_push = {{0.0f, cc[0], cc[1], cc[2]}, {0.0f, 0.0f, 0.0f, 0.0f}};
            vkCmdPushConstants(vk.cmd, vk.gfx_pl,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                               sizeof(cry_push), &cry_push);
            vkCmdDraw(vk.cmd, vk.crystal_verts, 1, vk.crystal_offset_verts, 0);
        }

        // 4. Top-left 60 FPS status HUD bar (background track + live green FPS fill + audio pip)
        dyn_off = 0;
        vkCmdBindDescriptorSets(vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, vk.gfx_pl, 0, 1,
                                &vk.gfx_ds, 1, &dyn_off);
        const DrawPush hud_bg = {{1.0f, 0.12f, 0.16f, 0.24f}, {-0.92f, -0.90f, -0.32f, -0.84f}};
        vkCmdPushConstants(vk.cmd, vk.gfx_pl,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                           sizeof(hud_bg), &hud_bg);
        vkCmdDraw(vk.cmd, 6, 1, 0, 0);

        const float fill_x1 = -0.915f + 0.59f * fps_ratio;
        const DrawPush hud_fg = {
            {1.0f, (fps_ratio > 0.85f) ? 0.15f : 0.92f, (fps_ratio > 0.85f) ? 0.88f : 0.65f, 0.35f},
            {-0.915f, -0.892f, fill_x1, -0.848f}};
        vkCmdPushConstants(vk.cmd, vk.gfx_pl,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                           sizeof(hud_fg), &hud_fg);
        vkCmdDraw(vk.cmd, 6, 1, 0, 0);

        vkCmdEndRenderPass(vk.cmd);
        check_vk(vkEndCommandBuffer(vk.cmd), "vkEndCommandBuffer");

        const VkPipelineStageFlags ws = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        const VkSubmitInfo sub = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .waitSemaphoreCount = 1,
            .pWaitSemaphores = &vk.sem_acq,
            .pWaitDstStageMask = &ws,
            .commandBufferCount = 1,
            .pCommandBuffers = &vk.cmd,
            .signalSemaphoreCount = 1,
            .pSignalSemaphores = &vk.sem_ren,
        };
        check_vk(vkQueueSubmit(vk.queue, 1, &sub, vk.fence), "vkQueueSubmit");
        const VkPresentInfoKHR pres = {
            .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
            .waitSemaphoreCount = 1,
            .pWaitSemaphores = &vk.sem_ren,
            .swapchainCount = 1,
            .pSwapchains = &vk.swapchain,
            .pImageIndices = &img_idx,
        };
        vkQueuePresentKHR(vk.queue, &pres);

        if (ctest_mode && frame >= 7) {
            FILE *fp = fopen("sdmc:/mariachii_bench.txt", "w");
            if (fp) {
                fprintf(fp, "BENCH_PASS frames=%u ext=%ux%u audio_active=%d audio_queued=%llu\n",
                        frame + 1, vk.swap_ext.width, vk.swap_ext.height, audio.active ? 1 : 0,
                        (unsigned long long)audio.queued_total);
                fclose(fp);
            }
            break;
        }
    }

    shutdown_audio(&audio);
    shutdown_bench_vk(&vk);
    return 0;
}
