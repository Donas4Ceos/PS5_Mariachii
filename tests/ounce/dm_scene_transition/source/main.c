// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: MIT
//
// Switch 2 Direct Memory & Scene Transition Benchmark (`dm_scene_transition.nro`):
//   1. Allocates mixed compressible (structured pattern) + high-entropy incompressible
//      (xorshift64*) guest heap buffers and 1024x1024 RGBA8 DEVICE_LOCAL textures.
//   2. Renders 46 active 3D scene frames (9 render passes, 257 draws/frame) to arm
//      Mariachii's scene-transition heuristic.
//   3. Presents 14 low-draw loading-screen frames while tearing down Scene 1 assets,
//      triggering PurgeForSceneTransition() + BeginSceneTransitionReclaim().
//   4. Allocates fresh Scene 2 compressible + high-entropy textures/heap buffers under
//      a constrained --dm-mib pool, renders 4 active 3D Scene 2 frames (Cobalt Cyan),
//      completing EndSceneTransitionReclaim(), and writes sdmc:/transition_result.txt.

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <switch.h>

#define VK_USE_PLATFORM_VI_NN 1
#include <vulkan/vulkan.h>

#include "scene_frag_spv.h"
#include "scene_vert_spv.h"

#define MAX_IMAGES 8
#define MAX_SCENE_TEX 12
#define TEX_DIM 1024
#define MINI_RT_DIM 64

typedef struct {
    VkImage img;
    VkDeviceMemory mem;
    VkImageView view;
} GpuTex;

typedef struct {
    uint8_t *comp_heap;
    size_t comp_bytes;
    uint8_t *ent_heap;
    size_t ent_bytes;
    uint32_t tex_count;
    GpuTex tex[MAX_SCENE_TEX];
    uint64_t checksum;
} SceneAssets;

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

    VkCommandPool cmd_pool;
    VkCommandBuffer cmd;
    VkSemaphore sem_acq;
    VkSemaphore sem_ren;
    VkFence fence;

    VkSampler sampler;
    GpuTex mini_rt[2];
    VkRenderPass mini_rp;
    VkFramebuffer mini_fb[2];
    VkRenderPass swap_rp;

    VkDescriptorSetLayout dsl;
    VkPipelineLayout pl;
    VkPipeline mini_pipe;
    VkPipeline swap_pipe;
    VkDescriptorPool desc_pool;
    VkDescriptorSet ds[MAX_SCENE_TEX];
    VkDescriptorSet ui_ds;
    GpuTex ui_tex;

    VkBuffer stage_buf;
    VkDeviceMemory stage_mem;
    void *stage_map;
} App;

static void check_vk(VkResult r, const char *what) {
    if (r != VK_SUCCESS) {
        printf("dm_scene_transition: %s failed (%d)\n", what, (int)r);
        exit(1);
    }
}

static inline uint64_t xorshift64s(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545F4914F6CDD1DULL;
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

static void create_gpu_tex(App *a, uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage,
                           GpuTex *out) {
    const VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = fmt,
        .extent = {w, h, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    check_vk(vkCreateImage(a->dev, &ici, NULL, &out->img), "vkCreateImage");
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(a->dev, out->img, &mr);
    const VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex =
            find_mem_type(&a->mem_props, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
    };
    check_vk(vkAllocateMemory(a->dev, &mai, NULL, &out->mem), "vkAllocateMemory(img)");
    check_vk(vkBindImageMemory(a->dev, out->img, out->mem, 0), "vkBindImageMemory");

    const VkImageViewCreateInfo vci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = out->img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = fmt,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    check_vk(vkCreateImageView(a->dev, &vci, NULL, &out->view), "vkCreateImageView");
}

static void destroy_gpu_tex(App *a, GpuTex *t) {
    if (t->view) vkDestroyImageView(a->dev, t->view, NULL);
    if (t->img) vkDestroyImage(a->dev, t->img, NULL);
    if (t->mem) vkFreeMemory(a->dev, t->mem, NULL);
    memset(t, 0, sizeof(*t));
}

static void allocate_scene_assets(App *a, SceneAssets *sa, size_t comp_mib, size_t ent_mib,
                                  uint32_t comp_tex_cnt, uint32_t ent_tex_cnt, uint64_t seed) {
    memset(sa, 0, sizeof(*sa));
    sa->comp_bytes = comp_mib * 1024ull * 1024ull;
    sa->ent_bytes = ent_mib * 1024ull * 1024ull;

    sa->comp_heap = (uint8_t *)malloc(sa->comp_bytes);
    sa->ent_heap = (uint8_t *)malloc(sa->ent_bytes);
    if (!sa->comp_heap || !sa->ent_heap) {
        printf("dm_scene_transition: heap malloc failed\n");
        exit(1);
    }

    // Fill compressible heap with structured low-entropy tile records
    uint64_t *cp = (uint64_t *)sa->comp_heap;
    const size_t cwords = sa->comp_bytes / 8;
    for (size_t i = 0; i < cwords; ++i) {
        cp[i] = 0xA5A500005A5A0000ULL | (uint64_t)(i & 15u);
    }

    // Fill high-entropy incompressible heap with xorshift64* stream
    uint64_t rng = seed ? seed : 0x9E3779B97F4A7C15ULL;
    uint64_t *ep = (uint64_t *)sa->ent_heap;
    const size_t ewords = sa->ent_bytes / 8;
    uint64_t csum = 0;
    for (size_t i = 0; i < ewords; ++i) {
        const uint64_t v = xorshift64s(&rng);
        ep[i] = v;
        if ((i & 4095u) == 0u) csum ^= v;
    }
    sa->checksum = csum ^ cp[cwords / 2];

    // Allocate & upload 1024x1024 RGBA8 DEVICE_LOCAL textures (4 MiB each)
    const uint32_t total_tex = comp_tex_cnt + ent_tex_cnt;
    sa->tex_count = (total_tex > MAX_SCENE_TEX) ? MAX_SCENE_TEX : total_tex;
    const size_t tex_bytes = (size_t)TEX_DIM * TEX_DIM * 4u;

    for (uint32_t ti = 0; ti < sa->tex_count; ++ti) {
        create_gpu_tex(a, TEX_DIM, TEX_DIM, VK_FORMAT_R8G8B8A8_UNORM,
                       VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, &sa->tex[ti]);

        uint64_t *st = (uint64_t *)a->stage_map;
        const size_t swords = tex_bytes / 8u;
        if (ti < comp_tex_cnt) {
            const uint64_t pat = 0xFFFFFFFFFFFFFFFFULL;
            for (size_t w = 0; w < swords; ++w) {
                st[w] = ((w & 63u) < 32u) ? pat : 0xFF808080FF808080ULL;
            }
        } else {
            for (size_t w = 0; w < swords; ++w) {
                st[w] = xorshift64s(&rng);
            }
        }
        // Set center 8x8 block around (512, 512) to pure white (255,255,255,255) so sampled center
        // texel is exact 1.0 and multiplies cleanly with push-constant scene color!
        uint32_t *px32 = (uint32_t *)a->stage_map;
        for (uint32_t y = TEX_DIM / 2 - 4; y < TEX_DIM / 2 + 4; ++y) {
            for (uint32_t x = TEX_DIM / 2 - 4; x < TEX_DIM / 2 + 4; ++x) {
                px32[y * TEX_DIM + x] = 0xFFFFFFFFu;
            }
        }

        const VkCommandBufferBeginInfo cbbi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        check_vk(vkResetCommandBuffer(a->cmd, 0), "vkResetCommandBuffer(upload)");
        check_vk(vkBeginCommandBuffer(a->cmd, &cbbi), "vkBeginCommandBuffer(upload)");
        const VkImageMemoryBarrier b0 = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = 0,
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = sa->tex[ti].img,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        vkCmdPipelineBarrier(a->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &b0);
        const VkBufferImageCopy bic = {
            .bufferOffset = 0,
            .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .imageExtent = {TEX_DIM, TEX_DIM, 1},
        };
        vkCmdCopyBufferToImage(a->cmd, a->stage_buf, sa->tex[ti].img,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
        const VkImageMemoryBarrier b1 = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = sa->tex[ti].img,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        vkCmdPipelineBarrier(a->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, NULL, 0, NULL, 1, &b1);
        check_vk(vkEndCommandBuffer(a->cmd), "vkEndCommandBuffer(upload)");
        const VkSubmitInfo sub = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &a->cmd,
        };
        check_vk(vkQueueSubmit(a->queue, 1, &sub, VK_NULL_HANDLE), "vkQueueSubmit(upload)");
        check_vk(vkQueueWaitIdle(a->queue), "vkQueueWaitIdle(upload)");
    }

    // Bind every scene texture to its own descriptor set so all 48 MiB / 40 MiB are sampled
    for (uint32_t ti = 0; ti < sa->tex_count; ++ti) {
        const VkDescriptorImageInfo dii = {
            .sampler = a->sampler,
            .imageView = sa->tex[ti].view,
            .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        const VkWriteDescriptorSet wr = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = a->ds[ti],
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo = &dii,
        };
        vkUpdateDescriptorSets(a->dev, 1, &wr, 0, NULL);
    }
}

static void free_scene_assets(App *a, SceneAssets *sa) {
    vkDeviceWaitIdle(a->dev);
    for (uint32_t i = 0; i < sa->tex_count; ++i) {
        destroy_gpu_tex(a, &sa->tex[i]);
    }
    free(sa->comp_heap);
    free(sa->ent_heap);
    memset(sa, 0, sizeof(*sa));
}

static void init_app(App *a) {
    const char *inst_exts[] = {
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_NN_VI_SURFACE_EXTENSION_NAME,
    };
    const VkApplicationInfo app_info = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "dm_scene_transition",
        .apiVersion = VK_API_VERSION_1_3,
    };
    const VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app_info,
        .enabledExtensionCount = 2,
        .ppEnabledExtensionNames = inst_exts,
    };
    check_vk(vkCreateInstance(&ici, NULL, &a->instance), "vkCreateInstance");

    const VkViSurfaceCreateInfoNN sci = {
        .sType = VK_STRUCTURE_TYPE_VI_SURFACE_CREATE_INFO_NN,
        .window = nwindowGetDefault(),
    };
    check_vk(vkCreateViSurfaceNN(a->instance, &sci, NULL, &a->surface), "vkCreateViSurfaceNN");

    uint32_t pcnt = 1;
    check_vk(vkEnumeratePhysicalDevices(a->instance, &pcnt, &a->phys), "vkEnumeratePhysicalDevices");
    vkGetPhysicalDeviceMemoryProperties(a->phys, &a->mem_props);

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
    check_vk(vkCreateDevice(a->phys, &dci, NULL, &a->dev), "vkCreateDevice");
    vkGetDeviceQueue(a->dev, 0, 0, &a->queue);

    VkSurfaceCapabilitiesKHR caps;
    check_vk(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(a->phys, a->surface, &caps),
             "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
    uint32_t fcnt = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(a->phys, a->surface, &fcnt, NULL);
    VkSurfaceFormatKHR fmts[16];
    if (fcnt > 16) fcnt = 16;
    vkGetPhysicalDeviceSurfaceFormatsKHR(a->phys, a->surface, &fcnt, fmts);
    VkSurfaceFormatKHR chosen = fmts[0];
    for (uint32_t i = 0; i < fcnt; ++i) {
        if (fmts[i].format == VK_FORMAT_R8G8B8A8_UNORM ||
            fmts[i].format == VK_FORMAT_B8G8R8A8_UNORM) {
            chosen = fmts[i];
            break;
        }
    }
    a->swap_fmt = chosen.format;
    a->swap_ext = caps.currentExtent;

    const VkSwapchainCreateInfoKHR swci = {
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .surface = a->surface,
        .minImageCount = caps.minImageCount,
        .imageFormat = chosen.format,
        .imageColorSpace = chosen.colorSpace,
        .imageExtent = caps.currentExtent,
        .imageArrayLayers = 1,
        .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
        .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
        .presentMode = VK_PRESENT_MODE_FIFO_KHR,
        .clipped = VK_TRUE,
    };
    check_vk(vkCreateSwapchainKHR(a->dev, &swci, NULL, &a->swapchain), "vkCreateSwapchainKHR");
    a->image_count = MAX_IMAGES;
    check_vk(vkGetSwapchainImagesKHR(a->dev, a->swapchain, &a->image_count, a->images),
             "vkGetSwapchainImagesKHR");

    const VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = 0,
    };
    check_vk(vkCreateCommandPool(a->dev, &cpci, NULL, &a->cmd_pool), "vkCreateCommandPool");
    const VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = a->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    check_vk(vkAllocateCommandBuffers(a->dev, &cbai, &a->cmd), "vkAllocateCommandBuffers");

    const VkSemaphoreCreateInfo semci = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    check_vk(vkCreateSemaphore(a->dev, &semci, NULL, &a->sem_acq), "vkCreateSemaphore");
    check_vk(vkCreateSemaphore(a->dev, &semci, NULL, &a->sem_ren), "vkCreateSemaphore");
    const VkFenceCreateInfo fci = {
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        .flags = VK_FENCE_CREATE_SIGNALED_BIT,
    };
    check_vk(vkCreateFence(a->dev, &fci, NULL, &a->fence), "vkCreateFence");

    // 4 MiB staging buffer for 1024x1024 RGBA8 uploads
    const VkDeviceSize stage_sz = (VkDeviceSize)TEX_DIM * TEX_DIM * 4u;
    const VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = stage_sz,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    check_vk(vkCreateBuffer(a->dev, &bci, NULL, &a->stage_buf), "vkCreateBuffer(stage)");
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(a->dev, a->stage_buf, &mr);
    const VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = find_mem_type(&a->mem_props, mr.memoryTypeBits,
                                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
    };
    check_vk(vkAllocateMemory(a->dev, &mai, NULL, &a->stage_mem), "vkAllocateMemory(stage)");
    check_vk(vkBindBufferMemory(a->dev, a->stage_buf, a->stage_mem, 0), "vkBindBufferMemory");
    check_vk(vkMapMemory(a->dev, a->stage_mem, 0, stage_sz, 0, &a->stage_map), "vkMapMemory");

    const VkSamplerCreateInfo samp_ci = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_NEAREST,
        .minFilter = VK_FILTER_NEAREST,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
    };
    check_vk(vkCreateSampler(a->dev, &samp_ci, NULL, &a->sampler), "vkCreateSampler");

    for (int i = 0; i < 2; ++i) {
        create_gpu_tex(a, MINI_RT_DIM, MINI_RT_DIM, VK_FORMAT_R8G8B8A8_UNORM,
                       VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                       &a->mini_rt[i]);
    }

    const VkAttachmentReference color_ref = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    const VkSubpassDescription subpass = {
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = 1,
        .pColorAttachments = &color_ref,
    };
    const VkSubpassDependency dep = {
        .srcSubpass = VK_SUBPASS_EXTERNAL,
        .dstSubpass = 0,
        .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
    };

    const VkAttachmentDescription mini_att = {
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
        .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    };
    const VkRenderPassCreateInfo mini_rpci = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &mini_att,
        .subpassCount = 1,
        .pSubpasses = &subpass,
        .dependencyCount = 1,
        .pDependencies = &dep,
    };
    check_vk(vkCreateRenderPass(a->dev, &mini_rpci, NULL, &a->mini_rp), "vkCreateRenderPass(mini)");
    for (int i = 0; i < 2; ++i) {
        const VkFramebufferCreateInfo fbci = {
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            .renderPass = a->mini_rp,
            .attachmentCount = 1,
            .pAttachments = &a->mini_rt[i].view,
            .width = MINI_RT_DIM,
            .height = MINI_RT_DIM,
            .layers = 1,
        };
        check_vk(vkCreateFramebuffer(a->dev, &fbci, NULL, &a->mini_fb[i]),
                 "vkCreateFramebuffer(mini)");
    }

    const VkAttachmentDescription sw_att = {
        .format = a->swap_fmt,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
        .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
    };
    const VkRenderPassCreateInfo sw_rpci = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &sw_att,
        .subpassCount = 1,
        .pSubpasses = &subpass,
        .dependencyCount = 1,
        .pDependencies = &dep,
    };
    check_vk(vkCreateRenderPass(a->dev, &sw_rpci, NULL, &a->swap_rp), "vkCreateRenderPass(swap)");
    for (uint32_t i = 0; i < a->image_count; ++i) {
        const VkImageViewCreateInfo vci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = a->images[i],
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = a->swap_fmt,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        check_vk(vkCreateImageView(a->dev, &vci, NULL, &a->views[i]), "vkCreateImageView(swap)");
        const VkFramebufferCreateInfo fbci = {
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            .renderPass = a->swap_rp,
            .attachmentCount = 1,
            .pAttachments = &a->views[i],
            .width = a->swap_ext.width,
            .height = a->swap_ext.height,
            .layers = 1,
        };
        check_vk(vkCreateFramebuffer(a->dev, &fbci, NULL, &a->framebuffers[i]),
                 "vkCreateFramebuffer(swap)");
    }

    const VkDescriptorSetLayoutBinding bind = {
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
    };
    const VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &bind,
    };
    check_vk(vkCreateDescriptorSetLayout(a->dev, &dslci, NULL, &a->dsl),
             "vkCreateDescriptorSetLayout");

    const VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0,
        .size = 16,
    };
    const VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &a->dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    check_vk(vkCreatePipelineLayout(a->dev, &plci, NULL, &a->pl), "vkCreatePipelineLayout");

    VkShaderModule vs = make_shader(a->dev, scene_vert_spv, sizeof(scene_vert_spv));
    VkShaderModule fs = make_shader(a->dev, scene_frag_spv, sizeof(scene_frag_spv));
    const VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_VERTEX_BIT,
         vs, "main", NULL},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_FRAGMENT_BIT,
         fs, "main", NULL},
    };
    const VkPipelineVertexInputStateCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
    };
    const VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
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
    const VkPipelineColorBlendAttachmentState cba = {
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };
    const VkPipelineColorBlendStateCreateInfo cb = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &cba,
    };

    const VkViewport mini_vp = {0.0f, 0.0f, (float)MINI_RT_DIM, (float)MINI_RT_DIM, 0.0f, 1.0f};
    const VkRect2D mini_sc = {{0, 0}, {MINI_RT_DIM, MINI_RT_DIM}};
    const VkPipelineViewportStateCreateInfo mini_vpst = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .pViewports = &mini_vp,
        .scissorCount = 1,
        .pScissors = &mini_sc,
    };
    VkGraphicsPipelineCreateInfo gpci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2,
        .pStages = stages,
        .pVertexInputState = &vi,
        .pInputAssemblyState = &ia,
        .pViewportState = &mini_vpst,
        .pRasterizationState = &rs,
        .pMultisampleState = &ms,
        .pColorBlendState = &cb,
        .layout = a->pl,
        .renderPass = a->mini_rp,
        .subpass = 0,
    };
    check_vk(vkCreateGraphicsPipelines(a->dev, VK_NULL_HANDLE, 1, &gpci, NULL, &a->mini_pipe),
             "vkCreateGraphicsPipelines(mini)");

    const VkViewport sw_vp = {0.0f, 0.0f, (float)a->swap_ext.width, (float)a->swap_ext.height,
                              0.0f, 1.0f};
    const VkRect2D sw_sc = {{0, 0}, a->swap_ext};
    const VkPipelineViewportStateCreateInfo sw_vpst = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .pViewports = &sw_vp,
        .scissorCount = 1,
        .pScissors = &sw_sc,
    };
    gpci.pViewportState = &sw_vpst;
    gpci.renderPass = a->swap_rp;
    check_vk(vkCreateGraphicsPipelines(a->dev, VK_NULL_HANDLE, 1, &gpci, NULL, &a->swap_pipe),
             "vkCreateGraphicsPipelines(swap)");

    vkDestroyShaderModule(a->dev, vs, NULL);
    vkDestroyShaderModule(a->dev, fs, NULL);

    const VkDescriptorPoolSize psz = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, MAX_SCENE_TEX + 1};
    const VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = MAX_SCENE_TEX + 1,
        .poolSizeCount = 1,
        .pPoolSizes = &psz,
    };
    check_vk(vkCreateDescriptorPool(a->dev, &dpci, NULL, &a->desc_pool), "vkCreateDescriptorPool");
    VkDescriptorSetLayout dsls[MAX_SCENE_TEX + 1];
    for (uint32_t i = 0; i < MAX_SCENE_TEX + 1; ++i) dsls[i] = a->dsl;
    VkDescriptorSet all_ds[MAX_SCENE_TEX + 1];
    const VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = a->desc_pool,
        .descriptorSetCount = MAX_SCENE_TEX + 1,
        .pSetLayouts = dsls,
    };
    check_vk(vkAllocateDescriptorSets(a->dev, &dsai, all_ds), "vkAllocateDescriptorSets");
    for (uint32_t i = 0; i < MAX_SCENE_TEX; ++i) a->ds[i] = all_ds[i];
    a->ui_ds = all_ds[MAX_SCENE_TEX];

    create_gpu_tex(a, 4, 4, VK_FORMAT_R8G8B8A8_UNORM,
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, &a->ui_tex);
    memset(a->stage_map, 0xFF, 4 * 4 * 4);
    const VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    check_vk(vkResetCommandBuffer(a->cmd, 0), "vkResetCommandBuffer(ui_tex)");
    check_vk(vkBeginCommandBuffer(a->cmd, &cbbi), "vkBeginCommandBuffer(ui_tex)");
    const VkImageMemoryBarrier ub0 = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = a->ui_tex.img,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    vkCmdPipelineBarrier(a->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &ub0);
    const VkBufferImageCopy ubic = {
        .bufferOffset = 0,
        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .imageExtent = {4, 4, 1},
    };
    vkCmdCopyBufferToImage(a->cmd, a->stage_buf, a->ui_tex.img,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ubic);
    const VkImageMemoryBarrier ub1 = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = a->ui_tex.img,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    vkCmdPipelineBarrier(a->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, NULL, 0, NULL, 1, &ub1);
    check_vk(vkEndCommandBuffer(a->cmd), "vkEndCommandBuffer(ui_tex)");
    const VkSubmitInfo usub = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &a->cmd,
    };
    check_vk(vkQueueSubmit(a->queue, 1, &usub, VK_NULL_HANDLE), "vkQueueSubmit(ui_tex)");
    check_vk(vkQueueWaitIdle(a->queue), "vkQueueWaitIdle(ui_tex)");
    const VkDescriptorImageInfo udii = {
        .sampler = a->sampler,
        .imageView = a->ui_tex.view,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    const VkWriteDescriptorSet uwr = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = a->ui_ds,
        .dstBinding = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .pImageInfo = &udii,
    };
    vkUpdateDescriptorSets(a->dev, 1, &uwr, 0, NULL);
}

static void render_3d_scene_frame(App *a, uint32_t tex_cnt, float r, float g, float b) {
    const uint32_t active_cnt = (tex_cnt > 0 && tex_cnt <= MAX_SCENE_TEX) ? tex_cnt : 1u;
    check_vk(vkWaitForFences(a->dev, 1, &a->fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
    check_vk(vkResetFences(a->dev, 1, &a->fence), "vkResetFences");

    uint32_t idx = 0;
    vkAcquireNextImageKHR(a->dev, a->swapchain, UINT64_MAX, a->sem_acq, VK_NULL_HANDLE, &idx);

    const VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkResetCommandBuffer(a->cmd, 0);
    vkBeginCommandBuffer(a->cmd, &cbbi);

    const VkClearValue clr = {{{0.0f, 0.0f, 0.0f, 1.0f}}};
    // 8 offscreen passes x 32 draws = 256 draws (+ 1 swapchain pass/draw = 9 passes, 257 draws)
    for (uint32_t p = 0; p < 8; ++p) {
        const VkRenderPassBeginInfo rpbi = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = a->mini_rp,
            .framebuffer = a->mini_fb[p & 1u],
            .renderArea = {{0, 0}, {MINI_RT_DIM, MINI_RT_DIM}},
            .clearValueCount = 1,
            .pClearValues = &clr,
        };
        vkCmdBeginRenderPass(a->cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(a->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, a->mini_pipe);
        for (uint32_t d = 0; d < 32; ++d) {
            const uint32_t ti = (p * 4u + (d & 3u)) % active_cnt;
            vkCmdBindDescriptorSets(a->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, a->pl, 0, 1,
                                    &a->ds[ti], 0, NULL);
            const float pc[4] = {r, g, b, 0.0f};
            vkCmdPushConstants(a->cmd, a->pl,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16,
                               pc);
            vkCmdDraw(a->cmd, 3, 1, 0, 0);
        }
        vkCmdEndRenderPass(a->cmd);
    }

    const VkRenderPassBeginInfo sw_rpbi = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = a->swap_rp,
        .framebuffer = a->framebuffers[idx],
        .renderArea = {{0, 0}, a->swap_ext},
        .clearValueCount = 1,
        .pClearValues = &clr,
    };
    vkCmdBeginRenderPass(a->cmd, &sw_rpbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(a->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, a->swap_pipe);
    vkCmdBindDescriptorSets(a->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, a->pl, 0, 1,
                            &a->ds[active_cnt - 1u], 0, NULL);
    const float pc_full[4] = {r, g, b, 1.0f};
    vkCmdPushConstants(a->cmd, a->pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                       16, pc_full);
    vkCmdDraw(a->cmd, 3, 1, 0, 0);
    vkCmdEndRenderPass(a->cmd);

    check_vk(vkEndCommandBuffer(a->cmd), "vkEndCommandBuffer");

    const VkPipelineStageFlags ws = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    const VkSubmitInfo sub = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &a->sem_acq,
        .pWaitDstStageMask = &ws,
        .commandBufferCount = 1,
        .pCommandBuffers = &a->cmd,
        .signalSemaphoreCount = 1,
        .pSignalSemaphores = &a->sem_ren,
    };
    check_vk(vkQueueSubmit(a->queue, 1, &sub, a->fence), "vkQueueSubmit");
    const VkPresentInfoKHR pres = {
        .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &a->sem_ren,
        .swapchainCount = 1,
        .pSwapchains = &a->swapchain,
        .pImageIndices = &idx,
    };
    vkQueuePresentKHR(a->queue, &pres);
}

static void render_loading_frame(App *a, uint32_t ui_draws) {
    check_vk(vkWaitForFences(a->dev, 1, &a->fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
    check_vk(vkResetFences(a->dev, 1, &a->fence), "vkResetFences");

    uint32_t idx = 0;
    vkAcquireNextImageKHR(a->dev, a->swapchain, UINT64_MAX, a->sem_acq, VK_NULL_HANDLE, &idx);

    const VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkResetCommandBuffer(a->cmd, 0);
    vkBeginCommandBuffer(a->cmd, &cbbi);

    VkPipelineStageFlags ws = VK_PIPELINE_STAGE_TRANSFER_BIT;
    if (ui_draws > 0u) {
        const VkClearValue clr = {{{40.0f / 255.0f, 30.0f / 255.0f, 15.0f / 255.0f, 1.0f}}};
        const VkRenderPassBeginInfo sw_rpbi = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = a->swap_rp,
            .framebuffer = a->framebuffers[idx],
            .renderArea = {{0, 0}, a->swap_ext},
            .clearValueCount = 1,
            .pClearValues = &clr,
        };
        vkCmdBeginRenderPass(a->cmd, &sw_rpbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(a->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, a->swap_pipe);
        vkCmdBindDescriptorSets(a->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, a->pl, 0, 1, &a->ui_ds, 0,
                                NULL);
        for (uint32_t d = 0; d < ui_draws; ++d) {
            const float pc[4] = {0.20f, 0.16f, 0.08f, 0.0f};
            vkCmdPushConstants(a->cmd, a->pl,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16,
                               pc);
            vkCmdDraw(a->cmd, 3, 1, 0, 0);
        }
        vkCmdEndRenderPass(a->cmd);
        ws = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    } else {
        const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        const VkImageMemoryBarrier b0 = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = 0,
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = a->images[idx],
            .subresourceRange = range,
        };
        vkCmdPipelineBarrier(a->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &b0);
        const VkClearColorValue amber = {{40.0f / 255.0f, 30.0f / 255.0f, 15.0f / 255.0f, 1.0f}};
        vkCmdClearColorImage(a->cmd, a->images[idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &amber,
                             1, &range);
        const VkImageMemoryBarrier b1 = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = 0,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = a->images[idx],
            .subresourceRange = range,
        };
        vkCmdPipelineBarrier(a->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, NULL, 0, NULL, 1, &b1);
    }
    check_vk(vkEndCommandBuffer(a->cmd), "vkEndCommandBuffer");
    const VkSubmitInfo sub = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &a->sem_acq,
        .pWaitDstStageMask = &ws,
        .commandBufferCount = 1,
        .pCommandBuffers = &a->cmd,
        .signalSemaphoreCount = 1,
        .pSignalSemaphores = &a->sem_ren,
    };
    check_vk(vkQueueSubmit(a->queue, 1, &sub, a->fence), "vkQueueSubmit");
    const VkPresentInfoKHR pres = {
        .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &a->sem_ren,
        .swapchainCount = 1,
        .pSwapchains = &a->swapchain,
        .pImageIndices = &idx,
    };
    vkQueuePresentKHR(a->queue, &pres);
}

static void shutdown_app(App *a) {
    vkDeviceWaitIdle(a->dev);
    destroy_gpu_tex(a, &a->ui_tex);
    vkUnmapMemory(a->dev, a->stage_mem);
    vkDestroyBuffer(a->dev, a->stage_buf, NULL);
    vkFreeMemory(a->dev, a->stage_mem, NULL);
    vkDestroyDescriptorPool(a->dev, a->desc_pool, NULL);
    vkDestroyPipeline(a->dev, a->swap_pipe, NULL);
    vkDestroyPipeline(a->dev, a->mini_pipe, NULL);
    vkDestroyPipelineLayout(a->dev, a->pl, NULL);
    vkDestroyDescriptorSetLayout(a->dev, a->dsl, NULL);
    for (uint32_t i = 0; i < a->image_count; ++i) {
        vkDestroyFramebuffer(a->dev, a->framebuffers[i], NULL);
        vkDestroyImageView(a->dev, a->views[i], NULL);
    }
    vkDestroyRenderPass(a->dev, a->swap_rp, NULL);
    for (int i = 0; i < 2; ++i) {
        vkDestroyFramebuffer(a->dev, a->mini_fb[i], NULL);
        destroy_gpu_tex(a, &a->mini_rt[i]);
    }
    vkDestroyRenderPass(a->dev, a->mini_rp, NULL);
    vkDestroySampler(a->dev, a->sampler, NULL);
    vkDestroyFence(a->dev, a->fence, NULL);
    vkDestroySemaphore(a->dev, a->sem_ren, NULL);
    vkDestroySemaphore(a->dev, a->sem_acq, NULL);
    vkDestroyCommandPool(a->dev, a->cmd_pool, NULL);
    vkDestroySwapchainKHR(a->dev, a->swapchain, NULL);
    vkDestroyDevice(a->dev, NULL);
    vkDestroySurfaceKHR(a->instance, a->surface, NULL);
    vkDestroyInstance(a->instance, NULL);
}

// Exercise every constituent 16 KiB mapping, including the edges of a 64 KiB guest unit.
static bool page_marks(uint8_t *base, size_t units, bool write_marks) {
    for (size_t step = 0; step < units; ++step) {
        const size_t i = write_marks ? step : units - 1u - step;
        volatile uint64_t *page = (volatile uint64_t *)(base + i * 65536u);
        for (size_t q = 0; q < 4; ++q) {
            const uint64_t marker = 0xC11DD00D00000000ULL | (i << 8) | q;
            const size_t pos = q * 2048u;
            if (write_marks) {
                page[pos] = marker;
                page[pos + 2047u] = ~marker;
            } else if (page[pos] != marker || page[pos + 2047u] != ~marker) {
                printf("dm_scene_transition: corrupted unit %zu region %zu\n", i, q);
                return false;
            }
        }
    }
    return true;
}

static int page_probe(void) {
    const size_t units = 288u * 16u;
    void *raw = malloc((units + 1u) * 65536u);
    if (!raw) return 1;
    uint8_t *base = (uint8_t *)(((uintptr_t)raw + 65535u) & ~(uintptr_t)65535u);
    const bool ok = page_marks(base, units, true) && page_marks(base, units, false);
    free(raw);
    if (!ok) return 1;
    FILE *fp = fopen("sdmc:/dm_page_probe.txt", "w");
    if (!fp) return 1;
    fputs("PAGE_PROBE_OK\n", fp);
    return fclose(fp) != 0;
}

int main(int argc, char *argv[]) {
    bool ctest_mode = false;
    bool ui_load_mode = false;
    bool heavy_frag_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--page-probe") == 0) {
            return page_probe();
        } else if (strcmp(argv[i], "--ctest") == 0) {
            ctest_mode = true;
        } else if (strcmp(argv[i], "--ui-load") == 0) {
            ui_load_mode = true;
        } else if (strcmp(argv[i], "--heavy-frag") == 0) {
            heavy_frag_mode = true;
        }
    }

    padConfigureInput(1, HidNpadStyleSet_NpadStandard);
    PadState pad;
    padInitializeDefault(&pad);

    App app;
    memset(&app, 0, sizeof(app));
    init_app(&app);

    uint8_t *frag_raw = NULL;
    uint8_t *frag_heap = NULL;
    const size_t frag_blocks = 96u;
    const size_t kBlock2M = 2ull * 1024ull * 1024ull;
    const size_t frag_bytes = frag_blocks * kBlock2M;
    if (heavy_frag_mode) {
        // Populate 96 x 2 MiB blocks with 29 high-entropy 64 KiB units + 3 compressible 64 KiB units
        // per 2 MiB block (288 freeable sub-units = 18 MiB across 3-hole blocks), reproducing the
        // exact 1..3 free-subunits/block fragmentation pattern via portable malloc + 2 MiB align.
        frag_raw = (uint8_t *)malloc(frag_bytes + kBlock2M);
        if (!frag_raw) {
            printf("dm_scene_transition: frag_raw malloc failed\n");
            exit(1);
        }
        frag_heap = (uint8_t *)(((uintptr_t)frag_raw + (kBlock2M - 1ull)) & ~(uintptr_t)(kBlock2M - 1ull));
        uint64_t frng = 0xCAFEBABE12345678ULL;
        for (size_t blk = 0; blk < frag_blocks; ++blk) {
            for (size_t sub = 0; sub < 32; ++sub) {
                uint64_t *up = (uint64_t *)(frag_heap + blk * kBlock2M + sub * 65536ull);
                if (sub < 29) {
                    for (size_t w = 0; w < 65536ull / 8ull; ++w) {
                        up[w] = xorshift64s(&frng);
                    }
                } else {
                    for (size_t w = 0; w < 65536ull / 8ull; ++w) {
                        up[w] = 0x55AA55AA00FF00FFULL | (uint64_t)(sub);
                    }
                }
            }
        }
        page_marks(frag_heap, frag_blocks * 32u, true);
    }

    SceneAssets scene;
    // Scene 1: 32 MiB compressible heap + 48 MiB high-entropy heap + 4 comp + 8 ent 4MiB textures = 128 MiB
    allocate_scene_assets(&app, &scene, 32, 48, 4, 8, 0x1122334455667788ULL);
    const uint64_t csum1 = scene.checksum;

    // Phase 1: 46 active 3D scene frames (Warm Coral RGB(220, 85, 55))
    for (uint32_t f = 0; f < 46 && appletMainLoop(); ++f) {
        padUpdate(&pad);
        render_3d_scene_frame(&app, scene.tex_count, 220.0f / 255.0f, 85.0f / 255.0f,
                              55.0f / 255.0f);
    }

    // Phase 2: loading-screen frames (ui_load_mode tears down Scene 1 at f=0 and draws 64 UI quads/frame;
    // heavy_frag_mode paces loading frames at 6 ms so uncapped headless runs give the background packer
    // realistic wall-clock time to compress 438 MiB before Phase 3 allocates Scene 2).
    const uint32_t free_frame = ui_load_mode ? 0u : 6u;
    const uint32_t load_draws = ui_load_mode ? 64u : 0u;
    const uint32_t load_frames = heavy_frag_mode ? 20u : 14u;
    for (uint32_t f = 0; f < load_frames && appletMainLoop(); ++f) {
        padUpdate(&pad);
        if (f == free_frame) {
            free_scene_assets(&app, &scene);
        }
        render_loading_frame(&app, load_draws);
        if (heavy_frag_mode) {
            svcSleepThread(6000000ULL);
        }
    }

    // Phase 3: Fresh Scene 2 mixed allocation (24 MiB comp + 32 MiB ent heap + 4 comp + 6 ent textures = 96 MiB)
    allocate_scene_assets(&app, &scene, 24, 32, 4, 6, 0xFFEEDDCCBBAA9988ULL);
    const uint64_t csum2 = scene.checksum;
    if (frag_heap && !page_marks(frag_heap, frag_blocks * 32u, false)) return 1;

    // Render Scene 2 active 3D frames (Cobalt Cyan RGB(25, 175, 235))
    bool wrote_result = false;
    for (uint32_t f = 0; appletMainLoop(); ++f) {
        padUpdate(&pad);
        if (padGetButtonsDown(&pad) & HidNpadButton_Plus) break;
        render_3d_scene_frame(&app, scene.tex_count, 25.0f / 255.0f, 175.0f / 255.0f,
                              235.0f / 255.0f);
        if (!wrote_result && f >= 3) {
            FILE *fp = fopen("sdmc:/transition_result.txt", "w");
            if (fp) {
                fprintf(fp, "PASS scene1_csum=0x%llx scene2_csum=0x%llx\n",
                        (unsigned long long)csum1, (unsigned long long)csum2);
                fclose(fp);
            }
            wrote_result = true;
            if (ctest_mode) break;
        }
    }

    free_scene_assets(&app, &scene);
    if (frag_raw) free(frag_raw);
    shutdown_app(&app);
    return 0;
}
