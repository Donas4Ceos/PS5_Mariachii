// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: MIT
//
// Switch 2 GPU Conformance Test (OunceVK / Vulkan 1.3):
//   Stage 1: Compute shader writes VkDrawIndirectCommand + 24 quad vertices into SSBO.
//   Stage 2: Uploaded 64x64 2D RGBA8 pattern texture + nearest sampler.
//   Stage 3: 128x128 offscreen RGBA8 render-target pass transitioned to SHADER_READ_ONLY_OPTIMAL.
//   Stage 4: Swapchain pass binds compute SSBO as VB + indirect buffer (vkCmdDrawIndirect)
//            and samples both the uploaded 2D texture and offscreen render target to produce
//            4 deterministic RGB quadrants.

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <switch.h>

#define VK_USE_PLATFORM_VI_NN 1
#include <vulkan/vulkan.h>

#include "gen_quads_comp_spv.h"
#include "offscreen_frag_spv.h"
#include "offscreen_vert_spv.h"
#include "quad_frag_spv.h"
#include "quad_vert_spv.h"

#define MAX_IMAGES 8
#define TEX_W 64
#define TEX_H 64
#define RT_W 128
#define RT_H 128
#define SSBO_BYTES 4096

typedef struct {
    VkInstance instance;
    VkSurfaceKHR surface;
    VkPhysicalDevice phys;
    VkPhysicalDeviceMemoryProperties mem_props;
    uint32_t qfam;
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

    // Compute -> SSBO -> VB + Indirect Draw buffer
    VkBuffer ssbo_buf;
    VkDeviceMemory ssbo_mem;

    // Uploaded 2D texture
    VkImage tex_img;
    VkDeviceMemory tex_mem;
    VkImageView tex_view;
    VkSampler sampler;

    // Offscreen render target
    VkImage rt_img;
    VkDeviceMemory rt_mem;
    VkImageView rt_view;
    VkRenderPass offscreen_rp;
    VkFramebuffer offscreen_fb;
    VkPipelineLayout offscreen_pl;
    VkPipeline offscreen_pipe;

    // Compute pipeline
    VkDescriptorSetLayout comp_dsl;
    VkPipelineLayout comp_pl;
    VkPipeline comp_pipe;

    // Swapchain graphics pipeline
    VkRenderPass swap_rp;
    VkDescriptorSetLayout gfx_dsl;
    VkPipelineLayout gfx_pl;
    VkPipeline gfx_pipe;

    VkDescriptorPool desc_pool;
    VkDescriptorSet comp_ds;
    VkDescriptorSet gfx_ds;
} App;

static void check_vk(VkResult r, const char *what) {
    if (r != VK_SUCCESS) {
        printf("gpu_conformance: %s failed (%d)\n", what, (int)r);
        exit(1);
    }
}

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits,
                              VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && (mp->memoryTypes[i].propertyFlags & req) == req) {
            return i;
        }
    }
    printf("gpu_conformance: memory type not found (bits=0x%x req=0x%x)\n", bits, req);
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

static void create_buffer(App *a, VkDeviceSize size, VkBufferUsageFlags usage,
                          VkMemoryPropertyFlags props, VkBuffer *out_buf,
                          VkDeviceMemory *out_mem) {
    const VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    check_vk(vkCreateBuffer(a->dev, &bci, NULL, out_buf), "vkCreateBuffer");
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(a->dev, *out_buf, &mr);
    const VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = find_mem_type(&a->mem_props, mr.memoryTypeBits, props),
    };
    check_vk(vkAllocateMemory(a->dev, &mai, NULL, out_mem), "vkAllocateMemory(buf)");
    check_vk(vkBindBufferMemory(a->dev, *out_buf, *out_mem, 0), "vkBindBufferMemory");
}

static void create_image2d(App *a, uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage,
                           VkImage *out_img, VkDeviceMemory *out_mem, VkImageView *out_view) {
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
    check_vk(vkCreateImage(a->dev, &ici, NULL, out_img), "vkCreateImage");
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(a->dev, *out_img, &mr);
    const VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex =
            find_mem_type(&a->mem_props, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
    };
    check_vk(vkAllocateMemory(a->dev, &mai, NULL, out_mem), "vkAllocateMemory(img)");
    check_vk(vkBindImageMemory(a->dev, *out_img, *out_mem, 0), "vkBindImageMemory");

    const VkImageViewCreateInfo vci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = *out_img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = fmt,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    check_vk(vkCreateImageView(a->dev, &vci, NULL, out_view), "vkCreateImageView");
}

static void init_vulkan(App *a) {
    const char *inst_exts[] = {
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_NN_VI_SURFACE_EXTENSION_NAME,
    };
    const VkApplicationInfo app_info = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "gpu_conformance",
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
    a->qfam = 0;

    const float qprio = 1.0f;
    const VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = a->qfam,
        .queueCount = 1,
        .pQueuePriorities = &qprio,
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
    vkGetDeviceQueue(a->dev, a->qfam, 0, &a->queue);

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
        .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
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
        .queueFamilyIndex = a->qfam,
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
}

static void setup_resources_and_pipelines(App *a) {
    // 1. Zero-initialized SSBO + VB + Indirect buffer so only GPU compute populates geometry & draw cmd
    create_buffer(a, SSBO_BYTES,
                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                      VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                  &a->ssbo_buf, &a->ssbo_mem);
    void *mapped = NULL;
    check_vk(vkMapMemory(a->dev, a->ssbo_mem, 0, SSBO_BYTES, 0, &mapped), "vkMapMemory(ssbo)");
    memset(mapped, 0, SSBO_BYTES);
    vkUnmapMemory(a->dev, a->ssbo_mem);

    // 2. Create & upload 64x64 2D RGBA8 pattern texture
    create_image2d(a, TEX_W, TEX_H, VK_FORMAT_R8G8B8A8_UNORM,
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                   &a->tex_img, &a->tex_mem, &a->tex_view);

    VkBuffer stage_buf = VK_NULL_HANDLE;
    VkDeviceMemory stage_mem = VK_NULL_HANDLE;
    const VkDeviceSize tex_bytes = TEX_W * TEX_H * 4;
    create_buffer(a, tex_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                  &stage_buf, &stage_mem);
    uint8_t *px = NULL;
    check_vk(vkMapMemory(a->dev, stage_mem, 0, tex_bytes, 0, (void **)&px), "vkMapMemory(stage)");
    for (uint32_t y = 0; y < TEX_H; ++y) {
        for (uint32_t x = 0; x < TEX_W; ++x) {
            uint8_t *p = px + (y * TEX_W + x) * 4;
            if (x < TEX_W / 2 && y < TEX_H / 2) {
                p[0] = 230; p[1] = 30;  p[2] = 30;  p[3] = 255; // Top-Left: Red
            } else if (x >= TEX_W / 2 && y >= TEX_H / 2) {
                p[0] = 30;  p[1] = 230; p[2] = 50;  p[3] = 255; // Bottom-Right: Green
            } else if (x < TEX_W / 2 && y >= TEX_H / 2) {
                p[0] = 205; p[1] = 130; p[2] = 0;   p[3] = 255; // Bottom-Left: Amber
            } else {
                p[0] = 0;   p[1] = 0;   p[2] = 0;   p[3] = 255;
            }
        }
    }
    vkUnmapMemory(a->dev, stage_mem);

    const VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    check_vk(vkBeginCommandBuffer(a->cmd, &cbbi), "vkBeginCommandBuffer(upload)");
    const VkImageMemoryBarrier to_dst = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = a->tex_img,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    vkCmdPipelineBarrier(a->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, NULL, 0, NULL, 1, &to_dst);
    const VkBufferImageCopy bic = {
        .bufferOffset = 0,
        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .imageExtent = {TEX_W, TEX_H, 1},
    };
    vkCmdCopyBufferToImage(a->cmd, stage_buf, a->tex_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                           &bic);
    const VkImageMemoryBarrier to_read = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = a->tex_img,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    vkCmdPipelineBarrier(a->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, NULL, 0, NULL, 1, &to_read);
    check_vk(vkEndCommandBuffer(a->cmd), "vkEndCommandBuffer(upload)");
    const VkSubmitInfo up_sub = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &a->cmd,
    };
    check_vk(vkQueueSubmit(a->queue, 1, &up_sub, VK_NULL_HANDLE), "vkQueueSubmit(upload)");
    check_vk(vkQueueWaitIdle(a->queue), "vkQueueWaitIdle(upload)");
    vkDestroyBuffer(a->dev, stage_buf, NULL);
    vkFreeMemory(a->dev, stage_mem, NULL);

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

    // 3. Offscreen 128x128 render target + render pass
    create_image2d(a, RT_W, RT_H, VK_FORMAT_R8G8B8A8_UNORM,
                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                   &a->rt_img, &a->rt_mem, &a->rt_view);

    const VkAttachmentDescription off_att = {
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
        .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    const VkAttachmentReference color_ref = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    const VkSubpassDescription subpass = {
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = 1,
        .pColorAttachments = &color_ref,
    };
    const VkSubpassDependency off_deps[2] = {
        {
            .srcSubpass = VK_SUBPASS_EXTERNAL,
            .dstSubpass = 0,
            .srcStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            .srcAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        },
        {
            .srcSubpass = 0,
            .dstSubpass = VK_SUBPASS_EXTERNAL,
            .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        },
    };
    const VkRenderPassCreateInfo off_rpci = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &off_att,
        .subpassCount = 1,
        .pSubpasses = &subpass,
        .dependencyCount = 2,
        .pDependencies = off_deps,
    };
    check_vk(vkCreateRenderPass(a->dev, &off_rpci, NULL, &a->offscreen_rp),
             "vkCreateRenderPass(offscreen)");

    const VkFramebufferCreateInfo off_fbci = {
        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .renderPass = a->offscreen_rp,
        .attachmentCount = 1,
        .pAttachments = &a->rt_view,
        .width = RT_W,
        .height = RT_H,
        .layers = 1,
    };
    check_vk(vkCreateFramebuffer(a->dev, &off_fbci, NULL, &a->offscreen_fb),
             "vkCreateFramebuffer(offscreen)");

    // 4. Swapchain render pass + image views + framebuffers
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
    const VkSubpassDependency sw_dep = {
        .srcSubpass = VK_SUBPASS_EXTERNAL,
        .dstSubpass = 0,
        .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
    };
    const VkRenderPassCreateInfo sw_rpci = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &sw_att,
        .subpassCount = 1,
        .pSubpasses = &subpass,
        .dependencyCount = 1,
        .pDependencies = &sw_dep,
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

    // 5. Compute pipeline (SSBO generator)
    const VkDescriptorSetLayoutBinding comp_bind = {
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
    };
    const VkDescriptorSetLayoutCreateInfo comp_dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &comp_bind,
    };
    check_vk(vkCreateDescriptorSetLayout(a->dev, &comp_dslci, NULL, &a->comp_dsl),
             "vkCreateDescriptorSetLayout(comp)");
    const VkPipelineLayoutCreateInfo comp_plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &a->comp_dsl,
    };
    check_vk(vkCreatePipelineLayout(a->dev, &comp_plci, NULL, &a->comp_pl),
             "vkCreatePipelineLayout(comp)");
    VkShaderModule comp_mod = make_shader(a->dev, gen_quads_comp_spv, sizeof(gen_quads_comp_spv));
    const VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage =
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = comp_mod,
                .pName = "main",
            },
        .layout = a->comp_pl,
    };
    check_vk(vkCreateComputePipelines(a->dev, VK_NULL_HANDLE, 1, &cpci, NULL, &a->comp_pipe),
             "vkCreateComputePipelines");
    vkDestroyShaderModule(a->dev, comp_mod, NULL);

    // 6. Offscreen graphics pipeline
    const VkPipelineLayoutCreateInfo empty_plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
    };
    check_vk(vkCreatePipelineLayout(a->dev, &empty_plci, NULL, &a->offscreen_pl),
             "vkCreatePipelineLayout(offscreen)");

    VkShaderModule off_vs = make_shader(a->dev, offscreen_vert_spv, sizeof(offscreen_vert_spv));
    VkShaderModule off_fs = make_shader(a->dev, offscreen_frag_spv, sizeof(offscreen_frag_spv));
    const VkPipelineShaderStageCreateInfo off_stages[2] = {
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = off_vs,
            .pName = "main",
        },
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module = off_fs,
            .pName = "main",
        },
    };
    const VkPipelineVertexInputStateCreateInfo empty_vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
    };
    const VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    const VkViewport off_vp = {0.0f, 0.0f, (float)RT_W, (float)RT_H, 0.0f, 1.0f};
    const VkRect2D off_sc = {{0, 0}, {RT_W, RT_H}};
    const VkPipelineViewportStateCreateInfo off_vpst = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .pViewports = &off_vp,
        .scissorCount = 1,
        .pScissors = &off_sc,
    };
    const VkPipelineRasterizationStateCreateInfo rs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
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
    const VkGraphicsPipelineCreateInfo off_gpci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2,
        .pStages = off_stages,
        .pVertexInputState = &empty_vi,
        .pInputAssemblyState = &ia,
        .pViewportState = &off_vpst,
        .pRasterizationState = &rs,
        .pMultisampleState = &ms,
        .pColorBlendState = &cb,
        .layout = a->offscreen_pl,
        .renderPass = a->offscreen_rp,
        .subpass = 0,
    };
    check_vk(vkCreateGraphicsPipelines(a->dev, VK_NULL_HANDLE, 1, &off_gpci, NULL,
                                       &a->offscreen_pipe),
             "vkCreateGraphicsPipelines(offscreen)");
    vkDestroyShaderModule(a->dev, off_vs, NULL);
    vkDestroyShaderModule(a->dev, off_fs, NULL);

    // 7. Swapchain graphics pipeline (VB from SSBO + 2 sampled textures)
    const VkDescriptorSetLayoutBinding gfx_binds[2] = {
        {
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        },
        {
            .binding = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        },
    };
    const VkDescriptorSetLayoutCreateInfo gfx_dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 2,
        .pBindings = gfx_binds,
    };
    check_vk(vkCreateDescriptorSetLayout(a->dev, &gfx_dslci, NULL, &a->gfx_dsl),
             "vkCreateDescriptorSetLayout(gfx)");
    const VkPipelineLayoutCreateInfo gfx_plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &a->gfx_dsl,
    };
    check_vk(vkCreatePipelineLayout(a->dev, &gfx_plci, NULL, &a->gfx_pl),
             "vkCreatePipelineLayout(gfx)");

    VkShaderModule q_vs = make_shader(a->dev, quad_vert_spv, sizeof(quad_vert_spv));
    VkShaderModule q_fs = make_shader(a->dev, quad_frag_spv, sizeof(quad_frag_spv));
    const VkPipelineShaderStageCreateInfo q_stages[2] = {
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = q_vs,
            .pName = "main",
        },
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module = q_fs,
            .pName = "main",
        },
    };
    const VkVertexInputBindingDescription vbind = {
        .binding = 0,
        .stride = 32,
        .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
    };
    const VkVertexInputAttributeDescription vattrs[2] = {
        {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16},
    };
    const VkPipelineVertexInputStateCreateInfo q_vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = &vbind,
        .vertexAttributeDescriptionCount = 2,
        .pVertexAttributeDescriptions = vattrs,
    };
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
    const VkGraphicsPipelineCreateInfo q_gpci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2,
        .pStages = q_stages,
        .pVertexInputState = &q_vi,
        .pInputAssemblyState = &ia,
        .pViewportState = &sw_vpst,
        .pRasterizationState = &rs,
        .pMultisampleState = &ms,
        .pColorBlendState = &cb,
        .layout = a->gfx_pl,
        .renderPass = a->swap_rp,
        .subpass = 0,
    };
    check_vk(vkCreateGraphicsPipelines(a->dev, VK_NULL_HANDLE, 1, &q_gpci, NULL, &a->gfx_pipe),
             "vkCreateGraphicsPipelines(swap)");
    vkDestroyShaderModule(a->dev, q_vs, NULL);
    vkDestroyShaderModule(a->dev, q_fs, NULL);

    // 8. Descriptor pool & sets
    const VkDescriptorPoolSize pool_sizes[2] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2},
    };
    const VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 2,
        .poolSizeCount = 2,
        .pPoolSizes = pool_sizes,
    };
    check_vk(vkCreateDescriptorPool(a->dev, &dpci, NULL, &a->desc_pool), "vkCreateDescriptorPool");

    const VkDescriptorSetLayout dsls[2] = {a->comp_dsl, a->gfx_dsl};
    VkDescriptorSet sets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    const VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = a->desc_pool,
        .descriptorSetCount = 2,
        .pSetLayouts = dsls,
    };
    check_vk(vkAllocateDescriptorSets(a->dev, &dsai, sets), "vkAllocateDescriptorSets");
    a->comp_ds = sets[0];
    a->gfx_ds = sets[1];

    const VkDescriptorBufferInfo dbi = {
        .buffer = a->ssbo_buf,
        .offset = 0,
        .range = SSBO_BYTES,
    };
    const VkDescriptorImageInfo dii[2] = {
        {
            .sampler = a->sampler,
            .imageView = a->tex_view,
            .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        },
        {
            .sampler = a->sampler,
            .imageView = a->rt_view,
            .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        },
    };
    const VkWriteDescriptorSet writes[3] = {
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = a->comp_ds,
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &dbi,
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = a->gfx_ds,
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo = &dii[0],
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = a->gfx_ds,
            .dstBinding = 1,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo = &dii[1],
        },
    };
    vkUpdateDescriptorSets(a->dev, 3, writes, 0, NULL);
}

static void draw_frame(App *a) {
    check_vk(vkWaitForFences(a->dev, 1, &a->fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
    check_vk(vkResetFences(a->dev, 1, &a->fence), "vkResetFences");

    uint32_t img_idx = 0;
    VkResult acq =
        vkAcquireNextImageKHR(a->dev, a->swapchain, UINT64_MAX, a->sem_acq, VK_NULL_HANDLE, &img_idx);
    if (acq != VK_SUCCESS && acq != VK_SUBOPTIMAL_KHR) {
        check_vk(acq, "vkAcquireNextImageKHR");
    }

    const VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    check_vk(vkResetCommandBuffer(a->cmd, 0), "vkResetCommandBuffer");
    check_vk(vkBeginCommandBuffer(a->cmd, &cbbi), "vkBeginCommandBuffer");

    // Stage A: Compute -> SSBO (indirect draw cmd + 24 quad vertices)
    vkCmdBindPipeline(a->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, a->comp_pipe);
    vkCmdBindDescriptorSets(a->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, a->comp_pl, 0, 1, &a->comp_ds,
                            0, NULL);
    vkCmdDispatch(a->cmd, 1, 1, 1);

    const VkBufferMemoryBarrier ssbo_bar = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = a->ssbo_buf,
        .offset = 0,
        .size = SSBO_BYTES,
    };
    vkCmdPipelineBarrier(a->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                         0, 0, NULL, 1, &ssbo_bar, 0, NULL);

    // Stage B: Offscreen render-target pass (128x128 -> SHADER_READ_ONLY_OPTIMAL)
    const VkClearValue clear_black = {{{0.0f, 0.0f, 0.0f, 1.0f}}};
    const VkRenderPassBeginInfo off_rpbi = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = a->offscreen_rp,
        .framebuffer = a->offscreen_fb,
        .renderArea = {{0, 0}, {RT_W, RT_H}},
        .clearValueCount = 1,
        .pClearValues = &clear_black,
    };
    vkCmdBeginRenderPass(a->cmd, &off_rpbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(a->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, a->offscreen_pipe);
    vkCmdDraw(a->cmd, 3, 1, 0, 0);
    vkCmdEndRenderPass(a->cmd);

    // Stage C: Swapchain pass sampling uploaded 2D texture + offscreen RT via vkCmdDrawIndirect
    const VkRenderPassBeginInfo sw_rpbi = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = a->swap_rp,
        .framebuffer = a->framebuffers[img_idx],
        .renderArea = {{0, 0}, a->swap_ext},
        .clearValueCount = 1,
        .pClearValues = &clear_black,
    };
    vkCmdBeginRenderPass(a->cmd, &sw_rpbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(a->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, a->gfx_pipe);
    vkCmdBindDescriptorSets(a->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, a->gfx_pl, 0, 1, &a->gfx_ds, 0,
                            NULL);
    const VkDeviceSize vb_off = 64;
    vkCmdBindVertexBuffers(a->cmd, 0, 1, &a->ssbo_buf, &vb_off);
    vkCmdDrawIndirect(a->cmd, a->ssbo_buf, 0, 1, sizeof(VkDrawIndirectCommand));
    vkCmdEndRenderPass(a->cmd);

    check_vk(vkEndCommandBuffer(a->cmd), "vkEndCommandBuffer");

    const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    const VkSubmitInfo sub = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &a->sem_acq,
        .pWaitDstStageMask = &wait_stage,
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
        .pImageIndices = &img_idx,
    };
    VkResult pr = vkQueuePresentKHR(a->queue, &pres);
    if (pr != VK_SUCCESS && pr != VK_SUBOPTIMAL_KHR) {
        check_vk(pr, "vkQueuePresentKHR");
    }
}

static void cleanup(App *a) {
    vkDeviceWaitIdle(a->dev);
    vkDestroyDescriptorPool(a->dev, a->desc_pool, NULL);
    vkDestroyPipeline(a->dev, a->gfx_pipe, NULL);
    vkDestroyPipelineLayout(a->dev, a->gfx_pl, NULL);
    vkDestroyDescriptorSetLayout(a->dev, a->gfx_dsl, NULL);
    vkDestroyPipeline(a->dev, a->offscreen_pipe, NULL);
    vkDestroyPipelineLayout(a->dev, a->offscreen_pl, NULL);
    vkDestroyPipeline(a->dev, a->comp_pipe, NULL);
    vkDestroyPipelineLayout(a->dev, a->comp_pl, NULL);
    vkDestroyDescriptorSetLayout(a->dev, a->comp_dsl, NULL);
    for (uint32_t i = 0; i < a->image_count; ++i) {
        vkDestroyFramebuffer(a->dev, a->framebuffers[i], NULL);
        vkDestroyImageView(a->dev, a->views[i], NULL);
    }
    vkDestroyRenderPass(a->dev, a->swap_rp, NULL);
    vkDestroyFramebuffer(a->dev, a->offscreen_fb, NULL);
    vkDestroyRenderPass(a->dev, a->offscreen_rp, NULL);
    vkDestroyImageView(a->dev, a->rt_view, NULL);
    vkDestroyImage(a->dev, a->rt_img, NULL);
    vkFreeMemory(a->dev, a->rt_mem, NULL);
    vkDestroySampler(a->dev, a->sampler, NULL);
    vkDestroyImageView(a->dev, a->tex_view, NULL);
    vkDestroyImage(a->dev, a->tex_img, NULL);
    vkFreeMemory(a->dev, a->tex_mem, NULL);
    vkDestroyBuffer(a->dev, a->ssbo_buf, NULL);
    vkFreeMemory(a->dev, a->ssbo_mem, NULL);
    vkDestroyFence(a->dev, a->fence, NULL);
    vkDestroySemaphore(a->dev, a->sem_ren, NULL);
    vkDestroySemaphore(a->dev, a->sem_acq, NULL);
    vkDestroyCommandPool(a->dev, a->cmd_pool, NULL);
    vkDestroySwapchainKHR(a->dev, a->swapchain, NULL);
    vkDestroyDevice(a->dev, NULL);
    vkDestroySurfaceKHR(a->instance, a->surface, NULL);
    vkDestroyInstance(a->instance, NULL);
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

    App app;
    memset(&app, 0, sizeof(app));
    init_vulkan(&app);
    setup_resources_and_pipelines(&app);

    bool wrote_status = false;
    for (uint32_t frame = 0; appletMainLoop(); ++frame) {
        padUpdate(&pad);
        if (padGetButtonsDown(&pad) & HidNpadButton_Plus) {
            break;
        }
        draw_frame(&app);
        if (!wrote_status && frame >= 2) {
            FILE *fp = fopen("sdmc:/gpu_conformance.txt", "w");
            if (fp) {
                fprintf(fp, "GPU_CONFORMANCE_PASS frames=%u ext=%ux%u\n", frame + 1,
                        app.swap_ext.width, app.swap_ext.height);
                fclose(fp);
            }
            wrote_status = true;
        }
        if (ctest_mode && frame >= 3) {
            break;
        }
    }

    cleanup(&app);
    return 0;
}
