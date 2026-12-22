// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: MIT
// Render a texture once, then sample that previous frame's image using
// compute-generated indirect draws. The second submission never binds the
// history target as an attachment, so replay needs its previous contents.
#include <switch.h>
#define VK_USE_PLATFORM_VI_NN 1
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "history_vert_spv.h"
#include "history_frag_spv.h"
#include "indirect_comp_spv.h"
#include "tile_vert_spv.h"
#include "tile_frag_spv.h"

#define CHECK(expr) do { VkResult r = (expr); if (r != VK_SUCCESS) { \
    printf("gpu_history: %s failed (%d)\n", #expr, (int)r); exit(1); } } while (0)
#define ST(type) .sType = VK_STRUCTURE_TYPE_##type
enum { MAX_IMAGES = 8, BINDINGS = 8, MAX_SETS = 800, STRIDE = 4096 };
static const VkExtent2D history_size = {128, 128};

static VkInstance instance;
static VkSurfaceKHR surface;
static VkPhysicalDevice phys;
static VkDevice dev;
static VkQueue queue;
static VkCommandPool pool;
static VkCommandBuffer cmd;
static VkSemaphore acquired, ready[MAX_IMAGES];
static VkFence fence;
static VkSwapchainKHR swap;
static VkExtent2D extent;
static uint32_t image_count;
static VkImageView views[MAX_IMAGES], history_view;
static VkFramebuffer frames[MAX_IMAGES], history_frame;
static VkImage history;
static VkBuffer commands;
static VkDeviceMemory history_mem, command_mem;
static VkSampler sampler;
static VkRenderPass screen_pass, history_pass;
static VkPipeline produce, generate, sample;
static VkPipelineLayout produce_layout, generate_layout, sample_layout;
static VkDescriptorSetLayout gen_dsl, sample_dsl;
static VkDescriptorPool descriptors;
static VkDescriptorSet gen_sets[MAX_SETS], sample_set;

static VkDeviceMemory allocate(VkMemoryRequirements req, VkMemoryPropertyFlags properties) {
    VkPhysicalDeviceMemoryProperties props;
    vkGetPhysicalDeviceMemoryProperties(phys, &props);
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if ((req.memoryTypeBits & (1u << i)) && (props.memoryTypes[i].propertyFlags & properties) == properties) {
            VkDeviceMemory mem;
            CHECK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){ST(MEMORY_ALLOCATE_INFO),
                .allocationSize = req.size, .memoryTypeIndex = i}, NULL, &mem));
            return mem;
        }
    }
    exit(1);
}

static VkRenderPass make_pass(VkFormat format, VkImageLayout final_layout) {
    VkAttachmentDescription color = {.format = format, .samples = VK_SAMPLE_COUNT_1_BIT,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED, .finalLayout = final_layout};
    VkAttachmentReference ref = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub = {.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = 1, .pColorAttachments = &ref};
    VkSubpassDependency deps[] = {
        {.srcSubpass = VK_SUBPASS_EXTERNAL, .dstSubpass = 0,
         .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT},
        {.srcSubpass = 0, .dstSubpass = VK_SUBPASS_EXTERNAL,
         .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT}
    };
    VkRenderPass pass;
    CHECK(vkCreateRenderPass(dev, &(VkRenderPassCreateInfo){ST(RENDER_PASS_CREATE_INFO),
        .attachmentCount = 1, .pAttachments = &color, .subpassCount = 1, .pSubpasses = &sub,
        .dependencyCount = final_layout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR ? 1 : 2, .pDependencies = deps},
        NULL, &pass));
    return pass;
}

static VkFramebuffer framebuffer(VkRenderPass pass, VkImage image, VkFormat fmt, VkExtent2D size, VkImageView *view) {
    CHECK(vkCreateImageView(dev, &(VkImageViewCreateInfo){ST(IMAGE_VIEW_CREATE_INFO), .image = image,
        .format = fmt, .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}, NULL, view));
    VkFramebuffer fb;
    CHECK(vkCreateFramebuffer(dev, &(VkFramebufferCreateInfo){ST(FRAMEBUFFER_CREATE_INFO),
        .renderPass = pass, .attachmentCount = 1, .pAttachments = view,
        .width = size.width, .height = size.height, .layers = 1}, NULL, &fb));
    return fb;
}

static void init(void) {
    const char *exts[] = {VK_KHR_SURFACE_EXTENSION_NAME, VK_NN_VI_SURFACE_EXTENSION_NAME};
    CHECK(vkCreateInstance(&(VkInstanceCreateInfo){ST(INSTANCE_CREATE_INFO),
        .pApplicationInfo = &(VkApplicationInfo){ST(APPLICATION_INFO), .pApplicationName = "gpu_history",
                                                 .apiVersion = VK_API_VERSION_1_3},
        .enabledExtensionCount = 2, .ppEnabledExtensionNames = exts}, NULL, &instance));
    CHECK(vkCreateViSurfaceNN(instance, &(VkViSurfaceCreateInfoNN){ST(VI_SURFACE_CREATE_INFO_NN),
        .window = nwindowGetDefault()}, NULL, &surface));
    uint32_t n = 1;
    CHECK(vkEnumeratePhysicalDevices(instance, &n, &phys));
    const char *swap_ext = VK_KHR_SWAPCHAIN_EXTENSION_NAME;
    const float priority = 1;
    CHECK(vkCreateDevice(phys, &(VkDeviceCreateInfo){ST(DEVICE_CREATE_INFO),
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){ST(DEVICE_QUEUE_CREATE_INFO),
            .queueFamilyIndex = 0, .queueCount = 1, .pQueuePriorities = &priority},
        .enabledExtensionCount = 1, .ppEnabledExtensionNames = &swap_ext}, NULL, &dev));
    vkGetDeviceQueue(dev, 0, 0, &queue);
    VkSurfaceCapabilitiesKHR caps;
    CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(phys, surface, &caps));
    extent = caps.currentExtent;
    VkSurfaceFormatKHR formats[16];
    n = 16;
    CHECK(vkGetPhysicalDeviceSurfaceFormatsKHR(phys, surface, &n, formats));
    uint32_t i = 0;
    while (i < n && formats[i].format != VK_FORMAT_R8G8B8A8_UNORM &&
           formats[i].format != VK_FORMAT_B8G8R8A8_UNORM) ++i;
    if (i == n) exit(1);
    CHECK(vkCreateSwapchainKHR(dev, &(VkSwapchainCreateInfoKHR){ST(SWAPCHAIN_CREATE_INFO_KHR),
        .surface = surface, .minImageCount = caps.minImageCount, .imageFormat = formats[i].format,
        .imageColorSpace = formats[i].colorSpace, .imageExtent = extent, .imageArrayLayers = 1,
        .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, .preTransform = caps.currentTransform,
        .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, .presentMode = VK_PRESENT_MODE_FIFO_KHR,
        .clipped = VK_TRUE}, NULL, &swap));
    screen_pass = make_pass(formats[i].format, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    VkImage images[MAX_IMAGES];
    image_count = MAX_IMAGES;
    CHECK(vkGetSwapchainImagesKHR(dev, swap, &image_count, images));
    VkSemaphoreCreateInfo sem = {ST(SEMAPHORE_CREATE_INFO)};
    CHECK(vkCreateSemaphore(dev, &sem, NULL, &acquired));
    for (uint32_t j = 0; j < image_count; ++j) {
        frames[j] = framebuffer(screen_pass, images[j], formats[i].format, extent, &views[j]);
        CHECK(vkCreateSemaphore(dev, &sem, NULL, &ready[j]));
    }
    CHECK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){ST(COMMAND_POOL_CREATE_INFO),
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT}, NULL, &pool));
    CHECK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){ST(COMMAND_BUFFER_ALLOCATE_INFO),
        .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1}, &cmd));
    CHECK(vkCreateFence(dev, &(VkFenceCreateInfo){ST(FENCE_CREATE_INFO),
        .flags = VK_FENCE_CREATE_SIGNALED_BIT}, NULL, &fence));

    const VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
    CHECK(vkCreateImage(dev, &(VkImageCreateInfo){ST(IMAGE_CREATE_INFO), .imageType = VK_IMAGE_TYPE_2D,
        .format = fmt, .extent = {history_size.width, history_size.height, 1}, .mipLevels = 1,
        .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT}, NULL, &history));
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(dev, history, &req);
    history_mem = allocate(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    CHECK(vkBindImageMemory(dev, history, history_mem, 0));
    history_pass = make_pass(fmt, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    history_frame = framebuffer(history_pass, history, fmt, history_size, &history_view);
    CHECK(vkCreateSampler(dev, &(VkSamplerCreateInfo){ST(SAMPLER_CREATE_INFO),
        .magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE}, NULL, &sampler));
}

static VkPipelineShaderStageCreateInfo shader(VkShaderStageFlagBits stage, const uint32_t *code, size_t bytes) {
    VkShaderModule mod;
    CHECK(vkCreateShaderModule(dev, &(VkShaderModuleCreateInfo){ST(SHADER_MODULE_CREATE_INFO),
        .codeSize = bytes, .pCode = code}, NULL, &mod));
    return (VkPipelineShaderStageCreateInfo){ST(PIPELINE_SHADER_STAGE_CREATE_INFO),
        .stage = stage, .module = mod, .pName = "main"};
}
#define SHADER(stage, name) shader(VK_SHADER_STAGE_##stage##_BIT, name, sizeof(name))

static VkPipeline graphics(VkPipelineLayout layout, VkRenderPass pass, VkExtent2D size,
                           VkPipelineShaderStageCreateInfo vs, VkPipelineShaderStageCreateInfo fs) {
    VkPipelineShaderStageCreateInfo stages[] = {vs, fs};
    VkViewport vp = {0, 0, size.width, size.height, 0, 1};
    VkRect2D scissor = {{0, 0}, size};
    VkGraphicsPipelineCreateInfo info = {ST(GRAPHICS_PIPELINE_CREATE_INFO),
        .layout = layout, .renderPass = pass, .stageCount = 2, .pStages = stages,
        .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){ST(PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO)},
        .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){ST(PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO),
            .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST},
        .pViewportState = &(VkPipelineViewportStateCreateInfo){ST(PIPELINE_VIEWPORT_STATE_CREATE_INFO),
            .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &scissor},
        .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){ST(PIPELINE_RASTERIZATION_STATE_CREATE_INFO),
            .lineWidth = 1, .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE},
        .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo){ST(PIPELINE_MULTISAMPLE_STATE_CREATE_INFO),
            .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT},
        .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo){ST(PIPELINE_COLOR_BLEND_STATE_CREATE_INFO),
            .attachmentCount = 1, .pAttachments = &(VkPipelineColorBlendAttachmentState){.colorWriteMask = 15}}};
    VkPipeline pipeline;
    CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &info, NULL, &pipeline));
    vkDestroyShaderModule(dev, vs.module, NULL);
    vkDestroyShaderModule(dev, fs.module, NULL);
    return pipeline;
}

static VkPipelineLayout layout(VkDescriptorSetLayout *dsl, VkShaderStageFlags stage, uint32_t bytes) {
    VkPipelineLayout pl;
    CHECK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){ST(PIPELINE_LAYOUT_CREATE_INFO),
        .setLayoutCount = dsl != NULL, .pSetLayouts = dsl, .pushConstantRangeCount = bytes != 0,
        .pPushConstantRanges = &(VkPushConstantRange){stage, 0, bytes}}, NULL, &pl));
    return pl;
}

static void setup(uint32_t sets) {
    const VkDeviceSize size = sets * BINDINGS * STRIDE;
    CHECK(vkCreateBuffer(dev, &(VkBufferCreateInfo){ST(BUFFER_CREATE_INFO), .size = size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT}, NULL, &commands));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, commands, &req);
    command_mem = allocate(req, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    CHECK(vkBindBufferMemory(dev, commands, command_mem, 0));
    void *mapped;
    CHECK(vkMapMemory(dev, command_mem, 0, size, 0, &mapped));
    memset(mapped, 0, size);
    vkUnmapMemory(dev, command_mem);

    VkDescriptorPoolSize counts[] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, sets * BINDINGS},
                                      {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1}};
    CHECK(vkCreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){ST(DESCRIPTOR_POOL_CREATE_INFO),
        .maxSets = sets + 1, .poolSizeCount = 2, .pPoolSizes = counts}, NULL, &descriptors));
    VkDescriptorSetLayoutBinding bindings[BINDINGS];
    for (uint32_t b = 0; b < BINDINGS; ++b) {
        bindings[b] = (VkDescriptorSetLayoutBinding){b, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                                     VK_SHADER_STAGE_COMPUTE_BIT, NULL};
    }
    CHECK(vkCreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){ST(DESCRIPTOR_SET_LAYOUT_CREATE_INFO),
        .bindingCount = BINDINGS, .pBindings = bindings}, NULL, &gen_dsl));
    for (uint32_t i = 0; i < sets; ++i) {
        CHECK(vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){ST(DESCRIPTOR_SET_ALLOCATE_INFO),
            .descriptorPool = descriptors, .descriptorSetCount = 1, .pSetLayouts = &gen_dsl}, &gen_sets[i]));
        VkDescriptorBufferInfo slices[BINDINGS];
        for (uint32_t b = 0; b < BINDINGS; ++b) {
            slices[b] = (VkDescriptorBufferInfo){commands, (i * BINDINGS + b) * STRIDE, 32};
        }
        vkUpdateDescriptorSets(dev, 1, &(VkWriteDescriptorSet){ST(WRITE_DESCRIPTOR_SET),
            .dstSet = gen_sets[i], .descriptorCount = BINDINGS, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = slices}, 0, NULL);
    }
    VkDescriptorSetLayoutBinding tex = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                                       VK_SHADER_STAGE_FRAGMENT_BIT, NULL};
    CHECK(vkCreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){ST(DESCRIPTOR_SET_LAYOUT_CREATE_INFO),
        .bindingCount = 1, .pBindings = &tex}, NULL, &sample_dsl));
    CHECK(vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){ST(DESCRIPTOR_SET_ALLOCATE_INFO),
        .descriptorPool = descriptors, .descriptorSetCount = 1, .pSetLayouts = &sample_dsl}, &sample_set));
    VkDescriptorImageInfo info = {sampler, history_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    vkUpdateDescriptorSets(dev, 1, &(VkWriteDescriptorSet){ST(WRITE_DESCRIPTOR_SET), .dstSet = sample_set,
        .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .pImageInfo = &info}, 0, NULL);

    generate_layout = layout(&gen_dsl, 0, 0);
    VkPipelineShaderStageCreateInfo cs = SHADER(COMPUTE, indirect_comp_spv);
    CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &(VkComputePipelineCreateInfo){
        ST(COMPUTE_PIPELINE_CREATE_INFO), .layout = generate_layout, .stage = cs}, NULL, &generate));
    vkDestroyShaderModule(dev, cs.module, NULL);
    produce_layout = layout(NULL, 0, 0);
    sample_layout = layout(&sample_dsl, VK_SHADER_STAGE_VERTEX_BIT, 16);
    produce = graphics(produce_layout, history_pass, history_size,
                       SHADER(VERTEX, history_vert_spv), SHADER(FRAGMENT, history_frag_spv));
    sample = graphics(sample_layout, screen_pass, extent, SHADER(VERTEX, tile_vert_spv), SHADER(FRAGMENT, tile_frag_spv));
}

static void begin_pass(VkRenderPass pass, VkFramebuffer fb, VkExtent2D size) {
    const VkClearValue clear = {.color = {{0, 0, 0, 1}}};
    vkCmdBeginRenderPass(cmd, &(VkRenderPassBeginInfo){ST(RENDER_PASS_BEGIN_INFO),
        .renderPass = pass, .framebuffer = fb, .renderArea = {{0, 0}, size},
        .clearValueCount = 1, .pClearValues = &clear}, VK_SUBPASS_CONTENTS_INLINE);
}

static void render(uint32_t sets, bool first) {
    CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
    CHECK(vkResetFences(dev, 1, &fence));
    uint32_t image;
    CHECK(vkAcquireNextImageKHR(dev, swap, UINT64_MAX, acquired, VK_NULL_HANDLE, &image));
    CHECK(vkResetCommandBuffer(cmd, 0));
    CHECK(vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){ST(COMMAND_BUFFER_BEGIN_INFO),
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT}));
    if (first) {
        begin_pass(history_pass, history_frame, history_size);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, produce);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRenderPass(cmd);
        begin_pass(screen_pass, frames[image], extent);
    } else {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, generate);
        for (uint32_t i = 0; i < sets; ++i) {
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, generate_layout, 0, 1, &gen_sets[i], 0, NULL);
            vkCmdDispatch(cmd, 1, 1, 1);
        }
        VkMemoryBarrier barrier = {ST(MEMORY_BARRIER), .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                                   .dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                             0, 1, &barrier, 0, NULL, 0, NULL);
        begin_pass(screen_pass, frames[image], extent);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, sample);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, sample_layout, 0, 1, &sample_set, 0, NULL);
        const uint32_t width = sets == 1 ? 4 : 120, height = sets == 1 ? 2 : 80;
        const uint32_t ranges = sets * BINDINGS;
        for (uint32_t i = 0; i < width * height; ++i) {
            const float grid[] = {i % width, i / width, 1.0f / width, 1.0f / height};
            vkCmdPushConstants(cmd, sample_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(grid), grid);
            VkDeviceSize offset = (i % ranges) * STRIDE + (i / ranges) * sizeof(VkDrawIndirectCommand);
            vkCmdDrawIndirect(cmd, commands, offset, 1, sizeof(VkDrawIndirectCommand));
        }
    }
    vkCmdEndRenderPass(cmd);
    CHECK(vkEndCommandBuffer(cmd));
    VkPipelineStageFlags wait = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    CHECK(vkQueueSubmit(queue, 1, &(VkSubmitInfo){ST(SUBMIT_INFO), .waitSemaphoreCount = 1,
        .pWaitSemaphores = &acquired, .pWaitDstStageMask = &wait, .commandBufferCount = 1,
        .pCommandBuffers = &cmd, .signalSemaphoreCount = 1, .pSignalSemaphores = &ready[image]}, fence));
    CHECK(vkQueuePresentKHR(queue, &(VkPresentInfoKHR){ST(PRESENT_INFO_KHR), .waitSemaphoreCount = 1,
        .pWaitSemaphores = &ready[image], .swapchainCount = 1, .pSwapchains = &swap, .pImageIndices = &image}));
}

static void shutdown_gpu(void) {
    CHECK(vkDeviceWaitIdle(dev));
    vkDestroyFence(dev, fence, NULL);
    vkDestroyCommandPool(dev, pool, NULL);
    vkDestroyDescriptorPool(dev, descriptors, NULL);
    vkDestroyPipeline(dev, sample, NULL);
    vkDestroyPipeline(dev, produce, NULL);
    vkDestroyPipeline(dev, generate, NULL);
    vkDestroyPipelineLayout(dev, sample_layout, NULL);
    vkDestroyPipelineLayout(dev, produce_layout, NULL);
    vkDestroyPipelineLayout(dev, generate_layout, NULL);
    vkDestroyDescriptorSetLayout(dev, gen_dsl, NULL);
    vkDestroyDescriptorSetLayout(dev, sample_dsl, NULL);
    vkDestroySampler(dev, sampler, NULL);
    vkDestroyFramebuffer(dev, history_frame, NULL);
    vkDestroyImageView(dev, history_view, NULL);
    vkDestroyImage(dev, history, NULL);
    vkFreeMemory(dev, history_mem, NULL);
    vkDestroyBuffer(dev, commands, NULL);
    vkFreeMemory(dev, command_mem, NULL);
    for (uint32_t i = 0; i < image_count; ++i) {
        vkDestroySemaphore(dev, ready[i], NULL);
        vkDestroyFramebuffer(dev, frames[i], NULL);
        vkDestroyImageView(dev, views[i], NULL);
    }
    vkDestroyRenderPass(dev, history_pass, NULL);
    vkDestroyRenderPass(dev, screen_pass, NULL);
    vkDestroySemaphore(dev, acquired, NULL);
    vkDestroySwapchainKHR(dev, swap, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroySurfaceKHR(instance, surface, NULL);
    vkDestroyInstance(instance, NULL);
}

int main(int argc, char **argv) {
    uint32_t sets = 1;
    bool ctest = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--heavy")) sets = MAX_SETS;
        if (!strcmp(argv[i], "--ctest")) ctest = true;
    }
    padConfigureInput(1, HidNpadStyleSet_NpadStandard);
    PadState pad;
    padInitializeDefault(&pad);
    init();
    setup(sets);
    for (uint32_t frame = 0; appletMainLoop(); ++frame) {
        padUpdate(&pad);
        if (padGetButtonsDown(&pad) & HidNpadButton_Plus) break;
        render(sets, frame == 0);
        if (ctest && frame == 1) break;
    }
    shutdown_gpu();
    return 0;
}
