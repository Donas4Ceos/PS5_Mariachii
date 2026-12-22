// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: MIT
// A moving mosaic of depth-tested views. Each has a changing compressed
// material array and its own color and depth targets. Adapted from gpu_history.
#include <math.h>
#include <stddef.h>
#include <switch.h>
#define VK_USE_PLATFORM_VI_NN 1
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tile_vert_spv.h"
#include "blend_frag_spv.h"
#include "material_frag_spv.h"
#include "compose_frag_spv.h"
#include "cube_frag_spv.h"
#include "cube_mip_frag_spv.h"

#define CHECK(expr) do { VkResult r = (expr); if (r != VK_SUCCESS) { \
    printf("texture_stream: %s failed (%d)\n", #expr, (int)r); exit(1); } } while (0)
#define ST(type) .sType = VK_STRUCTURE_TYPE_##type
enum { MAX_IMAGES = 8, MAX_TILES = 192, VERTICES = 18 };
typedef struct {
    VkImage image;
    VkImageView view;
    VkDeviceMemory mem;
} Image;
typedef struct {
    VkBuffer buffer;
    VkDeviceMemory mem;
    void *mapped;
} Buffer;
typedef struct {
    Image material, color, depth;
    VkFramebuffer fb;
    VkDescriptorSet source, output;
} Tile;
typedef struct {
    float xyz[3], uvw[3];
} Vertex;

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
static VkImageView views[MAX_IMAGES];
static VkFramebuffer frames[MAX_IMAGES];
static VkSampler sampler;
static VkDescriptorSetLayout dsl;
static VkDescriptorPool descriptors;
static VkPipelineLayout layout;
static VkRenderPass screen_pass, tile_pass;
static VkPipeline produce, compose;
static Tile tiles[MAX_TILES];
static enum { SEPARATE, CUBE, CUBE_MIP, CUBE_VIEW } mode;
static Image cube;
enum { TIC_SIDE = 128, TIC_PREFIX = TIC_SIDE * TIC_SIDE };
static Image tic_array;
static VkImageView *tic_views;
enum { PATCH_COLS = 6, PATCH_ROWS = 4, PATCHES = PATCH_COLS * PATCH_ROWS };
typedef float Vec3[3];
static Buffer staging, vertices, positions, coords, indices;
static bool dense;
static uint32_t material_layers = 4;
static bool shared_depth;
static uint32_t columns, rows, tile_count, material_size;
static VkExtent2D target_size;
static const VkFormat compressed = VK_FORMAT_ASTC_4x4_UNORM_BLOCK;
static const VkFormat rgba = VK_FORMAT_R8G8B8A8_UNORM;
static const VkFormat depth_format = VK_FORMAT_D32_SFLOAT;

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

static VkRenderPass make_pass(VkFormat format, bool depth) {
    const VkAttachmentDescription attachments[] = {
        {.format = format, .samples = VK_SAMPLE_COUNT_1_BIT, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE, .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .finalLayout = depth ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_PRESENT_SRC_KHR},
        {.format = depth_format, .samples = VK_SAMPLE_COUNT_1_BIT, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE, .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL},
    };
    const VkAttachmentReference color_ref = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    const VkAttachmentReference depth_ref = {1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    const VkSubpassDescription sub = {.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = 1, .pColorAttachments = &color_ref,
        .pDepthStencilAttachment = depth ? &depth_ref : NULL};
    const VkSubpassDependency deps[] = {
        {.srcSubpass = VK_SUBPASS_EXTERNAL, .dstSubpass = 0,
         .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                         VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                         VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
         .srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
         .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                          VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT},
        {.srcSubpass = 0, .dstSubpass = VK_SUBPASS_EXTERNAL,
         .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT},
    };
    VkRenderPass pass;
    CHECK(vkCreateRenderPass(dev, &(VkRenderPassCreateInfo){ST(RENDER_PASS_CREATE_INFO),
        .attachmentCount = depth ? 2 : 1, .pAttachments = attachments, .subpassCount = 1, .pSubpasses = &sub,
        .dependencyCount = depth ? 2 : 1, .pDependencies = deps}, NULL, &pass));
    return pass;
}

static VkImageView image_view(VkImage image, VkFormat fmt, VkImageViewType type, VkImageSubresourceRange range) {
    VkImageView view;
    CHECK(vkCreateImageView(dev, &(VkImageViewCreateInfo){ST(IMAGE_VIEW_CREATE_INFO), .image = image,
        .format = fmt, .viewType = type, .subresourceRange = range}, NULL, &view));
    return view;
}

static VkFramebuffer framebuffer(VkRenderPass pass, const VkImageView *attachments, uint32_t count, VkExtent2D size) {
    VkFramebuffer fb;
    CHECK(vkCreateFramebuffer(dev, &(VkFramebufferCreateInfo){ST(FRAMEBUFFER_CREATE_INFO),
        .renderPass = pass, .attachmentCount = count, .pAttachments = attachments,
        .width = size.width, .height = size.height, .layers = 1}, NULL, &fb));
    return fb;
}

static void init(void) {
    const char *exts[] = {VK_KHR_SURFACE_EXTENSION_NAME, VK_NN_VI_SURFACE_EXTENSION_NAME};
    CHECK(vkCreateInstance(&(VkInstanceCreateInfo){ST(INSTANCE_CREATE_INFO),
        .pApplicationInfo = &(VkApplicationInfo){ST(APPLICATION_INFO), .pApplicationName = "texture_stream",
                                                 .apiVersion = VK_API_VERSION_1_3},
        .enabledExtensionCount = 2, .ppEnabledExtensionNames = exts}, NULL, &instance));
    CHECK(vkCreateViSurfaceNN(instance, &(VkViSurfaceCreateInfoNN){ST(VI_SURFACE_CREATE_INFO_NN),
        .window = nwindowGetDefault()}, NULL, &surface));
    uint32_t n = 1;
    CHECK(vkEnumeratePhysicalDevices(instance, &n, &phys));
    const char *swap_ext = VK_KHR_SWAPCHAIN_EXTENSION_NAME;
    VkPhysicalDeviceFeatures features;
    vkGetPhysicalDeviceFeatures(phys, &features);
    if (!features.textureCompressionASTC_LDR) {
        puts("texture_stream: ASTC LDR is unavailable");
        exit(1);
    }
    const float priority = 1;
    CHECK(vkCreateDevice(phys, &(VkDeviceCreateInfo){ST(DEVICE_CREATE_INFO),
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){ST(DEVICE_QUEUE_CREATE_INFO),
            .queueFamilyIndex = 0, .queueCount = 1, .pQueuePriorities = &priority},
        .pEnabledFeatures = &(VkPhysicalDeviceFeatures){.textureCompressionASTC_LDR = VK_TRUE},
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
    screen_pass = make_pass(formats[i].format, false);
    VkImage images[MAX_IMAGES];
    image_count = MAX_IMAGES;
    CHECK(vkGetSwapchainImagesKHR(dev, swap, &image_count, images));
    VkSemaphoreCreateInfo sem = {ST(SEMAPHORE_CREATE_INFO)};
    CHECK(vkCreateSemaphore(dev, &sem, NULL, &acquired));
    for (uint32_t j = 0; j < image_count; ++j) {
        views[j] = image_view(images[j], formats[i].format, VK_IMAGE_VIEW_TYPE_2D,
                              (VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1});
        frames[j] = framebuffer(screen_pass, &views[j], 1, extent);
        CHECK(vkCreateSemaphore(dev, &sem, NULL, &ready[j]));
    }
    CHECK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){ST(COMMAND_POOL_CREATE_INFO),
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT}, NULL, &pool));
    CHECK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){ST(COMMAND_BUFFER_ALLOCATE_INFO),
        .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1}, &cmd));
    CHECK(vkCreateFence(dev, &(VkFenceCreateInfo){ST(FENCE_CREATE_INFO),
        .flags = VK_FENCE_CREATE_SIGNALED_BIT}, NULL, &fence));
}

static VkPipelineShaderStageCreateInfo shader(VkShaderStageFlagBits stage, const uint32_t *code, size_t bytes) {
    VkShaderModule mod;
    CHECK(vkCreateShaderModule(dev, &(VkShaderModuleCreateInfo){ST(SHADER_MODULE_CREATE_INFO),
        .codeSize = bytes, .pCode = code}, NULL, &mod));
    return (VkPipelineShaderStageCreateInfo){ST(PIPELINE_SHADER_STAGE_CREATE_INFO),
        .stage = stage, .module = mod, .pName = "main"};
}
#define SHADER(stage, name) shader(VK_SHADER_STAGE_##stage##_BIT, name, sizeof(name))

static VkPipeline graphics(VkRenderPass pass, VkExtent2D size,
                           VkPipelineShaderStageCreateInfo vs, VkPipelineShaderStageCreateInfo fs) {
    VkPipelineShaderStageCreateInfo stages[] = {vs, fs};
    VkViewport vp = {0, 0, size.width, size.height, 0, 1};
    VkRect2D scissor = {{0, 0}, size};
    const bool split = dense && pass == tile_pass;
    const VkVertexInputBindingDescription bindings[] = {
        {0, split ? sizeof(Vec3) : sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX},
        {1, sizeof(Vec3), VK_VERTEX_INPUT_RATE_VERTEX},
    };
    const VkVertexInputAttributeDescription attributes[] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
        {1, split ? 1 : 0, VK_FORMAT_R32G32B32_SFLOAT, split ? 0 : offsetof(Vertex, uvw)},
    };
    VkGraphicsPipelineCreateInfo info = {ST(GRAPHICS_PIPELINE_CREATE_INFO),
        .layout = layout, .renderPass = pass, .stageCount = 2, .pStages = stages,
        .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){ST(PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO),
            .vertexBindingDescriptionCount = split ? 2 : 1, .pVertexBindingDescriptions = bindings,
            .vertexAttributeDescriptionCount = 2, .pVertexAttributeDescriptions = attributes},
        .pDepthStencilState = &(VkPipelineDepthStencilStateCreateInfo){ST(PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO),
            .depthTestEnable = pass == tile_pass, .depthWriteEnable = pass == tile_pass,
            .depthCompareOp = VK_COMPARE_OP_LESS},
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

static Image make_image(VkFormat fmt, VkExtent2D size, uint32_t layers, VkImageUsageFlags usage) {
    Image im;
    const bool is_cube = layers == 6;
    const uint32_t levels = is_cube && mode != CUBE ? 2 : 1;
    const uint32_t base = is_cube && mode == CUBE_VIEW ? 1 : 0;
    const VkImageAspectFlags aspect = fmt == depth_format ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    const VkImageViewType type = is_cube ? VK_IMAGE_VIEW_TYPE_CUBE :
                                 layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    CHECK(vkCreateImage(dev, &(VkImageCreateInfo){ST(IMAGE_CREATE_INFO), .imageType = VK_IMAGE_TYPE_2D,
        .flags = is_cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0,
        .format = fmt, .extent = {size.width, size.height, 1}, .mipLevels = levels, .arrayLayers = layers,
        .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = usage}, NULL, &im.image));
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(dev, im.image, &req);
    im.mem = allocate(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    CHECK(vkBindImageMemory(dev, im.image, im.mem, 0));
    im.view = image_view(im.image, fmt, type, (VkImageSubresourceRange){aspect, base, levels - base, 0, layers});
    return im;
}

static void destroy_image(Image im) {
    vkDestroyImageView(dev, im.view, NULL);
    vkDestroyImage(dev, im.image, NULL);
    vkFreeMemory(dev, im.mem, NULL);
}

static Buffer mapped_buffer(VkDeviceSize bytes, VkBufferUsageFlags usage) {
    Buffer b;
    CHECK(vkCreateBuffer(dev, &(VkBufferCreateInfo){ST(BUFFER_CREATE_INFO), .size = bytes, .usage = usage},
                         NULL, &b.buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, b.buffer, &req);
    b.mem = allocate(req, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    CHECK(vkBindBufferMemory(dev, b.buffer, b.mem, 0));
    CHECK(vkMapMemory(dev, b.mem, 0, bytes, 0, &b.mapped));
    return b;
}

static VkDescriptorSet sampled(VkImageView view) {
    VkDescriptorSet set;
    CHECK(vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){ST(DESCRIPTOR_SET_ALLOCATE_INFO),
        .descriptorPool = descriptors, .descriptorSetCount = 1, .pSetLayouts = &dsl}, &set));
    const VkDescriptorImageInfo info = {sampler, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    vkUpdateDescriptorSets(dev, 1, &(VkWriteDescriptorSet){ST(WRITE_DESCRIPTOR_SET), .dstSet = set,
        .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &info},
        0, NULL);
    return set;
}

static void setup_patches(void) {
    const uint16_t pattern[] = {0, 1, 2, 2, 3, 0, 0, 1, 3, 1, 2, 3};
    indices = mapped_buffer(sizeof(pattern), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    memcpy(indices.mapped, pattern, sizeof(pattern));
    positions = mapped_buffer(tile_count * 2 * PATCHES * 4 * sizeof(Vec3), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    coords = mapped_buffer(material_layers * PATCHES * 4 * sizeof(Vec3), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    Vec3 *uv = coords.mapped;
    for (uint32_t l = 0; l < material_layers; ++l) {
        for (uint32_t p = 0; p < PATCHES; ++p) {
            for (uint32_t j = 0; j < 4; ++j) {
                (*uv)[0] = (p % PATCH_COLS + (j == 1 || j == 2)) / (float)PATCH_COLS;
                (*uv)[1] = (p / PATCH_COLS + (j >= 2)) / (float)PATCH_ROWS;
                (*uv)[2] = l;
                ++uv;
            }
        }
    }
}

// Keep distinct sampled subranges live so the actual scene starts above TIC 16383.
static void reserve_tics(void) {
    tic_views = calloc(TIC_PREFIX, sizeof(*tic_views));
    if (!tic_views) exit(1);
    tic_array = make_image(rgba, (VkExtent2D){1, 1}, 2 * TIC_SIDE, VK_IMAGE_USAGE_SAMPLED_BIT);
    for (uint32_t i = 0; i < TIC_PREFIX; ++i) {
        tic_views[i] = image_view(tic_array.image, rgba, VK_IMAGE_VIEW_TYPE_2D_ARRAY,
            (VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, i % TIC_SIDE, 1 + i / TIC_SIDE});
    }
}

static void setup(bool dynamic_layer) {
    CHECK(vkCreateSampler(dev, &(VkSamplerCreateInfo){ST(SAMPLER_CREATE_INFO),
        .magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST,
        .maxLod = mode == CUBE_MIP ? 1.0f : 0.0f,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE}, NULL, &sampler));
    const VkDescriptorPoolSize count = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, tile_count * 2};
    CHECK(vkCreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){ST(DESCRIPTOR_POOL_CREATE_INFO),
        .maxSets = tile_count * 2, .poolSizeCount = 1, .pPoolSizes = &count}, NULL, &descriptors));
    const VkDescriptorSetLayoutBinding binding = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                                                  VK_SHADER_STAGE_FRAGMENT_BIT, NULL};
    CHECK(vkCreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){ST(DESCRIPTOR_SET_LAYOUT_CREATE_INFO),
        .bindingCount = 1, .pBindings = &binding}, NULL, &dsl));
    CHECK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){ST(PIPELINE_LAYOUT_CREATE_INFO),
        .setLayoutCount = 1, .pSetLayouts = &dsl}, NULL, &layout));
    tile_pass = make_pass(rgba, true);
    produce = graphics(tile_pass, target_size, SHADER(VERTEX, tile_vert_spv),
                       dynamic_layer ? SHADER(FRAGMENT, material_frag_spv) : SHADER(FRAGMENT, blend_frag_spv));
    compose = graphics(screen_pass, extent, SHADER(VERTEX, tile_vert_spv),
                       mode == SEPARATE ? SHADER(FRAGMENT, compose_frag_spv) :
                       mode == CUBE_MIP ? SHADER(FRAGMENT, cube_mip_frag_spv) : SHADER(FRAGMENT, cube_frag_spv));
    if (dense) setup_patches();
    vertices = mapped_buffer(tile_count * VERTICES * sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    staging = mapped_buffer(tile_count * material_layers * material_size * material_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
}

static void load_scene(void) {
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    const uint32_t mip = mode == CUBE_MIP || mode == CUBE_VIEW;
    if (mode != SEPARATE) {
        const uint32_t edge = target_size.width << mip;
        cube = make_image(rgba, (VkExtent2D){edge, edge}, 6, usage | (mip ? VK_IMAGE_USAGE_TRANSFER_DST_BIT : 0));
    }
    const VkExtent2D material = {material_size, material_size};
    for (uint32_t i = 0; i < tile_count; ++i) {
        Tile *t = &tiles[i];
        t->material = make_image(compressed, material, material_layers, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        if (mode == SEPARATE)
            t->color = make_image(rgba, target_size, 1, usage);
        else
            t->color.view = image_view(cube.image, rgba, VK_IMAGE_VIEW_TYPE_2D,
                                       (VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, i, 1});
        t->depth = (shared_depth && i) ? tiles[0].depth :
            make_image(depth_format, target_size, 1, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
        const VkImageView views[] = {t->color.view, t->depth.view};
        t->fb = framebuffer(tile_pass, views, 2, target_size);
        t->source = sampled(t->material.view);
        t->output = sampled(mode == SEPARATE ? t->color.view : cube.view);
    }
}

static void unload_scene(void) {
    CHECK(vkDeviceWaitIdle(dev));
    CHECK(vkResetDescriptorPool(dev, descriptors, 0));
    for (uint32_t i = 0; i < tile_count; ++i) vkDestroyFramebuffer(dev, tiles[i].fb, NULL);
    for (uint32_t i = 0; i < tile_count; ++i) {
        const Tile *t = &tiles[i];
        destroy_image(t->material);
        if (mode == SEPARATE) destroy_image(t->color);
        else vkDestroyImageView(dev, t->color.view, NULL);
        if (!shared_depth || !i) destroy_image(t->depth);
    }
    if (mode != SEPARATE) destroy_image(cube);
}

static void transfer(VkImage image, uint32_t layers, const VkBufferImageCopy *region) {
    VkImageMemoryBarrier b = {ST(IMAGE_MEMORY_BARRIER), .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = image,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers},
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, NULL, 0, NULL, 1, &b);
    if (region) {
        vkCmdCopyBufferToImage(cmd, staging.buffer, image, b.newLayout, 1, region);
    } else {
        // A mip selection error must be distinguishable from a missing image.
        const VkClearColorValue magenta = {{1, 0, 1, 1}};
        vkCmdClearColorImage(cmd, image, b.newLayout, &magenta, 1, &b.subresourceRange);
    }
    b.oldLayout = b.newLayout;
    b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0, 0, NULL, 0, NULL, 1, &b);
}

static void upload(uint32_t tile, uint32_t phase) {
    // ASTC 4x4 LDR void-extent blocks encode a UNORM16 constant. Stripe
    // positions vary spatially, exposing swizzle and layer stride errors.
    static const uint8_t colors[4][3] = {{224, 32, 48}, {32, 208, 64}, {32, 80, 224}, {224, 192, 32}};
    const uint32_t blocks = material_size / 4;
    const VkDeviceSize offset = tile * material_layers * material_size * material_size;
    uint16_t *out = (uint16_t *)((uint8_t *)staging.mapped + offset);
    for (uint32_t l = 0; l < material_layers; ++l) {
        const uint8_t *rgb = colors[(l + phase) % 4];
        for (uint32_t y = 0; y < blocks; ++y) {
            for (uint32_t x = 0; x < blocks; ++x) {
                const bool stripe = (x == blocks / 2 || y == (phase + tile + l) % blocks);
                const uint16_t scale = stripe ? 128 : 257;
                const uint16_t block[] = {0xfdfc, 0xffff, 0xffff, 0xffff,
                    rgb[0] * scale, rgb[1] * scale, rgb[2] * scale, 0xffff};
                memcpy(out, block, sizeof(block));
                out += 8;
            }
        }
    }
    const VkBufferImageCopy region = {.bufferOffset = offset,
        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, material_layers},
        .imageExtent = {material_size, material_size, 1}};
    transfer(tiles[tile].material.image, material_layers, &region);
}

static void quad(Vertex *v, float x, float y, float w, float h, float angle, float depth, float layer) {
    const float c = cosf(angle), s = sinf(angle);
    for (uint32_t i = 0; i < 6; ++i) {
        const float u = i == 1 || i == 2 || i == 4, t = i == 2 || i >= 4;
        const float a = (2 * u - 1) * w, b = (2 * t - 1) * h;
        v[i] = (Vertex){{x + c * a - s * b, y + s * a + c * b, depth}, {u, t, layer}};
    }
}

static void begin(VkRenderPass pass, VkFramebuffer fb, VkExtent2D size, VkPipeline pipeline) {
    const VkClearValue clear[] = {{.color = {{0, 0, 0, 1}}}, {.depthStencil = {1, 0}}};
    vkCmdBeginRenderPass(cmd, &(VkRenderPassBeginInfo){ST(RENDER_PASS_BEGIN_INFO),
        .renderPass = pass, .framebuffer = fb, .renderArea = {{0, 0}, size},
        .clearValueCount = pass == tile_pass ? 2 : 1, .pClearValues = clear}, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    if (!dense || pass == screen_pass) {
        const VkDeviceSize offset = 0;
        vkCmdBindVertexBuffers(cmd, 0, 1, &vertices.buffer, &offset);
    }
}

// Give each patch its own material, static array coordinates and dynamic positions.
// Alternate diagonals as the camera moves. Both triangulations must agree.
static void draw_patches(uint32_t tile, const Vertex *corners, uint32_t frame) {
    const VkBuffer streams[] = {positions.buffer, coords.buffer};
    for (uint32_t p = 0; p < 2 * PATCHES; ++p) {
        const Vertex *quad = corners + 6 * (p / PATCHES);
        const uint32_t pos_start = (tile * 2 * PATCHES + p) * 4;
        const uint32_t uv_start = ((uint32_t)quad[0].uvw[2] * PATCHES + p % PATCHES) * 4;
        const Vec3 *uv = (const Vec3 *)coords.mapped + uv_start;
        Vec3 *xyz = (Vec3 *)positions.mapped + pos_start;
        for (uint32_t j = 0; j < 4; ++j) {
            for (uint32_t k = 0; k < 3; ++k) {
                const float origin = quad[0].xyz[k];
                xyz[j][k] = origin + uv[j][0] * (quad[1].xyz[k] - origin) + uv[j][1] * (quad[5].xyz[k] - origin);
            }
        }
        const VkDeviceSize offsets[] = {pos_start * sizeof(Vec3), uv_start * sizeof(Vec3)};
        const uint32_t source = (tile + p) % tile_count;
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &tiles[source].source, 0, NULL);
        vkCmdBindVertexBuffers(cmd, 0, 2, streams, offsets);
        vkCmdBindIndexBuffer(cmd, indices.buffer, ((p + frame) % 2) * 6 * sizeof(uint16_t), VK_INDEX_TYPE_UINT16);
        vkCmdDrawIndexed(cmd, 6, 1, 0, 0, 0);
    }
}

static void render(uint32_t frame, uint32_t scene_length) {
    CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
    CHECK(vkResetFences(dev, 1, &fence));
    uint32_t image;
    CHECK(vkAcquireNextImageKHR(dev, swap, UINT64_MAX, acquired, VK_NULL_HANDLE, &image));
    CHECK(vkResetCommandBuffer(cmd, 0));
    CHECK(vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){ST(COMMAND_BUFFER_BEGIN_INFO),
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT}));
    const uint32_t scene = frame / scene_length;
    if (mode == CUBE_MIP && frame % scene_length == 0) transfer(cube.image, 6, NULL);
    for (uint32_t i = 0; i < tile_count; ++i) {
        if (frame % scene_length == 0 || tile_count == 4 || (i + frame) % 4 == 0)
            upload(i, frame + 2 * scene);
    }
    for (uint32_t i = 0; i < tile_count; ++i) {
        Vertex *v = (Vertex *)vertices.mapped + VERTICES * i;
        const float angle = frame * 0.785398163f + (i % 2) * 3.14159265f;
        // Sample the last group, beyond both the first bind batch and staging half.
        const uint32_t first = material_layers - 4;
        const uint32_t layer = first + (i + scene) % 4;
        quad(v, .29f * cosf(angle), .17f * sinf(angle), .51f, .51f, angle, .2f, layer);
        quad(v + 6, 0, 0, 1, 1, 0, .8f, first + (layer + 2) % 4);
        quad(v + 12, (2.f * (i % columns) + 1) / columns - 1, (2.f * (i / columns) + 1) / rows - 1,
             1.f / columns, 1.f / rows, 0, 0, mode == SEPARATE ? 0 : i);
        begin(tile_pass, tiles[i].fb, target_size, produce);
        // Background arrives second and must fail depth under the moving foreground.
        if (dense) {
            draw_patches(i, v, frame);
        } else {
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &tiles[i].source, 0, NULL);
            vkCmdDraw(cmd, 6, 1, i * VERTICES, 0);
            vkCmdDraw(cmd, 6, 1, i * VERTICES + 6, 0);
        }
        vkCmdEndRenderPass(cmd);
    }
    begin(screen_pass, frames[image], extent, compose);
    for (uint32_t i = 0; i < tile_count; ++i) {
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &tiles[i].output, 0, NULL);
        vkCmdDraw(cmd, 6, 1, i * VERTICES + 12, 0);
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
    if (tic_views) {
        for (uint32_t i = 0; i < TIC_PREFIX; ++i) vkDestroyImageView(dev, tic_views[i], NULL);
        free(tic_views);
        destroy_image(tic_array);
    }
    vkDestroyFence(dev, fence, NULL);
    vkDestroyCommandPool(dev, pool, NULL);
    vkDestroyDescriptorPool(dev, descriptors, NULL);
    vkDestroyPipeline(dev, produce, NULL);
    vkDestroyPipeline(dev, compose, NULL);
    vkDestroyPipelineLayout(dev, layout, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    vkDestroySampler(dev, sampler, NULL);
    Buffer buffers[] = {staging, vertices, positions, coords, indices};
    for (uint32_t i = 0; i < sizeof(buffers) / sizeof(buffers[0]); ++i) {
        if (!buffers[i].buffer) continue;
        vkUnmapMemory(dev, buffers[i].mem);
        vkDestroyBuffer(dev, buffers[i].buffer, NULL);
        vkFreeMemory(dev, buffers[i].mem, NULL);
    }
    for (uint32_t i = 0; i < image_count; ++i) {
        vkDestroySemaphore(dev, ready[i], NULL);
        vkDestroyFramebuffer(dev, frames[i], NULL);
        vkDestroyImageView(dev, views[i], NULL);
    }
    vkDestroyRenderPass(dev, tile_pass, NULL);
    vkDestroyRenderPass(dev, screen_pass, NULL);
    vkDestroySemaphore(dev, acquired, NULL);
    vkDestroySwapchainKHR(dev, swap, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroySurfaceKHR(instance, surface, NULL);
    vkDestroyInstance(instance, NULL);
}

int main(int argc, char **argv) {
    bool ctest = false, stress = false, dynamic_layer = false;
    bool rectangular = false, high_tic = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--stress")) stress = true;
        else if (!strcmp(argv[i], "--wide-array")) material_layers = 176;
        else if (!strcmp(argv[i], "--dense")) dense = true;
        else if (!strcmp(argv[i], "--dynamic-layer")) dynamic_layer = true;
        else if (!strcmp(argv[i], "--shared-depth")) shared_depth = true;
        else if (!strcmp(argv[i], "--high-tic")) high_tic = true;
        else if (!strcmp(argv[i], "--ctest")) ctest = true;
        else if (!strcmp(argv[i], "--rect")) rectangular = true;
        else if (mode == SEPARATE && !strcmp(argv[i], "--cube")) mode = CUBE;
        else if (mode == SEPARATE && !strcmp(argv[i], "--cube-mip")) mode = CUBE_MIP;
        else if (mode == SEPARATE && !strcmp(argv[i], "--cube-view")) mode = CUBE_VIEW;
        else if (!strcmp(argv[i], "--grid")) {
            if (++i == argc || sscanf(argv[i], "%ux%u", &columns, &rows) != 2 ||
                !columns || !rows || columns > MAX_TILES / rows) return 1;
        } else return 1;
    }
    if (mode != SEPARATE) {
        if (rectangular || (columns && (columns != 3 || rows != 2))) return 1;
        columns = 3;
        rows = 2;
    }
    if (!columns) columns = stress || dense ? 16 : 2;
    if (!rows) rows = stress || dense ? 12 : 2;
    tile_count = columns * rows;
    if (material_layers > 4) {
        if (tile_count != 1 || mode != SEPARATE || dense || stress) return 1;
        dynamic_layer = true;
    }
    material_size = material_layers > 4 ? 1152 : stress ? 512 : 128;
    target_size = stress ? (VkExtent2D){256, 256} : (VkExtent2D){128, 128};
    if (rectangular) target_size.height = target_size.width * 3 / 4;
    const uint32_t scene_length = ctest ? (stress ? 8 : 3) : 120;
    padConfigureInput(1, HidNpadStyleSet_NpadStandard);
    PadState pad;
    padInitializeDefault(&pad);
    init();
    setup(dynamic_layer);
    if (high_tic) reserve_tics();
    load_scene();
    uint32_t frame = 0;
    while (appletMainLoop()) {
        padUpdate(&pad);
        if (padGetButtonsDown(&pad) & HidNpadButton_Plus) break;
        if (frame && frame % scene_length == 0) {
            unload_scene();
            load_scene();
        }
        render(frame, scene_length);
        if (++frame == scene_length * 3 && ctest) break;
    }
    unload_scene();
    shutdown_gpu();
    if (ctest && frame == scene_length * 3) {
        FILE *f = fopen("sdmc:/texture_stream.txt", "w");
        if (!f) return 1;
        fprintf(f, "PASS frames=%u tiles=%u layers=%u edge=%u\n", frame, tile_count, material_layers, material_size);
        return fclose(f) != 0;
    }
    return 0;
}
