// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: MIT
//
// Switch 2 GPU & Sync Conformance Test Suite (OunceVK / Vulkan 1.3 + libounce):
//   1. GPU Timestamp Coherence: vkCmdWriteTimestamp bracketing compute + graphics draws,
//      asserting strictly monotonic non-zero GPU delta timestamps across consecutive frames.
//   2. Compute-Baked 2D-Array Sub-Slice Promotion: 4 compute dispatches write distinct color
//      patterns into slices 0..3 via single-slice 2D-Array image views, then a graphics pass
//      samples all 4 slices via a full sampler2DArray into a 2x2 quadrant grid on screen.
//   3. Truthful CPU-Readback vs GPU-Only SSBO Sync: one compute shader writes a monotonic
//      frame-dependent counter/luminance payload into a 64-byte host-visible SSBO (verified
//      on CPU after GPU wait with zero stale-frame oscillation), while a second compute shader
//      writes a GPU-only DEVICE_LOCAL SSBO consumed by the swapchain fragment shader for the
//      center verification badge.
//   4. Multi-Mutex Arbiter / Condvar Contention: 4 Horizon threads contending across 3 distinct
//      Mutex/CondVar pairs (svcArbitrateLock / svcArbitrateUnlock / svcWaitProcessWideKeyAtomic /
//      svcSignalProcessWideKey) for 240 iterations + timed-wait reacquire verification.

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <switch.h>

#define VK_USE_PLATFORM_VI_NN 1
#include <vulkan/vulkan.h>

#include "bake_slice_comp_spv.h"
#include "compose_frag_spv.h"
#include "compose_vert_spv.h"
#include "ssbo_cpu_rb_comp_spv.h"
#include "ssbo_gpu_only_comp_spv.h"

#define MAX_IMAGES 8
#define ARR_W 64u
#define ARR_H 64u
#define ARR_LAYERS 4u
#define CPU_RB_BYTES 64u
#define GPU_ONLY_BYTES 256u
#define RB_SALT 0x1357u
#define GPU_SALT 0x2468u
#define CTEST_FRAMES 5u

#define ARB_WORKERS 4u
#define ARB_ITERS 240u

typedef struct {
    uint32_t packed_color;
    uint32_t packed_border;
    uint32_t slice_id;
    uint32_t frame_id;
} BakePush;

typedef struct {
    uint32_t frame_idx;
    uint32_t salt;
} RbPush;

typedef struct {
    uint32_t frame_idx;
    uint32_t status_ok;
    uint32_t salt;
    uint32_t pad0;
} GpuOnlyPush;

typedef struct {
    uint32_t frame_idx;
    uint32_t salt;
} ComposePush;

typedef struct {
    // Channel 0: 4-thread sense-reversing barrier
    __attribute__((aligned(64))) Mutex m0;
    CondVar cv0;
    uint32_t b_arrived;
    uint32_t b_gen;
    uint32_t m0_total;

    // Channel 1: 2-producer / 2-consumer 1-slot bounded queue with wake-one
    __attribute__((aligned(64))) Mutex m1;
    CondVar cv1_prod;
    CondVar cv1_cons;
    uint32_t q_cnt;
    uint32_t q_slot;
    uint32_t m1_produced;
    uint32_t m1_consumed;
    uint64_t m1_consumed_sum;

    // Channel 2: alternating 2-vs-2 phase gate + timed-wait reacquire check
    __attribute__((aligned(64))) Mutex m2;
    CondVar cv2;
    CondVar cv2_timeout;
    uint32_t m2_phase_hits;
    uint64_t m2_non_atomic_sum;
    uint32_t m2_timedout_ok;

    // Atomic completion & error accounting
    __attribute__((aligned(64))) volatile uint32_t atomic_completions;
    __attribute__((aligned(64))) volatile uint32_t errors[ARB_WORKERS];
} ArbShared;

typedef struct {
    ArbShared *sh;
    uint32_t id;
} ArbWorkerArg;

typedef struct {
    bool ok;
    uint32_t m0_total;
    uint32_t m1_produced;
    uint32_t m1_consumed;
    uint32_t m2_hits;
    uint32_t m2_timedout_ok;
    uint32_t atomic_completions;
    uint32_t total_errors;
} ArbReport;

static void arb_worker_entry(void *raw_arg) {
    ArbWorkerArg *wa = (ArbWorkerArg *)raw_arg;
    ArbShared *sh = wa->sh;
    const uint32_t id = wa->id;
    const uint64_t kWaitTimeoutNs = 5000000000ULL;

    for (uint32_t iter = 0; iter < ARB_ITERS; ++iter) {
        // 1. Mutex #0 + CondVar #0: 4-thread barrier (maximizes simultaneous wakeup contention)
        mutexLock(&sh->m0);
        const uint32_t my_gen = sh->b_gen;
        sh->b_arrived++;
        if (sh->b_arrived == ARB_WORKERS) {
            sh->b_arrived = 0u;
            sh->b_gen = my_gen + 1u;
            sh->m0_total += ARB_WORKERS;
            condvarWakeAll(&sh->cv0);
        } else {
            while (sh->b_gen == my_gen) {
                Result rc = condvarWaitTimeout(&sh->cv0, &sh->m0, kWaitTimeoutNs);
                if (R_FAILED(rc)) {
                    sh->errors[id]++;
                    break;
                }
            }
        }
        mutexUnlock(&sh->m0);
        __atomic_fetch_add(&sh->atomic_completions, 1u, __ATOMIC_RELAXED);

        // 2. Mutex #1 + CondVar #1a/#1b: 1-slot 2P/2C queue using condvarWakeOne
        mutexLock(&sh->m1);
        if (id < 2u) {
            while (sh->q_cnt != 0u) {
                Result rc = condvarWaitTimeout(&sh->cv1_prod, &sh->m1, kWaitTimeoutNs);
                if (R_FAILED(rc)) {
                    sh->errors[id]++;
                    break;
                }
            }
            if (sh->q_cnt == 0u) {
                sh->q_slot = (iter + 1u) * 16u + (id + 1u);
                sh->q_cnt = 1u;
                sh->m1_produced++;
                condvarWakeOne(&sh->cv1_cons);
            }
        } else {
            while (sh->q_cnt == 0u) {
                Result rc = condvarWaitTimeout(&sh->cv1_cons, &sh->m1, kWaitTimeoutNs);
                if (R_FAILED(rc)) {
                    sh->errors[id]++;
                    break;
                }
            }
            if (sh->q_cnt != 0u) {
                sh->m1_consumed_sum += (uint64_t)sh->q_slot;
                sh->q_cnt = 0u;
                sh->m1_consumed++;
                condvarWakeOne(&sh->cv1_prod);
            }
        }
        mutexUnlock(&sh->m1);
        __atomic_fetch_add(&sh->atomic_completions, 1u, __ATOMIC_RELAXED);

        // 3. Mutex #2 + CondVar #2: alternating 2-vs-2 phase gate + non-atomic accumulation
        const bool is_signaler = ((iter & 1u) == 0u) ? (id < 2u) : (id >= 2u);
        const uint32_t target_hits = 2u * (iter + 1u);
        mutexLock(&sh->m2);
        if (is_signaler) {
            sh->m2_non_atomic_sum += (uint64_t)(iter + 1u) * (uint64_t)(id + 1u);
            sh->m2_phase_hits++;
            if (sh->m2_phase_hits == target_hits) {
                condvarWakeAll(&sh->cv2);
            }
        } else {
            while (sh->m2_phase_hits < target_hits) {
                Result rc = condvarWaitTimeout(&sh->cv2, &sh->m2, kWaitTimeoutNs);
                if (R_FAILED(rc)) {
                    sh->errors[id]++;
                    break;
                }
            }
            sh->m2_non_atomic_sum += (uint64_t)(iter + 1u) * (uint64_t)(id + 1u);
        }
        mutexUnlock(&sh->m2);
        __atomic_fetch_add(&sh->atomic_completions, 1u, __ATOMIC_RELAXED);
    }

    // 4. Verify timed-wait timeout return code (0xEA01) and mutex re-acquisition
    mutexLock(&sh->m2);
    Result trc = condvarWaitTimeout(&sh->cv2_timeout, &sh->m2, 1000000ULL);
    if (R_VALUE(trc) == 0xEA01u && mutexIsLockedByCurrentThread(&sh->m2)) {
        sh->m2_timedout_ok++;
    } else {
        sh->errors[id]++;
    }
    mutexUnlock(&sh->m2);
}

static ArbReport run_arbiter_contention_test(void) {
    ArbReport rep;
    memset(&rep, 0, sizeof(rep));

    ArbShared *sh = (ArbShared *)aligned_alloc(64, sizeof(ArbShared));
    if (!sh) {
        rep.total_errors = 999u;
        return rep;
    }
    memset(sh, 0, sizeof(*sh));
    mutexInit(&sh->m0);
    condvarInit(&sh->cv0);
    mutexInit(&sh->m1);
    condvarInit(&sh->cv1_prod);
    condvarInit(&sh->cv1_cons);
    mutexInit(&sh->m2);
    condvarInit(&sh->cv2);
    condvarInit(&sh->cv2_timeout);

    uint64_t expected_m1_sum = 0;
    uint64_t expected_m2_sum = 0;
    for (uint32_t iter = 0; iter < ARB_ITERS; ++iter) {
        expected_m1_sum += (uint64_t)((iter + 1u) * 16u + 1u);
        expected_m1_sum += (uint64_t)((iter + 1u) * 16u + 2u);
        for (uint32_t id = 0; id < ARB_WORKERS; ++id) {
            expected_m2_sum += (uint64_t)(iter + 1u) * (uint64_t)(id + 1u);
        }
    }

    Thread threads[ARB_WORKERS];
    ArbWorkerArg args[ARB_WORKERS];
    uint32_t started = 0;
    for (uint32_t w = 0; w < ARB_WORKERS; ++w) {
        args[w].sh = sh;
        args[w].id = w;
        Result rc = threadCreate(&threads[w], arb_worker_entry, &args[w], NULL, 0x20000, 0x2C,
                                 (int)(w % 4u));
        if (R_FAILED(rc)) {
            rep.total_errors++;
            break;
        }
        svcSetThreadCoreMask(threads[w].handle, (int)(w % 4u), 0xFu);
        threadStart(&threads[w]);
        started++;
    }

    for (uint32_t w = 0; w < started; ++w) {
        threadWaitForExit(&threads[w]);
        threadClose(&threads[w]);
    }

    for (uint32_t w = 0; w < ARB_WORKERS; ++w) {
        rep.total_errors += sh->errors[w];
    }
    rep.m0_total = sh->m0_total;
    rep.m1_produced = sh->m1_produced;
    rep.m1_consumed = sh->m1_consumed;
    rep.m2_hits = sh->m2_phase_hits;
    rep.m2_timedout_ok = sh->m2_timedout_ok;
    rep.atomic_completions = __atomic_load_n(&sh->atomic_completions, __ATOMIC_ACQUIRE);

    const uint32_t want_m0 = ARB_WORKERS * ARB_ITERS;
    const uint32_t want_m1 = 2u * ARB_ITERS;
    const uint32_t want_m2_hits = 2u * ARB_ITERS;
    const uint32_t want_ops = ARB_WORKERS * ARB_ITERS * 3u;

    rep.ok = (started == ARB_WORKERS) &&
             (rep.total_errors == 0u) &&
             (rep.m0_total == want_m0) &&
             (rep.m1_produced == want_m1) &&
             (rep.m1_consumed == want_m1) &&
             (sh->q_cnt == 0u) &&
             (sh->m1_consumed_sum == expected_m1_sum) &&
             (rep.m2_hits == want_m2_hits) &&
             (sh->m2_non_atomic_sum == expected_m2_sum) &&
             (rep.m2_timedout_ok == ARB_WORKERS) &&
             (rep.atomic_completions == want_ops);

    free(sh);
    return rep;
}

typedef struct {
    VkInstance instance;
    VkSurfaceKHR surface;
    VkPhysicalDevice phys;
    VkPhysicalDeviceProperties phys_props;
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
    VkSemaphore sem_ren[MAX_IMAGES];
    VkFence fence;

    VkQueryPool query_pool;

    // 64-byte host-visible CPU readback SSBO
    VkBuffer cpu_rb_buf;
    VkDeviceMemory cpu_rb_mem;
    volatile uint32_t *cpu_rb_words;

    // GPU-only DEVICE_LOCAL SSBO
    VkBuffer gpu_only_buf;
    VkDeviceMemory gpu_only_mem;

    // 4-slice 2D-Array texture baked per-slice via compute storage image views
    VkImage arr_img;
    VkDeviceMemory arr_mem;
    VkImageView arr_slice_views[ARR_LAYERS];
    VkImageView arr_full_view;
    VkSampler sampler;
    bool arr_initialized;

    // Pipelines
    VkRenderPass swap_rp;

    VkDescriptorSetLayout bake_dsl;
    VkPipelineLayout bake_pl;
    VkPipeline bake_pipe;

    VkDescriptorSetLayout ssbo_dsl;
    VkPipelineLayout cpu_rb_pl;
    VkPipeline cpu_rb_pipe;

    VkPipelineLayout gpu_only_pl;
    VkPipeline gpu_only_pipe;

    VkDescriptorSetLayout compose_dsl;
    VkPipelineLayout compose_pl;
    VkPipeline compose_pipe;

    VkDescriptorPool desc_pool;
    VkDescriptorSet bake_ds[ARR_LAYERS];
    VkDescriptorSet cpu_rb_ds;
    VkDescriptorSet gpu_only_ds;
    VkDescriptorSet compose_ds;
} App;

static void check_vk(VkResult r, const char *what) {
    if (r != VK_SUCCESS) {
        printf("gpu_sync_cts: %s failed (%d)\n", what, (int)r);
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
    printf("gpu_sync_cts: memory type not found (bits=0x%x req=0x%x)\n", bits, req);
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

static void init_vulkan(App *a) {
    const char *inst_exts[] = {
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_NN_VI_SURFACE_EXTENSION_NAME,
    };
    const VkApplicationInfo app_info = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "gpu_sync_cts",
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
    vkGetPhysicalDeviceProperties(a->phys, &a->phys_props);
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
    check_vk(vkCreateSemaphore(a->dev, &semci, NULL, &a->sem_acq), "vkCreateSemaphore(acq)");
    for (uint32_t i = 0; i < a->image_count; ++i) {
        check_vk(vkCreateSemaphore(a->dev, &semci, NULL, &a->sem_ren[i]), "vkCreateSemaphore(ren)");
    }
    const VkFenceCreateInfo fci = {
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        .flags = VK_FENCE_CREATE_SIGNALED_BIT,
    };
    check_vk(vkCreateFence(a->dev, &fci, NULL, &a->fence), "vkCreateFence");

    const VkQueryPoolCreateInfo qpci = {
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = 4,
    };
    check_vk(vkCreateQueryPool(a->dev, &qpci, NULL, &a->query_pool), "vkCreateQueryPool");
}

static void setup_resources_and_pipelines(App *a) {
    // 1. 64-byte host-visible CPU readback SSBO (zero-initialized, persistently mapped)
    create_buffer(a, CPU_RB_BYTES, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                  &a->cpu_rb_buf, &a->cpu_rb_mem);
    void *mapped = NULL;
    check_vk(vkMapMemory(a->dev, a->cpu_rb_mem, 0, CPU_RB_BYTES, 0, &mapped), "vkMapMemory(rb)");
    memset(mapped, 0, CPU_RB_BYTES);
    a->cpu_rb_words = (volatile uint32_t *)mapped;

    // 2. GPU-only DEVICE_LOCAL SSBO (never mapped or read by CPU)
    create_buffer(a, GPU_ONLY_BYTES, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &a->gpu_only_buf, &a->gpu_only_mem);

    // 3. 64x64x4 2D-Array image (R32_UINT, STORAGE + SAMPLED) with 4 single-slice views + 1 full 4-layer view
    const VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_R32_UINT,
        .extent = {ARR_W, ARR_H, 1},
        .mipLevels = 1,
        .arrayLayers = ARR_LAYERS,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    check_vk(vkCreateImage(a->dev, &ici, NULL, &a->arr_img), "vkCreateImage(arr)");
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(a->dev, a->arr_img, &mr);
    const VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex =
            find_mem_type(&a->mem_props, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
    };
    check_vk(vkAllocateMemory(a->dev, &mai, NULL, &a->arr_mem), "vkAllocateMemory(arr)");
    check_vk(vkBindImageMemory(a->dev, a->arr_img, a->arr_mem, 0), "vkBindImageMemory(arr)");

    for (uint32_t s = 0; s < ARR_LAYERS; ++s) {
        const VkImageViewCreateInfo svci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = a->arr_img,
            .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
            .format = VK_FORMAT_R32_UINT,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, s, 1},
        };
        check_vk(vkCreateImageView(a->dev, &svci, NULL, &a->arr_slice_views[s]),
                 "vkCreateImageView(slice)");
    }
    const VkImageViewCreateInfo fvci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = a->arr_img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
        .format = VK_FORMAT_R32_UINT,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, ARR_LAYERS},
    };
    check_vk(vkCreateImageView(a->dev, &fvci, NULL, &a->arr_full_view),
             "vkCreateImageView(full)");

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

    // 4. Swapchain render pass + framebuffers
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
    const VkAttachmentReference color_ref = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    const VkSubpassDescription subpass = {
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = 1,
        .pColorAttachments = &color_ref,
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
    check_vk(vkCreateRenderPass(a->dev, &sw_rpci, NULL, &a->swap_rp), "vkCreateRenderPass");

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

    // 5. Compute pipeline: bake_slice (storage image2DArray)
    const VkDescriptorSetLayoutBinding bake_bind = {
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
    };
    const VkDescriptorSetLayoutCreateInfo bake_dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &bake_bind,
    };
    check_vk(vkCreateDescriptorSetLayout(a->dev, &bake_dslci, NULL, &a->bake_dsl),
             "vkCreateDescriptorSetLayout(bake)");
    const VkPushConstantRange bake_pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(BakePush)};
    const VkPipelineLayoutCreateInfo bake_plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &a->bake_dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &bake_pcr,
    };
    check_vk(vkCreatePipelineLayout(a->dev, &bake_plci, NULL, &a->bake_pl),
             "vkCreatePipelineLayout(bake)");
    VkShaderModule bake_mod = make_shader(a->dev, bake_slice_comp_spv, sizeof(bake_slice_comp_spv));
    const VkComputePipelineCreateInfo bake_cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
                  VK_SHADER_STAGE_COMPUTE_BIT, bake_mod, "main", NULL},
        .layout = a->bake_pl,
    };
    check_vk(vkCreateComputePipelines(a->dev, VK_NULL_HANDLE, 1, &bake_cpci, NULL, &a->bake_pipe),
             "vkCreateComputePipelines(bake)");
    vkDestroyShaderModule(a->dev, bake_mod, NULL);

    // 6. Compute pipelines: ssbo_cpu_rb and ssbo_gpu_only (shared single-SSBO DSL)
    const VkDescriptorSetLayoutBinding ssbo_bind = {
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
    };
    const VkDescriptorSetLayoutCreateInfo ssbo_dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &ssbo_bind,
    };
    check_vk(vkCreateDescriptorSetLayout(a->dev, &ssbo_dslci, NULL, &a->ssbo_dsl),
             "vkCreateDescriptorSetLayout(ssbo)");

    const VkPushConstantRange rb_pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(RbPush)};
    const VkPipelineLayoutCreateInfo rb_plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &a->ssbo_dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &rb_pcr,
    };
    check_vk(vkCreatePipelineLayout(a->dev, &rb_plci, NULL, &a->cpu_rb_pl),
             "vkCreatePipelineLayout(cpu_rb)");
    VkShaderModule rb_mod = make_shader(a->dev, ssbo_cpu_rb_comp_spv, sizeof(ssbo_cpu_rb_comp_spv));
    const VkComputePipelineCreateInfo rb_cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
                  VK_SHADER_STAGE_COMPUTE_BIT, rb_mod, "main", NULL},
        .layout = a->cpu_rb_pl,
    };
    check_vk(vkCreateComputePipelines(a->dev, VK_NULL_HANDLE, 1, &rb_cpci, NULL, &a->cpu_rb_pipe),
             "vkCreateComputePipelines(cpu_rb)");
    vkDestroyShaderModule(a->dev, rb_mod, NULL);

    const VkPushConstantRange go_pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(GpuOnlyPush)};
    const VkPipelineLayoutCreateInfo go_plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &a->ssbo_dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &go_pcr,
    };
    check_vk(vkCreatePipelineLayout(a->dev, &go_plci, NULL, &a->gpu_only_pl),
             "vkCreatePipelineLayout(gpu_only)");
    VkShaderModule go_mod =
        make_shader(a->dev, ssbo_gpu_only_comp_spv, sizeof(ssbo_gpu_only_comp_spv));
    const VkComputePipelineCreateInfo go_cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
                  VK_SHADER_STAGE_COMPUTE_BIT, go_mod, "main", NULL},
        .layout = a->gpu_only_pl,
    };
    check_vk(vkCreateComputePipelines(a->dev, VK_NULL_HANDLE, 1, &go_cpci, NULL, &a->gpu_only_pipe),
             "vkCreateComputePipelines(gpu_only)");
    vkDestroyShaderModule(a->dev, go_mod, NULL);

    // 7. Graphics compose pipeline (sampler2DArray + readonly GPU-only SSBO)
    const VkDescriptorSetLayoutBinding comp_binds[2] = {
        {
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        },
        {
            .binding = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        },
    };
    const VkDescriptorSetLayoutCreateInfo comp_dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 2,
        .pBindings = comp_binds,
    };
    check_vk(vkCreateDescriptorSetLayout(a->dev, &comp_dslci, NULL, &a->compose_dsl),
             "vkCreateDescriptorSetLayout(compose)");
    const VkPushConstantRange comp_pcr = {VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(ComposePush)};
    const VkPipelineLayoutCreateInfo comp_plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &a->compose_dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &comp_pcr,
    };
    check_vk(vkCreatePipelineLayout(a->dev, &comp_plci, NULL, &a->compose_pl),
             "vkCreatePipelineLayout(compose)");

    VkShaderModule c_vs = make_shader(a->dev, compose_vert_spv, sizeof(compose_vert_spv));
    VkShaderModule c_fs = make_shader(a->dev, compose_frag_spv, sizeof(compose_frag_spv));
    const VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_VERTEX_BIT,
         c_vs, "main", NULL},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_FRAGMENT_BIT,
         c_fs, "main", NULL},
    };
    const VkPipelineVertexInputStateCreateInfo empty_vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
    };
    const VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    const VkViewport vp = {0.0f, 0.0f, (float)a->swap_ext.width, (float)a->swap_ext.height, 0.0f,
                           1.0f};
    const VkRect2D sc = {{0, 0}, a->swap_ext};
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
    const VkGraphicsPipelineCreateInfo gpci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2,
        .pStages = stages,
        .pVertexInputState = &empty_vi,
        .pInputAssemblyState = &ia,
        .pViewportState = &vpst,
        .pRasterizationState = &rs,
        .pMultisampleState = &ms,
        .pColorBlendState = &cb,
        .layout = a->compose_pl,
        .renderPass = a->swap_rp,
        .subpass = 0,
    };
    check_vk(vkCreateGraphicsPipelines(a->dev, VK_NULL_HANDLE, 1, &gpci, NULL, &a->compose_pipe),
             "vkCreateGraphicsPipelines(compose)");
    vkDestroyShaderModule(a->dev, c_vs, NULL);
    vkDestroyShaderModule(a->dev, c_fs, NULL);

    // 8. Descriptor pool & sets (4 bake sets + 2 compute SSBO sets + 1 compose set = 7 sets)
    const VkDescriptorPoolSize pool_sizes[3] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, ARR_LAYERS},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
    };
    const VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = ARR_LAYERS + 3u,
        .poolSizeCount = 3,
        .pPoolSizes = pool_sizes,
    };
    check_vk(vkCreateDescriptorPool(a->dev, &dpci, NULL, &a->desc_pool), "vkCreateDescriptorPool");

    const VkDescriptorSetLayout dsls[ARR_LAYERS + 3u] = {
        a->bake_dsl, a->bake_dsl, a->bake_dsl, a->bake_dsl,
        a->ssbo_dsl, a->ssbo_dsl, a->compose_dsl,
    };
    VkDescriptorSet sets[ARR_LAYERS + 3u];
    const VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = a->desc_pool,
        .descriptorSetCount = ARR_LAYERS + 3u,
        .pSetLayouts = dsls,
    };
    check_vk(vkAllocateDescriptorSets(a->dev, &dsai, sets), "vkAllocateDescriptorSets");
    for (uint32_t s = 0; s < ARR_LAYERS; ++s) {
        a->bake_ds[s] = sets[s];
    }
    a->cpu_rb_ds = sets[ARR_LAYERS + 0u];
    a->gpu_only_ds = sets[ARR_LAYERS + 1u];
    a->compose_ds = sets[ARR_LAYERS + 2u];

    VkDescriptorImageInfo bake_infos[ARR_LAYERS];
    VkWriteDescriptorSet writes[ARR_LAYERS + 4u];
    uint32_t widx = 0;
    for (uint32_t s = 0; s < ARR_LAYERS; ++s) {
        bake_infos[s] = (VkDescriptorImageInfo){
            .sampler = VK_NULL_HANDLE,
            .imageView = a->arr_slice_views[s],
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
        };
        writes[widx++] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = a->bake_ds[s],
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .pImageInfo = &bake_infos[s],
        };
    }

    const VkDescriptorBufferInfo rb_bi = {a->cpu_rb_buf, 0, CPU_RB_BYTES};
    const VkDescriptorBufferInfo go_bi = {a->gpu_only_buf, 0, GPU_ONLY_BYTES};
    const VkDescriptorImageInfo arr_ii = {
        .sampler = a->sampler,
        .imageView = a->arr_full_view,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    writes[widx++] = (VkWriteDescriptorSet){
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = a->cpu_rb_ds,
        .dstBinding = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pBufferInfo = &rb_bi,
    };
    writes[widx++] = (VkWriteDescriptorSet){
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = a->gpu_only_ds,
        .dstBinding = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pBufferInfo = &go_bi,
    };
    writes[widx++] = (VkWriteDescriptorSet){
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = a->compose_ds,
        .dstBinding = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .pImageInfo = &arr_ii,
    };
    writes[widx++] = (VkWriteDescriptorSet){
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = a->compose_ds,
        .dstBinding = 1,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pBufferInfo = &go_bi,
    };
    vkUpdateDescriptorSets(a->dev, widx, writes, 0, NULL);
}

static uint32_t float_to_u32_bits(float v) {
    uint32_t bits = 0;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

typedef struct {
    bool rb_ok;
    bool ts_ok;
    uint32_t rb_counter;
    uint64_t ts0;
    uint64_t ts1;
    uint64_t ts2;
    uint64_t delta_ns;
} FrameResult;

static inline uint32_t pack_rgba8(uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    return (uint32_t)r | ((uint32_t)g << 8) | ((uint32_t)b << 16) | ((uint32_t)a << 24);
}

static FrameResult run_frame(App *a, uint32_t frame, bool status_so_far, uint64_t prev_ts_end,
                             uint32_t prev_rb_counter) {
    static const uint8_t slice_rgb[ARR_LAYERS][3] = {
        {228, 36, 44},  // Slice 0: Top-Left Red
        {32, 220, 64},  // Slice 1: Top-Right Green
        {36, 84, 232},  // Slice 2: Bottom-Left Blue
        {236, 196, 28}, // Slice 3: Bottom-Right Gold
    };

    check_vk(vkWaitForFences(a->dev, 1, &a->fence, VK_TRUE, UINT64_MAX), "vkWaitForFences(pre)");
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

    // Reset timestamp pool & record start timestamp (q0)
    vkCmdResetQueryPool(a->cmd, a->query_pool, 0, 4);
    vkCmdWriteTimestamp(a->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, a->query_pool, 0);

    // Stage 1: Compute write to 64-byte host-visible CPU-readback SSBO
    vkCmdBindPipeline(a->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, a->cpu_rb_pipe);
    vkCmdBindDescriptorSets(a->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, a->cpu_rb_pl, 0, 1,
                            &a->cpu_rb_ds, 0, NULL);
    const RbPush rb_pc = {.frame_idx = frame, .salt = RB_SALT};
    vkCmdPushConstants(a->cmd, a->cpu_rb_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rb_pc), &rb_pc);
    vkCmdDispatch(a->cmd, 1, 1, 1);

    // Stage 2: Compute write to GPU-only DEVICE_LOCAL SSBO
    vkCmdBindPipeline(a->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, a->gpu_only_pipe);
    vkCmdBindDescriptorSets(a->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, a->gpu_only_pl, 0, 1,
                            &a->gpu_only_ds, 0, NULL);
    const GpuOnlyPush go_pc = {
        .frame_idx = frame,
        .status_ok = status_so_far ? 1u : 0u,
        .salt = GPU_SALT,
        .pad0 = 0u,
    };
    vkCmdPushConstants(a->cmd, a->gpu_only_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(go_pc),
                       &go_pc);
    vkCmdDispatch(a->cmd, 1, 1, 1);

    // Stage 3: Transition 2D-Array -> GENERAL and bake slices 0..3 via single-slice views.
    // Rotate slice colors across frames 0..3 and land on canonical (0,1,2,3) on the final frame
    // so both first-frame 2D-Array promotion and steady-state sub-slice updates are proven.
    const uint32_t color_rot =
        (frame + 1u == CTEST_FRAMES) ? 0u : ((frame % 3u) + 1u);
    const VkImageMemoryBarrier to_gen = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = a->arr_initialized ? VK_ACCESS_SHADER_READ_BIT : 0u,
        .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .oldLayout =
            a->arr_initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = a->arr_img,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, ARR_LAYERS},
    };
    vkCmdPipelineBarrier(a->cmd,
                         a->arr_initialized ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
                                            : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL, 0, NULL, 1, &to_gen);

    vkCmdBindPipeline(a->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, a->bake_pipe);
    for (uint32_t s = 0; s < ARR_LAYERS; ++s) {
        const uint32_t cidx = (s + color_rot) % ARR_LAYERS;
        vkCmdBindDescriptorSets(a->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, a->bake_pl, 0, 1,
                                &a->bake_ds[s], 0, NULL);
        const BakePush bp = {
            .packed_color =
                pack_rgba8(slice_rgb[cidx][0], slice_rgb[cidx][1], slice_rgb[cidx][2], 255),
            .packed_border = pack_rgba8(slice_rgb[cidx][0] / 2, slice_rgb[cidx][1] / 2,
                                        slice_rgb[cidx][2] / 2, 255),
            .slice_id = s,
            .frame_id = frame,
        };
        vkCmdPushConstants(a->cmd, a->bake_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bp), &bp);
        vkCmdDispatch(a->cmd, ARR_W / 8u, ARR_H / 8u, 1u);
    }

    // Record post-compute timestamp (q1)
    vkCmdWriteTimestamp(a->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, a->query_pool, 1);

    // Barriers: CPU-readback SSBO -> HOST, GPU-only SSBO -> FRAGMENT, 2D-Array -> SHADER_READ_ONLY
    const VkBufferMemoryBarrier rb_bar = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = a->cpu_rb_buf,
        .offset = 0,
        .size = CPU_RB_BYTES,
    };
    vkCmdPipelineBarrier(a->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 0, NULL, 1, &rb_bar, 0, NULL);

    const VkBufferMemoryBarrier go_bar = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = a->gpu_only_buf,
        .offset = 0,
        .size = GPU_ONLY_BYTES,
    };
    const VkImageMemoryBarrier to_read = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
        .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = a->arr_img,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, ARR_LAYERS},
    };
    vkCmdPipelineBarrier(a->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, NULL, 1, &go_bar, 1,
                         &to_read);
    a->arr_initialized = true;

    // Stage 4: Swapchain graphics compose pass sampling all 4 2D-Array slices + GPU-only SSBO
    const VkClearValue clear_black = {{{0.0f, 0.0f, 0.0f, 1.0f}}};
    const VkRenderPassBeginInfo rpbi = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = a->swap_rp,
        .framebuffer = a->framebuffers[img_idx],
        .renderArea = {{0, 0}, a->swap_ext},
        .clearValueCount = 1,
        .pClearValues = &clear_black,
    };
    vkCmdBeginRenderPass(a->cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(a->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, a->compose_pipe);
    vkCmdBindDescriptorSets(a->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, a->compose_pl, 0, 1,
                            &a->compose_ds, 0, NULL);
    const ComposePush comp_pc = {.frame_idx = frame, .salt = GPU_SALT};
    vkCmdPushConstants(a->cmd, a->compose_pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(comp_pc),
                       &comp_pc);
    vkCmdDraw(a->cmd, 3, 1, 0, 0);
    vkCmdEndRenderPass(a->cmd);

    // Record post-graphics timestamp (q2)
    vkCmdWriteTimestamp(a->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, a->query_pool, 2);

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
        .pSignalSemaphores = &a->sem_ren[img_idx],
    };
    check_vk(vkQueueSubmit(a->queue, 1, &sub, a->fence), "vkQueueSubmit");

    const VkPresentInfoKHR pres = {
        .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &a->sem_ren[img_idx],
        .swapchainCount = 1,
        .pSwapchains = &a->swapchain,
        .pImageIndices = &img_idx,
    };
    VkResult pr = vkQueuePresentKHR(a->queue, &pres);
    if (pr != VK_SUCCESS && pr != VK_SUBOPTIMAL_KHR) {
        check_vk(pr, "vkQueuePresentKHR");
    }

    // Explicit GPU fence wait so CPU readback SSBO and GPU timestamps reflect completed frame
    check_vk(vkWaitForFences(a->dev, 1, &a->fence, VK_TRUE, UINT64_MAX), "vkWaitForFences(post)");

    FrameResult fr;
    memset(&fr, 0, sizeof(fr));

    // Verify Subsystem 3: Truthful CPU-readback SSBO (zero stale-frame oscillation)
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    const uint32_t f1 = frame + 1u;
    bool rb_ok = true;
    uint32_t w[16];
    for (uint32_t i = 0; i < 16u; ++i) {
        w[i] = a->cpu_rb_words[i];
    }
    const uint32_t want_lum_bits = float_to_u32_bits(0.125f * (float)f1);
    if (w[0] != 0x53594E43u || w[1] != f1 || w[1] <= prev_rb_counter ||
        w[2] != (f1 * 17u + RB_SALT) || w[3] != want_lum_bits) {
        rb_ok = false;
    }
    for (uint32_t lane = 4u; lane < 16u; ++lane) {
        const uint32_t expect = (f1 << 16u) ^ (lane * 0x0101u) ^ RB_SALT;
        if (w[lane] != expect) {
            rb_ok = false;
        }
    }
    fr.rb_ok = rb_ok;
    fr.rb_counter = w[1];

    // Verify Subsystem 1: GPU Timestamp Coherence
    uint64_t ts[3] = {0, 0, 0};
    VkResult qr = vkGetQueryPoolResults(
        a->dev, a->query_pool, 0, 3, sizeof(ts), ts, sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    const double period = (a->phys_props.limits.timestampPeriod > 0.0f)
                              ? (double)a->phys_props.limits.timestampPeriod
                              : 1.0;
    const bool mono_intra = (ts[0] > 0ull) && (ts[1] >= ts[0]) && (ts[2] >= ts[1]) &&
                            (ts[2] > ts[0]);
    const uint64_t delta_ticks = (ts[2] >= ts[0]) ? (ts[2] - ts[0]) : 0ull;
    const uint64_t delta_ns = (uint64_t)((double)delta_ticks * period);
    const uint64_t max_sane_ns = (frame == 0u) ? 30000000000ULL : 5000000000ULL;
    const bool sane_delta = (delta_ns > 0ull) && (delta_ns < max_sane_ns);
    const bool mono_inter = (frame == 0u) || (ts[0] >= prev_ts_end && ts[2] > prev_ts_end);

    fr.ts_ok = (qr == VK_SUCCESS) && mono_intra && sane_delta && mono_inter;
    fr.ts0 = ts[0];
    fr.ts1 = ts[1];
    fr.ts2 = ts[2];
    fr.delta_ns = delta_ns;

    printf("gpu_sync_cts: frame=%u rb_ok=%d rb_cnt=%u (w0=0x%08x w2=0x%x) | ts_ok=%d "
           "ts=[%llu,%llu,%llu] dt=%llu ns\n",
           frame, fr.rb_ok ? 1 : 0, fr.rb_counter, w[0], w[2], fr.ts_ok ? 1 : 0,
           (unsigned long long)ts[0], (unsigned long long)ts[1], (unsigned long long)ts[2],
           (unsigned long long)delta_ns);
    return fr;
}

static void cleanup(App *a) {
    vkDeviceWaitIdle(a->dev);
    vkDestroyDescriptorPool(a->dev, a->desc_pool, NULL);
    vkDestroyPipeline(a->dev, a->compose_pipe, NULL);
    vkDestroyPipelineLayout(a->dev, a->compose_pl, NULL);
    vkDestroyDescriptorSetLayout(a->dev, a->compose_dsl, NULL);
    vkDestroyPipeline(a->dev, a->gpu_only_pipe, NULL);
    vkDestroyPipelineLayout(a->dev, a->gpu_only_pl, NULL);
    vkDestroyPipeline(a->dev, a->cpu_rb_pipe, NULL);
    vkDestroyPipelineLayout(a->dev, a->cpu_rb_pl, NULL);
    vkDestroyDescriptorSetLayout(a->dev, a->ssbo_dsl, NULL);
    vkDestroyPipeline(a->dev, a->bake_pipe, NULL);
    vkDestroyPipelineLayout(a->dev, a->bake_pl, NULL);
    vkDestroyDescriptorSetLayout(a->dev, a->bake_dsl, NULL);
    for (uint32_t i = 0; i < a->image_count; ++i) {
        vkDestroyFramebuffer(a->dev, a->framebuffers[i], NULL);
        vkDestroyImageView(a->dev, a->views[i], NULL);
        vkDestroySemaphore(a->dev, a->sem_ren[i], NULL);
    }
    vkDestroyRenderPass(a->dev, a->swap_rp, NULL);
    vkDestroySampler(a->dev, a->sampler, NULL);
    vkDestroyImageView(a->dev, a->arr_full_view, NULL);
    for (uint32_t s = 0; s < ARR_LAYERS; ++s) {
        vkDestroyImageView(a->dev, a->arr_slice_views[s], NULL);
    }
    vkDestroyImage(a->dev, a->arr_img, NULL);
    vkFreeMemory(a->dev, a->arr_mem, NULL);
    vkDestroyBuffer(a->dev, a->gpu_only_buf, NULL);
    vkFreeMemory(a->dev, a->gpu_only_mem, NULL);
    vkUnmapMemory(a->dev, a->cpu_rb_mem);
    vkDestroyBuffer(a->dev, a->cpu_rb_buf, NULL);
    vkFreeMemory(a->dev, a->cpu_rb_mem, NULL);
    vkDestroyQueryPool(a->dev, a->query_pool, NULL);
    vkDestroyFence(a->dev, a->fence, NULL);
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

    // Subsystem 4: Multi-Mutex Arbiter / Condvar Contention
    const ArbReport arb = run_arbiter_contention_test();
    printf("gpu_sync_cts: arb_ok=%d m0=%u m1=%u/%u m2=%u to=%u ops=%u err=%u\n",
           arb.ok ? 1 : 0, arb.m0_total, arb.m1_produced, arb.m1_consumed, arb.m2_hits,
           arb.m2_timedout_ok, arb.atomic_completions, arb.total_errors);

    App app;
    memset(&app, 0, sizeof(app));
    init_vulkan(&app);
    setup_resources_and_pipelines(&app);

    bool all_rb_ok = true;
    bool all_ts_ok = true;
    uint64_t prev_ts_end = 0;
    uint32_t prev_rb_counter = 0;
    uint64_t last_delta_ns = 0;
    uint32_t frames_done = 0;
    FrameResult hist[CTEST_FRAMES];
    memset(hist, 0, sizeof(hist));

    for (uint32_t frame = 0; appletMainLoop(); ++frame) {
        padUpdate(&pad);
        if (padGetButtonsDown(&pad) & HidNpadButton_Plus) {
            break;
        }
        const bool ok_so_far = arb.ok && all_rb_ok && all_ts_ok;
        const FrameResult fr =
            run_frame(&app, frame, ok_so_far, prev_ts_end, prev_rb_counter);
        if (frame < CTEST_FRAMES) {
            hist[frame] = fr;
        }
        if (!fr.rb_ok) all_rb_ok = false;
        if (!fr.ts_ok) all_ts_ok = false;
        prev_ts_end = fr.ts2;
        prev_rb_counter = fr.rb_counter;
        last_delta_ns = fr.delta_ns;
        frames_done = frame + 1u;

        if (ctest_mode && frames_done >= CTEST_FRAMES) {
            break;
        }
    }

    const bool all_ok = arb.ok && all_rb_ok && all_ts_ok && (frames_done >= CTEST_FRAMES);
    FILE *fp = fopen("sdmc:/gpu_sync_cts.txt", "w");
    if (fp) {
        fprintf(fp,
                "%s frames=%u ext=%ux%u ts_period=%.3f arb=%d(ops=%u,m0=%u,m1=%u/%u,m2=%u,to=%u,err=%u) "
                "rb=%d(last=%u) ts=%d(last_dt_ns=%llu)\n",
                all_ok ? "GPU_SYNC_CTS_PASS" : "GPU_SYNC_CTS_FAIL", frames_done,
                app.swap_ext.width, app.swap_ext.height,
                (double)app.phys_props.limits.timestampPeriod, arb.ok ? 1 : 0,
                arb.atomic_completions, arb.m0_total, arb.m1_produced, arb.m1_consumed,
                arb.m2_hits, arb.m2_timedout_ok, arb.total_errors, all_rb_ok ? 1 : 0,
                prev_rb_counter, all_ts_ok ? 1 : 0, (unsigned long long)last_delta_ns);
        for (uint32_t i = 0; i < frames_done && i < CTEST_FRAMES; ++i) {
            fprintf(fp, "  f%u: rb=%d(cnt=%u) ts=%d([%llu,%llu,%llu] dt=%llu ns)\n", i,
                    hist[i].rb_ok ? 1 : 0, hist[i].rb_counter, hist[i].ts_ok ? 1 : 0,
                    (unsigned long long)hist[i].ts0, (unsigned long long)hist[i].ts1,
                    (unsigned long long)hist[i].ts2, (unsigned long long)hist[i].delta_ns);
        }
        fclose(fp);
    }

    cleanup(&app);
    return all_ok ? 0 : 1;
}
