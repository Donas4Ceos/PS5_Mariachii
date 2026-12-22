// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
#include "gpu/mesh_dist_atomic_spv.h"

#include <vulkan/vulkan.hpp>
#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>

// Exercise the embedded distribution shader itself. The task and mesh stages
// exchange offsets even for empty tasks, including trailing indirect capacity.
int main() try {
    const vk::ApplicationInfo app("mesh-scan", 0, nullptr, 0, VK_API_VERSION_1_3);
    const auto instance = vk::createInstanceUnique({{}, &app});
    const auto gpus = instance->enumeratePhysicalDevices();
    for (auto gpu : gpus) {
        if (gpu.getProperties().apiVersion < VK_API_VERSION_1_3) continue;
        const auto families = gpu.getQueueFamilyProperties();
        uint32_t family = 0;
        while (family < families.size() && !(families[family].queueFlags & vk::QueueFlagBits::eCompute)) ++family;
        if (family == families.size()) continue;
        vk::PhysicalDeviceVulkan13Features v13;
        vk::PhysicalDeviceFeatures2 supported;
        supported.pNext = &v13;
        gpu.getFeatures2(&supported);
        if (!v13.maintenance4) continue;
        v13 = vk::PhysicalDeviceVulkan13Features{};
        v13.maintenance4 = true;
        const float priority = 1.0f;
        const vk::DeviceQueueCreateInfo queue_info({}, family, 1, &priority);
        vk::DeviceCreateInfo device_info({}, queue_info);
        device_info.pNext = &v13;
        const auto device = gpu.createDeviceUnique(device_info);
        const auto queue = device->getQueue(family, 0);

        constexpr uint32_t payload_words = 1u << 20;
        constexpr uint32_t offset_words = 1u << 16;
        constexpr uint32_t args_start = payload_words + offset_words;
        constexpr uint32_t counter_start = args_start + 64;
        constexpr uint32_t words = counter_start + 64;
        vk::UniqueDeviceMemory memory;
        const auto buffer = device->createBufferUnique({{}, words * 4, vk::BufferUsageFlagBits::eStorageBuffer});
        const auto req = device->getBufferMemoryRequirements(*buffer);
        const auto props = gpu.getMemoryProperties();
        constexpr auto flags = vk::MemoryPropertyFlagBits::eHostCoherent | vk::MemoryPropertyFlagBits::eHostVisible;
        for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
            if ((req.memoryTypeBits & (1u << i)) && (props.memoryTypes[i].propertyFlags & flags) == flags) {
                memory = device->allocateMemoryUnique({req.size, i});
                break;
            }
        }
        if (!memory) continue;
        device->bindBufferMemory(*buffer, *memory, 0);
        auto* data = static_cast<uint32_t*>(device->mapMemory(*memory, 0, req.size));

        constexpr auto stage = vk::ShaderStageFlagBits::eCompute;
        constexpr auto storage = vk::DescriptorType::eStorageBuffer;
        std::array<vk::DescriptorSetLayoutBinding, 4> bindings;
        for (uint32_t i = 0; i < 4; ++i) bindings[i] = vk::DescriptorSetLayoutBinding(i, storage, 1, stage);
        const auto set_layout = device->createDescriptorSetLayoutUnique({{}, bindings});
        const vk::DescriptorPoolSize pool_size(storage, 4);
        const auto pool = device->createDescriptorPoolUnique({{}, 1, pool_size});
        auto set = device->allocateDescriptorSets({*pool, *set_layout}).front();
        constexpr uint32_t starts[] = {0, payload_words, args_start, counter_start, words};
        for (uint32_t i = 0; i < 4; ++i) {
            const vk::DescriptorBufferInfo slice(*buffer, starts[i] * 4, (starts[i+1] - starts[i]) * 4);
            const vk::WriteDescriptorSet write(set, i, 0, 1, storage, nullptr, &slice);
            device->updateDescriptorSets(write, {});
        }
        const vk::PushConstantRange range(stage, 0, 24);
        const auto layout = device->createPipelineLayoutUnique({{}, *set_layout, range});
        const auto module = device->createShaderModuleUnique({{}, sizeof(kMeshDistAtomicSpv), kMeshDistAtomicSpv});
        const auto pipeline = device->createComputePipelineUnique({}, {{}, {{}, stage, *module, "main"}, *layout}).value;
        const auto commands = device->createCommandPoolUnique({vk::CommandPoolCreateFlagBits::eResetCommandBuffer, family});
        auto cmd = device->allocateCommandBuffers({*commands, vk::CommandBufferLevel::ePrimary, 1}).front();

        for (uint32_t n : {0u, 1u, 3u, 4u, 127u, 128u, 511u, 512u, 513u, 1025u, 4096u, 16384u, 65535u}) {
            for (uint32_t mode = 0; mode < 4; ++mode) {
                constexpr uint32_t sentinel = 0x99669966u;
                const uint32_t stride = mode == 0 ? 2 : 13;
                const uint32_t base = mode * 96;
                const uint32_t max = mode == 2 ? 15 : 65535;
                const uint32_t capacity = mode == 3 ? 120u : 150000u;
                const uint32_t pc[6] = {n, stride, capacity, 96, 48, max};
                std::fill(data + payload_words, data + words, sentinel);
                data[counter_start] = base;
                for (uint32_t i = 0; i < n; ++i)
                    data[stride * i + 1] = mode == 0 || (mode == 2 && i >= n / 3) ? 0 : ((i * 17u) ^ (i >> 5)) % 7u;
                cmd.begin(vk::CommandBufferBeginInfo{});
                cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
                cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *layout, 0, set, {});
                cmd.pushConstants(*layout, stage, 0, sizeof(pc), pc);
                cmd.dispatch(1, 1, 1);
                const vk::MemoryBarrier barrier(vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eHostRead);
                cmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eHost, {}, barrier, {}, {});
                cmd.end();
                queue.submit(vk::SubmitInfo({}, {}, cmd), {});
                queue.waitIdle();
                uint32_t total = 0;
                for (uint32_t i = 0; i < n; ++i) {
                    if (data[payload_words + i] != total) throw std::runtime_error("mesh offset mismatch");
                    total += data[stride * i + 1];
                }
                const uint32_t groups = std::min({total, capacity > base ? (capacity - base) / 96 : 0u, max});
                const uint32_t expected[] = {groups, 1, 1, total, groups * 48, 1, 0, 0, base, n, sentinel};
                if (!std::equal(std::begin(expected), std::end(expected), data + args_start) ||
                    data[payload_words + n] != sentinel || data[counter_start] != base + total * 96 ||
                    data[counter_start + 1] != sentinel) throw std::runtime_error("mesh arguments or bounds mismatch");
            }
        }
        device->unmapMemory(*memory);
        std::puts("52 mesh distribution cases passed");
        return 0;
    }
    std::fputs("No suitable Vulkan 1.3 compute queue and coherent memory\n", stderr);
    return 77;
} catch (const std::exception& e) {
    std::fprintf(stderr, "mesh distribution test: %s\n", e.what());
    return 1;
}
