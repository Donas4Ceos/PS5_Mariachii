// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/ubo_ring.h"
#include "gpu/depth_reservation.h"

#include <ps5platform/kernel.h>
#include <ps5platform/memory.h>

#include <array>
#include <cstdio>
#include <cstdlib>

namespace {
using namespace mariachii;
constexpr size_t MiB = 1u << 20;
constexpr size_t bind_unit = 64u << 10;
constexpr size_t chunk = gpu::DeviceBumpBuffer::kSparseChunkBytes;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed at line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)

// Inject queue responses only. All allocations flow through the real ring,
// host Direct Memory extents, fragmentation fallback and accounting ledger.
struct Queue {
    uintptr_t handle = 1;
    uint32_t binds = 0, unbinds = 0, waits = 0, last_count = 0;
    size_t alignment = bind_unit;
    size_t capacity = 4 * chunk;
    std::array<VkDeviceMemory, 4 * chunk / bind_unit> mapped{};
    bool complete = false, fail = false;
    static Queue& From(VkDevice dev) { return *reinterpret_cast<Queue*>(dev); }

    void Install(gpu::VkContext& ctx) {
        ctx.device = reinterpret_cast<VkDevice>(this);
        ctx.graphics_queue = reinterpret_cast<VkQueue>(this);
        ctx.shared_dm = ctx.has_sparse_buffer = true;
        ctx.mem_props.memoryTypeCount = 1;
        ctx.mem_props.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        ctx.CreateBuffer = [](VkDevice d, const VkBufferCreateInfo* info, const VkAllocationCallbacks*, VkBuffer* b) {
            CHECK(info->size == From(d).capacity);
            *b = reinterpret_cast<VkBuffer>(++From(d).handle);
            return VK_SUCCESS;
        };
        ctx.DestroyBuffer = [](VkDevice d, VkBuffer, const VkAllocationCallbacks*) {
            From(d).mapped.fill(VK_NULL_HANDLE);
        };
        ctx.CreateImage = [](VkDevice d, const VkImageCreateInfo* info, const VkAllocationCallbacks*, VkImage* out) {
            CHECK(info->usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
            *out = reinterpret_cast<VkImage>(++From(d).handle);
            return VK_SUCCESS;
        };
        ctx.DestroyImage = [](VkDevice, VkImage, const VkAllocationCallbacks*) {};
        ctx.GetImageMemoryRequirements = [](VkDevice d, VkImage, VkMemoryRequirements* req) {
            *req = {From(d).capacity, From(d).alignment, 1u};
        };
        ctx.GetBufferMemoryRequirements = [](VkDevice d, VkBuffer, VkMemoryRequirements* req) {
            *req = {From(d).capacity, From(d).alignment, 1u};
        };
        ctx.GetBufferDeviceAddress = [](VkDevice, const VkBufferDeviceAddressInfo*) -> VkDeviceAddress {
            return 1ull << 36;
        };
        ctx.CreateFence = [](VkDevice d, const VkFenceCreateInfo*, const VkAllocationCallbacks*, VkFence* f) {
            *f = reinterpret_cast<VkFence>(++From(d).handle);
            return VK_SUCCESS;
        };
        ctx.DestroyFence = [](VkDevice, VkFence, const VkAllocationCallbacks*) {};
        ctx.ResetFences = [](VkDevice, uint32_t, const VkFence*) { return VK_SUCCESS; };
        ctx.WaitForFences = [](VkDevice d, uint32_t, const VkFence*, VkBool32, uint64_t) {
            ++From(d).waits;
            return VK_SUCCESS;
        };
        ctx.GetFenceStatus = [](VkDevice d, VkFence) { return From(d).complete ? VK_SUCCESS : VK_NOT_READY; };
        ctx.driver_allocate = [](VkDevice d, const VkMemoryAllocateInfo*, const VkAllocationCallbacks*,
                                 VkDeviceMemory* out) {
            *out = reinterpret_cast<VkDeviceMemory>(++From(d).handle);
            return VK_SUCCESS;
        };
        ctx.driver_free = [](VkDevice d, VkDeviceMemory m, const VkAllocationCallbacks*) {
            for (auto bound : From(d).mapped) CHECK(m != bound);
        };
        ctx.QueueBindSparse = [](VkQueue q, uint32_t n, const VkBindSparseInfo* info, VkFence) {
            auto& self = *reinterpret_cast<Queue*>(q);
            CHECK(n == 1 && info->bufferBindCount == 1);
            const auto& batch = *info->pBufferBinds;
            CHECK(batch.bindCount > 0);
            self.last_count = batch.bindCount;
            bool binding = batch.pBinds[0].memory != VK_NULL_HANDLE;
            if (binding) ++self.binds;
            else ++self.unbinds;
            size_t end = 0;
            for (uint32_t i = 0; i < batch.bindCount; ++i) {
                const auto& b = batch.pBinds[i];
                CHECK(b.resourceOffset % self.alignment == 0 && b.size % self.alignment == 0);
                CHECK((b.memory != VK_NULL_HANDLE) == binding);
                CHECK(b.resourceOffset >= end && b.resourceOffset + b.size <= self.capacity);
                if (end % chunk) CHECK(b.resourceOffset == end);
                end = b.resourceOffset + b.size;
                // Model a driver which has already mapped or unmapped the
                // first half of the range when the next mapping fails.
                for (size_t at = b.resourceOffset; at < end; at += bind_unit) {
                    if (!self.fail || at < chunk / 2) self.mapped[at / bind_unit] = b.memory;
                }
            }
            CHECK(end % chunk == 0);
            return self.fail ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_SUCCESS;
        };
    }
};

void CommandStart() {
    struct Script {
        VkResult reset[2]{}, begin[2]{};
        unsigned resets = 0, begins = 0;
    } script;
    gpu::VkContext ctx;
    ctx.device = reinterpret_cast<VkDevice>(&script);
    const auto cb = reinterpret_cast<VkCommandBuffer>(&script);
    const auto pool = reinterpret_cast<VkCommandPool>(&script);
    ctx.ResetCommandPool = [](VkDevice device, VkCommandPool p, VkCommandPoolResetFlags flags) {
        auto& s = *reinterpret_cast<Script*>(device);
        CHECK(p == reinterpret_cast<VkCommandPool>(&s) && s.resets < 2);
        CHECK(flags == (s.resets ? VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT : 0));
        return s.reset[s.resets++];
    };
    ctx.BeginCommandBuffer = [](VkCommandBuffer b, const VkCommandBufferBeginInfo* info) {
        auto& s = *reinterpret_cast<Script*>(b);
        CHECK(s.begins < s.resets && info->sType == VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
        CHECK(info->flags == VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
        return s.begin[s.begins++];
    };
    ctx.BeginOneShot(pool, cb);
    CHECK(script.resets == 1 && script.begins == 1);
    script = {};
    script.reset[0] = VK_ERROR_OUT_OF_HOST_MEMORY;
    CHECK(ctx.TryBeginOneShot(pool, cb) == VK_SUCCESS && script.resets == 2 && script.begins == 1);
    script = {};
    script.begin[0] = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    CHECK(ctx.TryBeginOneShot(pool, cb) == VK_SUCCESS && script.resets == 2 && script.begins == 2);
    script = {};
    script.begin[0] = script.begin[1] = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    CHECK(ctx.TryBeginOneShot(pool, cb) == VK_ERROR_OUT_OF_DEVICE_MEMORY && script.begins == 2);
    script = {};
    script.begin[0] = VK_ERROR_DEVICE_LOST;
    CHECK(ctx.TryBeginOneShot(pool, cb) == VK_ERROR_DEVICE_LOST && script.resets == 1);
}

void Depth() {
    mariachii_host_set_dm_pool_bytes(512 * MiB);
    Queue queue;
    gpu::VkContext ctx;
    queue.Install(ctx);
    constexpr VkFormat fmt = VK_FORMAT_D16_UNORM;
    constexpr uint64_t va = 0x420000;
    queue.capacity = 297 * MiB;
    {
        gpu::DepthReservation loan(ctx);
        CHECK(!loan.Prepare(va, 12288, 12288, 1, fmt, 300 * MiB));
        CHECK(loan.Prepare(va, 12288, 12288, 1, fmt, 128 * MiB));
        CHECK(!loan.Prepare(va, 12288, 12288, 1, fmt, 128 * MiB));
        CHECK(ctx.dm_live == queue.capacity);
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        CHECK(!loan.Take(va, 12288, 12288, 2, fmt, image, mem));
        CHECK(!loan.Take(va + 1, 12288, 12288, 1, fmt, image, mem));
        CHECK(!loan.Take(va, 12288, 12288, 1, VK_FORMAT_D32_SFLOAT_S8_UINT, image, mem));
        CHECK(!image && !mem && loan.Pending());
        gpu::DepthReservation competing(ctx);
        CHECK(!competing.Prepare(va + 2, 12288, 12288, 1, fmt, 128 * MiB));
        CHECK(loan.Take(va, 12288, 12288, 1, fmt, image, mem));
        CHECK(!loan.Pending() && image && mem);
        loan.Reset();
        CHECK(ctx.dm_live == queue.capacity);
        ctx.DestroyImage(ctx.device, image, nullptr);
        ctx.FreeMemory(ctx.device, mem, nullptr);
        CHECK(competing.Prepare(va + 2, 12288, 12288, 1, fmt, 128 * MiB));
    }
    CHECK(ctx.dm_live == 0 && ctx.dm_extents.empty());
}

void Exercise(size_t capacity, size_t hole) {
    mariachii_host_set_dm_pool_bytes(capacity);
    int64_t base = -1;
    CHECK(!sceKernelAllocateDirectMemory(0, capacity, capacity, 2 * MiB, 0, &base) && !base);
    // Two chunks' worth of holes. No single hole fits a normal 4 MiB bind.
    for (size_t off = 0; off < 4 * chunk; off += 2 * hole)
        CHECK(!sceKernelReleaseDirectMemory(off, hole));
    ps5_memory_stats ms{};
    CHECK(ps5_memory_query(&ms) && ms.largest_bytes == hole && ms.free_bytes == 2 * chunk);
    const auto ledger = platform::MemoryAccount::DirectUsage();
    Queue queue;
    gpu::VkContext ctx;
    queue.Install(ctx);
    gpu::DeviceBumpBuffer ring;
    CHECK(ring.Init(&ctx, queue.capacity, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, true));
    CHECK(ring.IsSparse());
    ring.SetCurrentFrame(12);
    CHECK(!ring.AllocateAtomic(SIZE_MAX, 16, nullptr, nullptr));
    CHECK(!ring.Allocate(SIZE_MAX, 16, nullptr, nullptr));
    CHECK(ring.UsedBytes() == 0 && !queue.binds);
    // A failed request must publish no prefix, retain no memory and consume no tail.
    CHECK(!ring.AllocateAtomic(3 * chunk, 16, nullptr, nullptr));
    CHECK(ring.UsedBytes() == 0 && !ctx.dm_live && !ring.CommittedBytes() && !queue.binds);
    queue.fail = true;
    CHECK(!ring.EnsureRangeCommitted(0, chunk));
    CHECK(ctx.dm_live == chunk && ring.CommittedBytes() == chunk && queue.binds == 1);
    CHECK(queue.mapped[0] && !queue.mapped[chunk / (2 * bind_unit)]);
    const auto partial = queue.mapped;
    queue.fail = false;
    CHECK(!ring.EnsureRangeCommitted(0, 3 * chunk)); // repair plus failed fresh allocation
    CHECK(queue.mapped == partial && queue.binds == 1 && ctx.dm_live == chunk);
    CHECK(ring.EnsureRangeCommitted(0, chunk));
    CHECK(queue.last_count == chunk / hole && queue.waits == 1);
    CHECK(queue.mapped[0] == partial[0] && queue.mapped[chunk / (2 * bind_unit)]);
    const auto original = queue.mapped;
    CHECK(!ring.EnsureRangeCommitted(0, 3 * chunk));
    CHECK(ring.CommittedBytes() == chunk && ctx.dm_live == chunk && queue.binds == 2);
    CHECK(ring.EnsureRangeCommitted(0, 1) && queue.binds == 2);
    CHECK(!ring.EnsureRangeCommitted(queue.capacity, 1));
    ring.SetCurrentFrame(18);
    ring.TrimIdleChunks(11, 0); // In flight.
    ring.TrimIdleChunks(12, 0, 0, [](size_t, size_t, void*) { return false; });
    CHECK(!queue.unbinds);
    queue.fail = true;
    ring.TrimIdleChunks(12, 0);
    CHECK(!queue.mapped[0] && queue.mapped[chunk / (2 * bind_unit)]);
    queue.fail = false;
    CHECK(ring.EnsureRangeCommitted(0, chunk) && queue.binds == 3);
    CHECK(queue.mapped == original && ring.CommittedBytes() == chunk);
    ring.SetCurrentFrame(22);
    ring.TrimIdleChunks(18, 0);
    CHECK(queue.unbinds == 2 && !ring.ReapCompletedChunks() && ctx.dm_live == chunk);
    // Rebind the same VA before the old unbind fence signals.
    CHECK(ring.EnsureRangeCommitted(0, chunk));
    CHECK(ctx.dm_live == 2 * chunk && ring.CommittedBytes() == 2 * chunk);
    queue.complete = true;
    CHECK(ring.ReapCompletedChunks() == chunk && ctx.dm_live == chunk);
    CHECK(!ring.ReapCompletedChunks() && ring.CommittedBytes() == chunk);
    for (uint32_t i = 1; i <= 96; ++i) {
        ring.SetCurrentFrame(22 + i * 4);
        ring.TrimIdleChunks(22 + i * 4 - 1, 0);
        CHECK(ring.ReapCompletedChunks() == chunk);
        CHECK(ring.EnsureRangeCommitted(0, chunk));
    }
    queue.complete = false;
    ring.TrimIdleChunks(UINT64_MAX, 0);
    const auto waits = queue.waits;
    ring.Shutdown();
    CHECK(queue.waits == waits + 1 && !ctx.dm_live && ctx.dm_extents.empty());
    CHECK(platform::MemoryAccount::GetPoolBytes(platform::MemPool::GpuSparseChunks) == 0);
    CHECK(platform::MemoryAccount::DirectUsage().live_bytes == ledger.live_bytes);
    CHECK(platform::MemoryAccount::DirectUsage().faults == ledger.faults);
    CHECK(ps5_memory_query(&ms) && ms.free_bytes == 2 * chunk && ms.largest_bytes == hole);
    for (size_t off = hole; off < 4 * chunk; off += 2 * hole)
        CHECK(!sceKernelReleaseDirectMemory(off, hole));
    CHECK(!sceKernelReleaseDirectMemory(4 * chunk, capacity - 4 * chunk));
    CHECK(ps5_memory_query(&ms) && ms.free_bytes == capacity && ms.largest_bytes == capacity);
    std::printf("sparse: %zu MiB pool, %zu KiB holes, %zu pieces per chunk, no leaked bytes\n",
                capacity / MiB, hole >> 10, chunk / hole);
}
} // namespace

int main() {
    CommandStart();
    Depth();
    for (size_t cap : {11072 * MiB, 13120 * MiB}) {
        Exercise(cap, MiB);
        Exercise(cap, MiB / 4);
        Exercise(cap, MiB / 16);
    }
}
