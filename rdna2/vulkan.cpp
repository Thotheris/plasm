#include "engine.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace rdna2 {
namespace {

constexpr U shader_code[] =
#include "kernels.inc"
    ;

void check(VkResult result, const char *operation) {
    if (result != VK_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": VkResult " + std::to_string(result));
}

struct Buffer {
    VkBuffer handle{};
    VkDeviceMemory memory{};
    void *mapped{};

    void destroy(VkDevice device) {
        if (mapped)
            vkUnmapMemory(device, memory);
        vkDestroyBuffer(device, handle, nullptr);
        vkFreeMemory(device, memory, nullptr);
    }
};

enum class State { idle, recording, pending, failed };

struct Resources {
    State state = State::idle;
    VkInstance instance{};
    VkPhysicalDevice gpu{};
    VkPhysicalDeviceProperties props{};
    VkDevice device{};
    VkQueue queue{};
    Buffer weights, arena;
    VkDescriptorSetLayout bindings{};
    VkDescriptorPool descriptors{};
    VkDescriptorSet set{};
    VkPipelineLayout layout{};
    VkShaderModule shader{};
    std::array<VkPipeline, op_count> pipelines{};
    VkCommandPool pool{};
    VkCommandBuffer cmd{};
    VkFence fence{};

    Resources() = default;
    Resources(const Resources &) = delete;
    Resources &operator=(const Resources &) = delete;

    ~Resources() {
        if (state == State::pending) {
            // A failed wait does not cancel the submission. Never tear down live objects.
            const auto status = vkGetFenceStatus(device, fence);
            if (status != VK_SUCCESS && status != VK_ERROR_DEVICE_LOST) {
                std::fputs("Vulkan: retaining in-flight resources until process exit\n", stderr);
                return;
            }
        }
        if (device) {
            vkDestroyFence(device, fence, nullptr);
            vkDestroyCommandPool(device, pool, nullptr);
            for (auto pipeline : pipelines)
                vkDestroyPipeline(device, pipeline, nullptr);
            vkDestroyShaderModule(device, shader, nullptr);
            vkDestroyPipelineLayout(device, layout, nullptr);
            vkDestroyDescriptorPool(device, descriptors, nullptr);
            vkDestroyDescriptorSetLayout(device, bindings, nullptr);
            arena.destroy(device);
            weights.destroy(device);
            vkDestroyDevice(device, nullptr);
        }
        if (instance)
            vkDestroyInstance(instance, nullptr);
    }

    const std::string &select_gpu() {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        info.pApplicationInfo = &app;
        check(vkCreateInstance(&info, nullptr, &instance), "vkCreateInstance");
        U count = 0;
        check(vkEnumeratePhysicalDevices(instance, &count, nullptr), "enumerate devices");
        std::vector<VkPhysicalDevice> devices(count);
        if (count)
            check(vkEnumeratePhysicalDevices(instance, &count, devices.data()), "enumerate devices");
        devices.resize(count);
        for (auto candidate : devices) {
            vkGetPhysicalDeviceProperties(candidate, &props);
            if (props.vendorID != 0x1002 || props.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
                props.apiVersion < VK_API_VERSION_1_2)
                continue;
            check(vkEnumerateDeviceExtensionProperties(candidate, nullptr, &count, nullptr),
                  "enumerate extensions");
            std::vector<VkExtensionProperties> extensions(count);
            check(vkEnumerateDeviceExtensionProperties(candidate, nullptr, &count, extensions.data()),
                  "enumerate extensions");
            if (std::none_of(extensions.begin(), extensions.end(), [](const auto &ext) {
                    return std::strcmp(ext.extensionName, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME) == 0;
                }))
                continue;
            VkPhysicalDevicePCIBusInfoPropertiesEXT pci{};
            pci.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT;
            VkPhysicalDeviceProperties2 query{};
            query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            query.pNext = &pci;
            vkGetPhysicalDeviceProperties2(candidate, &query);
            char bdf[40];
            std::snprintf(bdf, sizeof bdf, "%04x:%02x:%02x.%x", pci.pciDomain, pci.pciBus, pci.pciDevice,
                          pci.pciFunction);
            const std::string path = std::string("/sys/bus/pci/devices/") + bdf;
            U vendor, id;
            if (!(std::ifstream(path + "/vendor") >> std::hex >> vendor) || vendor != 0x1002 ||
                !(std::ifstream(path + "/device") >> std::hex >> id) || id != 0x73af)
                continue;
            // Different instances need not enumerate identical cards in the same order.
            static const std::string selected = bdf;
            if (selected != bdf)
                continue;
            gpu = candidate;
            return selected;
        }
        throw std::runtime_error(
            "No Vulkan 1.2 Navi21 (PCI 1002:73af) found via VK_EXT_pci_bus_info and sysfs");
    }

    void create_device() {
        U count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, families.data());
        U family = 0;
        while (family < count && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT))
            ++family;
        if (family == count)
            throw std::runtime_error("No Vulkan compute queue");
        const float priority = 1;
        VkDeviceQueueCreateInfo queue_info{};
        queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queue_info.queueFamilyIndex = family;
        queue_info.queueCount = 1;
        queue_info.pQueuePriorities = &priority;
        VkDeviceCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        info.queueCreateInfoCount = 1;
        info.pQueueCreateInfos = &queue_info;
        check(vkCreateDevice(gpu, &info, nullptr, &device), "vkCreateDevice");
        vkGetDeviceQueue(device, family, 0, &queue);
        VkCommandPoolCreateInfo pool_info{};
        pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pool_info.queueFamilyIndex = family;
        check(vkCreateCommandPool(device, &pool_info, nullptr, &pool), "vkCreateCommandPool");
        VkCommandBufferAllocateInfo allocate{};
        allocate.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocate.commandPool = pool;
        allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocate.commandBufferCount = 1;
        check(vkAllocateCommandBuffers(device, &allocate, &cmd), "vkAllocateCommandBuffers");
        VkFenceCreateInfo fence_info{};
        fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        check(vkCreateFence(device, &fence_info, nullptr, &fence), "vkCreateFence");
    }

    void allocate(Buffer &buffer, VkDeviceSize size) {
        if (!size || size > props.limits.maxStorageBufferRange)
            throw std::runtime_error("Invalid storage buffer size " + std::to_string(size) +
                                     ", Vulkan limit " + std::to_string(props.limits.maxStorageBufferRange));
        VkBufferCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        info.size = size;
        info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check(vkCreateBuffer(device, &info, nullptr, &buffer.handle), "vkCreateBuffer");
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(device, buffer.handle, &req);
        VkPhysicalDeviceMemoryProperties memory;
        vkGetPhysicalDeviceMemoryProperties(gpu, &memory);
        constexpr VkMemoryPropertyFlags flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        U type = 0;
        while (type < memory.memoryTypeCount && (!(req.memoryTypeBits & (1u << type)) ||
                                                 (memory.memoryTypes[type].propertyFlags & flags) != flags))
            ++type;
        if (type == memory.memoryTypeCount)
            throw std::runtime_error("No coherent host-visible VRAM; enable ReBAR");
        VkMemoryAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc.allocationSize = req.size;
        alloc.memoryTypeIndex = type;
        check(vkAllocateMemory(device, &alloc, nullptr, &buffer.memory), "vkAllocateMemory (ReBAR VRAM)");
        check(vkBindBufferMemory(device, buffer.handle, buffer.memory, 0), "vkBindBufferMemory");
        check(vkMapMemory(device, buffer.memory, 0, VK_WHOLE_SIZE, 0, &buffer.mapped), "vkMapMemory");
    }

    void bind_buffers() {
        constexpr auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        constexpr auto compute = VK_SHADER_STAGE_COMPUTE_BIT;
        const VkDescriptorSetLayoutBinding entries[] = {{0, storage, 1, compute, nullptr},
                                                        {1, storage, 1, compute, nullptr}};
        VkDescriptorSetLayoutCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        info.bindingCount = 2;
        info.pBindings = entries;
        check(vkCreateDescriptorSetLayout(device, &info, nullptr, &bindings), "vkCreateDescriptorSetLayout");
        const VkDescriptorPoolSize size{storage, 2};
        VkDescriptorPoolCreateInfo pool_info{};
        pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        pool_info.maxSets = 1;
        pool_info.poolSizeCount = 1;
        pool_info.pPoolSizes = &size;
        check(vkCreateDescriptorPool(device, &pool_info, nullptr, &descriptors), "vkCreateDescriptorPool");
        VkDescriptorSetAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        alloc.descriptorPool = descriptors;
        alloc.descriptorSetCount = 1;
        alloc.pSetLayouts = &bindings;
        check(vkAllocateDescriptorSets(device, &alloc, &set), "vkAllocateDescriptorSets");
        const VkDescriptorBufferInfo buffers[] = {{weights.handle, 0, VK_WHOLE_SIZE},
                                                  {arena.handle, 0, VK_WHOLE_SIZE}};
        // Consecutive bindings have identical type and stage flags.
        VkWriteDescriptorSet write{};
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = set;
        write.descriptorType = storage;
        write.descriptorCount = 2;
        write.pBufferInfo = buffers;
        vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
    }

    void create_pipelines() {
        const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Args)};
        VkPipelineLayoutCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        info.setLayoutCount = 1;
        info.pSetLayouts = &bindings;
        info.pushConstantRangeCount = 1;
        info.pPushConstantRanges = &push;
        check(vkCreatePipelineLayout(device, &info, nullptr, &layout), "vkCreatePipelineLayout");
        VkShaderModuleCreateInfo module{};
        module.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        module.codeSize = sizeof shader_code;
        module.pCode = shader_code;
        check(vkCreateShaderModule(device, &module, nullptr, &shader), "vkCreateShaderModule");
        const VkSpecializationMapEntry entry{0, 0, sizeof(U)};
        for (U op = 0; op < pipelines.size(); ++op) {
            const VkSpecializationInfo spec{1, &entry, sizeof op, &op};
            VkComputePipelineCreateInfo pipeline{};
            pipeline.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            pipeline.layout = layout;
            pipeline.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            pipeline.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            pipeline.stage.module = shader;
            pipeline.stage.pName = "main";
            pipeline.stage.pSpecializationInfo = &spec;
            check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline, nullptr, &pipelines[op]),
                  "vkCreateComputePipelines");
        }
    }
};

constexpr std::uint64_t wait_ns = 30'000'000'000ull;

class Vulkan final : public Backend {
    Resources r;
    U arena_size;

    void barrier(VkPipelineStageFlags stage, VkAccessFlags access) {
        VkMemoryBarrier memory{};
        memory.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        memory.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        memory.dstAccessMask = access;
        vkCmdPipelineBarrier(r.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, stage, 0, 1, &memory, 0, nullptr, 0,
                             nullptr);
    }

  public:
    Vulkan(const Model &model, U size) : arena_size(size) {
        const auto &address = r.select_gpu();
        std::fprintf(stderr, "Vulkan: %s at %s (PCI 1002:73af, Vulkan %04x:%04x)\n", r.props.deviceName,
                     address.c_str(), r.props.vendorID, r.props.deviceID);
        r.create_device();
        // A final halfword may share the last uint read by the shader.
        const VkDeviceSize bytes = model.weights.size();
        r.allocate(r.weights, std::max<VkDeviceSize>(4, (bytes + 3) & ~VkDeviceSize{3}));
        r.allocate(r.arena, VkDeviceSize(size) * sizeof(float));
        if (bytes)
            std::memcpy(r.weights.mapped, model.weights.data(), bytes);
        r.bind_buffers();
        r.create_pipelines();
    }

    void begin() override {
        if (r.state != State::idle)
            throw std::runtime_error("Vulkan backend not idle");
        check(vkResetCommandPool(r.device, r.pool, 0), "vkResetCommandPool");
        VkCommandBufferBeginInfo info{};
        info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(r.cmd, &info), "vkBeginCommandBuffer");
        vkCmdBindDescriptorSets(r.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, r.layout, 0, 1, &r.set, 0, nullptr);
        r.state = State::recording;
    }

    void run(Op op, Args args) override {
        if (r.state != State::recording)
            throw std::runtime_error("Vulkan backend not recording");
        const auto *limit = r.props.limits.maxComputeWorkGroupCount;
        U x = args.m, y = 1;
        switch (op) {
        case Op::Embed:
        case Op::Add:
        case Op::Swiglu:
            x = args.n / 128 + (args.n % 128 != 0);
            break;
        case Op::Gemv:
            // The vocabulary projection may exceed the X limit. The shader
            // linearizes workgroups and discards excess rows in the last strip.
            if (x > limit[0]) {
                y = 1 + (x - 1) / limit[0];
                x = 1 + (x - 1) / y;
            }
            break;
        case Op::Norm:
        case Op::Rope:
        case Op::Attention:
        case Op::Argmax:
            break;
        default:
            throw std::invalid_argument("Unknown Vulkan operation");
        }
        if (x > limit[0] || y > limit[1])
            throw std::out_of_range("Vulkan dispatch exceeds device limits");
        // Includes earlier submissions' KV writes. Queue submission makes coherent
        // host writes available to the device without flushing mapped ranges.
        barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        vkCmdBindPipeline(r.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, r.pipelines[static_cast<U>(op)]);
        vkCmdPushConstants(r.cmd, r.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof args, &args);
        vkCmdDispatch(r.cmd, x, y, 1);
        if (op == Op::Argmax) {
            // One workgroup selects the final winner from the first pass's IDs.
            barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
            vkCmdDispatch(r.cmd, 1, 1, 1);
        }
    }

    std::span<float> finish() override {
        if (r.state != State::recording)
            throw std::runtime_error("Vulkan backend not recording");
        r.state = State::failed;
        barrier(VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        check(vkEndCommandBuffer(r.cmd), "vkEndCommandBuffer");
        check(vkResetFences(r.device, 1, &r.fence), "vkResetFences");
        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &r.cmd;
        check(vkQueueSubmit(r.queue, 1, &submit, r.fence), "vkQueueSubmit");
        r.state = State::pending;
        const auto result = vkWaitForFences(r.device, 1, &r.fence, VK_TRUE, wait_ns);
        if (result == VK_ERROR_DEVICE_LOST)
            r.state = State::failed;
        if (result == VK_TIMEOUT)
            throw std::runtime_error("Vulkan submission timed out after 30 seconds");
        check(result, "vkWaitForFences");
        r.state = State::idle;
        return {static_cast<float *>(r.arena.mapped), arena_size};
    }
};

} // namespace

std::string vulkan_pci_address() {
    return Resources{}.select_gpu();
}

std::unique_ptr<Backend> make_vulkan(const Model &model, U arena_size) {
    return std::make_unique<Vulkan>(model, arena_size);
}

} // namespace rdna2
