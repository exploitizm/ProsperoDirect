// Fills in the expected results of a compute test file (tests/compute/content.h) by running its SPIR-V on a Vulkan driver,
// by default Mesa's Lavapipe. VK_LIB names another driver library. Build: tools/ref/build_compute.sh
#define VK_NO_PROTOTYPES
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <vulkan/vulkan.h>

#include "../../tests/compute/content.h"

#define FUNCS(X) X(EnumeratePhysicalDevices) X(GetPhysicalDeviceProperties) X(GetPhysicalDeviceFeatures2) X(GetPhysicalDeviceMemoryProperties) \
    X(CreateDevice) X(GetDeviceQueue) X(CreateBuffer) X(GetBufferMemoryRequirements) X(AllocateMemory) X(BindBufferMemory) X(MapMemory) \
    X(CreateImage) X(GetImageMemoryRequirements) X(BindImageMemory) X(CreateImageView) X(CreateSampler) X(CreateDescriptorSetLayout) \
    X(CreatePipelineLayout) X(CreateDescriptorPool) X(AllocateDescriptorSets) X(UpdateDescriptorSets) X(CreateShaderModule) \
    X(DestroyShaderModule) X(CreateComputePipelines) X(DestroyPipeline) X(CreateCommandPool) X(AllocateCommandBuffers) X(BeginCommandBuffer) \
    X(EndCommandBuffer) X(CmdPipelineBarrier) X(CmdCopyBufferToImage) X(CmdBindPipeline) X(CmdBindDescriptorSets) X(CmdDispatch) \
    X(QueueSubmit) X(QueueWaitIdle)
#define X(n) static PFN_vk##n vk##n;
FUNCS(X)
#undef X
#define VK(e) do { VkResult r_ = (e); if (r_) { fprintf(stderr, "vk_compute: %s:%d: %d\n", __FILE__, __LINE__, r_); exit(1); } } while (0)

static VkDevice dev;
static VkPhysicalDevice phys;

static VkDeviceMemory memory(VkMemoryRequirements q, int mapped) {
    VkPhysicalDeviceMemoryProperties p;
    vkGetPhysicalDeviceMemoryProperties(phys, &p);
    const VkMemoryPropertyFlags want = mapped ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT : 0;
    for (uint32_t i = 0; i < p.memoryTypeCount; i++)
        if (q.memoryTypeBits >> i & 1 && (p.memoryTypes[i].propertyFlags & want) == want) {
            VkDeviceMemory m;
            VK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, q.size, i}, NULL, &m));
            return m;
        }
    fprintf(stderr, "vk_compute: no memory type\n");
    exit(1);
}
static VkBuffer buffer(VkDeviceSize size, void **cpu) {
    VkBuffer b;
    VK(vkCreateBuffer(dev, &(VkBufferCreateInfo){VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT}, NULL, &b));
    VkMemoryRequirements q;
    vkGetBufferMemoryRequirements(dev, b, &q);
    VkDeviceMemory m = memory(q, 1);
    VK(vkBindBufferMemory(dev, b, m, 0));
    VK(vkMapMemory(dev, m, 0, VK_WHOLE_SIZE, 0, cpu));
    return b;
}

int main(int argc, char **argv) {
    FILE *f = argc == 2 ? fopen(argv[1], "r+b") : NULL;
    if (!f) return fprintf(stderr, "usage: vk_compute compute.bin\n"), 2;
    fseek(f, 0, SEEK_END);
    const long size = ftell(f);
    rewind(f);
    uint8_t *file = malloc((size_t)size);
    const ComputeFile *h = (const void *)file;
    if (fread(file, 1, (size_t)size, f) != (size_t)size || h->magic != COMPUTE_MAGIC) return fprintf(stderr, "vk_compute: no test file\n"), 2;
    const ComputeTest *tests = (const void *)(file + h->tests);

    const char *name = getenv("VK_LIB") ? getenv("VK_LIB") : "libvulkan_lvp.so";
    void *lib = dlopen(name, RTLD_NOW);
    if (!lib) return fprintf(stderr, "vk_compute: %s\n", dlerror()), 1;
    PFN_vkGetInstanceProcAddr get = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vk_icdGetInstanceProcAddr");
    VkInstance inst;
    VK(((PFN_vkCreateInstance)get(NULL, "vkCreateInstance"))(&(VkInstanceCreateInfo){VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &(VkApplicationInfo){VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3}}, NULL, &inst));
#define X(n) vk##n = (PFN_vk##n)get(inst, "vk" #n);
    FUNCS(X)
#undef X
    uint32_t one = 1;
    VkResult e = vkEnumeratePhysicalDevices(inst, &one, &phys);
    if (e && e != VK_INCOMPLETE) VK(e);
    VkPhysicalDeviceProperties prop;
    vkGetPhysicalDeviceProperties(phys, &prop);
    VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
    VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
    VkPhysicalDeviceFeatures2 all = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11};
    vkGetPhysicalDeviceFeatures2(phys, &all);
    all.features.robustBufferAccess = 0;
    const float prio = 1;
    VK(vkCreateDevice(phys, &(VkDeviceCreateInfo){VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &all, .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1, .pQueuePriorities = &prio}}, NULL, &dev));
    VkQueue queue;
    vkGetDeviceQueue(dev, 0, 0, &queue);

    uint32_t *in, *constants, *out, *staging;
    VkBuffer b_in = buffer(IN_WORDS * 4, (void **)&in), b_const = buffer(CONST_WORDS * 4, (void **)&constants), b_out = buffer(OUT_WORDS_MAX * 4, (void **)&out);
    VkBuffer b_staging = buffer(4 << 20, (void **)&staging);
    for (uint32_t i = 0; i < IN_WORDS; i++) in[i] = input_word(i);
    memcpy(constants, in, CONST_WORDS * 4);

    VkDescriptorSetLayoutBinding bind[3 + IMAGE_COUNT];
    VkImage image[IMAGE_COUNT];
    VkDescriptorImageInfo info[IMAGE_COUNT];
    const VkDescriptorBufferInfo buf[3] = {{b_const, 0, VK_WHOLE_SIZE}, {b_in, 0, VK_WHOLE_SIZE}, {b_out, 0, VK_WHOLE_SIZE}};
    for (uint32_t i = 0; i < 3; i++)
        bind[i] = (VkDescriptorSetLayoutBinding){i, i ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
    static VkBufferImageCopy copy[IMAGE_COUNT][16];
    VkDeviceSize used = 0;
    for (uint32_t i = 0; i < IMAGE_COUNT; i++) {
        const TestImage *t = &IMAGES[i];
        const VkFormat format = t->kind == TEX_RGBA8 ? VK_FORMAT_R8G8B8A8_UNORM : t->kind == TEX_DEPTH ? VK_FORMAT_D32_SFLOAT : VK_FORMAT_R32_UINT;
        const int solid = t->shape == IMG_3D;
        const VkImageAspectFlags aspect = t->kind == TEX_DEPTH ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
        static const VkImageViewType VIEW[] = {VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_IMAGE_VIEW_TYPE_3D, VK_IMAGE_VIEW_TYPE_CUBE, VK_IMAGE_VIEW_TYPE_CUBE_ARRAY};
        VK(vkCreateImage(dev, &(VkImageCreateInfo){VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .flags = t->shape >= IMG_CUBE ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0,
            .imageType = solid ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D, .format = format, .extent = {t->size, t->size, solid ? t->layers : 1},
            .mipLevels = t->mips, .arrayLayers = solid ? 1 : t->layers, .samples = 1,
            .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | (t->storage ? VK_IMAGE_USAGE_STORAGE_BIT : VK_IMAGE_USAGE_SAMPLED_BIT)}, NULL, &image[i]));
        VkMemoryRequirements q;
        vkGetImageMemoryRequirements(dev, image[i], &q);
        VK(vkBindImageMemory(dev, image[i], memory(q, 0), 0));
        VK(vkCreateImageView(dev, &(VkImageViewCreateInfo){VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = image[i], .viewType = VIEW[t->shape], .format = format,
            .subresourceRange = {aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}}, NULL, &info[i].imageView));
        const VkFilter filter = t->linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
        const VkSamplerAddressMode wrap = t->clamp ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE : VK_SAMPLER_ADDRESS_MODE_REPEAT;
        VK(vkCreateSampler(dev, &(VkSamplerCreateInfo){VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = filter, .minFilter = filter,
            .mipmapMode = t->linear ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST, .addressModeU = wrap, .addressModeV = wrap, .addressModeW = wrap,
            .compareEnable = t->kind == TEX_DEPTH, .compareOp = VK_COMPARE_OP_LESS_OR_EQUAL, .maxLod = t->mips == 1 ? 0 : 15}, NULL, &info[i].sampler));
        info[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        bind[3 + i] = (VkDescriptorSetLayoutBinding){t->binding, t->storage ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
        for (uint32_t mip = 0; mip < t->mips; mip++) {
            const uint32_t n = mip_size(t, mip);
            copy[i][mip] = (VkBufferImageCopy){used, 0, 0, {aspect, mip, 0, solid ? 1 : t->layers}, {0, 0, 0}, {n, n, solid ? t->layers : 1}};
            for (uint32_t z = 0; z < t->layers; z++)
                for (uint32_t y = 0; y < n; y++)
                    for (uint32_t x = 0; x < n; x++) staging[used / 4] = texel(t, mip, x, y, z), used += 4;
        }
    }
    VkDescriptorSetLayout set_layout;
    VK(vkCreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 3 + IMAGE_COUNT, .pBindings = bind}, NULL, &set_layout));
    VkPipelineLayout layout;
    VK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &set_layout}, NULL, &layout));
    const VkDescriptorPoolSize ps[] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, IMAGE_COUNT}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, IMAGE_COUNT}};
    VkDescriptorPool dp;
    VK(vkCreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 4, .pPoolSizes = ps}, NULL, &dp));
    VkDescriptorSet set;
    VK(vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, dp, 1, &set_layout}, &set));
    VkWriteDescriptorSet w[3 + IMAGE_COUNT];
    for (uint32_t i = 0; i < 3 + IMAGE_COUNT; i++)
        w[i] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = bind[i].binding, .descriptorCount = 1, .descriptorType = bind[i].descriptorType,
                                      .pBufferInfo = i < 3 ? &buf[i] : NULL, .pImageInfo = i < 3 ? NULL : &info[i - 3]};
    vkUpdateDescriptorSets(dev, 3 + IMAGE_COUNT, w, 0, NULL);
    VkCommandPool pool;
    VK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT}, NULL, &pool));
    VkCommandBuffer cb;
    VK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1}, &cb));

    for (uint32_t k = 0; k < h->count; k++) {
        const ComputeTest *t = &tests[k];
        VkShaderModule m;
        VK(vkCreateShaderModule(dev, &(VkShaderModuleCreateInfo){VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = t->spirv_bytes, .pCode = (const void *)(file + t->spirv)}, NULL, &m));
        VkPipeline p;
        VK(vkCreateComputePipelines(dev, NULL, 1, &(VkComputePipelineCreateInfo){VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"}, .layout = layout}, NULL, &p));
        memset(out, 0xcd, t->out_words * 4ull);
        VK(vkBeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
        for (uint32_t i = 0; i < IMAGE_COUNT; i++) {
            if (k && !IMAGES[i].storage) continue;
            VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                      .image = image[i], .subresourceRange = {copy[i][0].imageSubresource.aspectMask, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}};
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &b);
            vkCmdCopyBufferToImage(cb, b_staging, image[i], VK_IMAGE_LAYOUT_GENERAL, IMAGES[i].mips, copy[i]);
        }
        const VkMemoryBarrier b = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0, NULL, 0, NULL);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, NULL);
        vkCmdDispatch(cb, t->groups[0], t->groups[1], t->groups[2]);
        VK(vkEndCommandBuffer(cb));
        VK(vkQueueSubmit(queue, 1, &(VkSubmitInfo){VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb}, NULL));
        VK(vkQueueWaitIdle(queue));
        memcpy(file + t->expect, out, t->out_words * 4ull);
        uint32_t untouched = 0;
        for (uint32_t i = 0; i < t->out_words; i++) untouched += out[i] == 0xcdcdcdcd;
        if (untouched) printf("%s: %u of %u words not written\n", t->name, untouched, t->out_words);
        vkDestroyPipeline(dev, p, NULL), vkDestroyShaderModule(dev, m, NULL);
    }
    rewind(f);
    if (fwrite(file, 1, (size_t)size, f) != (size_t)size || fclose(f)) return fprintf(stderr, "vk_compute: cannot write\n"), 1;
    printf("reference: %s, %u tests\n", prop.deviceName, h->count);
    return 0;
}
