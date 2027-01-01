// Draws the mesh probe's scene (tests/mesh) on a Vulkan driver in five ways and compares the pictures, so that a difference on
// the console is the console's or ours and not the scene's. By default on Mesa's Lavapipe; VK_LIB names another driver library.
// With RADV on Mesa's drm-shim and RADV_DEBUG=dumpibs it shows the packets instead; nothing runs then, and all pictures are empty.
// Usage: vk_mesh SPIRV_DIRECTORY [-i]    -i: also record indirect dispatches and draws. Build: tools/ref/build_mesh.sh
#define VK_NO_PROTOTYPES
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define FUNCS(X) X(EnumeratePhysicalDevices) X(GetPhysicalDeviceProperties) X(GetPhysicalDeviceMemoryProperties) X(CreateDevice) X(GetDeviceQueue) \
    X(CreateBuffer) X(GetBufferMemoryRequirements) X(AllocateMemory) X(BindBufferMemory) X(MapMemory) X(CreateImage) X(GetImageMemoryRequirements) \
    X(BindImageMemory) X(CreateImageView) X(CreatePipelineLayout) X(CreateShaderModule) X(CreateGraphicsPipelines) X(CreateComputePipelines) \
    X(CreateCommandPool) X(AllocateCommandBuffers) X(BeginCommandBuffer) X(EndCommandBuffer) X(CmdPipelineBarrier) X(CmdCopyImageToBuffer) \
    X(CmdBindPipeline) X(CmdPushConstants) X(CmdBeginRendering) X(CmdEndRendering) X(CmdDraw) X(CmdDrawMeshTasksEXT) X(CmdDispatchIndirect) \
    X(CmdBindIndexBuffer) X(CmdDrawIndirect) X(CmdDrawIndexedIndirect) X(CmdDrawIndexedIndirectCount) X(QueueSubmit) X(QueueWaitIdle)
#define X(n) static PFN_vk##n vk##n;
FUNCS(X)
#undef X
#define VK(e) do { VkResult r_ = (e); if (r_) { fprintf(stderr, "vk_mesh: %s:%d: %d\n", __FILE__, __LINE__, r_); exit(1); } } while (0)
enum { W = 1920, H = 1080, ACROSS = 32, DOWN = 20, WAYS = 5 };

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
    fprintf(stderr, "vk_mesh: no memory type\n");
    exit(1);
}
static VkBuffer buffer(VkDeviceSize size, VkBufferUsageFlags use, void **cpu) {
    VkBuffer b;
    VK(vkCreateBuffer(dev, &(VkBufferCreateInfo){VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .usage = use}, NULL, &b));
    VkMemoryRequirements q;
    vkGetBufferMemoryRequirements(dev, b, &q);
    VkDeviceMemory m = memory(q, 1);
    VK(vkBindBufferMemory(dev, b, m, 0));
    VK(vkMapMemory(dev, m, 0, VK_WHOLE_SIZE, 0, cpu));
    return b;
}
static VkShaderModule module(const char *dir, const char *name) {
    char path[600];
    static uint32_t words[1 << 18];
    snprintf(path, sizeof path, "%s/%s.spv", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "vk_mesh: %s\n", path); exit(1); }
    const size_t n = fread(words, 1, sizeof words, f);
    fclose(f);
    VkShaderModule m;
    VK(vkCreateShaderModule(dev, &(VkShaderModuleCreateInfo){VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = n, .pCode = words}, NULL, &m));
    return m;
}

int main(int argc, char **argv) {
    if (argc < 2) return fprintf(stderr, "usage: vk_mesh SPIRV_DIRECTORY [-i]\n"), 2;
    const int indirect = argc > 2 && !strcmp(argv[2], "-i");
    void *lib = dlopen(getenv("VK_LIB") ? getenv("VK_LIB") : "libvulkan_lvp.so", RTLD_NOW);
    if (!lib) return fprintf(stderr, "vk_mesh: %s\n", dlerror()), 1;
    PFN_vkGetInstanceProcAddr get = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vk_icdGetInstanceProcAddr");
    VkInstance inst;
    VK(((PFN_vkCreateInstance)get(NULL, "vkCreateInstance"))(&(VkInstanceCreateInfo){VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &(VkApplicationInfo){VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3}}, NULL, &inst));
#define X(n) vk##n = (PFN_vk##n)get(inst, "vk" #n);
    FUNCS(X)
#undef X
    uint32_t one = 1;
    const VkResult e = vkEnumeratePhysicalDevices(inst, &one, &phys);
    if (e && e != VK_INCOMPLETE) VK(e);
    VkPhysicalDeviceProperties prop;
    vkGetPhysicalDeviceProperties(phys, &prop);
    VkPhysicalDeviceMeshShaderFeaturesEXT fm = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT, .taskShader = 1, .meshShader = 1};
    VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &fm, .dynamicRendering = 1, .maintenance4 = 1};
    VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13, .drawIndirectCount = 1};
    const float prio = 1;
    const char *ext = "VK_EXT_mesh_shader";
    VK(vkCreateDevice(phys, &(VkDeviceCreateInfo){VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f12, .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1, .pQueuePriorities = &prio},
        .enabledExtensionCount = 1, .ppEnabledExtensionNames = &ext, .pEnabledFeatures = &(VkPhysicalDeviceFeatures){.multiDrawIndirect = 1}}, NULL, &dev));
    VkQueue queue;
    vkGetDeviceQueue(dev, 0, 0, &queue);

    VkImage image;
    const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
    VK(vkCreateImage(dev, &(VkImageCreateInfo){VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = format, .extent = {W, H, 1},
        .mipLevels = 1, .arrayLayers = 1, .samples = 1, .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT}, NULL, &image));
    VkMemoryRequirements q;
    vkGetImageMemoryRequirements(dev, image, &q);
    VK(vkBindImageMemory(dev, image, memory(q, 0), 0));
    VkImageView view;
    const VkImageSubresourceRange all = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VK(vkCreateImageView(dev, &(VkImageViewCreateInfo){VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = image, .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = format, .subresourceRange = all}, NULL, &view));
    uint32_t *pixels, *args;
    VkBuffer out = buffer((VkDeviceSize)W * H * 4 * WAYS, VK_BUFFER_USAGE_TRANSFER_DST_BIT, (void **)&pixels);
    VkBuffer arg = buffer(4096, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT, (void **)&args);
    memset(args, 0, 4096);

    VkPipelineLayout layout;
    const VkShaderStageFlags stages = VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT;
    VK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .pushConstantRangeCount = 1,
        .pPushConstantRanges = &(VkPushConstantRange){stages, 0, 16}}, NULL, &layout));
    VkPipeline pipe[3];
    static const struct { const char *a, *b; } SHADERS[3] = {{"vert", NULL}, {"mesh", NULL}, {"meshtask", "task"}};
    for (int k = 0; k < 3; k++) {
        VkPipelineShaderStageCreateInfo s[3] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = module(argv[1], "frag"), .pName = "main"},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = k ? VK_SHADER_STAGE_MESH_BIT_EXT : VK_SHADER_STAGE_VERTEX_BIT, .module = module(argv[1], SHADERS[k].a), .pName = "main"},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_TASK_BIT_EXT, .pName = "main"}};
        if (SHADERS[k].b) s[2].module = module(argv[1], SHADERS[k].b);
        VkPipelineRenderingCreateInfo r = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .colorAttachmentCount = 1, .pColorAttachmentFormats = &format};
        VK(vkCreateGraphicsPipelines(dev, 0, 1, &(VkGraphicsPipelineCreateInfo){VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &r,
            .stageCount = SHADERS[k].b ? 3 : 2, .pStages = s, .layout = layout,
            .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO},
            .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST},
            .pViewportState = &(VkPipelineViewportStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .pViewports = &(VkViewport){0, 0, W, H, 0, 1},
                .scissorCount = 1, .pScissors = &(VkRect2D){{0, 0}, {W, H}}},
            .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .lineWidth = 1},
            .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = 1},
            .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1,
                .pAttachments = &(VkPipelineColorBlendAttachmentState){.colorWriteMask = 15}}}, NULL, &pipe[k]));
    }
    VkCommandPool pool;
    VK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}, NULL, &pool));
    VkCommandBuffer cb;
    VK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool, .commandBufferCount = 1}, &cb));
    VK(vkBeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
    const char *only = getenv("WAY");                                // for the packet dumps: one way alone
    static const struct { int pipe; uint32_t only; } WAY[WAYS] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}, {2, 1}};
    for (uint32_t k = 0; k < WAYS; k++) {
        if (only && atoi(only) != (int)k) continue;
        VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                  .image = image, .subresourceRange = all};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, 1, &b);
        vkCmdBeginRendering(cb, &(VkRenderingInfo){VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, {W, H}}, .layerCount = 1, .colorAttachmentCount = 1,
            .pColorAttachments = &(VkRenderingAttachmentInfo){VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = view, .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE}});
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe[WAY[k].pipe]);
        vkCmdPushConstants(cb, layout, stages, 0, 16, (uint32_t[]){ACROSS, DOWN, WAY[k].only, 7});
        if (WAY[k].pipe == 0) vkCmdDraw(cb, ACROSS * DOWN * 96, 1, 0, 0);
        else if (WAY[k].pipe == 1) vkCmdDrawMeshTasksEXT(cb, 8, 5, 16);
        else vkCmdDrawMeshTasksEXT(cb, 10, 2, 1);
        if (indirect) {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe[0]);
            vkCmdBindIndexBuffer(cb, arg, 1024, VK_INDEX_TYPE_UINT16);
            vkCmdDrawIndirect(cb, arg, 64, 1, 16);
            vkCmdDrawIndirect(cb, arg, 64, 3, 16);
            vkCmdDrawIndexedIndirect(cb, arg, 256, 1, 20);
            vkCmdDrawIndexedIndirectCount(cb, arg, 256, arg, 48, 5, 20);
        }
        vkCmdEndRendering(cb);
        b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT, b.oldLayout = b.newLayout, b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, 1, &b);
        vkCmdCopyImageToBuffer(cb, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, out, 1, &(VkBufferImageCopy){(VkDeviceSize)k * W * H * 4, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {W, H, 1}});
    }
    if (indirect) {
        VkPipeline cs;
        VK(vkCreateComputePipelines(dev, 0, 1, &(VkComputePipelineCreateInfo){VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = layout,
            .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module(argv[1], "comp"), .pName = "main"}}, NULL, &cs));
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, cs);
        VkMemoryBarrier b = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 1, &b, 0, NULL, 0, NULL);
        vkCmdDispatchIndirect(cb, arg, 128);
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0, NULL, 0, NULL);
        vkCmdDispatchIndirect(cb, arg, 128);
    }
    VK(vkEndCommandBuffer(cb));
    VK(vkQueueSubmit(queue, 1, &(VkSubmitInfo){VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb}, 0));
    VK(vkQueueWaitIdle(queue));
    if (only || indirect) return 0;
    uint32_t drawn[WAYS] = {0}, bad = 0;
    static const uint8_t LIKE[WAYS] = {0, 0, 2, 2, 3};
    for (uint32_t k = 0; k < WAYS; k++) {
        uint32_t differ = 0, most = 0;
        for (uint32_t i = 0; i < W * H * 4; i++) {
            const int a = ((const uint8_t *)&pixels[k * W * H])[i], b = ((const uint8_t *)&pixels[LIKE[k] * W * H])[i], x = a < b ? b - a : a - b;
            if ((uint32_t)x > most) most = (uint32_t)x;
        }
        for (uint32_t i = 0; i < W * H; i++) drawn[k] += pixels[k * W * H + i] != 0, differ += pixels[k * W * H + i] != pixels[LIKE[k] * W * H + i];
        printf("%s, %-9s %7u pixels drawn, %u differ, by up to %u\n", prop.deviceName, ((const char *[]){"vertex", "mesh", "vertex*", "mesh*", "task*"})[k], drawn[k], differ, most);
        bad += most > 1 || !drawn[k];      // Lavapipe interpolates a mesh shader's triangles a little differently
    }
    return bad != 0 || drawn[0] == drawn[2];
}
