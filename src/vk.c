/* av1gpu — petit runtime Vulkan compute */
#include "vk.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define VKCHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { \
    fprintf(stderr, "Vulkan: %s -> %d (%s:%d)\n", #x, r_, __FILE__, __LINE__); \
    return -1; } } while (0)

int vk_init(VkCtx *ctx, int verbose)
{
    memset(ctx, 0, sizeof(*ctx));

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "av1gpu",
        .apiVersion = VK_API_VERSION_1_1,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VKCHECK(vkCreateInstance(&ici, NULL, &ctx->instance));

    uint32_t n = 0;
    vkEnumeratePhysicalDevices(ctx->instance, &n, NULL);
    if (!n) { fprintf(stderr, "Aucun GPU Vulkan trouvé\n"); return -1; }
    VkPhysicalDevice *devs = calloc(n, sizeof(*devs));
    vkEnumeratePhysicalDevices(ctx->instance, &n, devs);

    /* Préférence : GPU intégré/discret, sinon le premier (ex. llvmpipe) */
    int best = 0;
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDeviceProperties pr;
        vkGetPhysicalDeviceProperties(devs[i], &pr);
        if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
            pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { best = i; break; }
    }
    const char *env = getenv("AV1GPU_DEVICE");
    if (env && atoi(env) < (int)n) best = atoi(env);
    ctx->phys = devs[best];
    free(devs);

    vkGetPhysicalDeviceProperties(ctx->phys, &ctx->props);
    vkGetPhysicalDeviceMemoryProperties(ctx->phys, &ctx->memprops);
    ctx->ts_period_ns = ctx->props.limits.timestampPeriod;
    if (verbose)
        fprintf(stderr, "GPU : %s (Vulkan %u.%u)\n", ctx->props.deviceName,
                VK_VERSION_MAJOR(ctx->props.apiVersion),
                VK_VERSION_MINOR(ctx->props.apiVersion));

    vkGetPhysicalDeviceQueueFamilyProperties(ctx->phys, &n, NULL);
    VkQueueFamilyProperties *qf = calloc(n, sizeof(*qf));
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->phys, &n, qf);
    ctx->qfam = UINT32_MAX;
    for (uint32_t i = 0; i < n; i++)
        if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { ctx->qfam = i; break; }
    int has_ts = ctx->qfam != UINT32_MAX && qf[ctx->qfam].timestampValidBits > 0;
    free(qf);
    if (ctx->qfam == UINT32_MAX) { fprintf(stderr, "Pas de file compute\n"); return -1; }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = ctx->qfam, .queueCount = 1, .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
    };
    VKCHECK(vkCreateDevice(ctx->phys, &dci, NULL, &ctx->dev));
    vkGetDeviceQueue(ctx->dev, ctx->qfam, 0, &ctx->queue);

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = ctx->qfam,
    };
    VKCHECK(vkCreateCommandPool(ctx->dev, &cpci, NULL, &ctx->cmdpool));

    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 256 };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
        .maxSets = 64, .poolSizeCount = 1, .pPoolSizes = &ps,
    };
    VKCHECK(vkCreateDescriptorPool(ctx->dev, &dpci, NULL, &ctx->dpool));

    if (has_ts) {
        VkQueryPoolCreateInfo qpci = {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2,
        };
        if (vkCreateQueryPool(ctx->dev, &qpci, NULL, &ctx->tsq) != VK_SUCCESS)
            ctx->tsq = VK_NULL_HANDLE;
    }
    return 0;
}

void vk_destroy(VkCtx *ctx)
{
    if (!ctx->dev) return;
    vkDeviceWaitIdle(ctx->dev);
    if (ctx->tsq) vkDestroyQueryPool(ctx->dev, ctx->tsq, NULL);
    vkDestroyDescriptorPool(ctx->dev, ctx->dpool, NULL);
    vkDestroyCommandPool(ctx->dev, ctx->cmdpool, NULL);
    vkDestroyDevice(ctx->dev, NULL);
    vkDestroyInstance(ctx->instance, NULL);
    memset(ctx, 0, sizeof(*ctx));
}

static int find_mem(VkCtx *ctx, uint32_t bits, VkMemoryPropertyFlags want)
{
    for (uint32_t i = 0; i < ctx->memprops.memoryTypeCount; i++)
        if ((bits & (1u << i)) &&
            (ctx->memprops.memoryTypes[i].propertyFlags & want) == want)
            return (int)i;
    return -1;
}

int vk_buf_create(VkCtx *ctx, VkBuf *b, VkDeviceSize size)
{
    memset(b, 0, sizeof(*b));
    if (size == 0) size = 4;
    b->size = size;
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VKCHECK(vkCreateBuffer(ctx->dev, &bci, NULL, &b->buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(ctx->dev, b->buf, &mr);
    /* Sur Adreno / mémoire unifiée, host-visible + device-local existe souvent */
    int mt = find_mem(ctx, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt < 0)
        mt = find_mem(ctx, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt < 0) { fprintf(stderr, "Pas de mémoire host-visible\n"); return -1; }
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size, .memoryTypeIndex = (uint32_t)mt,
    };
    VKCHECK(vkAllocateMemory(ctx->dev, &mai, NULL, &b->mem));
    VKCHECK(vkBindBufferMemory(ctx->dev, b->buf, b->mem, 0));
    VKCHECK(vkMapMemory(ctx->dev, b->mem, 0, VK_WHOLE_SIZE, 0, &b->map));
    return 0;
}

void vk_buf_destroy(VkCtx *ctx, VkBuf *b)
{
    if (!b->buf) return;
    vkUnmapMemory(ctx->dev, b->mem);
    vkDestroyBuffer(ctx->dev, b->buf, NULL);
    vkFreeMemory(ctx->dev, b->mem, NULL);
    memset(b, 0, sizeof(*b));
}

int vk_pipe_create(VkCtx *ctx, VkPipe *p, const uint32_t *spirv, size_t spirv_bytes,
                   uint32_t nbind, uint32_t pc_size)
{
    memset(p, 0, sizeof(*p));
    p->nbind = nbind;
    p->pc_size = pc_size;

    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spirv_bytes, .pCode = spirv,
    };
    VKCHECK(vkCreateShaderModule(ctx->dev, &smci, NULL, &p->module));

    VkDescriptorSetLayoutBinding binds[16];
    for (uint32_t i = 0; i < nbind; i++)
        binds[i] = (VkDescriptorSetLayoutBinding){
            .binding = i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        };
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = nbind, .pBindings = binds,
    };
    VKCHECK(vkCreateDescriptorSetLayout(ctx->dev, &dslci, NULL, &p->dsl));

    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &p->dsl,
        .pushConstantRangeCount = pc_size ? 1 : 0, .pPushConstantRanges = &pcr,
    };
    VKCHECK(vkCreatePipelineLayout(ctx->dev, &plci, NULL, &p->layout));

    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = p->module, .pName = "main",
        },
        .layout = p->layout,
    };
    VKCHECK(vkCreateComputePipelines(ctx->dev, VK_NULL_HANDLE, 1, &cpci, NULL, &p->pipe));

    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = ctx->dpool, .descriptorSetCount = 1, .pSetLayouts = &p->dsl,
    };
    VKCHECK(vkAllocateDescriptorSets(ctx->dev, &dsai, &p->set));
    return 0;
}

void vk_pipe_bind(VkCtx *ctx, VkPipe *p, VkBuf *const *bufs)
{
    VkDescriptorBufferInfo bi[16];
    VkWriteDescriptorSet w[16];
    for (uint32_t i = 0; i < p->nbind; i++) {
        bi[i] = (VkDescriptorBufferInfo){ bufs[i]->buf, 0, VK_WHOLE_SIZE };
        w[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = p->set, .dstBinding = i, .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[i],
        };
    }
    vkUpdateDescriptorSets(ctx->dev, p->nbind, w, 0, NULL);
}

void vk_pipe_destroy(VkCtx *ctx, VkPipe *p)
{
    if (!p->pipe) return;
    vkFreeDescriptorSets(ctx->dev, ctx->dpool, 1, &p->set);
    vkDestroyPipeline(ctx->dev, p->pipe, NULL);
    vkDestroyPipelineLayout(ctx->dev, p->layout, NULL);
    vkDestroyDescriptorSetLayout(ctx->dev, p->dsl, NULL);
    vkDestroyShaderModule(ctx->dev, p->module, NULL);
    memset(p, 0, sizeof(*p));
}

double vk_dispatch_sync(VkCtx *ctx, VkPipe *p, const void *pc,
                        uint32_t gx, uint32_t gy, uint32_t gz)
{
    VkCommandBuffer cb;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = ctx->cmdpool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    if (vkAllocateCommandBuffers(ctx->dev, &cbai, &cb) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkBeginCommandBuffer(cb, &cbbi);
    if (ctx->tsq) {
        vkCmdResetQueryPool(cb, ctx->tsq, 0, 2);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ctx->tsq, 0);
    }
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, 0, 1, &p->set, 0, NULL);
    if (p->pc_size)
        vkCmdPushConstants(cb, p->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, p->pc_size, pc);
    vkCmdDispatch(cb, gx, gy, gz);
    if (ctx->tsq)
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ctx->tsq, 1);
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
    vkEndCommandBuffer(cb);

    VkFence fence;
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    vkCreateFence(ctx->dev, &fci, NULL, &fence);
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb,
    };
    vkQueueSubmit(ctx->queue, 1, &si, fence);
    vkWaitForFences(ctx->dev, 1, &fence, VK_TRUE, UINT64_MAX);
    vkDestroyFence(ctx->dev, fence, NULL);
    vkFreeCommandBuffers(ctx->dev, ctx->cmdpool, 1, &cb);

    double us = -1;
    if (ctx->tsq) {
        uint64_t ts[2];
        if (vkGetQueryPoolResults(ctx->dev, ctx->tsq, 0, 2, sizeof(ts), ts, sizeof(ts[0]),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS)
            us = (double)(ts[1] - ts[0]) * ctx->ts_period_ns / 1000.0;
    }
    return us;
}
