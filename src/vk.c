/* av1gpu — petit runtime Vulkan compute */
#include "vk.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define PROF_MAX 2048
static VkQueryPool profq;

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

    /* Préférence : GPU dédié (ex. NVIDIA d'un portable Optimus), puis intégré,
     * puis le reste (llvmpipe). AV1GPU_DEVICE=<n> force un GPU. */
    static const int score[] = {
        [VK_PHYSICAL_DEVICE_TYPE_OTHER] = 0, [VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU] = 2,
        [VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU] = 3, [VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU] = 1,
        [VK_PHYSICAL_DEVICE_TYPE_CPU] = 0,
    };
    int best = 0, best_score = -1;
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDeviceProperties pr;
        vkGetPhysicalDeviceProperties(devs[i], &pr);
        int sc = pr.deviceType <= VK_PHYSICAL_DEVICE_TYPE_CPU ? score[pr.deviceType] : 0;
        if (verbose > 1)
            fprintf(stderr, "  [%u] %s\n", i, pr.deviceName);
        if (sc > best_score) { best = i; best_score = sc; }
    }
    const char *env = getenv("AV1GPU_DEVICE");
    if (env && atoi(env) >= 0 && atoi(env) < (int)n) best = atoi(env);
    ctx->phys = devs[best];
    free(devs);

    vkGetPhysicalDeviceProperties(ctx->phys, &ctx->props);
    vkGetPhysicalDeviceMemoryProperties(ctx->phys, &ctx->memprops);
    ctx->ts_period_ns = ctx->props.limits.timestampPeriod;

    /* GPU dédié : données en VRAM + copie de transit. AV1GPU_STAGING=0/1 force. */
    ctx->use_staging = ctx->props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    env = getenv("AV1GPU_STAGING");
    if (env) ctx->use_staging = atoi(env) != 0;

    if (verbose)
        fprintf(stderr, "GPU : %s (Vulkan %u.%u, mémoire %s)\n", ctx->props.deviceName,
                VK_VERSION_MAJOR(ctx->props.apiVersion),
                VK_VERSION_MINOR(ctx->props.apiVersion),
                ctx->use_staging ? "VRAM + transit" : "partagée");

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
    /* AV1GPU_ROBUST=1 : accès hors limites neutralisés (débogage des shaders) */
    VkPhysicalDeviceFeatures feats = { 0 };
    const char *robust = getenv("AV1GPU_ROBUST");
    if (robust && atoi(robust)) feats.robustBufferAccess = VK_TRUE;
    /* pixels en 16 bits dans les tampons de stockage */
    VkPhysicalDevice16BitStorageFeatures s16q = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES };
    VkPhysicalDeviceFeatures2 f2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &s16q };
    vkGetPhysicalDeviceFeatures2(ctx->phys, &f2);
    ctx->has_s16 = s16q.storageBuffer16BitAccess;
    VkPhysicalDevice16BitStorageFeatures s16 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
                                                 .storageBuffer16BitAccess = ctx->has_s16 };
    /* horloge des shaders : seulement pour la mesure AV1GPU_CLOCK */
    VkPhysicalDeviceShaderClockFeaturesKHR clk = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR };
    const char *exts[2];
    uint32_t next = 0;
    /* AV1GPU_SUBGROUP=N : taille de sous-groupe imposée aux pipelines (VK_EXT_subgroup_size_control) */
    VkPhysicalDeviceSubgroupSizeControlFeaturesEXT sgc = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT };
    ctx->req_sg = 0;
    {
        const char *e = getenv("AV1GPU_SUBGROUP");
        if (e && atoi(e) > 0) {
            uint32_t ne = 0;
            int ok = 0;
            vkEnumerateDeviceExtensionProperties(ctx->phys, NULL, &ne, NULL);
            VkExtensionProperties *ep = calloc(ne ? ne : 1, sizeof(*ep));
            vkEnumerateDeviceExtensionProperties(ctx->phys, NULL, &ne, ep);
            for (uint32_t i = 0; i < ne; i++)
                if (!strcmp(ep[i].extensionName, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME)) ok = 1;
            free(ep);
            if (ok) {
                sgc.subgroupSizeControl = VK_TRUE;
                sgc.pNext = s16.pNext;
                s16.pNext = &sgc;
                exts[next++] = VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME;
                ctx->req_sg = (uint32_t)atoi(e);
            } else fprintf(stderr, "AV1GPU_SUBGROUP : extension absente, ignoré\n");
        }
    }
    if (getenv("AV1GPU_CLOCK")) {
        uint32_t ne = 0;
        vkEnumerateDeviceExtensionProperties(ctx->phys, NULL, &ne, NULL);
        VkExtensionProperties *ep = calloc(ne ? ne : 1, sizeof(*ep));
        vkEnumerateDeviceExtensionProperties(ctx->phys, NULL, &ne, ep);
        for (uint32_t i = 0; i < ne; i++)
            if (!strcmp(ep[i].extensionName, VK_KHR_SHADER_CLOCK_EXTENSION_NAME)) ctx->has_clock = 1;
        free(ep);
        if (ctx->has_clock) {
            VkPhysicalDeviceShaderClockFeaturesKHR q = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR };
            VkPhysicalDeviceFeatures2 g = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &q };
            vkGetPhysicalDeviceFeatures2(ctx->phys, &g);
            ctx->has_clock = q.shaderSubgroupClock;
        }
        if (ctx->has_clock) {
            clk.shaderSubgroupClock = VK_TRUE;
            s16.pNext = &clk;
            exts[next++] = VK_KHR_SHADER_CLOCK_EXTENSION_NAME;
        }
    }
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &s16,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
        .pEnabledFeatures = &feats,
        .enabledExtensionCount = next, .ppEnabledExtensionNames = exts,
    };
    VKCHECK(vkCreateDevice(ctx->phys, &dci, NULL, &ctx->dev));
    vkGetDeviceQueue(ctx->dev, ctx->qfam, 0, &ctx->queue);

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = ctx->qfam,
    };
    VKCHECK(vkCreateCommandPool(ctx->dev, &cpci, NULL, &ctx->cmdpool));

    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1024 };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
        .maxSets = 256, .poolSizeCount = 1, .pPoolSizes = &ps,
    };
    VKCHECK(vkCreateDescriptorPool(ctx->dev, &dpci, NULL, &ctx->dpool));

    if (has_ts) {
        VkQueryPoolCreateInfo qpci = {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2 * VK_SLOTS,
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
    for (int s = 0; s < VK_SLOTS; s++) {
        if (ctx->fence[s]) vkDestroyFence(ctx->dev, ctx->fence[s], NULL);
        if (ctx->cbs[s]) vkFreeCommandBuffers(ctx->dev, ctx->cmdpool, 1, &ctx->cbs[s]);
    }
    if (ctx->tsq) vkDestroyQueryPool(ctx->dev, ctx->tsq, NULL);
    if (profq) { vkDestroyQueryPool(ctx->dev, profq, NULL); profq = VK_NULL_HANDLE; }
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

static int alloc_buffer(VkCtx *ctx, VkDeviceSize size, VkBufferUsageFlags usage,
                        int host, VkBuffer *buf, VkDeviceMemory *mem)
{
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size, .usage = usage, .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VKCHECK(vkCreateBuffer(ctx->dev, &bci, NULL, buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(ctx->dev, *buf, &mr);
    int mt;
    if (host) {
        /* Mémoire unifiée (Adreno, Intel) : host-visible + device-local existe */
        mt = ctx->use_staging ? -1 :
             find_mem(ctx, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt < 0) /* transit : mémoire système mise en cache côté CPU si possible */
            mt = find_mem(ctx, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        if (mt < 0)
            mt = find_mem(ctx, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    } else {
        mt = find_mem(ctx, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }
    if (mt < 0) { fprintf(stderr, "Aucun type de mémoire adapté\n"); return -1; }
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size, .memoryTypeIndex = (uint32_t)mt,
    };
    VKCHECK(vkAllocateMemory(ctx->dev, &mai, NULL, mem));
    VKCHECK(vkBindBufferMemory(ctx->dev, *buf, *mem, 0));
    return 0;
}

int vk_buf_create(VkCtx *ctx, VkBuf *b, VkDeviceSize size)
{
    memset(b, 0, sizeof(*b));
    if (size == 0) size = 4;
    static uint64_t next_gen;
    b->size = size;
    b->cap = size;
    b->gen = __atomic_add_fetch(&next_gen, 1, __ATOMIC_RELAXED);   /* tampons créés aussi par le fil du pont */
    const VkBufferUsageFlags xfer = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (ctx->use_staging) {
        if (alloc_buffer(ctx, size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | xfer, 0, &b->buf, &b->mem) ||
            alloc_buffer(ctx, size, xfer, 1, &b->stg, &b->stg_mem))
            return -1;
        VKCHECK(vkMapMemory(ctx->dev, b->stg_mem, 0, VK_WHOLE_SIZE, 0, &b->map));
    } else {
        if (alloc_buffer(ctx, size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | xfer, 1, &b->buf, &b->mem))
            return -1;
        VKCHECK(vkMapMemory(ctx->dev, b->mem, 0, VK_WHOLE_SIZE, 0, &b->map));
    }
    return 0;
}

int vk_buf_reserve(VkCtx *ctx, VkBuf *b, VkDeviceSize size)
{
    if (size == 0) size = 4;
    if (b->buf && b->cap >= size) { b->size = size; return 0; }
    const int persist = b->persist;
    VkDeviceSize want = size + size / 4;     /* marge pour éviter de réallouer à chaque variation */
    vk_buf_destroy(ctx, b);
    if (vk_buf_create(ctx, b, want)) return -1;
    b->size = size;
    b->persist = persist;
    return 0;
}

void vk_buf_destroy(VkCtx *ctx, VkBuf *b)
{
    if (!b->buf) return;
    if (b->stg) {
        vkUnmapMemory(ctx->dev, b->stg_mem);
        vkDestroyBuffer(ctx->dev, b->stg, NULL);
        vkFreeMemory(ctx->dev, b->stg_mem, NULL);
    } else {
        vkUnmapMemory(ctx->dev, b->mem);
    }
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

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT rsg = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT,
        .requiredSubgroupSize = ctx->req_sg,
    };
    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = ctx->req_sg ? &rsg : NULL,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = p->module, .pName = "main",
        },
        .layout = p->layout,
    };
    VKCHECK(vkCreateComputePipelines(ctx->dev, VK_NULL_HANDLE, 1, &cpci, NULL, &p->pipe));

    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = ctx->dpool, .descriptorSetCount = 1, .pSetLayouts = &p->dsl,
    };
    for (int s = 0; s < VK_SLOTS; s++) VKCHECK(vkAllocateDescriptorSets(ctx->dev, &dsai, &p->sets[s]));
    return 0;
}

void vk_pipe_bind(VkCtx *ctx, VkPipe *p, VkBuf *const *bufs)
{
    /* seuls les descripteurs dont le tampon a changé d'allocation sont réécrits */
    VkDescriptorBufferInfo bi[16];
    VkWriteDescriptorSet w[16];
    uint32_t nw = 0;
    const int s = ctx->slot;
    for (uint32_t i = 0; i < p->nbind; i++) {
        p->bounds[s][i] = bufs[i];
        if (p->bgen[s][i] == bufs[i]->gen) continue;
        p->bgen[s][i] = bufs[i]->gen;
        bi[nw] = (VkDescriptorBufferInfo){ bufs[i]->buf, 0, VK_WHOLE_SIZE };
        w[nw] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = p->sets[s], .dstBinding = i, .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[nw],
        };
        nw++;
    }
    if (nw) vkUpdateDescriptorSets(ctx->dev, nw, w, 0, NULL);
}

void vk_pipe_destroy(VkCtx *ctx, VkPipe *p)
{
    if (!p->pipe) return;
    vkFreeDescriptorSets(ctx->dev, ctx->dpool, VK_SLOTS, p->sets);
    vkDestroyPipeline(ctx->dev, p->pipe, NULL);
    vkDestroyPipelineLayout(ctx->dev, p->layout, NULL);
    vkDestroyDescriptorSetLayout(ctx->dev, p->dsl, NULL);
    vkDestroyShaderModule(ctx->dev, p->module, NULL);
    memset(p, 0, sizeof(*p));
}

static int prof_on = -1, prof_n[VK_SLOTS];
static uint8_t prof_tag[VK_SLOTS][PROF_MAX];
static int prof_aux[VK_SLOTS][PROF_MAX];
static VkProf prof;
const VkProf *vk_prof(void) { return &prof; }
static int prof_bucket(int ops)
{
    int b = 0;   /* <16, <64, <256, <1024, <4096, <16384, >= */
    for (int lim = 16; b < VK_PROF_BUCKETS - 1 && ops >= lim; lim *= 4) b++;
    return b;
}
static void prof_read(VkCtx *ctx, int s)
{
    const int n = prof_n[s];
    prof_n[s] = 0;
    if (n < 2 || !profq) return;
    static uint64_t ts[PROF_MAX];
    if (vkGetQueryPoolResults(ctx->dev, profq, (uint32_t)s * PROF_MAX, (uint32_t)n, n * sizeof(uint64_t), ts,
                              sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) return;
    uint64_t be[2];
    if (vkGetQueryPoolResults(ctx->dev, profq, (uint32_t)s * PROF_MAX + PROF_MAX - 2, 2, sizeof(be), be,
                              sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
        const double k = ctx->ts_period_ns / 1000.0;
        prof.up_us += (double)(ts[0] - be[0]) * k;
        prof.down_us += (double)(be[1] - ts[n - 1]) * k;
        static uint64_t last_end;
        if (last_end && be[0] > last_end) prof.gap_us += (double)(be[0] - last_end) * k;
 {   /* AV1GPU_GAPS=µs : temps morts du GPU plus longs que ce seuil, avec le rang de la trame */
     static double lim = -1;
     if (lim < 0) { const char *e = getenv("AV1GPU_GAPS"); lim = e ? atof(e) : 0; }
     if (lim > 0 && ((double)(be[0] - last_end) * k) > lim) fprintf(stderr, "temps mort : trame %ld, %.0f µs\n", prof.frames, (double)((double)(be[0] - last_end) * k));
 }
        last_end = be[1];
    }
    for (int i = 1; i < n; i++) {
        const double us = (double)(ts[i] - ts[i - 1]) * ctx->ts_period_ns / 1000.0;
        const int t = prof_tag[s][i] < VK_PROF_TAGS ? prof_tag[s][i] : 0;
        prof.us[t] += us; prof.n[t]++;
        if (t == 1) { const int b = prof_bucket(prof_aux[s][i]); prof.bus[b] += us; prof.bn[b]++; prof.bops[b] += prof_aux[s][i]; }
        if (t == 1 || t >= 8) { const int b = prof_bucket(prof_aux[s][i]); prof.kus[t][b] += us; prof.kn[t][b]++; }
    }
    prof.frames++;
}

static double read_ts(VkCtx *ctx, int s)
{
    if (prof_on > 0) prof_read(ctx, s);
    double us = -1;
    if (ctx->tsq) {
        uint64_t ts[2];
        if (vkGetQueryPoolResults(ctx->dev, ctx->tsq, 2 * s, 2, sizeof(ts), ts, sizeof(ts[0]),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS)
            us = (double)(ts[1] - ts[0]) * ctx->ts_period_ns / 1000.0;
    }
    return us;
}

double vk_wait_slot(VkCtx *ctx, int s)
{
    if (!ctx->pend[s]) return 0;
    vkWaitForFences(ctx->dev, 1, &ctx->fence[s], VK_TRUE, UINT64_MAX);
    vkResetFences(ctx->dev, 1, &ctx->fence[s]);
    ctx->pend[s] = 0;
    return read_ts(ctx, s);
}

double vk_finish(VkCtx *ctx)
{
    double us = 0;
    for (int s = 0; s < VK_SLOTS; s++) us += vk_wait_slot(ctx, s);
    return us;
}

double vk_run_steps(VkCtx *ctx, const VkStep *steps, size_t nsteps)
{
    const int slot = ctx->slot;
    vk_wait_slot(ctx, slot);
    if (!ctx->cbs[slot]) {
        VkCommandBufferAllocateInfo cbai = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = ctx->cmdpool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };
        if (vkAllocateCommandBuffers(ctx->dev, &cbai, &ctx->cbs[slot]) != VK_SUCCESS) return -1;
        VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        if (vkCreateFence(ctx->dev, &fci, NULL, &ctx->fence[slot]) != VK_SUCCESS) return -1;
    }
    VkCommandBuffer cb = ctx->cbs[slot];
    VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkBeginCommandBuffer(cb, &cbbi);
    if (prof_on < 0) {
        prof_on = getenv("AV1GPU_GPROF") && ctx->tsq;
        if (prof_on) {
            VkQueryPoolCreateInfo qpci = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = PROF_MAX * VK_SLOTS };
            if (vkCreateQueryPool(ctx->dev, &qpci, NULL, &profq) != VK_SUCCESS) prof_on = 0;
        }
    }
    const int prof_here = prof_on > 0 && nsteps + 3 < PROF_MAX;
    if (prof_here) {
        vkCmdResetQueryPool(cb, profq, (uint32_t)slot * PROF_MAX, PROF_MAX);
        /* début du tampon de commandes (avant les envois), fin en PROF_MAX - 1 */
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, profq, (uint32_t)slot * PROF_MAX + PROF_MAX - 2);
        prof_n[slot] = (int)nsteps + 1;
        for (size_t s = 0; s < nsteps; s++) { prof_tag[slot][s + 1] = (uint8_t)steps[s].tag; prof_aux[slot][s + 1] = steps[s].aux; }
    }
    /* tampons distincts utilisés par l'ensemble des étapes */
    VkBuf *uniq[64];
    size_t nu = 0;
    for (size_t s = 0; s < nsteps; s++)
        for (uint32_t i = 0; i < steps[s].pipe->nbind; i++) {
            VkBuf *b = steps[s].pipe->bounds[slot][i];
            if (!b || !b->stg || b->persist) continue;
            size_t k = 0;
            while (k < nu && uniq[k] != b) k++;
            if (k == nu && nu < 64) uniq[nu++] = b;
        }

    /* GPU dédié : transit -> VRAM avant le calcul */
    /* AV1GPU_POISON=hexa (vérification) : motif écrit à la place des zéros */
    static uint32_t poison; static int poison_ok;
    if (!poison_ok) { const char *e = getenv("AV1GPU_POISON"); poison = e ? (uint32_t)strtoul(e, NULL, 16) : 0; poison_ok = 1; }
    size_t ndn = 0;
    for (size_t k = 0; k < nu; k++) {
        if (uniq[k]->gpu_zero) {
            vkCmdFillBuffer(cb, uniq[k]->buf, 0, (uniq[k]->size + 3) & ~(VkDeviceSize)3, poison);
        } else if (!uniq[k]->no_up) {
            VkBufferCopy rg = { 0, 0, uniq[k]->size };
            vkCmdCopyBuffer(cb, uniq[k]->stg, uniq[k]->buf, 1, &rg);
        }
        ndn += !uniq[k]->no_down;
    }
    {   /* Avant le calcul : envois de cette séquence terminés, et séquences précédentes (autres
         * emplacements : atlas, brouillon commun) terminées. Les envois eux-mêmes n'attendent
         * rien : ils n'écrivent que dans les tampons de cet emplacement, libérés par sa
         * barrière CPU (vk_wait_slot) ; ils se font donc pendant le calcul de la trame d'avant. */
        VkMemoryBarrier up = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &up, 0, NULL, 0, NULL);
    }

    if (ctx->tsq) {
        vkCmdResetQueryPool(cb, ctx->tsq, 2 * slot, 2);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ctx->tsq, 2 * slot);   /* après la trame précédente */
    }
    if (prof_here)
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, profq, (uint32_t)slot * PROF_MAX);
    VkMemoryBarrier cc = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    const VkPipe *last = NULL;
    /* AV1GPU_BIGBAR=1 : barrière maximale (toutes étapes, toute la mémoire) entre toutes les étapes (diagnostic) */
    static int bigbar = -1;
    if (bigbar < 0) bigbar = getenv("AV1GPU_BIGBAR") != NULL;
    VkMemoryBarrier big = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
    };
    for (size_t s = 0; s < nsteps; s++) {
        const VkStep *st = &steps[s];
        VkPipe *p = st->pipe;
        if (s && bigbar)
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                 0, 1, &big, 0, NULL, 0, NULL);
        else if (s && !st->nobar)
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &cc, 0, NULL, 0, NULL);
        if (p != last) {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, 0, 1, &p->sets[slot], 0, NULL);
            last = p;
        }
        if (p->pc_size)
            vkCmdPushConstants(cb, p->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, p->pc_size, st->pc);
        vkCmdDispatch(cb, st->gx, st->gy ? st->gy : 1, st->gz ? st->gz : 1);
        if (prof_here)
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, profq, (uint32_t)(slot * PROF_MAX + s + 1));
    }
    if (ctx->tsq)
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ctx->tsq, 2 * slot + 1);
    if (ndn) {
        /* VRAM -> transit après le calcul, pour que le CPU lise les résultats */
        VkMemoryBarrier down = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        };
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &down, 0, NULL, 0, NULL);
        for (size_t k = 0; k < nu; k++) {
            if (uniq[k]->no_down) continue;
            VkBufferCopy rg = { 0, 0, uniq[k]->size };
            vkCmdCopyBuffer(cb, uniq[k]->buf, uniq[k]->stg, 1, &rg);
        }
    }
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    if (prof_here)
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, profq, (uint32_t)slot * PROF_MAX + PROF_MAX - 1);
    vkEndCommandBuffer(cb);

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb,
    };
    vkQueueSubmit(ctx->queue, 1, &si, ctx->fence[slot]);
    ctx->pend[slot] = 1;
    if (ctx->async) return 0;
    return vk_wait_slot(ctx, slot);
}

double vk_dispatch_sync(VkCtx *ctx, VkPipe *p, const void *pc,
                        uint32_t gx, uint32_t gy, uint32_t gz)
{
    VkStep st = { p, pc, gx, gy, gz };
    return vk_run_steps(ctx, &st, 1);
}
