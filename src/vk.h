/* av1gpu — petit runtime Vulkan compute */
#ifndef AV1GPU_VK_H
#define AV1GPU_VK_H

#include <stddef.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

#define VK_SLOTS 4   /* séquences GPU : 3 trames en vol + 1 pour l'affichage */

typedef struct VkCtx {
    VkInstance instance;
    VkPhysicalDevice phys;
    VkDevice dev;
    VkQueue queue;
    uint32_t qfam;
    VkCommandPool cmdpool;
    VkDescriptorPool dpool;
    VkPhysicalDeviceMemoryProperties memprops;
    VkPhysicalDeviceProperties props;
    VkQueryPool tsq;
    int async;                 /* vk_run_steps soumet sans attendre ; vk_finish attend */
    int slot;                  /* emplacement courant : choisit ensembles de descripteurs et requêtes */
    VkFence fence[VK_SLOTS];          /* créés une fois, réutilisés */
    VkCommandBuffer cbs[VK_SLOTS];
    int pend[VK_SLOTS];               /* séquence soumise, pas encore attendue */
    float ts_period_ns;
    /* GPU dédié (NVIDIA, AMD...) : les tampons vivent en VRAM et passent par
     * une copie de transit. GPU intégré (Adreno, Intel) : accès direct. */
    int use_staging;
    int has_s16;               /* storageBuffer16BitAccess */
    int has_clock;             /* VK_KHR_shader_clock (mesure AV1GPU_CLOCK) */
    uint32_t req_sg;           /* AV1GPU_SUBGROUP : taille de sous-groupe imposée (0 = défaut) */
} VkCtx;

typedef struct VkBuf {
    VkBuffer buf;          /* tampon lu/écrit par les shaders */
    VkDeviceMemory mem;
    VkDeviceSize size;
    void *map;             /* vue CPU (directe, ou tampon de transit) */
    VkBuffer stg;          /* tampon de transit (GPU dédié seulement) */
    VkDeviceMemory stg_mem;
    int persist;           /* reste en VRAM : ni envoyé avant ni relu après chaque séquence */
    int gpu_zero;          /* GPU dédié : remis à zéro par le GPU au lieu d'être envoyé */
    int no_up, no_down;    /* pas d'envoi avant / pas de relecture après (si le CPU n'écrit pas / ne lit pas) */
    VkDeviceSize cap;      /* capacité allouée (>= size) */
    uint64_t gen;          /* identifiant unique de l'allocation (descripteurs à jour ?) */
} VkBuf;

typedef struct VkPipe {
    VkShaderModule module;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline pipe;
    VkDescriptorSet sets[VK_SLOTS];   /* un ensemble par emplacement de trame en vol */
    uint32_t nbind;
    uint32_t pc_size;
    VkBuf *bounds[VK_SLOTS][16];
    uint64_t bgen[VK_SLOTS][16];      /* génération du tampon décrit (0 = rien) */
} VkPipe;

int  vk_init(VkCtx *ctx, int verbose);
void vk_destroy(VkCtx *ctx);

int  vk_buf_create(VkCtx *ctx, VkBuf *b, VkDeviceSize size);
/* Comme vk_buf_create, mais réutilise l'allocation existante si elle suffit
 * (size devient la taille logique ; le contenu précédent est conservé). */
int  vk_buf_reserve(VkCtx *ctx, VkBuf *b, VkDeviceSize size);
void vk_buf_destroy(VkCtx *ctx, VkBuf *b);

int  vk_pipe_create(VkCtx *ctx, VkPipe *p, const uint32_t *spirv, size_t spirv_bytes,
                    uint32_t nbind, uint32_t pc_size);
void vk_pipe_bind(VkCtx *ctx, VkPipe *p, VkBuf *const *bufs);
void vk_pipe_destroy(VkCtx *ctx, VkPipe *p);

/* Lance un dispatch et attend la fin. Sur GPU dédié, les tampons liés sont
 * envoyés en VRAM avant et relus après. Retourne le temps GPU en µs (ou -1). */
/* Une étape d'une séquence : un dispatch avec ses constantes */
typedef struct VkStep {
    VkPipe *pipe;
    const void *pc;       /* copié à l'enregistrement */
    uint32_t gx, gy, gz;  /* gy, gz = 0 vaut 1 */
    int nobar;            /* pas de barrière avant cette étape (indépendante de la précédente) */
    int tag, aux;         /* profilage (AV1GPU_GPROF) : catégorie, nombre d'opérations */
} VkStep;

/* Profilage GPU par étape (AV1GPU_GPROF=1) : horodatage après chaque étape,
 * temps cumulés par catégorie et, pour la catégorie 1, par largeur (aux). */
#define VK_PROF_TAGS 13
#define VK_PROF_BUCKETS 8
typedef struct VkProf {
    double us[VK_PROF_TAGS]; long n[VK_PROF_TAGS];
    double kus[VK_PROF_TAGS][VK_PROF_BUCKETS]; long kn[VK_PROF_TAGS][VK_PROF_BUCKETS];   /* par catégorie et par largeur */
    double bus[VK_PROF_BUCKETS]; long bn[VK_PROF_BUCKETS]; long bops[VK_PROF_BUCKETS];
    long frames;
    double up_us, down_us, gap_us;   /* envois avant, relectures après, GPU inactif entre deux trames */
} VkProf;
const VkProf *vk_prof(void);

/* Enregistre toutes les étapes dans un seul tampon de commandes (barrière entre
 * chaque), envoie les tampons en VRAM avant, les relit après, et attend. */
double vk_run_steps(VkCtx *ctx, const VkStep *steps, size_t nsteps);
/* attend la séquence soumise en mode asynchrone ; renvoie son temps GPU (µs), 0 si rien */
double vk_finish(VkCtx *ctx);
/* attend la séquence de l'emplacement s ; renvoie son temps GPU (µs), 0 si rien */
double vk_wait_slot(VkCtx *ctx, int s);

double vk_dispatch_sync(VkCtx *ctx, VkPipe *p, const void *pc,
                        uint32_t gx, uint32_t gy, uint32_t gz);

#endif
