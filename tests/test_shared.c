/*
 * Test autonome de la mémoire partagée du GPU (sans vidéo).
 * Pour chaque taille de T et de workgroupe, chaque workgroupe vérifie que sa
 * mémoire partagée n'est écrasée par personne ; chaque cas est répété pour
 * mesurer un taux d'échec (le défaut observé sur Adreno est intermittent).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_shared_1024_32_spv.h"
#include "test_shared_1024_64_spv.h"
#include "test_shared_1024_128_spv.h"
#include "test_shared_1024_256_spv.h"
#include "test_shared_4160_32_spv.h"
#include "test_shared_4160_64_spv.h"
#include "test_shared_4160_128_spv.h"
#include "test_shared_4160_256_spv.h"
#include "test_shared_8128_32_spv.h"
#include "test_shared_8128_64_spv.h"
#include "test_shared_8128_128_spv.h"
#include "test_shared_8128_256_spv.h"
#include "vk.h"

typedef struct { const uint32_t *spv; size_t bytes; int tsize, lsz; } Var;
#define VAR(n, l) { test_shared_##n##_##l##_spv, sizeof(test_shared_##n##_##l##_spv), n, l }

int main(int argc, char **argv)
{
    const int iters = argc > 1 ? atoi(argv[1]) : 200;
    const int reps = argc > 2 ? atoi(argv[2]) : 8;
    VkCtx vk;
    if (vk_init(&vk, 1)) return 1;
    const Var vars[] = {
        VAR(1024, 32), VAR(1024, 64), VAR(1024, 128), VAR(1024, 256),
        VAR(4160, 32), VAR(4160, 64), VAR(4160, 128), VAR(4160, 256),
        VAR(8128, 32), VAR(8128, 64), VAR(8128, 128), VAR(8128, 256),
    };
    const int wgs[] = { 8, 16, 64, 256, 1024 };
    printf("échecs / %d essais, par nombre de workgroupes :", reps);
    for (size_t k = 0; k < sizeof(wgs) / sizeof(wgs[0]); k++) printf(" %6d", wgs[k]);
    printf("\n");
    for (size_t v = 0; v < sizeof(vars) / sizeof(vars[0]); v++) {
        VkPipe pipe;
        if (vk_pipe_create(&vk, &pipe, vars[v].spv, vars[v].bytes, 1, 16)) { fprintf(stderr, "pipeline T=%d L=%d KO\n", vars[v].tsize, vars[v].lsz); continue; }
        VkBuf out;
        if (vk_buf_create(&vk, &out, 64)) return 1;
        printf("T=%5d (%5.1f Ko) wg=%3d :                    ", vars[v].tsize, vars[v].tsize * 4 / 1024.0, vars[v].lsz);
        for (size_t k = 0; k < sizeof(wgs) / sizeof(wgs[0]); k++) {
            int fails = 0;
            for (int r = 0; r < reps; r++) {
                uint32_t *e = out.map;
                e[0] = 0; e[1] = 0xffffffffu; e[2] = 0; e[3] = 0;
                VkBuf *b[1] = { &out };
                vk_pipe_bind(&vk, &pipe, b);
                const int pc[4] = { iters, vars[v].tsize, 0, 0 };
                vk_dispatch_sync(&vk, &pipe, pc, wgs[k], 1, 1);
                if (e[0]) fails++;
            }
            printf(" %3d/%-2d ", fails, reps);
        }
        printf("\n");
        fflush(stdout);
        vk_buf_destroy(&vk, &out);
        vk_pipe_destroy(&vk, &pipe);
    }
    vk_destroy(&vk);
    return 0;
}
