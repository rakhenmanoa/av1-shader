/*
 * Comparaison mémoire partagée / mémoire globale pour le brouillon T d'un workgroupe :
 * taux d'échec (écrasement entre workgroupes) et temps GPU.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_shared_1024_64_spv.h"
#include "test_shared_4160_64_spv.h"
#include "test_shared_g4160_64_spv.h"
#include "test_shared_g8128_64_spv.h"
#include "vk.h"

typedef struct { const char *name; const uint32_t *spv; size_t bytes; int tsize, glob; } Var;
#define VAR(nm, sym, ts, g) { nm, sym, sizeof(sym), ts, g }

int main(int argc, char **argv)
{
    const int iters = argc > 1 ? atoi(argv[1]) : 200;
    const int reps = argc > 2 ? atoi(argv[2]) : 10;
    VkCtx vk;
    if (vk_init(&vk, 1)) return 1;
    const Var vars[] = {
        VAR("partagée  4 Ko ", test_shared_1024_64_spv, 1024, 0),
        VAR("partagée 16 Ko ", test_shared_4160_64_spv, 4160, 0),
        VAR("globale  16 Ko ", test_shared_g4160_64_spv, 4160, 1),
        VAR("globale  32 Ko ", test_shared_g8128_64_spv, 8128, 1),
    };
    const int wgs[] = { 16, 64, 256, 1024 };
    VkBuf scr;
    if (vk_buf_create(&vk, &scr, (size_t)1024 * 8128 * 4)) return 1;
    printf("échecs / %d essais et temps GPU moyen (us) par nombre de workgroupes :", reps);
    for (size_t k = 0; k < 4; k++) printf("      %5d      ", wgs[k]);
    printf("\n");
    for (size_t v = 0; v < sizeof(vars) / sizeof(vars[0]); v++) {
        VkPipe pipe;
        if (vk_pipe_create(&vk, &pipe, vars[v].spv, vars[v].bytes, vars[v].glob ? 2 : 1, 16)) { fprintf(stderr, "pipeline %s KO\n", vars[v].name); continue; }
        VkBuf out;
        if (vk_buf_create(&vk, &out, 64)) return 1;
        printf("%s :", vars[v].name);
        for (size_t k = 0; k < 4; k++) {
            int fails = 0; double tot = 0;
            for (int r = 0; r < reps; r++) {
                uint32_t *e = out.map;
                e[0] = 0; e[1] = 0xffffffffu; e[2] = 0; e[3] = 0;
                VkBuf *b[2] = { &out, &scr };
                vk_pipe_bind(&vk, &pipe, b);
                const int pc[4] = { iters, vars[v].tsize, 0, 0 };
                const double us = vk_dispatch_sync(&vk, &pipe, pc, wgs[k], 1, 1);
                tot += us;
                if (e[0]) fails++;
            }
            printf("   %2d/%-2d %8.0f ", fails, reps, tot / reps);
        }
        printf("\n");
        fflush(stdout);
        vk_buf_destroy(&vk, &out);
        vk_pipe_destroy(&vk, &pipe);
    }
    vk_destroy(&vk);
    return 0;
}
