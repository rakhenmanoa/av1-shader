/*
 * Test autonome de la mémoire partagée du GPU (sans vidéo).
 * Pour plusieurs tailles de T et plusieurs nombres de workgroupes, chaque
 * workgroupe vérifie que sa mémoire partagée n'est écrasée par personne.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_shared_4160_spv.h"
#include "test_shared_6144_spv.h"
#include "test_shared_8128_spv.h"
#include "vk.h"

typedef struct { const char *name; const uint32_t *spv; size_t bytes; int tsize; } Var;

int main(int argc, char **argv)
{
    const int iters = argc > 1 ? atoi(argv[1]) : 300;
    VkCtx vk;
    if (vk_init(&vk, 1)) return 1;
    const Var vars[] = {
        { "T=4160 ent. (16,3 Ko)", test_shared_4160_spv, sizeof(test_shared_4160_spv), 4160 },
        { "T=6144 ent. (24 Ko)",   test_shared_6144_spv, sizeof(test_shared_6144_spv), 6144 },
        { "T=8128 ent. (31,75 Ko)", test_shared_8128_spv, sizeof(test_shared_8128_spv), 8128 },
    };
    const int wgs[] = { 1, 4, 8, 9, 12, 16, 32, 64, 256, 1024 };
    for (size_t v = 0; v < sizeof(vars) / sizeof(vars[0]); v++) {
        VkPipe pipe;
        if (vk_pipe_create(&vk, &pipe, vars[v].spv, vars[v].bytes, 1, 16)) { fprintf(stderr, "pipeline %s KO\n", vars[v].name); continue; }
        VkBuf out;
        if (vk_buf_create(&vk, &out, 64)) return 1;
        printf("%s\n", vars[v].name);
        for (size_t k = 0; k < sizeof(wgs) / sizeof(wgs[0]); k++) {
            uint32_t *e = out.map;
            e[0] = 0; e[1] = 0xffffffffu; e[2] = 0; e[3] = 0;
            VkBuf *b[1] = { &out };
            vk_pipe_bind(&vk, &pipe, b);
            const int pc[4] = { iters, vars[v].tsize, 0, 0 };
            const double us = vk_dispatch_sync(&vk, &pipe, pc, wgs[k], 1, 1);
            printf("  %5d workgroupes : %s  erreurs %u, workgroupes fautifs %u (premier %d)  [%.0f us]\n",
                   wgs[k], e[0] ? "FAUX" : "ok  ", e[0], e[2], e[0] ? (int)e[1] : -1, us);
        }
        vk_buf_destroy(&vk, &out);
        vk_pipe_destroy(&vk, &pipe);
    }
    vk_destroy(&vk);
    return 0;
}
