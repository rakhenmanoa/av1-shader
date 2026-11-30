/*
 * Banc de vitesse : décodeur arithmétique AV1 sur GPU (CDF en mémoire globale
 * ou partagée, 1 ou 64 flux en parallèle) comparé à dav1d sur un cœur CPU,
 * avec exactement la même suite d'opérations.
 *
 * C'est la mesure qui décide si le décodage du flux peut rester sur le GPU.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "vk.h"
#include "bench_msac_g_spv.h"
#include "bench_msac_s_spv.h"

typedef struct MsacContext {
    const uint8_t *buf_pos, *buf_end;
    size_t dif;
    unsigned rng;
    int cnt, allow_update_cdf;
} MsacContext;
void dav1d_msac_init(MsacContext *s, const uint8_t *data, size_t sz, int disable_cdf_update_flag);
unsigned dav1d_msac_decode_symbol_adapt_c(MsacContext *s, uint16_t *cdf, size_t n_symbols);
unsigned dav1d_msac_decode_bool_adapt_c(MsacContext *s, uint16_t *cdf);
unsigned dav1d_msac_decode_bool_equi_c(MsacContext *s);

#define NSLOTS 256
#define NCDF (NSLOTS * 16)
#define MAX_STREAMS 64

static uint32_t g = 0x2545F491u;
static uint32_t grand(void) { g ^= g << 13; g ^= g >> 17; g ^= g << 5; return g; }

static void init_cdfs(uint16_t *c16)
{
    for (int sl = 0; sl < NSLOTS; sl++) {
        uint16_t *c = c16 + sl * 16;
        int n = sl % 15 + 1, prev = 32768;
        for (int k = 0; k < n; k++) {
            int left = n - 1 - k;
            int lo = left + 1, hi = prev - 1;
            int v = hi > lo ? lo + (int)(grand() % (uint32_t)(hi - lo)) : hi;
            c[k] = (uint16_t)v;
            prev = v;
        }
        for (int k = n; k < 16; k++) c[k] = 0;
    }
}

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* même suite d'opérations que le shader */
static uint32_t cpu_stream(const uint8_t *data, uint32_t len, uint16_t *cdf0, uint32_t sid, uint32_t nops)
{
    MsacContext s;
    dav1d_msac_init(&s, data, len, 0);
    uint32_t st = (0x9E3779B9u ^ (sid * 0x85EBCA6Bu)) | 1u, acc = 0;
    for (uint32_t i = 0; i < nops; i++) {
        st ^= st << 13; st ^= st >> 17; st ^= st << 5;
        uint32_t r = st, type = r & 3, slot = (r >> 2) % NSLOTS, n = slot % 15 + 1;
        uint16_t *cdf = cdf0 + slot * 16;
        uint32_t v;
        if (type <= 1)      v = dav1d_msac_decode_symbol_adapt_c(&s, cdf, n);
        else if (type == 2) v = n == 1 ? dav1d_msac_decode_bool_adapt_c(&s, cdf)
                                       : dav1d_msac_decode_symbol_adapt_c(&s, cdf, n);
        else                v = dav1d_msac_decode_bool_equi_c(&s);
        acc = acc * 31 + v;
    }
    return acc;
}

int main(int argc, char **argv)
{
    uint32_t nops = argc > 1 ? (uint32_t)atoi(argv[1]) : 100000;
    uint32_t data_len = nops * 2 + 64; /* assez de données : on ne lit jamais au-delà */

    VkCtx ctx;
    if (vk_init(&ctx, 1)) return 1;
    VkPipe pg, ps;
    if (vk_pipe_create(&ctx, &pg, bench_msac_g_spv, sizeof(bench_msac_g_spv), 3, 8) ||
        vk_pipe_create(&ctx, &ps, bench_msac_s_spv, sizeof(bench_msac_s_spv), 3, 8)) return 1;

    uint32_t stride = (data_len + 3) & ~3u;
    uint8_t *data = malloc((size_t)stride * MAX_STREAMS);
    for (size_t i = 0; i < (size_t)stride * MAX_STREAMS; i++) data[i] = (uint8_t)grand();
    uint16_t *cdf16 = malloc((size_t)NCDF * MAX_STREAMS * 2);
    for (int s = 0; s < MAX_STREAMS; s++) init_cdfs(cdf16 + (size_t)s * NCDF);

    VkBuf bdata, bcdf, bout;
    vk_buf_create(&ctx, &bdata, (size_t)stride * MAX_STREAMS);
    vk_buf_create(&ctx, &bcdf, (size_t)NCDF * MAX_STREAMS * 4);
    vk_buf_create(&ctx, &bout, MAX_STREAMS * 4);
    memcpy(bdata.map, data, (size_t)stride * MAX_STREAMS);

    /* référence CPU (dav1d compilé sans asm : sa version asm serait encore plus rapide) */
    uint16_t *cdf_cpu = malloc((size_t)NCDF * MAX_STREAMS * 2);
    memcpy(cdf_cpu, cdf16, (size_t)NCDF * MAX_STREAMS * 2);
    uint32_t ref[MAX_STREAMS];
    double t0 = now_s();
    ref[0] = cpu_stream(data, data_len, cdf_cpu, 0, nops);
    double cpu_ns = (now_s() - t0) * 1e9 / nops;
    for (int s = 1; s < MAX_STREAMS; s++) {
        memcpy(cdf_cpu + (size_t)s * NCDF, cdf16 + (size_t)s * NCDF, NCDF * 2);
        ref[s] = cpu_stream(data + (size_t)s * stride, data_len, cdf_cpu + (size_t)s * NCDF, s, nops);
    }

    printf("%u symboles par flux\n\n", nops);
    printf("%-34s %14s %16s %8s\n", "", "ns / symbole", "Msymboles/s", "correct");
    printf("%-34s %14.1f %16.1f %8s\n", "CPU, dav1d en C, 1 cœur", cpu_ns, 1e3 / cpu_ns, "réf.");

    struct { VkPipe *p; const char *name; } modes[2] = {
        { &pg, "CDF en mémoire globale" }, { &ps, "CDF en mémoire partagée" } };
    int all_ok = 1;
    double lat1[2] = { 0, 0 };
    for (int m = 0; m < 2; m++) {
        for (int ns = 1; ns <= MAX_STREAMS; ns *= 64) {
            double best = 1e30;
            int ok = 1;
            for (int rep = 0; rep < 3; rep++) {   /* 1re passe = chauffe ; on garde la meilleure */
                uint32_t *c = bcdf.map;
                for (size_t i = 0; i < (size_t)NCDF * MAX_STREAMS; i++) c[i] = cdf16[i];
                VkBuf *b[3] = { &bdata, &bcdf, &bout };
                vk_pipe_bind(&ctx, modes[m].p, b);
                uint32_t pc[2] = { nops, data_len };
                double t1 = now_s();
                double us = vk_dispatch_sync(&ctx, modes[m].p, pc, ns, 1, 1);
                double wall = (now_s() - t1) * 1e6;
                if (us <= 0) us = wall;
                if (us < best) best = us;
                for (int s = 0; s < ns; s++)
                    if (((uint32_t *)bout.map)[s] != ref[s]) ok = 0;
            }
            all_ok &= ok;
            char label[64];
            snprintf(label, sizeof(label), "GPU, %s, %d flux", modes[m].name, ns);
            double ns_per_sym = best * 1e3 / nops;            /* latence d'un flux */
            if (ns == 1) lat1[m] = ns_per_sym;
            double msym = (double)nops * ns / best;            /* débit total */
            printf("%-34s %14.1f %16.1f %8s\n", label, ns_per_sym, msym, ok ? "oui" : "NON");
        }
    }

    /* Ce que ça donne pour une vraie image */
    printf("\nEstimation pour une image clé 1080p (~300 000 symboles, 1 tuile) :\n");
    printf("  CPU                     : %8.1f ms\n", cpu_ns * 300000 / 1e6);
    printf("  GPU, mémoire globale    : %8.1f ms\n", lat1[0] * 300000 / 1e6);
    printf("  GPU, mémoire partagée   : %8.1f ms\n", lat1[1] * 300000 / 1e6);
    printf("  (une vidéo à 30 images/s laisse 33 ms par image pour tout le décodage)\n");
    printf("\nLes temps GPU incluent les copies vers la VRAM sur carte dédiée (quelques Mo).\n");

    vk_buf_destroy(&ctx, &bdata); vk_buf_destroy(&ctx, &bcdf); vk_buf_destroy(&ctx, &bout);
    vk_pipe_destroy(&ctx, &pg); vk_pipe_destroy(&ctx, &ps);
    vk_destroy(&ctx);
    free(data); free(cdf16); free(cdf_cpu);
    return !all_ok;
}
