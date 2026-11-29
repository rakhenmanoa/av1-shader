/*
 * Banc de test : shader itx.comp contre les fonctions C de référence de dav1d.
 * Toutes les combinaisons (taille, type) valides, en 8 et 10 bits.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stddef.h>

#include "vk.h"
#include "itx_spv.h"

/* --- Symboles internes de dav1d (lib statique compilée sans asm) --- */
typedef void (*itx8_fn)(uint8_t *dst, ptrdiff_t stride, int16_t *coef, int eob);
typedef void (*itx16_fn)(uint16_t *dst, ptrdiff_t stride, int32_t *coef, int eob, int bdmax);
typedef struct { void *f[19][17]; } ItxCtx;
void dav1d_itx_dsp_init_8bpc(ItxCtx *c, int bpc);
void dav1d_itx_dsp_init_16bpc(ItxCtx *c, int bpc);
void dav1d_init_last_nonzero_col_from_eob_tables(void);

typedef struct {
    uint32_t coef_off, res_off, res_stride, tx, txtp;
    int32_t eob;
    uint32_t pad0, pad1;
} TxBlock;

static const int TX_W[19] = { 4, 8, 16, 32, 64, 4, 8, 8, 16, 16, 32, 32, 64, 4, 16, 8, 32, 16, 64 };
static const int TX_H[19] = { 4, 8, 16, 32, 64, 8, 4, 16, 8, 32, 16, 64, 32, 16, 4, 32, 8, 64, 16 };
static const char *TX_NAME[19] = { "4x4","8x8","16x16","32x32","64x64","4x8","8x4","8x16","16x8",
    "16x32","32x16","32x64","64x32","4x16","16x4","8x32","32x8","16x64","64x16" };

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static uint32_t rnd32(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t)rng; }
static int rrange(int a) { return (int)(rnd32() % (2u * a + 1)) - a; }

typedef struct {
    int tx, txtp, eob, ncoef;
    int32_t *coef;   /* disposition dav1d */
    int32_t *pred;   /* w*h pixels */
} Case;

#define TRIALS 12
/* Balayage des valeurs DC : un arrondi faux ne se voit que sur 1 valeur sur 4096,
 * donc on balaie toutes les valeurs de -12000 à 12000 pour les petites tailles. */
#define DC_FULL 24001
#define DC_SWEEP 1100

int main(int argc, char **argv)
{
    int verbose = argc > 1 && !strcmp(argv[1], "-v");
    dav1d_init_last_nonzero_col_from_eob_tables();

    VkCtx ctx;
    if (vk_init(&ctx, 1)) return 1;
    VkPipe pipe;
    if (vk_pipe_create(&ctx, &pipe, itx_spv, sizeof(itx_spv), 3, 8)) return 1;

    int total_fail = 0, total_cases = 0;

    for (int bd = 8; bd <= 10; bd += 2) {
        const int bdmax = (1 << bd) - 1;
        ItxCtx dsp;
        memset(&dsp, 0, sizeof(dsp));
        if (bd == 8) dav1d_itx_dsp_init_8bpc(&dsp, 8);
        else         dav1d_itx_dsp_init_16bpc(&dsp, bd);

        /* 1) génération des cas */
        int ncase = 0, cap = 19 * 17 * TRIALS + 19 * DC_FULL;
        Case *cases = calloc(cap, sizeof(Case));
        size_t coef_total = 0, res_total = 0;
        for (int tx = 0; tx < 19; tx++)
            for (int txtp = 0; txtp < 17; txtp++) {
                if (!dsp.f[tx][txtp]) continue;
                int w = TX_W[tx], h = TX_H[tx];
                int sw = w < 32 ? w : 32, sh = h < 32 ? h : 32;
                int nsw = w * h <= 256 ? DC_FULL : DC_SWEEP;
                int ntr = txtp == 0 ? TRIALS + nsw : TRIALS;
                for (int t = 0; t < ntr; t++) {
                    Case *c = &cases[ncase++];
                    c->tx = tx; c->txtp = txtp; c->ncoef = sw * sh;
                    c->coef = calloc(c->ncoef, sizeof(int32_t));
                    c->pred = malloc(w * h * sizeof(int32_t));
                    for (int i = 0; i < w * h; i++) c->pred[i] = (int)(rnd32() % (bdmax + 1));
                    int big = bd == 8 ? 4000 : 16000;
                    int mode = txtp == 16 ? 3 : t >= TRIALS ? 0 : t % 4;
                    if (mode == 0) {            /* DC seul */
                        c->eob = 0;
                        c->coef[0] = t < TRIALS ? rrange(big) : nsw == DC_FULL ? t - TRIALS - DC_FULL / 2
                                                         : (t - TRIALS) * 7 - DC_SWEEP * 7 / 2;
                    } else if (mode == 1) {     /* basses fréquences, fortes valeurs */
                        c->eob = c->ncoef - 1;
                        for (int k = 0; k < 6; k++) {
                            int x = rnd32() % (sw < 4 ? sw : 4), y = rnd32() % (sh < 4 ? sh : 4);
                            c->coef[y + x * sh] = rrange(big);
                        }
                    } else if (mode == 2) {     /* dense, petites valeurs */
                        c->eob = c->ncoef - 1;
                        for (int i = 0; i < c->ncoef; i++) c->coef[i] = rrange(bd == 8 ? 300 : 1200);
                    } else {                    /* éparse partout */
                        c->eob = c->ncoef - 1;
                        for (int i = 0; i < c->ncoef; i++)
                            if (rnd32() % 8 == 0) c->coef[i] = rrange(big / 4);
                    }
                    coef_total += c->ncoef;
                    res_total += w * h;
                }
            }

        /* 2) GPU par lots : au plus 65535 workgroups par dispatch (limite garantie
         * par Vulkan, celle d'Adreno) et des tampons de quelques dizaines de Mo,
         * sous maxStorageBufferRange. */
        const size_t MAX_BLOCKS = 65535, MAX_RES = 8u << 20;
        int fails = 0;
        double us = 0;
        for (int start = 0; start < ncase; ) {
            int end = start;
            size_t ncoef = 0, nres = 0;
            while (end < ncase && (size_t)(end - start) < MAX_BLOCKS) {
                size_t px = (size_t)TX_W[cases[end].tx] * TX_H[cases[end].tx];
                if (nres + px > MAX_RES) break;
                ncoef += cases[end].ncoef;
                nres += px;
                end++;
            }
            VkBuf bblk, bcoef, bres;
            if (vk_buf_create(&ctx, &bblk, (end - start) * sizeof(TxBlock)) ||
                vk_buf_create(&ctx, &bcoef, ncoef * 4) ||
                vk_buf_create(&ctx, &bres, nres * 4)) return 1;
            TxBlock *blk = bblk.map;
            int32_t *gcoef = bcoef.map;
            size_t co = 0, ro = 0;
            for (int i = start; i < end; i++) {
                Case *c = &cases[i];
                blk[i - start] = (TxBlock){ (uint32_t)co, (uint32_t)ro, (uint32_t)TX_W[c->tx],
                                            (uint32_t)c->tx, (uint32_t)c->txtp, c->eob, 0, 0 };
                memcpy(gcoef + co, c->coef, c->ncoef * 4);
                co += c->ncoef;
                ro += TX_W[c->tx] * TX_H[c->tx];
            }
            VkBuf *binds[3] = { &bblk, &bcoef, &bres };
            vk_pipe_bind(&ctx, &pipe, binds);
            struct { int32_t bdmax; uint32_t base; } pc = { bdmax, 0 };
            double t = vk_dispatch_sync(&ctx, &pipe, &pc, end - start, 1, 1);
            if (t > 0) us += t;

            /* 3) référence dav1d et comparaison */
            int32_t *gres = bres.map;
            ro = 0;
            for (int i = start; i < end; i++) {
                Case *c = &cases[i];
                int w = TX_W[c->tx], h = TX_H[c->tx];
                int ok = 1;
                if (bd == 8) {
                    uint8_t dst[64 * 64];
                    int16_t cf[32 * 32];
                    for (int k = 0; k < w * h; k++) dst[k] = (uint8_t)c->pred[k];
                    for (int k = 0; k < c->ncoef; k++) cf[k] = (int16_t)c->coef[k];
                    ((itx8_fn)dsp.f[c->tx][c->txtp])(dst, w, cf, c->eob);
                    for (int k = 0; k < w * h && ok; k++) {
                        int v = c->pred[k] + gres[ro + k];
                        v = v < 0 ? 0 : v > bdmax ? bdmax : v;
                        if (v != dst[k]) ok = 0;
                    }
                } else {
                    uint16_t dst[64 * 64];
                    int32_t cf[32 * 32];
                    for (int k = 0; k < w * h; k++) dst[k] = (uint16_t)c->pred[k];
                    memcpy(cf, c->coef, c->ncoef * 4);
                    ((itx16_fn)dsp.f[c->tx][c->txtp])(dst, w * 2, cf, c->eob, bdmax);
                    for (int k = 0; k < w * h && ok; k++) {
                        int v = c->pred[k] + gres[ro + k];
                        v = v < 0 ? 0 : v > bdmax ? bdmax : v;
                        if (v != dst[k]) ok = 0;
                    }
                }
                if (!ok) {
                    fails++;
                    if (verbose || fails <= 10)
                        fprintf(stderr, "  ÉCHEC %d bits : %s type %d eob %d\n",
                                bd, TX_NAME[c->tx], c->txtp, c->eob);
                }
                ro += w * h;
            }
            vk_buf_destroy(&ctx, &bblk);
            vk_buf_destroy(&ctx, &bcoef);
            vk_buf_destroy(&ctx, &bres);
            start = end;
        }
        printf("%2d bits : %d blocs testés, %d échecs  (GPU %.0f µs)\n", bd, ncase, fails, us);
        total_fail += fails;
        total_cases += ncase;

        for (int i = 0; i < ncase; i++) { free(cases[i].coef); free(cases[i].pred); }
        free(cases);
    }

    vk_pipe_destroy(&ctx, &pipe);
    vk_destroy(&ctx);
    printf(total_fail ? "RÉSULTAT : %d échecs sur %d\n" : "RÉSULTAT : bit-exact (%d échecs / %d)\n",
           total_fail, total_cases);
    return total_fail != 0;
}
