/*
 * Banc de test : décodeur arithmétique GLSL (shaders/msac.glsl) contre
 * dav1d/src/msac.c. Compare chaque symbole décodé et l'état final des CDF.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vk.h"
#include "test_msac_spv.h"

/* --- Symboles internes de dav1d (compilé sans asm : pas de pointeur symbol_adapt16) --- */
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
unsigned dav1d_msac_decode_bool_c(MsacContext *s, unsigned f);
unsigned dav1d_msac_decode_hi_tok_c(MsacContext *s, uint16_t *cdf);
int dav1d_msac_decode_subexp(MsacContext *s, int ref, int n, unsigned k);

/* dav1d_msac_decode_uniform est "static inline" dans msac.h : recopié ici */
static unsigned ref_bools(MsacContext *s, unsigned n)
{
    unsigned v = 0;
    while (n--) v = (v << 1) | dav1d_msac_decode_bool_equi_c(s);
    return v;
}
static unsigned ref_uniform(MsacContext *s, unsigned n)
{
    const int l = 31 - __builtin_clz(n) + 1;
    const unsigned m = (1u << l) - n;
    const unsigned v = ref_bools(s, l - 1);
    return v < m ? v : (v << 1) - m + dav1d_msac_decode_bool_equi_c(s);
}

typedef struct {
    uint32_t data_off, data_len, seed, disable_update;
    uint32_t cdf_off, nops, out_off, pad;
} Stream;

#define NSTREAMS 4096
#define NSLOTS 32
#define MAX_OPS 3000

static uint32_t g = 0x12345678u;
static uint32_t grand(void) { g ^= g << 13; g ^= g >> 17; g ^= g << 5; return g; }

int main(void)
{
    VkCtx ctx;
    if (vk_init(&ctx, 1)) return 1;
    VkPipe pipe;
    if (vk_pipe_create(&ctx, &pipe, test_msac_spv, sizeof(test_msac_spv), 4, 4)) return 1;

    Stream *st = calloc(NSTREAMS, sizeof(*st));
    size_t data_total = 0, out_total = 0;
    for (int i = 0; i < NSTREAMS; i++) {
        st[i].seed = grand() | 1;
        st[i].disable_update = grand() % 5 == 0;
        st[i].cdf_off = (uint32_t)(i * NSLOTS * 16);
        st[i].nops = 1 + grand() % MAX_OPS;
        /* 2 flux sur 3 assez longs pour toutes les opérations ; les autres
         * courts, pour approcher la fin des données */
        st[i].data_len = i % 3 ? st[i].nops * 2 + 64 : 1 + grand() % 256;
        st[i].data_off = (uint32_t)data_total;
        data_total += (st[i].data_len + 3) & ~3u;
        st[i].out_off = (uint32_t)out_total;
        out_total += st[i].nops;
    }

    VkBuf bdata, bst, bcdf, bout;
    if (vk_buf_create(&ctx, &bdata, data_total) || vk_buf_create(&ctx, &bst, NSTREAMS * sizeof(Stream)) ||
        vk_buf_create(&ctx, &bcdf, (size_t)NSTREAMS * NSLOTS * 16 * 4) ||
        vk_buf_create(&ctx, &bout, out_total * 4)) return 1;

    uint8_t *data = malloc(data_total);
    for (size_t k = 0; k < data_total; k++) data[k] = (uint8_t)grand();
    /* quelques flux tout à 0 ou tout à 0xff */
    for (int i = 0; i < NSTREAMS; i += 97)
        memset(data + st[i].data_off, (i & 1) ? 0xff : 0x00, st[i].data_len);
    memcpy(bdata.map, data, data_total);
    memcpy(bst.map, st, NSTREAMS * sizeof(Stream));

    /* CDF initiales valides : n valeurs strictement décroissantes dans ]0, 32768[ puis compteur 0 */
    uint16_t *cdf_ref = calloc((size_t)NSTREAMS * NSLOTS * 16, 2);
    uint32_t *cdf_gpu = bcdf.map;
    for (int i = 0; i < NSTREAMS; i++)
        for (int sl = 0; sl < NSLOTS; sl++) {
            uint16_t *c = cdf_ref + ((size_t)i * NSLOTS + sl) * 16;
            int n = sl % 15 + 1;
            int prev = 32768;
            for (int k = 0; k < n; k++) {
                int room = prev - 1 - (n - 1 - k);       /* garde de la place pour la suite */
                int v = room > 1 ? 1 + (int)(grand() % (uint32_t)(room - 1)) + (n - 1 - k) : prev - 1;
                if (v >= prev) v = prev - 1;
                c[k] = (uint16_t)v;
                prev = v;
            }
            c[n] = 0;
            for (int k = 0; k < 16; k++) cdf_gpu[((size_t)i * NSLOTS + sl) * 16 + k] = c[k];
        }

    VkBuf *binds[4] = { &bdata, &bst, &bcdf, &bout };
    vk_pipe_bind(&ctx, &pipe, binds);
    uint32_t pc = getenv("MSAC_N") ? (uint32_t)atoi(getenv("MSAC_N")) : NSTREAMS;
    double us = vk_dispatch_sync(&ctx, &pipe, &pc, (NSTREAMS + 63) / 64, 1, 1);

    /* référence dav1d */
    uint32_t *gout = bout.map;
    long sym_total = 0, sym_bad = 0, cdf_bad = 0, streams_bad = 0, cdf_checked = 0;
    for (int i = 0; i < NSTREAMS; i++) {
        MsacContext s;
        dav1d_msac_init(&s, data + st[i].data_off, st[i].data_len, (int)st[i].disable_update);
        g = st[i].seed;   /* même générateur que le shader */
        int bad = 0, complete = 1;
        for (uint32_t k = 0; k < st[i].nops; k++) {
            /* Au-delà de la fin des données, seul un flux invalide continue à
             * lire, et dav1d lui-même ne garantit pas le même résultat entre
             * fenêtres de 32 et 64 bits : on arrête la comparaison là. */
            if (s.buf_pos >= s.buf_end) { complete = 0; break; }
            uint32_t type = grand() % 6, slot = grand() % 32, n = slot % 15 + 1;
            uint16_t *cdf = cdf_ref + ((size_t)i * NSLOTS + slot) * 16;
            uint32_t v;
            if (type <= 1) v = dav1d_msac_decode_symbol_adapt_c(&s, cdf, n);
            else if (type == 2) {
                if (n == 1)      v = dav1d_msac_decode_bool_adapt_c(&s, cdf);
                else if (n == 3) v = dav1d_msac_decode_hi_tok_c(&s, cdf);
                else             v = dav1d_msac_decode_symbol_adapt_c(&s, cdf, n);
            } else if (type == 3) v = dav1d_msac_decode_bool_equi_c(&s);
            else if (type == 4) v = dav1d_msac_decode_bool_c(&s, grand() % 32768);
            else {
                if (grand() & 1) v = ref_uniform(&s, 2 + grand() % 200);
                else {
                    uint32_t kk = grand() % 4;
                    int nn = 8 << kk;
                    int ref = (int)(grand() % (uint32_t)nn);
                    v = (uint32_t)dav1d_msac_decode_subexp(&s, ref, nn, kk);
                }
            }
            sym_total++;
            if (gout[st[i].out_off + k] != v) {
                if (!bad && streams_bad < 5)
                    fprintf(stderr, "  flux %d : 1re différence à l'opération %u (type %u) : GPU %u, dav1d %u\n",
                            i, k, type, gout[st[i].out_off + k], v);
                bad = 1;
                sym_bad++;
            }
        }
        if (complete) cdf_checked++;
        for (int k = 0; complete && k < NSLOTS * 16; k++)
            if (cdf_gpu[(size_t)i * NSLOTS * 16 + k] != cdf_ref[(size_t)i * NSLOTS * 16 + k]) { cdf_bad++; bad = 1; break; }
        streams_bad += bad;
    }

    printf("%d flux, %ld symboles comparés : %ld différents\n", NSTREAMS, sym_total, sym_bad);
    printf("%ld états finaux de CDF comparés : %ld différents (GPU %.0f µs)\n", cdf_checked, cdf_bad, us);
    printf(streams_bad ? "RÉSULTAT : %ld flux en échec\n" : "RÉSULTAT : bit-exact (%ld échec)\n", streams_bad);

    vk_buf_destroy(&ctx, &bdata); vk_buf_destroy(&ctx, &bst);
    vk_buf_destroy(&ctx, &bcdf); vk_buf_destroy(&ctx, &bout);
    vk_pipe_destroy(&ctx, &pipe);
    vk_destroy(&ctx);
    free(st); free(data); free(cdf_ref);
    return streams_bad != 0;
}
