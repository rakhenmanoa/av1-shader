/*
 * Test de la prédiction intra GPU (shaders/ipred.glsl) sur de vraies vidéos.
 *
 * Pendant la reconstruction CPU de dav1d, chaque prédiction est capturée
 * (entrées exactes et sortie). Le GPU refait chaque prédiction à partir des
 * mêmes entrées, et on compare les sorties pixel par pixel, par mode.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <dav1d/dav1d.h>

#include "av1_pass1.h"
#include "ivf.h"
#include "test_ipred_spv.h"
#include "vk.h"

typedef struct {
    int32_t kind, mode, w, h;
    int32_t angle, a, b, ss_hor;
    int32_t ss_ver, in_off, in2_off, out_off;
} IpJob;

static const char *NAMES[4][14] = {
    { "DC", "V", "H", "DC gauche", "DC haut", "DC 128", "Z1", "Z2", "Z3",
      "lissée", "lissée V", "lissée H", "Paeth", "filter-intra" },
    { "CFL DC", "", "", "CFL DC gauche", "CFL DC haut", "CFL DC 128" },
    { "CFL AC 4:2:0", "CFL AC 4:2:2", "CFL AC 4:4:4" },
    { "palette" },
};

typedef struct Ctx {
    VkCtx vk;
    VkPipe pipe;
    long count[4][14], bad[4][14];
    long reported;
} Ctx;

static void on_frame(void *opaque, const Av1P1Frame *fr)
{
    Ctx *c = opaque;
    if (!fr->has_capture || !fr->n_ipred) return;
    const int n = fr->n_ipred;
    size_t pool_n = 0;
    for (int i = 0; i < n; i++) {
        const Av1IpredCap *p = &fr->ipred[i];
        size_t end = p->out_off + (size_t)p->w * p->h;
        if (end > pool_n) pool_n = end;
    }
    VkBuf bj, bp, bo;
    if (vk_buf_create(&c->vk, &bj, n * sizeof(IpJob)) ||
        vk_buf_create(&c->vk, &bp, pool_n * 4) ||
        vk_buf_create(&c->vk, &bo, pool_n * 4)) exit(1);
    IpJob *jobs = bj.map;
    for (int i = 0; i < n; i++) {
        const Av1IpredCap *p = &fr->ipred[i];
        jobs[i] = (IpJob){ p->kind, p->mode, p->w, p->h, p->angle, p->a, p->b, p->ss_hor,
                           p->ss_ver, (int32_t)p->in_off, (int32_t)p->in2_off, (int32_t)p->out_off };
    }
    memcpy(bp.map, fr->ip_pool, pool_n * 4);
    memset(bo.map, 0xff, pool_n * 4);
    VkBuf *binds[3] = { &bj, &bp, &bo };
    vk_pipe_bind(&c->vk, &c->pipe, binds);
    struct { int32_t bdmax, njobs; } pc = { (1 << (fr->seq->hbd * 2 + 8)) - 1, n };
    vk_dispatch_sync(&c->vk, &c->pipe, &pc, (n + 63) / 64, 1, 1);

    const int32_t *out = bo.map;
    for (int i = 0; i < n; i++) {
        const Av1IpredCap *p = &fr->ipred[i];
        const int k = p->kind, m = p->mode;
        c->count[k][m]++;
        if (memcmp(out + p->out_off, fr->ip_pool + p->out_off, (size_t)p->w * p->h * 4)) {
            c->bad[k][m]++;
            if (c->reported++ < 8)
                fprintf(stderr, "  différence : %s %dx%d angle=%d (0x%x)\n",
                        NAMES[k][m], p->w, p->h, p->angle & 511, p->angle);
        }
    }
    vk_buf_destroy(&c->vk, &bj);
    vk_buf_destroy(&c->vk, &bp);
    vk_buf_destroy(&c->vk, &bo);
}

static int run(Ctx *c, const char *path)
{
    IvfReader ivf;
    if (ivf_open(&ivf, path)) { fprintf(stderr, "%s : impossible d'ouvrir\n", path); return 1; }
    Dav1dSettings s;
    dav1d_default_settings(&s);
    s.n_threads = 1;
    s.max_frame_delay = 1;
    s.logger.callback = NULL;
    Dav1dContext *d;
    if (dav1d_open(&d, &s) || av1p1_attach(d, on_frame, c, AV1P1_CAPTURE)) {
        fprintf(stderr, "dav1d sans le patch av1gpu ?\n");
        return 1;
    }
    uint8_t *buf = NULL;
    size_t cap = 0, sz;
    while ((sz = ivf_read_frame(&ivf, &buf, &cap, NULL)) > 0) {
        Dav1dData data;
        memcpy(dav1d_data_create(&data, sz), buf, sz);
        do {
            int r = dav1d_send_data(d, &data);
            Dav1dPicture pic = { 0 };
            while (dav1d_get_picture(d, &pic) == 0) dav1d_picture_unref(&pic);
            if (r < 0 && r != DAV1D_ERR(EAGAIN)) { data.sz = 0; break; }
        } while (data.sz);
    }
    Dav1dPicture pic = { 0 };
    while (dav1d_get_picture(d, &pic) == 0) dav1d_picture_unref(&pic);
    dav1d_close(&d);
    free(buf);
    ivf_close(&ivf);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage : %s video.ivf [...]\n", argv[0]); return 1; }
    Ctx c = { 0 };
    if (vk_init(&c.vk, 1)) return 1;
    if (vk_pipe_create(&c.vk, &c.pipe, test_ipred_spv, sizeof(test_ipred_spv), 3, 8)) return 1;
    for (int i = 1; i < argc; i++) run(&c, argv[i]);

    long total = 0, bad = 0;
    printf("%-16s %10s %10s\n", "mode", "testées", "différentes");
    for (int k = 0; k < 4; k++)
        for (int m = 0; m < 14; m++) {
            if (!c.count[k][m]) continue;
            printf("%-16s %10ld %10ld\n", NAMES[k][m], c.count[k][m], c.bad[k][m]);
            total += c.count[k][m];
            bad += c.bad[k][m];
        }
    printf(bad ? "RÉSULTAT : %ld prédictions différentes sur %ld\n"
               : "RÉSULTAT : bit-exact (%ld différente sur %ld prédictions)\n", bad, total);
    vk_pipe_destroy(&c.vk, &c.pipe);
    vk_destroy(&c.vk);
    return bad != 0;
}
