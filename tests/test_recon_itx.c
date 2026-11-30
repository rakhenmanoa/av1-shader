/*
 * Test de bout en bout des transformées sur de vraies vidéos :
 *
 *   1re passe dav1d (CPU) -> parcours enregistré -> jobs GPU -> shader itx
 *
 * comparé, bloc par bloc, à ce que dav1d calcule pendant sa propre
 * reconstruction (capture de la prédiction juste avant chaque transformée
 * et du résultat juste après) : clip(prédiction + résidu GPU) == résultat dav1d.
 * Vérifie aussi que les coefficients envoyés au GPU sont ceux que dav1d lit.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <dav1d/dav1d.h>

#include "av1_pass1.h"
#include "ivf.h"
#include "itx_spv.h"
#include "vk.h"

typedef struct {
    uint32_t coef_off, res_off, res_stride, tx, txtp;
    int32_t eob;
    uint32_t pad0, pad1;
} TxBlock;

typedef struct Ctx {
    VkCtx vk;
    VkPipe pipe;
    long frames, jobs, bad_jobs, bad_coefs, bad_frames;
    double gpu_us;
} Ctx;

static void on_frame(void *opaque, const Av1P1Frame *fr)
{
    Ctx *c = opaque;
    c->frames++;
    if (!fr->has_capture || !fr->n_jobs) return;

    /* coefficients : ceux du parcours == ceux que dav1d a lus */
    if (memcmp(fr->coefs, fr->cap_coefs, fr->n_coefs * 4)) c->bad_coefs++;

    size_t res_total = 0;
    for (int i = 0; i < fr->n_jobs; i++)
        res_total += (size_t)av1p1_tx_w(fr->jobs[i].tx) * av1p1_tx_h(fr->jobs[i].tx);

    VkBuf bblk, bcoef, bres;
    if (vk_buf_create(&c->vk, &bblk, fr->n_jobs * sizeof(TxBlock)) ||
        vk_buf_create(&c->vk, &bcoef, fr->n_coefs * 4) ||
        vk_buf_create(&c->vk, &bres, res_total * 4)) exit(1);
    TxBlock *blk = bblk.map;
    size_t ro = 0;
    for (int i = 0; i < fr->n_jobs; i++) {
        const Av1TxJob *j = &fr->jobs[i];
        const int w = av1p1_tx_w(j->tx);
        blk[i] = (TxBlock){ j->coef_off, (uint32_t)ro, (uint32_t)w, j->tx, j->txtp, j->eob, 0, 0 };
        ro += (size_t)w * av1p1_tx_h(j->tx);
    }
    memcpy(bcoef.map, fr->coefs, fr->n_coefs * 4);
    VkBuf *binds[3] = { &bblk, &bcoef, &bres };
    vk_pipe_bind(&c->vk, &c->pipe, binds);
    const int bdmax = (1 << (fr->seq->hbd * 2 + 8)) - 1;
    for (int base = 0; base < fr->n_jobs; base += 65535) {
        struct { int32_t bdmax; uint32_t base; } pc = { bdmax, (uint32_t)base };
        int n = fr->n_jobs - base < 65535 ? fr->n_jobs - base : 65535;
        double us = vk_dispatch_sync(&c->vk, &c->pipe, &pc, n, 1, 1);
        if (us > 0) c->gpu_us += us;
    }

    const int32_t *res = bres.map;
    int bad = 0;
    ro = 0;
    for (int i = 0; i < fr->n_jobs; i++) {
        const Av1TxJob *j = &fr->jobs[i];
        const size_t n = (size_t)av1p1_tx_w(j->tx) * av1p1_tx_h(j->tx);
        for (size_t k = 0; k < n; k++) {
            int v = fr->cap_pred[ro + k] + res[ro + k];
            v = v < 0 ? 0 : v > bdmax ? bdmax : v;
            if (v != fr->cap_recon[ro + k]) {
                if (c->bad_jobs < 5)
                    fprintf(stderr, "  trame %ld, job %d (plan %d, %d,%d, tx %d, type %d, eob %d) différent\n",
                            c->frames - 1, i, j->plane, j->x, j->y, j->tx, j->txtp, j->eob);
                c->bad_jobs++;
                bad = 1;
                break;
            }
        }
        ro += n;
    }
    c->jobs += fr->n_jobs;
    c->bad_frames += bad;
    vk_buf_destroy(&c->vk, &bblk);
    vk_buf_destroy(&c->vk, &bcoef);
    vk_buf_destroy(&c->vk, &bres);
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
    long f0 = c->frames, j0 = c->jobs, bj0 = c->bad_jobs, bc0 = c->bad_coefs;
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
    const long bad = (c->bad_jobs - bj0) + (c->bad_coefs - bc0);
    printf("%-22s %4ld trames, %7ld blocs de transformée  %s\n",
           strrchr(path, '/') ? strrchr(path, '/') + 1 : path,
           c->frames - f0, c->jobs - j0, bad ? "ÉCHEC" : "identiques à dav1d");
    return bad != 0;
}

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage : %s video.ivf [...]\n", argv[0]); return 1; }
    Ctx c = { 0 };
    if (vk_init(&c.vk, 1)) return 1;
    if (vk_pipe_create(&c.vk, &c.pipe, itx_spv, sizeof(itx_spv), 3, 8)) return 1;
    int bad = 0;
    for (int i = 1; i < argc; i++) bad += run(&c, argv[i]);
    printf("Total : %ld blocs de transformée calculés sur le GPU, temps GPU %.1f ms\n",
           c.jobs, c.gpu_us / 1e3);
    printf(bad ? "RÉSULTAT : %d vidéo(s) en échec\n" : "RÉSULTAT : bit-exact sur toutes les vidéos\n", bad);
    vk_pipe_destroy(&c.vk, &c.pipe);
    vk_destroy(&c.vk);
    return bad != 0;
}
