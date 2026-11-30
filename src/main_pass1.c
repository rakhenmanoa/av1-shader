/*
 * av1gpu-pass1 : décode le flux d'une vidéo AV1 sur le CPU avec la 1re passe
 * de dav1d (patchée), et affiche ce qui sera envoyé au GPU.
 *
 *   av1gpu-pass1 video.ivf [-v]     statistiques + temps (1re passe / dav1d complet)
 *   av1gpu-pass1 video.ivf --verify reconstruit sur le CPU depuis les seules
 *                                   données de 1re passe et compare chaque
 *                                   image à un décodage dav1d normal
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <dav1d/dav1d.h>

#include "av1_pass1.h"
#include "ivf.h"

static const char *FT[4] = { "KEY", "INTER", "INTRA_ONLY", "SWITCH" };

typedef struct Stats {
    int verbose;
    long frames, txb, coef, nonzero;
    long *trace;      /* (txb, coef, nonzero) par trame, pour --verify */
    long trace_cap;
} Stats;

static void on_frame(void *opaque, const Av1P1Frame *fr)
{
    Stats *s = opaque;
    if (s->verbose)
        printf("  #%-4ld %-10s %dx%d tuiles=%d  blocs de transformée=%-6ld coefficients non nuls=%ld\n",
               s->frames, FT[fr->hdr->frame_type & 3], fr->width, fr->height, fr->n_tiles,
               fr->n_txb, fr->n_nonzero);
    if (s->frames * 3 + 3 > s->trace_cap) {
        s->trace_cap = s->trace_cap ? s->trace_cap * 2 : 3 * 256;
        s->trace = realloc(s->trace, s->trace_cap * sizeof(*s->trace));
    }
    s->trace[s->frames * 3 + 0] = fr->n_txb;
    s->trace[s->frames * 3 + 1] = fr->n_coef;
    s->trace[s->frames * 3 + 2] = fr->n_nonzero;
    s->frames++;
    s->txb += fr->n_txb;
    s->coef += fr->n_coef;
    s->nonzero += fr->n_nonzero;
}

typedef struct PicList {
    Dav1dPicture *p;
    int n, cap;
} PicList;

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* mode 0 : dav1d normal ; 1 : 1re passe seule ; 2 : 1re passe + 2e passe CPU */
static int decode_file(const char *path, int mode, Stats *st, PicList *keep, double *secs)
{
    IvfReader ivf;
    if (ivf_open(&ivf, path)) { fprintf(stderr, "Impossible d'ouvrir %s (IVF attendu)\n", path); return -1; }
    Dav1dSettings s;
    dav1d_default_settings(&s);
    s.n_threads = 1;
    s.max_frame_delay = 1;
    s.apply_grain = 0;
    s.logger.callback = NULL;
    Dav1dContext *c;
    if (dav1d_open(&c, &s)) return -1;
    if (mode && av1p1_attach(c, on_frame, st, mode == 2 ? AV1P1_CPU_PASS2 : 0)) {
        fprintf(stderr, "dav1d sans le patch av1gpu ?\n");
        return -1;
    }

    uint8_t *buf = NULL;
    size_t cap = 0, sz;
    int err = 0;
    double t0 = now_s();
    for (int draining = 0; ; ) {
        Dav1dData data = { 0 };
        if (!draining) {
            sz = ivf_read_frame(&ivf, &buf, &cap, NULL);
            if (!sz) draining = 1;
            else memcpy(dav1d_data_create(&data, sz), buf, sz);
        }
        for (;;) {
            int r = draining ? 0 : dav1d_send_data(c, &data);
            if (r < 0 && r != DAV1D_ERR(EAGAIN)) { err = 1; break; }
            Dav1dPicture pic = { 0 };
            int got = 0;
            while ((r = dav1d_get_picture(c, &pic)) == 0) {
                got = 1;
                if (keep) {
                    if (keep->n == keep->cap) {
                        keep->cap = keep->cap ? keep->cap * 2 : 64;
                        keep->p = realloc(keep->p, keep->cap * sizeof(*keep->p));
                    }
                    keep->p[keep->n++] = pic;
                } else {
                    dav1d_picture_unref(&pic);
                }
                memset(&pic, 0, sizeof(pic));
            }
            if (r < 0 && r != DAV1D_ERR(EAGAIN)) { err = 1; break; }
            if (draining ? !got : !data.sz) break;
        }
        if (data.sz) dav1d_data_unref(&data);
        if (draining || err) break;
    }
    *secs = now_s() - t0;
    dav1d_close(&c);
    free(buf);
    ivf_close(&ivf);
    return err ? -1 : 0;
}

static int same_picture(const Dav1dPicture *a, const Dav1dPicture *b)
{
    if (a->p.w != b->p.w || a->p.h != b->p.h || a->p.layout != b->p.layout || a->p.bpc != b->p.bpc)
        return 0;
    const int bps = a->p.bpc > 8 ? 2 : 1;
    for (int pl = 0; pl < (a->p.layout == DAV1D_PIXEL_LAYOUT_I400 ? 1 : 3); pl++) {
        int w = a->p.w, h = a->p.h;
        if (pl) {
            if (a->p.layout != DAV1D_PIXEL_LAYOUT_I444) w = (w + 1) >> 1;
            if (a->p.layout == DAV1D_PIXEL_LAYOUT_I420) h = (h + 1) >> 1;
        }
        const ptrdiff_t sa = a->stride[pl ? 1 : 0], sb = b->stride[pl ? 1 : 0];
        for (int y = 0; y < h; y++)
            if (memcmp((uint8_t *)a->data[pl] + y * sa, (uint8_t *)b->data[pl] + y * sb, (size_t)w * bps))
                return 0;
    }
    return 1;
}

int main(int argc, char **argv)
{
    const char *path = NULL;
    int verbose = 0, verify = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-v")) verbose = 1;
        else if (!strcmp(argv[i], "--verify")) verify = 1;
        else path = argv[i];
    }
    if (!path) {
        fprintf(stderr, "usage : %s video.ivf [-v] [--verify]\n", argv[0]);
        return 1;
    }

    if (verify) {
        PicList ref = { 0 }, test = { 0 };
        Stats st0 = { 0 }, st1 = { 0 }, st2 = { 0 };
        double t;
        /* 1) images reconstruites depuis la seule 1re passe == dav1d normal */
        if (decode_file(path, 0, &st0, &ref, &t) || decode_file(path, 2, &st2, &test, &t)) return 1;
        /* 2) en mode 1re passe seule, mêmes données exportées trame par trame
         *    (vérifie la remise à zéro des coefficients entre les trames) */
        if (decode_file(path, 1, &st1, NULL, &t)) return 1;
        int bad = ref.n != test.n;
        if (st1.frames != st2.frames ||
            memcmp(st1.trace, st2.trace, st1.frames * 3 * sizeof(long))) {
            fprintf(stderr, "  données de 1re passe différentes sans la 2e passe CPU\n");
            bad++;
        }
        for (int i = 0; i < ref.n && i < test.n; i++)
            if (!same_picture(&ref.p[i], &test.p[i])) {
                if (bad < 5) fprintf(stderr, "  image %d différente\n", i);
                bad++;
            }
        printf("%s : %d images, %s\n", path, ref.n,
               bad ? "ÉCHEC : la 1re passe n'exporte pas tout"
                   : "identiques : la 1re passe exporte tout ce qu'il faut");
        for (int i = 0; i < ref.n; i++) dav1d_picture_unref(&ref.p[i]);
        for (int i = 0; i < test.n; i++) dav1d_picture_unref(&test.p[i]);
        return bad != 0;
    }

    Stats st = { .verbose = verbose };
    double t_full, t_p1;
    Stats dummy = { 0 };
    if (decode_file(path, 0, &dummy, NULL, &t_full)) return 1;
    if (verbose) printf("Trames décodées (1re passe) :\n");
    if (decode_file(path, 1, &st, NULL, &t_p1)) return 1;

    printf("%ld trames, %ld blocs de transformée, %ld coefficients non nuls\n",
           st.frames, st.txb, st.nonzero);
    printf("Temps CPU, 1 cœur :\n");
    printf("  dav1d complet               : %8.1f ms\n", t_full * 1e3);
    printf("  1re passe seule (av1gpu)    : %8.1f ms  (%.0f %% du décodage complet)\n",
           t_p1 * 1e3, 100.0 * t_p1 / t_full);
    printf("  -> part qui reviendra au GPU : %.0f %%\n", 100.0 * (1.0 - t_p1 / t_full));
    return 0;
}
