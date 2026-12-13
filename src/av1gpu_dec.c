/* av1gpu — décodeur complet : dav1d (1re passe, patchée) + reconstruction GPU,
 * repli sur la 2e passe CPU de dav1d pour les trames que le GPU ne sait pas
 * encore reconstruire. Voir av1gpu.h.
 *
 * Version simple et sûre : dav1d mono-fil, GPU synchrone. Chaque image produite
 * par le GPU est recopiée dans l'image de dav1d, ce qui permet :
 *   - de rendre les images par l'API normale de dav1d (ordre d'affichage,
 *     show_existing_frame, film grain appliqué par dav1d) ;
 *   - à une trame de repli CPU de lire ses références, qu'elles viennent du GPU
 *     ou non ; dans l'autre sens, le GPU envoie depuis l'image de dav1d toute
 *     référence absente de son atlas (trame faite par le CPU).
 * À optimiser ensuite : recopie seulement des images affichées ou lues par le
 * CPU, GPU asynchrone, dav1d multi-fils. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "av1gpu.h"
#include "av1_pass1.h"
#include "av1_recon.h"
#include "vk.h"

struct Av1gpuContext {
    Av1gpuSettings s;
    Dav1dContext *d;
    VkCtx vk;
    int vk_ok;
    Av1Recon *rec;
    Av1gpuStats st;
    int err;              /* échec GPU : les données suivantes sont refusées */
};

static double now_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

void av1gpu_default_settings(Av1gpuSettings *s)
{
    memset(s, 0, sizeof(*s));
    s->apply_grain = 1;
}

/* recopie l'image finale du GPU dans l'image de dav1d */
static void readback(Av1gpuContext *c, const Av1P1Frame *fr)
{
    const double t0 = now_ms();
    const int layout = fr->seq->layout, hbd = fr->seq->hbd;
    const int ssh = layout != DAV1D_PIXEL_LAYOUT_I444, ssv = layout == DAV1D_PIXEL_LAYOUT_I420;
    const int np = layout == DAV1D_PIXEL_LAYOUT_I400 ? 1 : 3;
    for (int p = 0; p < np; p++) {
        const int w = p ? (fr->width + ssh) >> ssh : fr->width;
        const int h = p ? (fr->height + ssv) >> ssv : fr->height;
        uint8_t *dst = fr->cur_data[p];
        const ptrdiff_t ds = fr->cur_stride[p ? 1 : 0];
        for (int y = 0; y < h; y++, dst += ds) {
            const uint16_t *src = av1_recon_row(c->rec, p, y);
            if (hbd) memcpy(dst, src, (size_t)w * 2);
            else for (int x = 0; x < w; x++) dst[x] = (uint8_t)src[x];
        }
    }
    c->st.readback_ms += now_ms() - t0;
}

static void on_frame(void *opaque, const Av1P1Frame *fr)
{
    Av1gpuContext *c = opaque;
    c->st.frames++;
    /* l'image de dav1d va changer de contenu : la copie de l'atlas n'est plus valable */
    av1_recon_invalidate(c->rec, fr->cur_key);
    if (fr->cpu_fallback || c->err) {
        c->st.cpu_frames++;
        int why = -1;
        if (fr->hdr->width[0] != fr->hdr->width[1]) why = 6;
        else if (fr->hdr->allow_intrabc) why = 7;
        else for (int k = 1; k < 6 && why < 0; k++) if (fr->unsup_kind[k]) why = k;
        if (why < 0) why = 0;
        c->st.cpu_why[why]++;
        if (c->s.verbose > 1)
            fprintf(stderr, "av1gpu : trame %ld sur le CPU (cause %d)\n", c->st.frames - 1, why);
        return;   /* dav1d fait la 2e passe juste après ce rappel */
    }
    if (av1_recon_frame(c->rec, fr)) {
        fprintf(stderr, "av1gpu : échec de la reconstruction GPU (trame %ld)\n", c->st.frames - 1);
        c->err = 1;
        return;
    }
    c->st.gpu_ms += av1_recon_stats(c->rec)->gpu_us / 1e3;
    c->st.gpu_frames++;
    readback(c, fr);
}

int av1gpu_open(Av1gpuContext **c_out, const Av1gpuSettings *s)
{
    *c_out = NULL;
    Av1gpuContext *c = calloc(1, sizeof(*c));
    if (!c) return DAV1D_ERR(ENOMEM);
    if (s) c->s = *s; else av1gpu_default_settings(&c->s);
    if (vk_init(&c->vk, c->s.verbose)) { free(c); return DAV1D_ERR(ENODEV); }
    c->vk_ok = 1;
    c->rec = av1_recon_create(&c->vk);
    if (!c->rec) { av1gpu_close(&c); return DAV1D_ERR(ENODEV); }
    av1_recon_set_async(c->rec, 0);
    av1_recon_set_out8(c->rec, 0, 1);
    av1_recon_set_discard(c->rec, 0);

    Dav1dSettings ds;
    dav1d_default_settings(&ds);
    ds.n_threads = 1;
    ds.max_frame_delay = 1;
    ds.apply_grain = c->s.apply_grain;
    ds.operating_point = c->s.operating_point;
    ds.all_layers = c->s.all_layers;
    if (!c->s.verbose) ds.logger.callback = NULL;
    int r = dav1d_open(&c->d, &ds);
    if (r) { c->d = NULL; av1gpu_close(&c); return r; }
    av1p1_set_force_fallback(c->s.force_cpu_every);
    if (av1p1_attach(c->d, on_frame, c, AV1P1_LIGHT | AV1P1_COMPACT | AV1P1_DEBLOCK | AV1P1_CDEF |
                     AV1P1_LR | AV1P1_FALLBACK)) {
        fprintf(stderr, "av1gpu : dav1d n'a pas le patch av1gpu\n");
        av1gpu_close(&c);
        return DAV1D_ERR(EINVAL);
    }
    *c_out = c;
    return 0;
}

int av1gpu_send_data(Av1gpuContext *c, Dav1dData *in)
{
    if (c->err) return DAV1D_ERR(EIO);
    const int r = dav1d_send_data(c->d, in);
    return c->err ? DAV1D_ERR(EIO) : r;
}

int av1gpu_get_picture(Av1gpuContext *c, Dav1dPicture *out)
{
    const int r = dav1d_get_picture(c->d, out);
    if (c->err && r == 0) { dav1d_picture_unref(out); return DAV1D_ERR(EIO); }
    return r;
}

void av1gpu_flush(Av1gpuContext *c)
{
    dav1d_flush(c->d);
}

void av1gpu_close(Av1gpuContext **cp)
{
    Av1gpuContext *c = *cp;
    if (!c) return;
    if (c->d) dav1d_close(&c->d);
    if (c->rec) av1_recon_destroy(c->rec);
    if (c->vk_ok) vk_destroy(&c->vk);
    free(c);
    *cp = NULL;
}

const Av1gpuStats *av1gpu_stats(const Av1gpuContext *c) { return &c->st; }
const char *av1gpu_device_name(const Av1gpuContext *c) { return c->vk.props.deviceName; }
