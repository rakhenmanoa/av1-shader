/* av1gpu — pont vers la 1re passe de dav1d. Seul fichier d'av1gpu qui
 * inclut les en-têtes internes de dav1d (version épinglée + patch). */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "src/internal.h"

#include "av1_pass1.h"

typedef struct Bridge {
    Av1P1Callback cb;
    void *opaque;
    int cpu_pass2;
} Bridge;

/* mêmes valeurs que ss_size_mul dans dav1d/src/decode.c */
static const uint8_t SIZE_MUL[4][2] = {
    [DAV1D_PIXEL_LAYOUT_I400] = {  4, 4 },
    [DAV1D_PIXEL_LAYOUT_I420] = {  6, 5 },
    [DAV1D_PIXEL_LAYOUT_I422] = {  8, 6 },
    [DAV1D_PIXEL_LAYOUT_I444] = { 12, 8 },
};

static void on_pass1(void *cookie, Dav1dFrameContext *f)
{
    Bridge *br = cookie;
    Av1P1Frame fr = {
        .seq = f->seq_hdr, .hdr = f->frame_hdr,
        .width = f->frame_hdr->width[0], .height = f->frame_hdr->height,
        .n_tiles = f->n_ts, .internal = f,
    };
    const uint8_t *mul = SIZE_MUL[f->cur.p.layout];
    const int hbd = !!f->seq_hdr->hbd;

    /* Chaque tuile écrit ses blocs à partir de sa position de départ :
     * la différence avec la position finale donne ce qui a été lu. */
    for (int i = 0; i < f->n_ts; i++) {
        const Dav1dTileState *ts = &f->ts[i];
        const size_t off = f->frame_thread.tile_start_off[i];
        const int16_t *cbi0 = &f->frame_thread.cbi[off * mul[0] / 64];
        const uint8_t *cf0 = (const uint8_t *)f->frame_thread.cf + ((off * mul[0]) >> !hbd);
        fr.n_txb += ts->frame_thread[1].cbi - cbi0;
        const size_t bytes = (const uint8_t *)ts->frame_thread[1].cf - cf0;
        if (hbd) {
            const int32_t *c = (const int32_t *)cf0;
            for (size_t k = 0; k < bytes / 4; k++) fr.n_nonzero += c[k] != 0;
            fr.n_coef += bytes / 4;
        } else {
            const int16_t *c = (const int16_t *)cf0;
            for (size_t k = 0; k < bytes / 2; k++) fr.n_nonzero += c[k] != 0;
            fr.n_coef += bytes / 2;
        }
    }
    br->cb(br->opaque, &fr);

    /* La 1re passe n'écrit que les coefficients non nuls et suppose le tampon
     * à zéro ; c'est d'habitude la 2e passe de dav1d qui le remet à zéro.
     * Sans elle, on le fait ici, une fois les données consommées. */
    if (!br->cpu_pass2) {
        for (int i = 0; i < f->n_ts; i++) {
            const size_t off = f->frame_thread.tile_start_off[i];
            uint8_t *cf0 = (uint8_t *)f->frame_thread.cf + ((off * mul[0]) >> !hbd);
            memset(cf0, 0, (uint8_t *)f->ts[i].frame_thread[1].cf - cf0);
        }
    }
}

int av1p1_attach(Dav1dContext *c, Av1P1Callback cb, void *opaque, int cpu_pass2)
{
    Bridge *br = calloc(1, sizeof(*br));
    if (!br) return -1;
    br->cb = cb;
    br->opaque = opaque;
    br->cpu_pass2 = cpu_pass2;
    /* fuite volontaire de br (quelques octets, vit autant que le décodeur) */
    return dav1d_av1gpu_set_pass1_cb(c, on_pass1, br, cpu_pass2);
}
