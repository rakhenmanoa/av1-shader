/* av1gpu — préparation du grain de film (voir av1_grain.h).
 * generate_scaling et les tirages : portage de dav1d/src/fg_apply_tmpl.c et
 * filmgrain_tmpl.c (BSD-2) ; les motifs sont produits par les fonctions de dav1d. */
#include "config.h"
#include <string.h>
#include "av1_grain.h"
#include "src/filmgrain.h"

int av1_grain_needed(const Dav1dFilmGrainData *fg)
{
    return fg->num_y_points || fg->num_uv_points[0] || fg->num_uv_points[1] ||
           (fg->clip_to_restricted_range && fg->chroma_scaling_from_luma);
}

#define NLUT (GRAIN_HEIGHT * GRAIN_WIDTH)

size_t av1_grain_size(int w, int h, int bpc)
{
    const size_t ncol = (size_t)(w + 31) >> 5, nrow = (size_t)(h + 31) >> 5;
    return GR_HEAD + 3 * ((size_t)1 << bpc) / 4 + 3 * (size_t)(NLUT + 1) / 2 + 2 + (ncol * nrow + 3) / 4;
}

/* courbe d'intensité : interpolation linéaire entre les points, 1 << bpc entrées */
static void scaling(uint8_t *s, int bpc, const uint8_t (*pt)[2], int n)
{
    const int sh = bpc - 8, size = 1 << bpc;
    if (!n) { memset(s, 0, (size_t)size); return; }
    memset(s, pt[0][1], (size_t)pt[0][0] << sh);
    for (int i = 0; i < n - 1; i++) {
        const int bx = pt[i][0], by = pt[i][1], dx = pt[i + 1][0] - bx, dy = pt[i + 1][1] - by;
        const int delta = dy * ((0x10000 + (dx >> 1)) / dx);
        for (int x = 0, d = 0x8000; x < dx; x++, d += delta) s[(bx + x) << sh] = (uint8_t)(by + (d >> 16));
    }
    const int last = pt[n - 1][0] << sh;
    memset(&s[last], pt[n - 1][1], (size_t)(size - last));
    if (!sh) return;
    const int pad = 1 << sh, rnd = pad >> 1;
    for (int i = 0; i < n - 1; i++) {
        const int bx = pt[i][0] << sh, dx = (pt[i + 1][0] << sh) - bx;
        for (int x = 0; x < dx; x += pad) {
            const int range = s[bx + x + pad] - s[bx + x];
            for (int k = 1, r = rnd; k < pad; k++) { r += range; s[bx + x + k] = (uint8_t)(s[bx + x] + (r >> sh)); }
        }
    }
}

void av1_grain_fill(int32_t *tab, const Dav1dFilmGrainData *fg, int w, int h, int bpc, int layout, int identity)
{
    const int np = layout == DAV1D_PIXEL_LAYOUT_I400 ? 1 : 3, bdmax = (1 << bpc) - 1, m8 = bpc - 8;
    const int cfl = fg->chroma_scaling_from_luma;
    memset(tab, 0, GR_HEAD * 4);
    tab[GR_APPLY] = fg->num_y_points > 0;
    for (int p = 0; p < 2; p++) {
        tab[GR_APPLY + 1 + p] = np > 1 && (cfl || fg->num_uv_points[p]);
        tab[GR_UV_MULT + p] = fg->uv_mult[p];
        tab[GR_UV_LUMA_MULT + p] = fg->uv_luma_mult[p];
        tab[GR_UV_OFFSET + p] = fg->uv_offset[p] * (1 << m8);
    }
    tab[GR_SSX] = layout != DAV1D_PIXEL_LAYOUT_I444;
    tab[GR_SSY] = layout == DAV1D_PIXEL_LAYOUT_I420;
    tab[GR_BDMAX] = bdmax;
    tab[GR_OVERLAP] = fg->overlap_flag;
    tab[GR_SHIFT] = fg->scaling_shift;
    const int lim = fg->clip_to_restricted_range;
    tab[GR_MIN] = lim ? 16 << m8 : 0;
    tab[GR_MAX_Y] = lim ? 235 << m8 : bdmax;
    tab[GR_MAX_UV] = lim ? (identity ? 235 : 240) << m8 : bdmax;
    tab[GR_CFL] = cfl;
    const int ncol = (w + 31) >> 5, nrow = (h + 31) >> 5;
    tab[GR_SCAL] = GR_HEAD;
    tab[GR_LUT] = GR_HEAD + 3 * (1 << bpc) / 4;
    tab[GR_RAND] = tab[GR_LUT] + 3 * (NLUT + 1) / 2 + 2;
    tab[GR_NCOL] = ncol;
    tab[GR_LUMA_W] = w;

    uint8_t *sc = (uint8_t *)&tab[tab[GR_SCAL]];
    if (fg->num_y_points || cfl) scaling(sc, bpc, fg->y_points, fg->num_y_points);
    for (int p = 0; p < 2; p++)
        if (fg->num_uv_points[p]) scaling(sc + ((size_t)(p + 1) << bpc), bpc, fg->uv_points[p], fg->num_uv_points[p]);

    int16_t *lut = (int16_t *)&tab[tab[GR_LUT]];
    if (bpc == 8) {
        static Dav1dFilmGrainDSPContext dsp;
        static int ok;
        if (!__atomic_load_n(&ok, __ATOMIC_ACQUIRE)) { dav1d_film_grain_dsp_init_8bpc(&dsp); __atomic_store_n(&ok, 1, __ATOMIC_RELEASE); }
        _Alignas(64) int8_t g[3][GRAIN_HEIGHT + 1][GRAIN_WIDTH];
        dsp.generate_grain_y((void *)g[0], fg);
        for (int p = 0; p < 2; p++)
            if (tab[GR_APPLY + 1 + p]) dsp.generate_grain_uv[layout - 1]((void *)g[1 + p], (void *)g[0], fg, p);
        for (int p = 0; p < np; p++)
            if (tab[GR_APPLY + p]) {
                const int8_t *q = (const int8_t *)g[p];
                for (int i = 0; i < NLUT; i++) lut[p * NLUT + i] = q[i];
            }
    } else {
        static Dav1dFilmGrainDSPContext dsp;
        static int ok;
        if (!__atomic_load_n(&ok, __ATOMIC_ACQUIRE)) { dav1d_film_grain_dsp_init_16bpc(&dsp); __atomic_store_n(&ok, 1, __ATOMIC_RELEASE); }
        _Alignas(64) int16_t g[3][GRAIN_HEIGHT + 1][GRAIN_WIDTH];
        /* ces fonctions prennent un argument de plus en 16 bits (bitdepth_max) */
        ((void (*)(void *, const Dav1dFilmGrainData *, int))(void (*)(void))dsp.generate_grain_y)(g[0], fg, bdmax);
        for (int p = 0; p < 2; p++)
            if (tab[GR_APPLY + 1 + p])
                ((void (*)(void *, const void *, const Dav1dFilmGrainData *, intptr_t, int))(void (*)(void))
                 dsp.generate_grain_uv[layout - 1])(g[1 + p], g[0], fg, p, bdmax);
        for (int p = 0; p < np; p++) if (tab[GR_APPLY + p]) memcpy(lut + p * NLUT, g[p], NLUT * 2);
    }

    /* un tirage par bloc de 32x32 : registre à décalage propre à chaque rangée */
    uint8_t *rnd = (uint8_t *)&tab[tab[GR_RAND]];
    for (int r = 0; r < nrow; r++) {
        unsigned s = fg->seed;
        s ^= (unsigned)((r * 37 + 178) & 0xFF) << 8;
        s ^= (unsigned)((r * 173 + 105) & 0xFF);
        for (int c = 0; c < ncol; c++) {
            const unsigned bit = (s ^ (s >> 1) ^ (s >> 3) ^ (s >> 12)) & 1;
            s = (s >> 1) | (bit << 15);
            rnd[r * ncol + c] = (uint8_t)(s >> 8);
        }
    }
}
