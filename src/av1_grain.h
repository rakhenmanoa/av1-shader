/* av1gpu — grain de film : tables calculées par le CPU pour recon_grain.comp.
 *
 * Le motif de grain (filtre autorégressif, donc séquentiel), les courbes
 * d'intensité et le tirage pseudo-aléatoire des blocs de 32x32 sont préparés
 * ici une fois par image ; le shader fait tout le travail par pixel. */
#ifndef AV1GPU_AV1_GRAIN_H
#define AV1GPU_AV1_GRAIN_H

#include <stddef.h>
#include <stdint.h>
#include "dav1d/headers.h"

/* en-tête de la table (entiers) ; les positions sont celles de recon_grain.comp */
enum {
    GR_SRC_OFF = 0, GR_SRC_ST = 3, GR_DST_OFF = 6, GR_DST_ST = 9,
    GR_APPLY = 12,          /* par plan : 1 = grain, 0 = copie */
    GR_SSX = 15, GR_SSY, GR_BDMAX, GR_OVERLAP, GR_SHIFT, GR_MIN, GR_MAX_Y, GR_MAX_UV,
    GR_CFL,                 /* intensité de la chroma tirée de la luma seule */
    GR_UV_MULT = 24, GR_UV_LUMA_MULT = 26, GR_UV_OFFSET = 28,
    GR_SCAL = 30,           /* débuts : courbes (octets), motifs (16 bits), tirages (octets) */
    GR_LUT, GR_RAND, GR_NCOL, GR_LUMA_W,
    GR_HEAD = 48
};

/* L'image (après décodage) doit-elle recevoir du grain ? Même règle que dav1d. */
int av1_grain_needed(const Dav1dFilmGrainData *fg);
/* Taille de la table, en entiers de 32 bits */
size_t av1_grain_size(int w, int h, int bpc);
/* Remplit la table, sauf les quatre géométries GR_SRC_* et GR_DST_* */
void av1_grain_fill(int32_t *tab, const Dav1dFilmGrainData *fg, int w, int h, int bpc, int layout, int identity);

#endif
