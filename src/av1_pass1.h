/* av1gpu — pont vers la 1re passe de dav1d (décodage entropique sur le CPU).
 *
 * Avec le patch patches/dav1d-av1gpu-pass1.patch, dav1d ne fait plus que
 * la 1re passe de chaque trame : lecture du flux, modes, vecteurs de
 * mouvement, coefficients. Le rappel reçoit ces données ; la reconstruction
 * (transformées, prédiction, filtres) est laissée au GPU.
 *
 * Ce fichier n'expose que l'API publique de dav1d ; av1_pass1.c est le seul
 * à inclure les en-têtes internes. */
#ifndef AV1GPU_AV1_PASS1_H
#define AV1GPU_AV1_PASS1_H

#include <stddef.h>
#include <dav1d/dav1d.h>

typedef struct Av1P1Frame {
    const Dav1dSequenceHeader *seq;
    const Dav1dFrameHeader *hdr;
    int width, height;        /* taille codée (avant superres) */
    int n_tiles;
    long n_txb;               /* blocs de transformée lus */
    long n_coef;              /* emplacements de coefficients écrits */
    long n_nonzero;           /* coefficients non nuls */
    void *internal;           /* Dav1dFrameContext * (usage interne d'av1gpu) */
} Av1P1Frame;

typedef void (*Av1P1Callback)(void *opaque, const Av1P1Frame *frame);

/* Active le mode « 1re passe seulement » sur un décodeur ouvert avec
 * n_threads = 1 et max_frame_delay = 1.
 * cpu_pass2 = 1 : dav1d refait ensuite la 2e passe sur le CPU (vérification). */
int av1p1_attach(Dav1dContext *c, Av1P1Callback cb, void *opaque, int cpu_pass2);

#endif
