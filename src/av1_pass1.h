/* av1gpu — pont vers la 1re passe de dav1d (décodage entropique sur le CPU).
 *
 * Avec le patch patches/dav1d-av1gpu-pass1.patch, dav1d ne fait plus que
 * la 1re passe de chaque trame : lecture du flux, modes, vecteurs de
 * mouvement, coefficients. Le pont parcourt ensuite les blocs avec la
 * logique exacte de dav1d (fonctions de pixels remplacées par des
 * enregistreurs) et produit les listes de travail du GPU.
 *
 * Ce fichier n'expose que l'API publique de dav1d ; av1_pass1.c est le seul
 * à inclure les en-têtes internes. */
#ifndef AV1GPU_AV1_PASS1_H
#define AV1GPU_AV1_PASS1_H

#include <stddef.h>
#include <stdint.h>
#include <dav1d/dav1d.h>

/* Un bloc de transformée à calculer sur le GPU (eob >= 0 uniquement) */
typedef struct Av1TxJob {
    uint32_t coef_off;   /* position dans Av1P1Frame.coefs, disposition dav1d coef[y + x*sh] */
    uint8_t  plane;      /* 0 = Y, 1 = U, 2 = V */
    uint8_t  tx;         /* RectTxfmSize (ordre de la spec) */
    uint8_t  txtp;       /* TxfmType (ordre de la spec), 16 = WHT */
    uint8_t  pad;
    int16_t  eob;
    uint16_t x, y;       /* position en pixels dans le plan */
} Av1TxJob;

typedef struct Av1P1Frame {
    const Dav1dSequenceHeader *seq;
    const Dav1dFrameHeader *hdr;
    int width, height;        /* taille codée (avant superres) */
    int n_tiles;
    long n_txb;               /* blocs de transformée lus (y compris sans coefficient) */
    long n_coef;              /* emplacements de coefficients écrits */
    long n_nonzero;           /* coefficients non nuls */

    /* travail GPU, dans l'ordre de reconstruction de dav1d */
    int n_jobs;
    const Av1TxJob *jobs;
    const int32_t *coefs;     /* coefficients compactés (int32 quelle que soit la profondeur) */
    size_t n_coefs;

    /* capture de vérification (AV1P1_CAPTURE) : pour chaque job, dans l'ordre,
     * la prédiction juste avant la transformée de dav1d et le résultat juste
     * après (w*h pixels chacun), et les coefficients que dav1d a lus. */
    int has_capture;
    const uint16_t *cap_pred, *cap_recon;   /* concaténés, w*h par job */
    const int32_t *cap_coefs;               /* concaténés, même taille que coefs */

    void *internal;           /* Dav1dFrameContext * (usage interne d'av1gpu) */
} Av1P1Frame;

typedef void (*Av1P1Callback)(void *opaque, const Av1P1Frame *frame);

enum {
    AV1P1_CPU_PASS2 = 1,  /* dav1d refait la 2e passe sur le CPU (vérification) */
    AV1P1_CAPTURE   = 2,  /* + capture prédictions / résultats de ses transformées */
};

/* Active le mode « 1re passe seulement » sur un décodeur ouvert avec
 * n_threads = 1 et max_frame_delay = 1. */
int av1p1_attach(Dav1dContext *c, Av1P1Callback cb, void *opaque, int flags);

/* Dimensions d'une taille de transformée, en pixels */
int av1p1_tx_w(int tx);
int av1p1_tx_h(int tx);

#endif
