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

/* Capture d'une prédiction de dav1d (vérification, AV1P1_CAPTURE) */
enum { AV1_CAP_INTRA = 0, AV1_CAP_CFL_PRED = 1, AV1_CAP_CFL_AC = 2, AV1_CAP_PAL = 3 };
typedef struct Av1IpredCap {
    uint8_t kind;        /* AV1_CAP_* */
    uint8_t mode;        /* case de la table de dav1d (intra_pred[] ou cfl_pred[]) */
    uint8_t w, h;        /* taille en pixels (CFL_AC : taille chroma) */
    int32_t angle;       /* INTRA : angle | drapeaux ; CFL_PRED : alpha */
    int16_t a, b;        /* INTRA : max_width, max_height ; CFL_AC : w_pad, h_pad */
    uint8_t ss_hor, ss_ver;  /* CFL_AC */
    uint8_t pad[2];
    uint32_t in_off;     /* INTRA/CFL_PRED : 257 pixels de bord (coin au milieu) ;
                            CFL_AC : luma (w<<ss_hor)*(h<<ss_ver) ; PAL : 8 couleurs */
    uint32_t in2_off;    /* CFL_PRED : AC (w*h) ; PAL : indices (w*h/2 octets) */
    uint32_t out_off;    /* sortie w*h (CFL_AC : AC w*h) */
} Av1IpredCap;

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
    int n_ipred;                            /* prédictions capturées, dans l'ordre */
    const Av1IpredCap *ipred;
    const int32_t *ip_pool;                 /* données référencées par les *_off */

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
