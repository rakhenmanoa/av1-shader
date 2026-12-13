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

/* Une opération de reconstruction, dans l'ordre de décodage de dav1d.
 * Tous les champs sont des int32 (les shaders lisent la même disposition :
 * 32 entiers par opération). */
enum { AV1_OP_INTRA = 0, AV1_OP_CFL_PRED = 1, AV1_OP_CFL_AC = 2, AV1_OP_PAL = 3, AV1_OP_RESID = 4, AV1_OP_MC = 5, AV1_OP_COMP = 6 };
enum { AV1_OPF_LEFT = 1, AV1_OPF_TOP = 2, AV1_OPF_TR = 4, AV1_OPF_BL = 8, AV1_OPF_FEDGE = 16 };
/* Une image de référence vue par la trame (adresses de dav1d, valables pendant le rappel) */
typedef struct Av1RefPic {
    const uint8_t *data[3];
    ptrdiff_t stride[3];      /* en octets */
    int w, h;                 /* taille luma */
} Av1RefPic;

typedef struct Av1Op {
    int32_t kind;          /* AV1_OP_* */
    int32_t plane;         /* 0 = Y, 1 = U, 2 = V (CFL_AC : plan chroma 1) */
    int32_t x, y;          /* pixels, dans le plan */
    int32_t w, h;          /* pixels */
    int32_t mode;          /* INTRA/CFL_PRED : case de la table de dav1d ;
                              RESID : tx ; CFL_AC : x luma (pixels) */
    int32_t angle;         /* INTRA : angle | drapeaux ; CFL_PRED : alpha ;
                              RESID : txtp ; CFL_AC : y luma (pixels) */
    int32_t a, b;          /* INTRA : max_width, max_height ; CFL_AC : w_pad, h_pad ; RESID : a = eob */
    int32_t flags;         /* AV1_OPF_* (INTRA, CFL_PRED) ; CFL_AC : ss_hor | ss_ver << 1 */
    int32_t tile_w4, tile_h4; /* fin de la tuile, en unités de 4 pixels du plan */
    int32_t aux0;          /* PAL : palette (8) dans op_pool ; CFL_* : position dans le
                              tampon AC ; RESID : position dans coefs */
    int32_t aux1;          /* PAL : indices (w*h/2) dans op_pool */
    int32_t aux2;          /* CFL_PRED : numéro de l'opération CFL_AC correspondante */
    /* MC (prédiction inter simple, directement dans l'image) : mode = filtre 2D de dav1d
       (0..9, 9 = bilinéaire), angle = mx, a = my (en 1/16 de pixel), b = x et flags = y
       de la source dans la référence (début du bloc), tile_w4 = numéro de référence,
       puis position dans le tampon de références (rempli par av1_recon) ; tile_h4 = pas
       de ce tampon ; aux0, aux1 = taille du plan de référence (écrêtage). */
    /* COMP (prédiction composée d'un bloc d'un plan : deux compensations de mouvement
       « prep » combinées) : e[0..7] = 1re référence, e[8..15] = 2e, chacune
       { numéro de référence puis position dans le tampon de références, largeur du plan,
         hauteur du plan, x source, y source, mx, my, filtre 2D } ;
       mode = combinaison (0 moyenne, 1 pondérée, 2 masque, 3 masque calculé) ;
       angle = poids (pondérée) ou signe (masque calculé) ; a = position du masque ;
       tile_w4 = origine du masque (0 : réserve op_pool, 1 : tampon de masques) ;
       b = sortie du masque calculé dans le tampon de masques ; flags = sous-échantillonnage
       du masque calculé (0 : 4:4:4, 1 : 4:2:2, 2 : 4:2:0) ; aux2 = opération dont dépend
       le masque lu (-1 : aucune). */
    int32_t e[16];
} Av1Op;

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
    size_t n_coefs;          /* en éléments */
    int coef_bytes;          /* 4, ou 2 (coefficients compacts 16 bits) */
    int coef_compact;        /* 1 : aux1 des RESID = nombre de coefficients envoyés */

    /* capture de vérification (AV1P1_CAPTURE) : pour chaque job, dans l'ordre,
     * la prédiction juste avant la transformée de dav1d et le résultat juste
     * après (w*h pixels chacun), et les coefficients que dav1d a lus. */
    int has_capture;
    const uint16_t *cap_pred, *cap_recon;   /* concaténés, w*h par job */
    const int32_t *cap_coefs;               /* concaténés, même taille que coefs */
    int n_ipred;                            /* prédictions capturées, dans l'ordre */
    const Av1IpredCap *ipred;
    const int32_t *ip_pool;                 /* données référencées par les *_off */

    /* reconstruction complète (toutes les opérations de pixels) */
    int n_ops;
    const Av1Op *ops;
    const int32_t *op_pool;
    size_t n_op_pool;
    size_t n_ac;              /* taille du tampon AC (entiers) */
    size_t n_mask;            /* taille du tampon de masques de la prédiction composée (entiers) */
    const void *live[8];      /* images que dav1d garde comme références avant cette trame (éviction de l'atlas) */
    const void *cur_key;      /* identité de l'image dav1d de cette trame (pour les références gardées par le GPU) */
    int n_lr;                 /* segments de restauration : 16 entiers chacun (voir shaders/recon_lr.comp) */
    const int32_t *lr;
    int n_cdef;               /* blocs CDEF : 8 entiers chacun (x, y, plan, w|h<<8|ssh<<16|ssv<<17|i422<<18, pri, sec, amortissement, bords) */
    const int32_t *cdef;
    int n_lf;                 /* déblocage : un enregistrement par appel de dav1d (jusqu'à 32 arêtes de
                                 4 pixels), 8 entiers : x, y, dir|uv<<1|plan<<2, masques 0..2,
                                 position (octets) dans les niveaux, pas des niveaux (en paires) */
    const int32_t *lf;        /* 64 entiers de seuils (E | I << 8 par niveau), puis les enregistrements */
    int lf_masks;             /* 1 : lf contient, après les seuils, les masques de dav1d (n_lf zones de
                                 128x128, 320 entiers chacune : filter_y puis filter_uv) ; le GPU
                                 refait les boucles de dav1d (recon_lfm), plus d'enregistrements */
    int lf_p[10];             /* paramètres des masques : sbh, sb128w, w4, h4, sb64, ss_hor, ss_ver,
                                 pas des niveaux, octets du 1er tableau de niveaux, chroma filtrée */
    int cdef_masks;           /* 1 : cdef contient 8 entiers de forces (y | uv << 8) puis, par zone de
                                 128x128, cdef_idx (4 octets) et noskip_mask (16 entiers) ; n_cdef
                                 compte alors des groupes de 8 entiers ; le GPU refait les décisions
                                 de dav1d_cdef_brow (recon_cdefm) */
    int cdef_p[5];            /* bw, bh (unités de 4), sb128w, disposition (0 = 400 .. 3 = 444), amortissement */
    int n_lf0;                /* les n_lf0 premiers enregistrements sont les arêtes verticales (passe 0) */
    const uint8_t *lflev;     /* copie des niveaux de déblocage de dav1d (f->lf.level[0]) */
    size_t n_lflev;           /* en octets */
    long unsup_kind[8];       /* par cause : 0 autre, 1 blend (inter-intra), 2 OBMC, 3 warp, 4 échelle, 5 intra dans un tampon */
    long n_unsup;             /* appels de fonctions inter non gérées (trame inutilisable si > 0) */
    int n_refs;
    Av1RefPic refs[8];
    long n_pair_err;          /* préparations de bords mal appariées avec leur prédiction (doit être 0) */
    int has_inter;            /* des blocs inter ont été vus (non gérés : MC ignorée) */

    /* image de référence de dav1d, sans filtres (AV1P1_CAPTURE | AV1P1_NO_FILTERS) */
    const uint8_t *ref_data[3];
    ptrdiff_t ref_stride[3];
    int ref_w4, ref_h4;       /* taille de la trame en unités de 4 pixels (luma) */

    /* AV1P1_FALLBACK : la trame n'est pas reconstructible par le GPU (fonction non gérée,
       superres, IntraBC) ; dav1d la reconstruit sur le CPU juste après le rappel, dans
       cur_data. Sinon, cur_data est l'image de dav1d où recopier le résultat du GPU
       (pour qu'elle serve de référence à une trame reconstruite par le CPU, et pour la
       sortie normale de dav1d, film grain compris). */
    int cpu_fallback;
    uint8_t *cur_data[3];
    ptrdiff_t cur_stride[2];  /* en octets (0 = luma, 1 = chroma) */

    void *internal;           /* Dav1dFrameContext * (usage interne d'av1gpu) */
} Av1P1Frame;

typedef void (*Av1P1Callback)(void *opaque, const Av1P1Frame *frame);

enum {
    AV1P1_CPU_PASS2 = 1,  /* dav1d refait la 2e passe sur le CPU (vérification) */
    AV1P1_CAPTURE   = 2,  /* + capture prédictions / résultats de ses transformées */
    AV1P1_LR         = 32, /* idem pour la restauration de boucle */
    AV1P1_LIGHT      = 64, /* lecture : pas de statistiques (n_txb, n_coef, n_nonzero) */
    AV1P1_COMPACT    = 128,/* coefficients compacts : jusqu'au dernier non nul de chaque
                              transformée (aux1 = nombre), en 16 bits si 8 bits */
    AV1P1_CDEF       = 16, /* idem pour le CDEF (avec NO_FILTERS la référence garde le CDEF) */
    AV1P1_DEBLOCK    = 8, /* enregistre les arêtes du déblocage ; avec NO_FILTERS, la référence garde le déblocage seul */
    AV1P1_FALLBACK   = 256,/* trames non gérées par le GPU : 2e passe de dav1d sur le CPU
                              (mono-fil seulement), cpu_fallback = 1 dans le rappel */
    AV1P1_NO_FILTERS = 4, /* avec CAPTURE : la 2e passe de dav1d n'applique aucun filtre,
                             l'image obtenue est la reconstruction pure (référence) */
};

/* Active le mode « 1re passe seulement » sur un décodeur ouvert avec
 * n_threads = 1 et max_frame_delay = 1. */
/* temps cumulés (ms) : statistiques, parcours, filtres, build_jobs, remise à zéro des coefficients */
const double *av1p1_timers(void);
/* Tampons d'une trame (ops, op_pool, coefs, lr, cdef, lf), capacités en éléments.
 * Appelé dans le rappel : échange les tampons du pont avec ceux fournis. Les
 * pointeurs de la trame restent valides et appartiennent alors à l'appelant ;
 * le pont réutilisera les tampons reçus pour la trame suivante. */
typedef struct Av1P1Bufs { void *p[7]; size_t cap[7]; } Av1P1Bufs;
void av1p1_swap_buffers(Av1P1Bufs *b);
/* Allocateur des tampons lus par le GPU (Av1P1Bufs p[2] coefficients et p[4]
 * CDEF en mots de 4 octets, p[5] déblocage en mots, p[6] niveaux en octets) :
 * permet au pont d'écrire directement dans de la mémoire visible par le GPU.
 * fn doit recopier les old_bytes premiers octets. NULL : realloc. */
typedef void *(*Av1P1Realloc)(void *opaque, void *old, size_t old_bytes, size_t new_bytes);
void av1p1_set_coef_alloc(Av1P1Realloc fn, void *opaque);
/* Tests (AV1P1_FALLBACK) : une trame sur n reconstruite par le CPU (1 = toutes, 0 = aucune forcée) */
void av1p1_set_force_fallback(int every);
int av1p1_attach(Dav1dContext *c, Av1P1Callback cb, void *opaque, int flags);
/* Pont parallèle : n fils (1 à 4) font le parcours de trames différentes en
 * même temps ; le rappel reste appelé dans l'ordre de décodage. Seulement en
 * mode multi-trames de dav1d, sans capture. 0 si accepté. */
int av1p1_set_workers(Dav1dContext *c, int n);

/* Dimensions d'une taille de transformée, en pixels */
int av1p1_tx_w(int tx);
int av1p1_tx_h(int tx);

#endif
