/* av1gpu — API du décodeur AV1 (CPU : entropie par dav1d ; GPU : reconstruction).
 *
 * Même modèle que dav1d : on envoie des données (Dav1dData, une unité temporelle
 * à la fois) et on récupère des images (Dav1dPicture) dans l'ordre d'affichage.
 * Les images rendues sont de vraies Dav1dPicture : libérer avec
 * dav1d_picture_unref(). Le film grain est appliqué (sauf apply_grain = 0).
 *
 * Toute trame est décodée : celles que le GPU sait reconstruire le sont sur le
 * GPU, les autres (superres, IntraBC, fonctions inter pas encore portées) par la
 * 2e passe de dav1d sur le CPU, à partir des références produites par le GPU.
 * Le résultat est identique à dav1d, image par image.
 *
 *     Av1gpuContext *c;
 *     Av1gpuSettings s;
 *     av1gpu_default_settings(&s);
 *     av1gpu_open(&c, &s);
 *     ... av1gpu_send_data(c, &data) / av1gpu_get_picture(c, &pic) ...
 *     av1gpu_close(&c);
 */
#ifndef AV1GPU_H
#define AV1GPU_H

#include <dav1d/dav1d.h>

typedef struct Av1gpuContext Av1gpuContext;

typedef struct Av1gpuSettings {
    int apply_grain;      /* 1 (défaut) : film grain appliqué aux images rendues */
    int operating_point;  /* 0..31, comme dav1d */
    int all_layers;       /* comme dav1d (défaut 0 : couche la plus haute seulement) */
    int verbose;          /* 1 : GPU choisi, causes des replis CPU */
    /* tests : 1 = toutes les trames sur le CPU (repli forcé), n > 1 = une trame sur n */
    int force_cpu_every;
} Av1gpuSettings;

typedef struct Av1gpuStats {
    long frames;          /* trames décodées (y compris non affichées) */
    long gpu_frames;      /* reconstruites par le GPU */
    long cpu_frames;      /* reconstruites par le CPU (repli) */
    long cpu_why[8];      /* cause du repli : 0 autre, 1 inter-intra, 2 OBMC, 3 warp,
                             4 mise à l'échelle, 5 intra en tampon, 6 superres, 7 IntraBC */
    double gpu_ms;        /* temps GPU cumulé */
    double readback_ms;   /* recopie des images du GPU vers dav1d (CPU) */
} Av1gpuStats;

void av1gpu_default_settings(Av1gpuSettings *s);
/* 0 si réussi ; échoue sans GPU Vulkan 1.1 avec storageBuffer16BitAccess */
int  av1gpu_open(Av1gpuContext **c_out, const Av1gpuSettings *s);
/* comme dav1d_send_data : 0, DAV1D_ERR(EAGAIN) (récupérer des images d'abord), ou erreur */
int  av1gpu_send_data(Av1gpuContext *c, Dav1dData *in);
/* comme dav1d_get_picture : 0, DAV1D_ERR(EAGAIN) (envoyer plus de données), ou erreur.
 * Après la fin des données, appeler jusqu'à EAGAIN pour vider le décodeur. */
int  av1gpu_get_picture(Av1gpuContext *c, Dav1dPicture *out);
void av1gpu_flush(Av1gpuContext *c);
void av1gpu_close(Av1gpuContext **c);
const Av1gpuStats *av1gpu_stats(const Av1gpuContext *c);
/* nom du GPU utilisé */
const char *av1gpu_device_name(const Av1gpuContext *c);

#endif
