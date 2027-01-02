/* av1gpu — reconstruction d'une trame sur le GPU à partir des opérations
 * enregistrées par le pont (av1_pass1.h).
 *
 * Planification : chaque opération reçoit un « niveau » = 1 + le plus haut
 * niveau des pixels qu'elle lit (voisins de prédiction, luma de CFL, son
 * propre bloc pour le résidu). Les opérations d'un même niveau sont
 * indépendantes : le GPU les exécute ensemble, niveau après niveau. */
#ifndef AV1GPU_AV1_RECON_H
#define AV1GPU_AV1_RECON_H

#include "av1_pass1.h"
#include "vk.h"

typedef struct Av1Recon Av1Recon;

Av1Recon *av1_recon_create(VkCtx *vk);
void av1_recon_destroy(Av1Recon *r);

/* Reconstruit la trame (image sans filtres). Retourne 0 si réussi.
 * Les pixels sont ensuite lus avec av1_recon_pixel(). */
int av1_recon_frame(Av1Recon *r, const Av1P1Frame *fr);

/* Coefficients sans copie : av1_recon_coef_alloc (opaque = r) s'installe avec
 * av1p1_set_coef_alloc ; le pont écrit alors dans des tampons Vulkan. Juste avant
 * av1_recon_frame, le consommateur passe les tampons de l'élément (Av1P1Bufs) :
 * la trame garde ceux du pont (coefficients, déblocage, niveaux, CDEF) le temps
 * du GPU et l'élément reçoit en échange des tampons libres. À n'utiliser que si le pont ne réécrit pas ce
 * tampon avant de le récupérer par av1p1_swap_buffers (mode file). */
void *av1_recon_coef_alloc(void *opaque, void *old, size_t old_bytes, size_t new_bytes);
void av1_recon_adopt(Av1Recon *r, Av1P1Bufs *b);

/* Oublie la référence enregistrée pour cette image dav1d (trame non reconstruite par le GPU) */
void av1_recon_invalidate(Av1Recon *r, const void *key);

/* Pixel (x, y) du plan p de la dernière trame reconstruite */
const uint16_t *av1_recon_row(const Av1Recon *r, int plane, int y);
/* Mode asynchrone : av1_recon_frame() soumet le travail GPU et rend la main ;
 * av1_recon_sync() attend la fin (à appeler avant de lire les pixels) et
 * renvoie le temps GPU (µs). La trame suivante attend d'elle-même la précédente. */
void av1_recon_set_async(Av1Recon *r, int on);
/* Affichage dans l'ordre de dav1d : l'image de clé key (data[0] de la Dav1dPicture
 * rendue par dav1d_get_picture) est convertie en I420 8 bits depuis l'atlas GPU.
 * Renvoie 0 si fait, 1 si l'image n'est pas dans l'atlas. Synchrone. */
int av1_recon_present(Av1Recon *r, const void *key, int width, int height, int layout, int hbd,
                      const Dav1dFilmGrainData *fg, int identity);   /* fg : grain à ajouter, ou NULL */
/* Grain de film sur les pixels rendus par av1_recon_frame (pixel, row, out8) ; les
 * références n'en reçoivent jamais. Désactivé par défaut (comparaison avec dav1d). */
void av1_recon_set_grain(Av1Recon *r, int on);
const uint8_t *av1_recon_present_buf(const Av1Recon *r, int *w, int *h);
/* Sortie d'affichage : le GPU produit aussi l'image en I420 8 bits tassé (Y W*H,
 * puis U et V W/2*H/2, W et H rendus pairs). Sans keep_full, l'image complète
 * n'est plus relue (av1_recon_pixel/row deviennent invalides). */
void av1_recon_set_out8(Av1Recon *r, int on, int keep_full);
/* Les pixels ne sont lus par personne (mesure de vitesse) : l'image finale reste
 * en VRAM, seule la référence de l'atlas est gardée. */
void av1_recon_set_discard(Av1Recon *r, int on);
/* Mesure AV1GPU_CLOCK (horloge des shaders) : sommes par phase en unités de
 * 16 cycles, nombre de trames lues ; 0 si inactive. */
long av1_recon_clock(const Av1Recon *r, double out[64]);
const uint8_t *av1_recon_out8(const Av1Recon *r, int *w, int *h);
double av1_recon_sync(Av1Recon *r);
uint32_t av1_recon_pixel(const Av1Recon *r, int plane, int x, int y);

/* Statistiques de la dernière trame */
typedef struct Av1ReconStats {
    int n_levels;          /* vagues */
    int max_width;         /* opérations dans la plus large vague */
    double gpu_us;         /* temps GPU */
    double plan_us;        /* temps de planification (CPU) */
    int refs_gpu, refs_up; /* références retrouvées sur le GPU / envoyées depuis dav1d */
} Av1ReconStats;
const Av1ReconStats *av1_recon_stats(const Av1Recon *r);

#endif
