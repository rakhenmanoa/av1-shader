#include <stddef.h>
/* av1gpu — reconstruction d'une trame sur le GPU (planification par vagues) */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>

#include "av1_recon.h"
#include "recon_pred_spv.h"
#include "recon_resid_spv.h"
#include "recon_mc_spv.h"
#include "recon_comp_spv.h"
#include "recon_lf_spv.h"
#include "recon_cdef_spv.h"
#include "recon_copy_spv.h"
#include "recon_lr_spv.h"
#include "recon_refcopy_spv.h"
#include "recon_resize_spv.h"
#include "recon_grain_spv.h"
#include "av1_grain.h"
#include "recon_out8_spv.h"
#include "recon_fused_spv.h"
#include "recon_inter_spv.h"
#include "recon_fused_g_spv.h"
#include "recon_inter_g_spv.h"
#include "recon_fused_clk_spv.h"
#include "recon_fused_trc_spv.h"
#include "recon_lfm_spv.h"
#include "recon_cdefm_spv.h"

#define NSLOT 10

/* tampons propres à une trame ; deux jeux pour avoir deux trames en vol sur le GPU */
/* tranches de brouillon T (mode global) : 1024 pour le fusionné + 1024 pour l'inter. Un workgroupe prend la
 * tranche (identifiant & 1023) : sûr tant que moins de 1024 workgroupes d'un même dispatch tournent en même
 * temps, ce que le matériel (démarrage dans l'ordre, une vingtaine de résidents) garantit ; un émulateur
 * logiciel qui lance des blocs d'identifiants éloignés (lavapipe) peut, lui, entrer en collision. */
#define GT_SLOTS 2048
#define GT_ENTS 4160

typedef struct FrameSet {
    VkBuf bops, bext, bpool, bpix, bac, bcoef, bref, bmask, blf, blev, bcdef, bpix2, blr, bpix3, bsr, bsrd, bgrain, bgtab, bup, bout8;
    int have_bup, have_bufs;
    VkBuf *bfin;              /* tampon de la trame finale : bpix, ou bpix2 après le CDEF */
    VkBuf *abuf[4];           /* tampons prêtés par le pont (coefficients, déblocage, niveaux, CDEF), gardés le temps du GPU */
    VkBuf bdbg;               /* mesure AV1GPU_CLOCK */
    int clk_pending;
    int o8_w, o8_h;
    int grain;                /* les pixels à lire sont dans bgrain */
    int poff[3], pst[3];      /* géométrie de bfin (la taille peut changer d'une trame en vol à l'autre) */
} FrameSet;

struct Av1Recon {
    FrameSet fs[VK_SLOTS], *F, *rd;   /* F : trame en préparation ; rd : trame lisible */
    int cur;                          /* emplacement de la prochaine trame */
    int16_t *map_buf[3];             /* cartes de niveaux, réutilisées */
    size_t map_cap[3];
    int pq[VK_SLOTS], npq;            /* emplacements soumis, pas encore attendus (ordre) */
    VkCtx *vk;
    VkPipe pred, resid, mc, comp, lf, lfm, cdef, cdefm, copy, copy2, copyup, refcopy, refback, resize, resized, grain, lr, out8, fused, inter, fusedclk, fusedtrc;
    int clk;                    /* mesure AV1GPU_CLOCK : cycles par phase (shader fusionné avec horloge) */
    double clk_acc[64]; long clk_frames;
    int split_inter;            /* MC et composées dans recon_inter (pipeline léger) */
    int fuse;                   /* un dispatch par niveau (recon_fused) */
    int trc;                    /* AV1GPU_TRACE : variante du shader fusionné qui relève un bloc */
    int want_out8, keep_full;
    int discard;                /* personne ne lit les pixels : pas de relecture de l'image finale */   /* sortie 8 bits pour l'affichage ; garder aussi l'image complète */
    /* références gardées par le GPU : atlas de NSLOT trames (plans serrés) */
    VkBuf atlas;
    VkBuf scr;                /* brouillon T des workgroupes en mémoire globale (Adreno) */
    int gt;                   /* 1 : variante « T global » (Qualcomm, ou AV1GPU_GLOBAL_T=1) */
    int atlas_ok, a_w, a_h, a_lay;     /* taille maximale et format de la séquence */
    size_t refsz;
    int grain_on;
    VkBuf pgrain, pgtab;              /* image à afficher avec son grain, et tables */
    VkBuf bpres;                      /* image à afficher, I420 8 bits */
    int pres_w, pres_h, pres_ok;
    struct { const void *key; unsigned long stamp; int valid, w, h; } slot[NSLOT];
    unsigned long clock;
    int nplanes;
    int pw[3], ph[3];         /* taille des plans (alignée sur 128) */
    int pst[3];               /* pas, en pixels */
    int poff[3];              /* début de chaque plan dans le tampon de pixels */
    Av1ReconStats st;
    /* tampons de coefficients écrits directement par le pont (av1p1_set_coef_alloc) */
#define NCPOOL 320           /* 4 par élément de file, par fil du pont et par trame en vol */
    VkBuf cpool[NCPOOL];
    pthread_mutex_t cpool_mtx;
    Av1P1Bufs *adopt;
};

typedef struct PC {
    int32_t i[18];
} PC;

static double now_us(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}

/* Plans serrés d'une image w x h dans un emplacement de l'atlas : début et largeur de
 * chaque plan ; rend la taille occupée (pixels). Chaque emplacement a la taille de son image. */
static size_t atlas_planes(int w, int h, int nplanes, int layout, size_t off[3], size_t cw[3])
{
    const int ssh = layout != DAV1D_PIXEL_LAYOUT_I444, ssv = layout == DAV1D_PIXEL_LAYOUT_I420;
    size_t n = 4;
    for (int p = 0; p < nplanes; p++) {
        off[p] = n;
        cw[p] = p ? (size_t)(w + ssh) >> ssh : (size_t)w;
        n += cw[p] * (p ? (size_t)(h + ssv) >> ssv : (size_t)h);
    }
    return n;
}

Av1Recon *av1_recon_create(VkCtx *vk)
{
    Av1Recon *r = calloc(1, sizeof(*r));
    if (r) r->F = r->rd = &r->fs[0];
    if (r) pthread_mutex_init(&r->cpool_mtx, NULL);
    if (!r) return NULL;
    r->vk = vk;
    if (!vk->has_s16) {
        fprintf(stderr, "av1_recon : le GPU ne gère pas storageBuffer16BitAccess (pixels 16 bits)\n");
        free(r);
        return NULL;
    }
    /* Adreno (Qualcomm) : la mémoire partagée > 4 Ko de Turnip superpose des workgroupes ; le brouillon T
     * va en mémoire globale. AV1GPU_GLOBAL_T=0|1 force le choix (mesures, autres GPU). */
    {
        const char *e = getenv("AV1GPU_GLOBAL_T");
        r->gt = e ? atoi(e) != 0 : vk->props.vendorID == 0x5143;
        if (r->gt && getenv("AV1GPU_TRACE")) r->gt = 0;   /* la trace n'existe qu'en mémoire partagée */
    }
    const uint32_t *fused_spv = r->gt ? recon_fused_g_spv : recon_fused_spv;
    const size_t fused_bytes = r->gt ? sizeof(recon_fused_g_spv) : sizeof(recon_fused_spv);
    const uint32_t *inter_spv = r->gt ? recon_inter_g_spv : recon_inter_spv;
    const size_t inter_bytes = r->gt ? sizeof(recon_inter_g_spv) : sizeof(recon_inter_spv);
    if (vk_pipe_create(vk, &r->pred, recon_pred_spv, sizeof(recon_pred_spv), 4, 48) ||
        vk_pipe_create(vk, &r->resid, recon_resid_spv, sizeof(recon_resid_spv), 3, 48) ||
        vk_pipe_create(vk, &r->mc, recon_mc_spv, sizeof(recon_mc_spv), 4, 48) ||
        vk_pipe_create(vk, &r->comp, recon_comp_spv, sizeof(recon_comp_spv), 6, 48) ||
        vk_pipe_create(vk, &r->lf, recon_lf_spv, sizeof(recon_lf_spv), 3, 48) ||
        vk_pipe_create(vk, &r->lfm, recon_lfm_spv, sizeof(recon_lfm_spv), 3, 72) ||
        vk_pipe_create(vk, &r->cdef, recon_cdef_spv, sizeof(recon_cdef_spv), 3, 48) ||
        vk_pipe_create(vk, &r->cdefm, recon_cdefm_spv, sizeof(recon_cdefm_spv), 3, 72) ||
        vk_pipe_create(vk, &r->copy, recon_copy_spv, sizeof(recon_copy_spv), 2, 12) ||
        vk_pipe_create(vk, &r->copy2, recon_copy_spv, sizeof(recon_copy_spv), 2, 12) ||
        vk_pipe_create(vk, &r->copyup, recon_copy_spv, sizeof(recon_copy_spv), 2, 12) ||
        vk_pipe_create(vk, &r->refcopy, recon_refcopy_spv, sizeof(recon_refcopy_spv), 2, 24) ||
        vk_pipe_create(vk, &r->refback, recon_refcopy_spv, sizeof(recon_refcopy_spv), 2, 24) ||
        vk_pipe_create(vk, &r->resize, recon_resize_spv, sizeof(recon_resize_spv), 2, 40) ||
        vk_pipe_create(vk, &r->grain, recon_grain_spv, sizeof(recon_grain_spv), 3, 12) ||
        vk_pipe_create(vk, &r->resized, recon_resize_spv, sizeof(recon_resize_spv), 2, 40) ||
        vk_pipe_create(vk, &r->lr, recon_lr_spv, sizeof(recon_lr_spv), 4, 48) ||
        vk_pipe_create(vk, &r->out8, recon_out8_spv, sizeof(recon_out8_spv), 2, 48) ||
        vk_pipe_create(vk, &r->fused, fused_spv, fused_bytes, r->gt ? 10 : 8, 72) ||
        vk_pipe_create(vk, &r->inter, inter_spv, inter_bytes, r->gt ? 10 : 8, 72) ||
        (getenv("AV1GPU_CLOCK") && vk->has_clock &&
         (r->clk = 1, vk_pipe_create(vk, &r->fusedclk, recon_fused_clk_spv, sizeof(recon_fused_clk_spv), 9, 72))) ||
        (getenv("AV1GPU_TRACE") &&
         (r->trc = 1, vk_pipe_create(vk, &r->fusedtrc, recon_fused_trc_spv, sizeof(recon_fused_trc_spv), 9, 72)))) {
        free(r);
        return NULL;
    }
    if (r->gt) {
        if (vk_buf_create(vk, &r->scr, (VkDeviceSize)GT_SLOTS * GT_ENTS * 4)) { free(r); return NULL; }
        r->scr.persist = 1; r->scr.no_up = 1; r->scr.no_down = 1;
    }
    return r;
}

static void free_bufs1(Av1Recon *r)
{
    if (!r->F->have_bufs) return;
    vk_buf_destroy(r->vk, &r->F->bops);
    vk_buf_destroy(r->vk, &r->F->bext);
    vk_buf_destroy(r->vk, &r->F->blev);
    vk_buf_destroy(r->vk, &r->F->bout8);
    vk_buf_destroy(r->vk, &r->F->bdbg);
    vk_buf_destroy(r->vk, &r->F->bpool);
    vk_buf_destroy(r->vk, &r->F->bpix);
    vk_buf_destroy(r->vk, &r->F->bac);
    vk_buf_destroy(r->vk, &r->F->bcoef);
    vk_buf_destroy(r->vk, &r->F->bmask);
    vk_buf_destroy(r->vk, &r->F->blf);
    vk_buf_destroy(r->vk, &r->F->bcdef);
    vk_buf_destroy(r->vk, &r->F->bpix2);
    vk_buf_destroy(r->vk, &r->F->blr);
    vk_buf_destroy(r->vk, &r->F->bpix3);
    vk_buf_destroy(r->vk, &r->F->bsr);
    vk_buf_destroy(r->vk, &r->F->bsrd);
    vk_buf_destroy(r->vk, &r->F->bgrain);
    vk_buf_destroy(r->vk, &r->F->bgtab);
    r->F->have_bufs = 0;
    if (r->F->have_bup) { vk_buf_destroy(r->vk, &r->F->bup); r->F->have_bup = 0; }
}

static void free_bufs(Av1Recon *r)
{
    for (int s = 0; s < VK_SLOTS; s++) {
        r->F = &r->fs[s];
        free_bufs1(r);
        }
    r->F = &r->fs[0];
}

static int cpool_find(Av1Recon *r, const void *p)
{
    for (int k = 0; k < NCPOOL; k++) if (r->cpool[k].buf && r->cpool[k].map == p) return k;
    return -1;
}

/* Appelé par le fil du pont : le tampon « old » lui appartient (ni en vol, ni dans la file) */
void *av1_recon_coef_alloc(void *opaque, void *old, size_t old_bytes, size_t new_bytes)
{
    Av1Recon *r = opaque;
    pthread_mutex_lock(&r->cpool_mtx);
    int k = 0;
    while (k < NCPOOL && r->cpool[k].buf) k++;
    void *res = NULL;
    if (k < NCPOOL && !vk_buf_create(r->vk, &r->cpool[k], new_bytes)) {
        r->cpool[k].no_down = 1;
        res = r->cpool[k].map;
        const int o = old ? cpool_find(r, old) : -1;
        if (old && old_bytes) memcpy(res, old, old_bytes);
        if (o >= 0) vk_buf_destroy(r->vk, &r->cpool[o]);
        else free(old);   /* tampon venu de realloc (avant l'installation du crochet) */
    } else if (k < NCPOOL) {
        memset(&r->cpool[k], 0, sizeof r->cpool[k]);
    }
    pthread_mutex_unlock(&r->cpool_mtx);
    if (!res) {   /* plus de place : mémoire ordinaire (la trame sera copiée) */
        res = malloc(new_bytes);
        if (res && old && old_bytes) memcpy(res, old, old_bytes);
        pthread_mutex_lock(&r->cpool_mtx);
        const int o = old ? cpool_find(r, old) : -1;
        if (o >= 0) vk_buf_destroy(r->vk, &r->cpool[o]); else free(old);
        pthread_mutex_unlock(&r->cpool_mtx);
    }
    return res;
}

void av1_recon_adopt(Av1Recon *r, Av1P1Bufs *b)
{
    r->adopt = b;
}

void av1_recon_destroy(Av1Recon *r)
{
    if (!r) return;
    vk_finish(r->vk);
    free_bufs(r);
    for (int k = 0; k < NCPOOL; k++) vk_buf_destroy(r->vk, &r->cpool[k]);
    pthread_mutex_destroy(&r->cpool_mtx);
    for (int p = 0; p < 3; p++) free(r->map_buf[p]);
    if (r->atlas_ok) vk_buf_destroy(r->vk, &r->atlas);
    vk_pipe_destroy(r->vk, &r->copyup);
    vk_pipe_destroy(r->vk, &r->refcopy);
    vk_pipe_destroy(r->vk, &r->resize);
    vk_pipe_destroy(r->vk, &r->resized);
    vk_pipe_destroy(r->vk, &r->grain);
    vk_pipe_destroy(r->vk, &r->refback);
    vk_pipe_destroy(r->vk, &r->pred);
    vk_pipe_destroy(r->vk, &r->resid);
    vk_pipe_destroy(r->vk, &r->mc);
    vk_pipe_destroy(r->vk, &r->comp);
    vk_pipe_destroy(r->vk, &r->lf);
    vk_pipe_destroy(r->vk, &r->lfm);
    vk_pipe_destroy(r->vk, &r->cdef);
    vk_pipe_destroy(r->vk, &r->cdefm);
    vk_pipe_destroy(r->vk, &r->copy);
    vk_pipe_destroy(r->vk, &r->copy2);
    vk_pipe_destroy(r->vk, &r->out8);
    vk_pipe_destroy(r->vk, &r->fused);
    vk_pipe_destroy(r->vk, &r->inter);
    if (r->gt) vk_buf_destroy(r->vk, &r->scr);
    if (r->clk) vk_pipe_destroy(r->vk, &r->fusedclk);
    if (r->trc) vk_pipe_destroy(r->vk, &r->fusedtrc);
    vk_buf_destroy(r->vk, &r->bpres);
    vk_buf_destroy(r->vk, &r->pgrain);
    vk_buf_destroy(r->vk, &r->pgtab);
    vk_pipe_destroy(r->vk, &r->lr);
    free(r);
}

const Av1ReconStats *av1_recon_stats(const Av1Recon *r) { return &r->st; }

void av1_recon_invalidate(Av1Recon *r, const void *key)
{
    for (int i = 0; i < NSLOT; i++)
        if (r->slot[i].valid && r->slot[i].key == key) r->slot[i].valid = 0;
}

/* l'emplacement k contient-il une image que dav1d garde encore comme référence ? */
static int slot_live(const Av1Recon *r, const Av1P1Frame *fr, int k)
{
    if (!r->slot[k].valid) return 0;
    for (int i = 0; i < 8; i++)
        if (fr->live[i] && fr->live[i] == r->slot[k].key) return 1;
    return 0;
}

void av1_recon_set_async(Av1Recon *r, int on) { r->vk->async = on; }

void av1_recon_set_grain(Av1Recon *r, int on) { r->grain_on = on; }

/* Étapes « grain » : emplacement de l'atlas (début base, plans tpoff, pas tpcw) -> out
 * (plans doff, pas dst). Rend le nombre d'étapes écrites, -1 si échec. */
static int grain_steps(Av1Recon *r, const Dav1dFilmGrainData *fg, int w, int h, int layout, int hbd, int identity,
                       size_t base, const size_t tpoff[3], const size_t tpcw[3],
                       VkBuf *tab, VkBuf *out, const int doff[3], const int dst[3], VkStep *st, PC *pc)
{
    VkCtx *vk = r->vk;
    const int bpc = 8 + 2 * hbd, np = layout == DAV1D_PIXEL_LAYOUT_I400 ? 1 : 3;
    const int ssh = layout != DAV1D_PIXEL_LAYOUT_I444, ssv = layout == DAV1D_PIXEL_LAYOUT_I420;
    if (vk_buf_reserve(vk, tab, av1_grain_size(w, h, bpc) * 4)) return -1;
    tab->no_down = 1;
    int32_t *t = tab->map;
    av1_grain_fill(t, fg, w, h, bpc, layout, identity);
    for (int p = 0; p < np; p++) {
        t[GR_SRC_OFF + p] = (int32_t)(base + tpoff[p]); t[GR_SRC_ST + p] = (int32_t)tpcw[p];
        t[GR_DST_OFF + p] = doff[p]; t[GR_DST_ST + p] = dst[p];
    }
    VkBuf *b[3] = { &r->atlas, tab, out };
    vk_pipe_bind(vk, &r->grain, b);
    for (int p = 0; p < np; p++) {
        const int cw = p ? (w + ssh) >> ssh : w, ch = p ? (h + ssv) >> ssv : h;
        pc[p] = (PC){ { p, cw, ch } };
        st[p] = (VkStep){ &r->grain, &pc[p], (uint32_t)(cw + 255) / 256, (uint32_t)(ch < 512 ? ch : 512), 1 };
        st[p].nobar = p > 0;
    }
    return np;
}

/* Image de l'atlas (clé = data[0] de l'image dav1d) convertie en I420 8 bits pour
 * l'affichage, sur le dernier emplacement Vulkan ; synchrone. 0 si fait, 1 si absente. */
int av1_recon_present(Av1Recon *r, const void *key, int width, int height, int layout, int hbd,
                      const Dav1dFilmGrainData *fg, int identity)
{
    VkCtx *vk = r->vk;
    int s = -1;
    for (int k = 0; k < NSLOT; k++)
        if (r->slot[k].valid && r->slot[k].key == key) s = k;
    if (s < 0 || !r->atlas_ok) return 1;
    const int W = width & ~1, H = height & ~1;
    const size_t words = ((size_t)W * H * 3 / 2 + 3) / 4;
    if (vk_buf_reserve(vk, &r->bpres, words * 4)) return 1;
    r->bpres.no_up = 1;
    r->bpres.no_down = 0;
    const int saved = vk->slot, sasync = vk->async;
    vk->slot = VK_SLOTS - 1;
    vk->async = 0;
    const int flags = (hbd ? 2 : 0) | (layout == DAV1D_PIXEL_LAYOUT_I400 ? 16 : 0) |
                      (layout != DAV1D_PIXEL_LAYOUT_I444 ? 32 : 0) | (layout == DAV1D_PIXEL_LAYOUT_I420 ? 64 : 0);
    const size_t base = (size_t)s * r->refsz;
    size_t tpoff[3] = { 0 }, tpcw[3] = { 0 };
    atlas_planes(r->slot[s].w, r->slot[s].h, r->nplanes, layout, tpoff, tpcw);
    VkStep st[4];
    PC pcs[4];
    int ns = 0;
    VkBuf *src = &r->atlas;
    size_t sbase = base;
    if (fg && av1_grain_needed(fg)) {       /* même disposition que l'atlas, à partir de 0 */
        int doff[3], dst[3];
        for (int p = 0; p < 3; p++) { doff[p] = (int)tpoff[p]; dst[p] = (int)tpcw[p]; }
        if (!vk_buf_reserve(vk, &r->pgrain, r->refsz * 2)) {
            r->pgrain.no_up = r->pgrain.no_down = 1;
            ns = grain_steps(r, fg, r->slot[s].w, r->slot[s].h, layout, hbd, identity, base, tpoff, tpcw,
                             &r->pgtab, &r->pgrain, doff, dst, st, pcs);
            if (ns > 0) { src = &r->pgrain; sbase = 0; } else ns = 0;
        }
    }
    VkBuf *bo[2] = { src, &r->bpres };
    vk_pipe_bind(vk, &r->out8, bo);
    pcs[ns] = (PC){ { W, H, W / 2, H / 2,
                (int32_t)(sbase + tpoff[0]), (int32_t)(sbase + tpoff[1]), (int32_t)(sbase + tpoff[2]),
                (int32_t)tpcw[0], (int32_t)tpcw[1], (int32_t)tpcw[2], flags, (int32_t)words } };
    st[ns] = (VkStep){ &r->out8, &pcs[ns], 1024, 1, 1 };
    const double us = vk_run_steps(vk, st, (size_t)ns + 1);
    vk->slot = saved;
    vk->async = sasync;
    if (us < 0) return 1;
    r->pres_w = W; r->pres_h = H; r->pres_ok = 1;
    return 0;
}

const uint8_t *av1_recon_present_buf(const Av1Recon *r, int *w, int *h)
{
    if (!r->pres_ok) return NULL;
    *w = r->pres_w; *h = r->pres_h;
    return r->bpres.map;
}
void av1_recon_set_out8(Av1Recon *r, int on, int keep_full) { r->want_out8 = on; r->keep_full = keep_full; }
void av1_recon_set_discard(Av1Recon *r, int on) { r->discard = on; }
const uint8_t *av1_recon_out8(const Av1Recon *r, int *w, int *h)
{
    if (!r->want_out8 || !r->rd->bout8.map) return NULL;
    *w = r->rd->o8_w; *h = r->rd->o8_h;
    return r->rd->bout8.map;
}
double av1_recon_sync(Av1Recon *r)
{
    if (!r->npq) return 0;
    const int s = r->pq[0];
    for (int i = 1; i < r->npq; i++) r->pq[i - 1] = r->pq[i];
    r->npq--;
    r->rd = &r->fs[s];
    return vk_wait_slot(r->vk, s);
}

/* mesure AV1GPU_CLOCK : sommes (unités de 16 cycles) et nombre de trames ; 0 si inactive */
long av1_recon_clock(const Av1Recon *r, double out[64])
{
    if (!r->clk) return 0;
    memcpy(out, r->clk_acc, sizeof(r->clk_acc));
    return r->clk_frames;
}

uint32_t av1_recon_pixel(const Av1Recon *r, int plane, int x, int y)
{
    const uint16_t *p = (r->rd->grain ? &r->rd->bgrain : r->rd->bfin ? r->rd->bfin : &r->rd->bpix)->map;
    return p[r->rd->poff[plane] + (size_t)y * r->rd->pst[plane] + x];
}

const uint16_t *av1_recon_row(const Av1Recon *r, int plane, int y)
{
    const uint16_t *p = (r->rd->grain ? &r->rd->bgrain : r->rd->bfin ? r->rd->bfin : &r->rd->bpix)->map;
    return p + r->rd->poff[plane] + (size_t)y * r->rd->pst[plane];
}

/* ---- niveaux -------------------------------------------------------------- */

typedef struct Map {
    int16_t *v;   /* signé : le maximum 16 bits signé existe en SSE2 */
    int cw, ch;   /* en cellules de 4x4 pixels */
} Map;

/* rectangle en cellules de 4x4, déjà limité à la carte */
typedef struct Cells { uint16_t x0, y0, x1, y1; } Cells;

static Cells cells(const Map *m, int x0, int y0, int x1, int y1)
{
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    int cx1 = (x1 + 3) >> 2, cy1 = (y1 + 3) >> 2;
    if (cx1 > m->cw) cx1 = m->cw;
    if (cy1 > m->ch) cy1 = m->ch;
    return (Cells){ (uint16_t)(x0 >> 2), (uint16_t)(y0 >> 2), (uint16_t)cx1, (uint16_t)cy1 };
}

static inline int map_max(const Map *m, Cells c)
{
    int16_t r = 0;
    for (int y = c.y0; y < c.y1; y++) {
        const int16_t *row = m->v + (size_t)y * m->cw;
        for (int x = c.x0; x < c.x1; x++) r = row[x] > r ? row[x] : r;
    }
    return r;
}
static inline void map_set(Map *m, Cells c, int v)
{
    const int16_t vv = (int16_t)v;
    for (int y = c.y0; y < c.y1; y++) {
        int16_t *row = m->v + (size_t)y * m->cw;
        for (int x = c.x0; x < c.x1; x++) row[x] = vv;
    }
}
/* relève à v les cellules plus basses */
static inline void map_raise(Map *m, Cells c, int v)
{
    const int16_t vv = (int16_t)v;
    for (int y = c.y0; y < c.y1; y++) {
        int16_t *row = m->v + (size_t)y * m->cw;
        for (int x = c.x0; x < c.x1; x++) row[x] = row[x] > vv ? row[x] : vv;
    }
}

/* classe d'exécution : 0 prédictions (une invocation), 1 compensation,
 * 2 résidus, 3 prédiction composée */
#define NCLS 5   /* prédictions, MC, résidus, composées, résidus joints à leur prédiction */
static int op_class(int kind)
{
    return kind == AV1_OP_RESID ? 2 : kind == AV1_OP_MC ? 1 : kind == AV1_OP_COMP ? 3 : 0;
}

/* Pixels de bord réellement utilisés par une prédiction intra (mêmes règles que
 * build_edges du shader et av1_intra_prediction_edges de dav1d) : rectangles
 * dans le plan ; rend leur nombre (2 au plus : colonne de gauche, ligne du haut). */
typedef struct Rect { int x0, y0, x1, y1; } Rect;
static int intra_reads(const Av1Op *o, int exact, Rect q[2])
{
    static const uint8_t needs[14] = { 3, 2, 1, 1, 2, 0, 14, 7, 21, 3, 3, 3, 7, 7 };
    const int hl = o->flags & AV1_OPF_LEFT, ht = o->flags & AV1_OPF_TOP;
    int n = 0;
    if (!exact) {
        if (ht) q[n++] = (Rect){ o->x - 1, o->y - 1, o->x + 2 * o->w, o->y };
        if (hl) q[n++] = (Rect){ o->x - 1, o->y, o->x, o->y + 2 * o->h };
        return n;
    }
    const int need = needs[o->mode], mn = o->w < o->h ? o->w : o->h;
    const int nl = need & 1, nt = need & 2, tl = need & 4;
    if (hl && (nl || (nt && !ht) || (tl && !ht)))
        q[n++] = (Rect){ o->x - 1, o->y, o->x,
                         o->y + (nl ? o->h : 1) + (nl && (need & 16) && (o->flags & AV1_OPF_BL) ? mn : 0) };
    if (ht && (nt || (nl && !hl) || tl))
        q[n++] = (Rect){ o->x - (tl && hl ? 1 : 0), o->y - 1,
                         o->x + (nt ? o->w : 1) + (nt && (need & 8) && (o->flags & AV1_OPF_TR) ? mn : 0), o->y };
    return n;
}

/* source d'une copie IntraBC (dans l'image courante), marge du filtre bilinéaire comprise */
static Rect ibc_read(const Av1Op *o)
{
    return (Rect){ o->b, o->flags, o->b + o->w + (o->angle != 0), o->flags + o->h + (o->a != 0) };
}

/* charge approchée d'une opération pour le remplissage des niveaux (pixels équivalents MC) */
static int op_load(const Av1Op *o)
{
    const int px = o->w * o->h;
    return 256 + (o->kind == AV1_OP_COMP ? 5 * px / 2 : o->kind == AV1_OP_RESID ? 2 * px : px);
}

/* Dépendances d'une opération, résumées une fois pour les deux passes (32 octets au lieu de 128) */
typedef struct Dep {
    uint8_t plane, nq, rplane;   /* plan écrit, nombre de zones lues, plan lu */
    uint8_t wr;                  /* écrit dans l'image (pas CFL_AC) */
    int32_t aux;                 /* opération dont elle dépend par numéro, ou -1 */
    Cells w, q[3];               /* zone écrite, zones lues */
} Dep;

static Dep op_dep(const Av1Op *o, const Map maps[3], int exact)
{
    const Map *m = &maps[o->plane];
    Dep d = { .plane = (uint8_t)o->plane, .rplane = (uint8_t)o->plane, .wr = o->kind != AV1_OP_CFL_AC, .aux = -1 };
    d.w = cells(m, o->x, o->y, o->x + o->w, o->y + o->h);
    switch (o->kind) {
    case AV1_OP_INTRA:
    case AV1_OP_CFL_PRED: {
        Rect q[2];
        d.nq = (uint8_t)intra_reads(o, exact, q);
        for (int k = 0; k < d.nq; k++) d.q[k] = cells(m, q[k].x0, q[k].y0, q[k].x1, q[k].y1);
        if (o->kind == AV1_OP_CFL_PRED) d.aux = o->aux2;
        else if (o->aux1) d.q[d.nq++] = d.w;     /* inter-intra : se mélange à la prédiction inter */
        break;
    }
    case AV1_OP_CFL_AC: {
        const int vw = (o->w - 4 * o->a) << (o->flags & 1);
        const int vh = (o->h - 4 * o->b) << ((o->flags >> 1) & 1);
        d.nq = 1; d.rplane = 0;
        d.q[0] = cells(&maps[0], o->mode, o->angle, o->mode + vw, o->angle + vh);
        break;
    }
    case AV1_OP_RESID:
        d.nq = 1; d.q[0] = d.w;
        break;
    case AV1_OP_MC:
        if (o->tile_w4 < 0) {    /* IntraBC */
            const Rect q = ibc_read(o);
            d.nq = 1; d.q[0] = cells(m, q.x0, q.y0, q.x1, q.y1);
        } else if (o->aux2) {    /* OBMC : se mélange à ce qui est déjà dans l'image */
            d.nq = 1; d.q[0] = d.w;
        }
        break;
    case AV1_OP_COMP:
        if (o->mode == 2 && o->tile_w4 == 1) d.aux = o->aux2;
        break;
    default:
        break;
    }
    return d;
}

int av1_recon_frame(Av1Recon *r, const Av1P1Frame *fr)
{
    VkCtx *vk = r->vk;
    /* emplacement de cette trame : ses tampons et descripteurs ne doivent plus être utilisés */
    const int myslot = r->cur;
    for (int i = 0; i < r->npq; i++)
        if (r->pq[i] == myslot) { for (int j = i + 1; j < r->npq; j++) r->pq[j - 1] = r->pq[j]; r->npq--; break; }
    vk->slot = myslot;
    vk_wait_slot(vk, myslot);
    r->F = &r->fs[myslot];
    if (r->trc && r->F->bdbg.map && r->F->clk_pending) {   /* trace de la trame précédente de cet emplacement */
        const uint32_t *d = r->F->bdbg.map;
        static int ntr;
        if (d[96] == 0x7ace7aceu && ntr < 4) {
            ntr++;
            fprintf(stderr, "TRACE %d : wg %u mode %u flags %u dst %u\n", ntr, d[0], d[1], d[2], d[3]);
            fprintf(stderr, "  E haut   : %u %u %u %u   E gauche : %u %u %u %u\n", d[4], d[5], d[6], d[7], d[8], d[9], d[10], d[11]);
            fprintf(stderr, "  pix haut : %u %u %u %u   pix gauche : %u %u %u %u\n", d[12], d[13], d[14], d[15], d[16], d[17], d[18], d[19]);
            fprintf(stderr, "  sommes : E haut %u, E gauche %u, pix haut %u, pix gauche %u\n", d[20], d[21], d[22], d[23]);
            fprintf(stderr, "  DC par invocation :");
            for (int i = 0; i < 64; i++) fprintf(stderr, " %u", d[32 + i]);
            fprintf(stderr, "\n");
            int n1 = 0, n2 = 0, only1 = 0, only2 = 0;
            fprintf(stderr, "  E[TL+1+i] vs source : i faux au 1er relevé :");
            for (int i = 0; i < 64; i++) {
                const uint32_t v = d[100 + i];
                if (v & 1) { n1++; if (n1 <= 40) fprintf(stderr, " %d(%u)", i, (v >> 8) & 0xff); }
                if (v & 2) n2++;
                if ((v & 1) && !(v & 2)) only1++;
                if (!(v & 1) && (v & 2)) only2++;
            }
            fprintf(stderr, "\n  faux au relevé 1 : %d, au relevé 2 (après attente) : %d ; corrigés entre-temps : %d, nouveaux : %d\n", n1, n2, only1, only2);
            {
                int bad_load = 0, bad_imm = 0, bad_sync = 0;
                fprintf(stderr, "  par lane (lu pix / E aussitôt / E après sync / pix direct) pour les lanes fausses :");
                int shown = 0;
                for (int i = 0; i < 64; i++) {
                    const uint32_t v = d[300 + i];
                    const uint32_t a = v & 0xff, b = (v >> 8) & 0xff, c = (v >> 16) & 0xff, e = v >> 24;
                    if (v == 0) continue;
                    if (e != a) bad_load++;
                    if (b != a) bad_imm++;
                    if (c != a) bad_sync++;
                    if (e != a || b != a || c != a) { if (shown++ < 6) fprintf(stderr, " [%d: %u/%u/%u/%u]", i, a, b, c, e); }
                }
                fprintf(stderr, "\n  lectures pix != pix direct plus tard : %d ; E aussitôt != lu : %d ; E après sync != lu : %d\n", bad_load, bad_imm, bad_sync);
            }
            {
                static const char *evn[] = { "?", "pred", "resid", "mc", "comp", "LECTURE bord E[TL+1]", "LECTURE directe pix" };
                const uint32_t cnt = d[200];
                fprintf(stderr, "  journal du pixel (x, y-1) : %u événements (ordre d'arrivée atomique)\n", cnt);
                for (uint32_t k = 0; k < cnt && k < 24; k++) {
                    const uint32_t e = d[204 + 2 * k], l = d[205 + 2 * k];
                    fprintf(stderr, "    #%u : %s valeur %u  (niveau base %u, wg %u)\n", k, (e >> 24) < 7 ? evn[e >> 24] : "?", e & 0xffff, l >> 12, l & 0xfff);
                }
            }
        }
        r->F->clk_pending = 0;
    }
    if (r->clk && r->F->bdbg.map && r->F->clk_pending) {   /* mesure de la trame précédente de cet emplacement */
        const uint32_t *d = r->F->bdbg.map;
        for (int i = 0; i < 64; i++) r->clk_acc[i] += d[i];
        r->clk_frames++;
        r->F->clk_pending = 0;
    }
    /* Tampons écrits par le pont directement en mémoire GPU (coefficients,
     * déblocage, niveaux, CDEF) : la trame les garde sans copie, et le pont
     * reçoit en échange ceux de la trame qui occupait cet emplacement (terminée). */
    VkBuf *cb = &r->F->bcoef, *lfb = &r->F->blf, *levb = &r->F->blev, *cdb = &r->F->bcdef;
    {
        static const int idx[4] = { 2, 5, 6, 4 };          /* indices dans Av1P1Bufs */
        static const size_t elem[4] = { 4, 4, 1, 4 };      /* unité de cap */
        const void *data[4] = { fr->coefs, fr->lf, fr->lflev, fr->cdef };
        VkBuf **dst[4] = { &cb, &lfb, &levb, &cdb };
        for (int a = 0; a < 4 && r->adopt; a++) {
            void **pp = &r->adopt->p[idx[a]];
            if (!data[a] || *pp != data[a]) continue;
            pthread_mutex_lock(&r->cpool_mtx);
            const int k = cpool_find(r, data[a]);
            pthread_mutex_unlock(&r->cpool_mtx);
            if (k < 0) continue;
            VkBuf *y = r->F->abuf[a];
            r->F->abuf[a] = *dst[a] = &r->cpool[k];
            *pp = y ? y->map : NULL;
            r->adopt->cap[idx[a]] = y ? (size_t)(y->cap / elem[a]) : 0;
        }
    }
    r->adopt = NULL;
    memset(&r->st, 0, sizeof(r->st));
    const double t0 = now_us();

    const int layout = fr->seq->layout;
    const int ssh = layout != DAV1D_PIXEL_LAYOUT_I444;
    const int ssv = layout == DAV1D_PIXEL_LAYOUT_I420;
    r->nplanes = layout == DAV1D_PIXEL_LAYOUT_I400 ? 1 : 3;
    const int Wp = (fr->width + 127) & ~127, Hp = (fr->height + 127) & ~127;
    size_t total = 0;
    for (int p = 0; p < 3; p++) {
        r->pw[p] = p && r->nplanes > 1 ? Wp >> ssh : Wp;
        r->ph[p] = p && r->nplanes > 1 ? Hp >> ssv : Hp;
        if (p >= r->nplanes) r->pw[p] = r->ph[p] = 0;
        r->pst[p] = r->pw[p];
        r->poff[p] = (int)total;
        total += (size_t)r->pw[p] * r->ph[p];
    }

    const int n = fr->n_ops;
    const Av1Op *ops = fr->ops;
    Map maps[3];
    for (int p = 0; p < 3; p++) {
        maps[p].cw = r->pw[p] >> 2;
        maps[p].ch = r->ph[p] >> 2;
        const size_t need = (size_t)maps[p].cw * maps[p].ch + 1;
        if (r->map_cap[p] < need) {
            free(r->map_buf[p]);
            r->map_buf[p] = malloc(need * 2);
            r->map_cap[p] = r->map_buf[p] ? need : 0;
        }
        maps[p].v = r->map_buf[p];
        memset(maps[p].v, 0, need * 2);
    }
    const double tq0 = now_us();
    int32_t *level = malloc((size_t)(n + 1) * 4);
    uint8_t *cls = malloc((size_t)n + 1);
    int32_t *partner = malloc((size_t)(n + 1) * 4);   /* prédiction <-> résidu joint */
    int last_on[3] = { -1, -1, -1 };                 /* dernière opération de chaque plan */
    r->fuse = !getenv("AV1GPU_NOFUSE");
    r->split_inter = !getenv("AV1GPU_NOSPLIT");
    const int join = r->fuse && !getenv("AV1GPU_NOJOIN");
    /* AV1GPU_EDGES=0 : bords intra supposés complets (ancien calcul) ;
     * AV1GPU_FILL : 0 = au plus tôt (défaut), n > 1 = charge minimale par niveau */
    static int exact = -1, fill_min = -1;
    if (exact < 0) { const char *e = getenv("AV1GPU_EDGES"); exact = !e || atoi(e); }
    if (fill_min < 0) {
        const char *e = getenv("AV1GPU_FILL");
        fill_min = e ? atoi(e) : 0;     /* mesuré plus lent sur RTX 2060 : 12 à 16 % en 1080p, 8 à 13 % en 4K */
    }
    int maxl = 0;
    Dep *dep = malloc((size_t)(n + 1) * sizeof(Dep));
    int32_t *oload = malloc((size_t)(n + 1) * 4);
    for (int i = 0; i < n; i++) {   /* classes ; résidus joints à leur prédiction */
        const Av1Op *o = &ops[i];
        cls[i] = (uint8_t)op_class(o->kind);
        partner[i] = -1;
        if (join && o->kind == AV1_OP_RESID && last_on[o->plane] >= 0) {
            /* résidu du bloc que la dernière opération de ce plan (une prédiction) vient
             * d'écrire : même workgroup, même niveau */
            const int qi = last_on[o->plane];
            const Av1Op *q = &ops[qi];
            if ((q->kind == AV1_OP_INTRA || q->kind == AV1_OP_CFL_PRED || q->kind == AV1_OP_PAL) &&
                cls[qi] == 0 && partner[qi] < 0 &&
                q->x == o->x && q->y == o->y && q->w == o->w && q->h == o->h &&
                o->w * o->h <= 1024) {   /* prédiction gardée dans T[3072..4095] du workgroup */
                cls[i] = 4;
                partner[i] = qi;
                partner[qi] = i;
            }
        }
        if (o->kind == AV1_OP_CFL_AC) last_on[0] = i;   /* lit la luma */
        last_on[o->plane] = i;
        dep[i] = op_dep(o, maps, exact);
        oload[i] = op_load(o);
    }
    /* Remplissage : hauteur de chaque opération (plus longue chaîne d'opérations qui
     * dépendent d'elle), à rebours ; elle fixe le nombre de niveaux et le dernier
     * niveau possible de chacune (total - hauteur). */
    int32_t *height = NULL, *load = NULL;
    int nlv = 0, cursor = 1;
    int64_t cap_lv = 0;
    if (fill_min > 0 && n) {
        height = calloc((size_t)n, 4);
        int64_t work = 0;
        for (int i = n - 1; i >= 0; i--) {
            work += oload[i];
            if (cls[i] == 4) continue;      /* même niveau que sa prédiction, même bloc */
            const Dep *d = &dep[i];
            int hh = height[i];             /* dépendances par numéro (AC de CFL, masques) */
            if (d->wr) {
                const int v = map_max(&maps[d->plane], d->w);
                if (v > hh) hh = v;
            }
            height[i] = hh;
            if (hh + 1 > nlv) nlv = hh + 1;
            for (int k = 0; k < d->nq; k++) map_raise(&maps[d->rplane], d->q[k], hh + 1);
            if (d->aux >= 0 && height[d->aux] < hh + 1) height[d->aux] = hh + 1;
        }
        for (int p = 0; p < 3; p++) memset(maps[p].v, 0, ((size_t)maps[p].cw * maps[p].ch + 1) * 2);
        load = calloc((size_t)nlv + 2, 4);
        cap_lv = work / nlv + work / nlv / 16;
        if (cap_lv < fill_min) cap_lv = fill_min;
    }
    for (int i = 0; i < n; i++) {
        if (cls[i] == 4) {
            level[i] = level[partner[i]];
            if (load) load[level[i]] += oload[i];
            continue;
        }
        const Dep *d = &dep[i];
        int rd = d->aux >= 0 ? level[d->aux] : 0;
        for (int k = 0; k < d->nq; k++) {
            const int v = map_max(&maps[d->rplane], d->q[k]);
            if (v > rd) rd = v;
        }
        int lv = rd + 1;
        if (load) {
            if (cls[i]) {   /* MC, composées, résidus seuls : premier niveau pas encore plein */
                while (cursor < nlv && load[cursor] >= cap_lv) cursor++;
                if (cursor > lv && cursor <= nlv - height[i]) lv = cursor;
            }
            load[lv] += oload[i];
        }
        level[i] = lv;
        if (lv > maxl) maxl = lv;
        if (d->wr) map_set(&maps[d->plane], d->w, lv);
    }
    free(height); free(load); free(dep); free(oload);

    if (getenv("AV1GPU_PLAN_DUMP")) {   /* diagnostic : niveau de chaque opération de la 1re trame, plan luma */
        static int dumped;
        if (!dumped++) {
            for (int i = 0; i < n; i++)
                if (ops[i].plane == 0)
                    fprintf(stderr, "PLAN op %3d kind %d (%3d,%3d) %2dx%-2d niveau %2d classe %d joint %d flags %d\n",
                            i, ops[i].kind, ops[i].x, ops[i].y, ops[i].w, ops[i].h, level[i], cls[i], partner[i], ops[i].flags);
        }
    }
    if (getenv("AV1GPU_LVLSTAT")) {   /* composition des niveaux étroits (< 16 opérations) */
        static long kc[7], px[7], nlev, nfr;
        int *cnt = calloc((size_t)maxl + 1, sizeof(int));
        for (int i = 0; i < n; i++) cnt[level[i]]++;
        for (int l = 1; l <= maxl; l++) nlev += cnt[l] && cnt[l] < 16;
        for (int i = 0; i < n; i++)
            if (cnt[level[i]] < 16 && ops[i].kind >= 0 && ops[i].kind < 7) { kc[ops[i].kind]++; px[ops[i].kind] += ops[i].w * ops[i].h; }
        free(cnt);
        if (++nfr % 5 == 0) {
            static const char *nm[7] = { "intra", "cfl", "cfl_ac", "palette", "résidu", "mc", "comp" };
            fprintf(stderr, "niveaux < 16 ops : %.1f/trame ; ops/trame :", (double)nlev / nfr);
            for (int k = 0; k < 7; k++) if (kc[k]) fprintf(stderr, " %s %.1f (%.0f px)", nm[k], (double)kc[k] / nfr, (double)px[k] / kc[k]);
            fprintf(stderr, "\n");
        }
    }
    const double tq1 = now_us();
    /* tri par (niveau, prédiction avant résidu) */
    const int nkeys = NCLS * (maxl + 1);
    uint32_t *start = calloc((size_t)nkeys + 1, 4);
    for (int i = 0; i < n; i++) start[NCLS * level[i] + cls[i] + 1]++;
    for (int k = 0; k < nkeys; k++) start[k + 1] += start[k];
    uint32_t *fill = malloc((size_t)(nkeys + 1) * 4);
    memcpy(fill, start, (size_t)(nkeys + 1) * 4);
    /* AV1GPU_REVERSE=1 (vérification) : ordre inverse dans chaque niveau ; une dépendance
     * oubliée entre deux opérations d'un même niveau devient une erreur visible même sur
     * un pilote qui exécute les workgroups dans l'ordre */
    static int reverse = -1;
    if (reverse < 0) reverse = getenv("AV1GPU_REVERSE") != NULL;
    if (reverse) for (int k = 0; k < nkeys; k++) fill[k] = start[k + 1] - 1;

    /* taille de la réserve : palette et indices, la plus haute position utilisée */
    size_t pool_need = fr->n_op_pool > 4 ? fr->n_op_pool : 4;

    /* références : atlas persistant de NSLOT trames, plans serrés (un pixel sur 16 bits).
     * Une référence déjà reconstruite par le GPU y est retrouvée par l'identité de
     * l'image dav1d ; sinon elle est envoyée depuis la copie de dav1d. */
    const int fw = fr->out_width, fh = fr->height;    /* image gardée : après superres */
    const int sr = fw != fr->width;
    size_t tpoff[3] = { 0 }, tpcw[3] = { 0 };
    const size_t cursz = atlas_planes(fw, fh, r->nplanes, layout, tpoff, tpcw);
    const int mw = fr->seq->max_width > fw ? fr->seq->max_width : fw, mh = fr->seq->max_height > fh ? fr->seq->max_height : fh;
    if (!r->atlas_ok || cursz > r->refsz || r->a_w != mw || r->a_h != mh || r->a_lay != layout) {
        /* emplacements à la taille maximale de la séquence : les références gardent leur place
         * quand la taille d'image change en cours de séquence */
        size_t o_[3], c_[3];
        if (r->atlas_ok) { vkDeviceWaitIdle(vk->dev); vk_buf_destroy(vk, &r->atlas); }
        r->atlas_ok = 0;
        memset(r->slot, 0, sizeof(r->slot));
        r->refsz = atlas_planes(mw, mh, r->nplanes, layout, o_, c_);
        if (vk_buf_create(vk, &r->atlas, (VkDeviceSize)NSLOT * r->refsz * 2)) {
            free(level); free(cls); free(partner); free(start); free(fill);
            return -1;
        }
        r->atlas.persist = 1;
        r->atlas_ok = 1; r->a_w = mw; r->a_h = mh; r->a_lay = layout;
    }
    const size_t refsz = r->refsz;
    av1_recon_invalidate(r, fr->cur_key);
    int rslot[8] = { 0 }, up_ref[8], n_up = 0;
    size_t refoff[8][3] = { { 0 } };
    int refw[8][3] = { { 0 } };
    for (int i = 0; i < fr->n_refs; i++) {
        int s = -1;
        for (int k = 0; k < NSLOT; k++)
            if (r->slot[k].valid && r->slot[k].key == fr->refs[i].data[0]) s = k;
        if (s < 0) {
            /* absente : l'emplacement le plus ancien (ou libre) qui n'est pas pris par cette trame */
            for (int pass = 0; pass < 2 && s < 0; pass++)       /* 1re passe : hors images encore vivantes */
                for (int k = 0; k < NSLOT; k++) {
                    int busy = 0;
                    for (int j = 0; j < i; j++) busy |= rslot[j] == k;
                    if (busy || (pass == 0 && slot_live(r, fr, k))) continue;
                    if (s < 0 || (!r->slot[k].valid && r->slot[s].valid) ||
                        (r->slot[k].valid == r->slot[s].valid && r->slot[k].stamp < r->slot[s].stamp))
                        s = k;
                }
            if (getenv("AV1GPU_DEBUG_REFS")) {
                fprintf(stderr, "ref manquante : trame cur=%p ref %d/%d key=%p ; emplacements :", fr->cur_key, i, fr->n_refs, fr->refs[i].data[0]);
                for (int k = 0; k < NSLOT; k++) fprintf(stderr, " %p%s", r->slot[k].key, r->slot[k].valid ? "" : "(inv)");
                fprintf(stderr, "\n");
            }
            r->slot[s].key = fr->refs[i].data[0];
            r->slot[s].valid = 1;
            r->slot[s].w = fr->refs[i].w; r->slot[s].h = fr->refs[i].h;
            up_ref[n_up++] = i;
        }
        r->slot[s].stamp = ++r->clock;
        rslot[i] = s;
        size_t ro[3], rw[3];
        atlas_planes(fr->refs[i].w, fr->refs[i].h, r->nplanes, layout, ro, rw);
        for (int p = 0; p < r->nplanes; p++) {
            refoff[i][p] = (size_t)s * refsz + ro[p];
            refw[i][p] = (int)rw[p];
        }
    }
    r->st.refs_up = n_up;
    r->st.refs_gpu = fr->n_refs - n_up;
    /* emplacement de la trame courante */
    int cur_slot = -1;
    for (int pass = 0; pass < 2 && cur_slot < 0; pass++)
        for (int k = 0; k < NSLOT; k++) {
            int used = 0;
            for (int i = 0; i < fr->n_refs; i++) used |= rslot[i] == k;
            if (used || (pass == 0 && slot_live(r, fr, k))) continue;
            if (cur_slot < 0 || (!r->slot[k].valid && r->slot[cur_slot].valid) ||
                (r->slot[k].valid == r->slot[cur_slot].valid && r->slot[k].stamp < r->slot[cur_slot].stamp))
                cur_slot = k;
        }
    if (cur_slot < 0) cur_slot = 0;

    /* superres : géométrie de l'image agrandie (même hauteur) */
    int upst[3] = { 0 }, upoff[3] = { 0 };
    size_t uptotal = 0;
    for (int p = 0; p < r->nplanes && sr; p++) {
        upst[p] = ((fw + 127) & ~127) >> (p ? ssh : 0);
        upoff[p] = (int)uptotal;
        uptotal += (size_t)upst[p] * r->ph[p];
    }

    const double tq2 = now_us();
    if (vk_buf_reserve(vk, &r->F->bmask, (fr->n_mask ? fr->n_mask : 1) * 4) ||
        (lfb == &r->F->blf ? vk_buf_reserve(vk, lfb, (size_t)(64 + (fr->n_lf ? fr->n_lf : 1) * (fr->lf_masks ? 320 : 8)) * 4) : 0) ||
        (levb == &r->F->blev ? vk_buf_reserve(vk, levb, fr->n_lflev ? fr->n_lflev : 4) : 0) ||
        (cdb == &r->F->bcdef ? vk_buf_reserve(vk, cdb, (size_t)(fr->n_cdef ? fr->n_cdef : 1) * 32) : 0) ||
        vk_buf_reserve(vk, &r->F->bpix2, fr->n_cdef ? total * 2 : 4) ||
        vk_buf_reserve(vk, &r->F->blr, (size_t)(fr->n_lr ? fr->n_lr : 1) * 64) ||
        vk_buf_reserve(vk, &r->F->bpix3, fr->n_lr ? (sr ? uptotal : total) * 2 : 4) ||
        vk_buf_reserve(vk, &r->F->bsr, sr ? uptotal * 2 : 4) ||
        vk_buf_reserve(vk, &r->F->bsrd, sr && fr->n_lr ? uptotal * 2 : 4) ||
        vk_buf_reserve(vk, &r->F->bops, (size_t)(n ? n : 1) * 64) ||
        vk_buf_reserve(vk, &r->F->bext, (size_t)(n ? n : 1) * 64) ||
        vk_buf_reserve(vk, &r->F->bpool, pool_need * 4) ||
        vk_buf_reserve(vk, &r->F->bpix, total * 2) ||
        vk_buf_reserve(vk, &r->F->bac, (fr->n_ac ? fr->n_ac : 1) * 4) ||
        (cb == &r->F->bcoef ? vk_buf_reserve(vk, cb, ((fr->n_coefs ? fr->n_coefs : 1) * (fr->coef_bytes ? fr->coef_bytes : 4) + 7) & ~(size_t)3) : 0)) {
        free(level); free(cls); free(partner); free(start); free(fill);
        return -1;
    }
    r->F->have_bufs = 1;
    {   /* seul le tampon de la trame finale est relu ; les autres restent en VRAM */
        VkBuf *down_never[] = { &r->F->bops, &r->F->bext, &r->F->bpool, &r->F->bac, cb, &r->F->bmask, lfb, levb, cdb, &r->F->blr };
        for (size_t k = 0; k < sizeof down_never / sizeof *down_never; k++) down_never[k]->no_down = 1;
        r->F->bpix2.no_up = r->F->bpix3.no_up = r->F->bsr.no_up = r->F->bsrd.no_up = 1;
        r->F->bpix.no_down = r->F->bpix2.no_down = r->F->bpix3.no_down = r->F->bsr.no_down = r->F->bsrd.no_down = 1;
    }
    const double tq3 = now_us();
    /* opérations GPU : 16 entiers (champs jusqu'à aux) ; e[] dans le tampon annexe,
     * au même indice, seulement pour COMP et le warp */
    _Static_assert(offsetof(Av1Op, e) == 64, "Av1Op : e[] doit commencer à l'octet 64");
    int32_t *sorted = r->F->bops.map, *ext = r->F->bext.map;
    uint32_t ext_end = 0;   /* e[] n'est envoyé que jusqu'à la dernière opération qui en a */
    for (int i = 0; i < n; i++) {
        const Av1Op *s = &ops[i];
        const uint32_t pos = fill[NCLS * level[i] + cls[i]];
        fill[NCLS * level[i] + cls[i]] += reverse ? -1u : 1u;
        int32_t *d = sorted + (size_t)pos * 16;
        memcpy(d, s, 64);
        if (r->fuse && cls[i] == 0) d[15] = -1;   /* résidu joint : aucun pour l'instant */
        if (cls[i] == 4) sorted[(size_t)partner[partner[i]] * 16 + 15] = (int32_t)pos;
        if (cls[i] == 0) partner[i] = (int32_t)pos;   /* devient la position triée de la prédiction */
        if (s->kind == AV1_OP_MC) {
            Av1Op *dd = (Av1Op *)d;   /* champs < 64 octets seulement */
            dd->tile_w4 = s->tile_w4 < 0 ? r->poff[s->plane] : (int32_t)refoff[s->tile_w4][s->plane];
            dd->tile_h4 = s->tile_w4 < 0 ? r->pst[s->plane] : refw[s->tile_w4][s->plane];
            if (s->mode >= 10 || s->aux2) { memcpy(ext + (size_t)pos * 16, s->e, s->aux2 ? 48 : 16); if (pos + 1 > ext_end) ext_end = pos + 1; }
        } else if (s->kind == AV1_OP_COMP) {
            if (pos + 1 > ext_end) ext_end = pos + 1;
            int32_t *x = ext + (size_t)pos * 16;
            memcpy(x, s->e, 64);
            x[0] = (int32_t)refoff[s->e[0]][s->plane];
            x[8] = (int32_t)refoff[s->e[8]][s->plane];
        }
    }
    r->F->bext.size = ext_end ? (VkDeviceSize)ext_end * 64 : 4;
    const double tq4 = now_us();
    if (n_up) {
        if (vk_buf_reserve(vk, &r->F->bup, ((VkDeviceSize)n_up * refsz * 2 + 3) & ~(VkDeviceSize)3)) {
            free(level); free(cls); free(partner); free(start); free(fill);
            return -1;
        }
        r->F->have_bup = 1;
        r->F->bup.no_down = 1;
        uint16_t *rp = r->F->bup.map;
        const int bps = fr->seq->hbd ? 2 : 1;
        for (int u = 0; u < n_up; u++) {
            const int i = up_ref[u];
            size_t ro[3], rw[3];
            if (atlas_planes(fr->refs[i].w, fr->refs[i].h, r->nplanes, layout, ro, rw) > refsz) { free(level); free(cls); free(partner); free(start); free(fill); return -1; }
            for (int p = 0; p < r->nplanes; p++) {
                const int cw = (int)rw[p];
                const int ch = p ? (fr->refs[i].h + ssv) >> ssv : fr->refs[i].h;
                for (int y = 0; y < ch; y++) {
                    const uint8_t *row = fr->refs[i].data[p] + (ptrdiff_t)y * fr->refs[i].stride[p];
                    uint16_t *o = rp + (size_t)u * refsz + ro[p] + (size_t)y * cw;
                    if (bps == 2) for (int x = 0; x < cw; x++) o[x] = ((const uint16_t *)row)[x];
                    else          for (int x = 0; x < cw; x++) o[x] = row[x];
                }
            }
        }
    }
    if (fr->op_pool) {
        size_t have = pool_need;
        memcpy(r->F->bpool.map, fr->op_pool, have * 4);
    }
    /* image et AC de CFL : jamais lus avant d'être écrits, donc ni envoyés ni mis à zéro.
     * AV1GPU_POISON=hexa (vérification) les remplit d'un motif qui rendrait une telle lecture visible. */
    static int poison = -1;
    if (poison < 0) poison = getenv("AV1GPU_POISON") != NULL;
    r->F->bpix.no_up = r->F->bac.no_up = r->F->bmask.no_up = 1;   /* masques calculés : écrits par le GPU */
    r->F->bpix.gpu_zero = r->F->bac.gpu_zero = poison && vk->use_staging;
    if (poison && !vk->use_staging) {
        memset(r->F->bpix.map, 0xc8, total * 2);
        memset(r->F->bac.map, 0xc8, (fr->n_ac ? fr->n_ac : 1) * 4);
    }
    if (cb == &r->F->bcoef) {
        if (fr->n_coefs) memcpy(cb->map, fr->coefs, fr->n_coefs * (fr->coef_bytes ? fr->coef_bytes : 4));
    } else {   /* déjà en place : seule la taille utile part en VRAM */
        const size_t need = ((fr->n_coefs ? fr->n_coefs : 1) * (fr->coef_bytes ? fr->coef_bytes : 4) + 7) & ~(size_t)3;
        cb->size = need < cb->cap ? need : cb->cap;
    }

    const double tq5 = now_us();
    VkBuf *bp[4] = { &r->F->bops, &r->F->bpool, &r->F->bpix, &r->F->bac };
    VkBuf *br_[3] = { &r->F->bops, cb, &r->F->bpix };
    vk_pipe_bind(vk, &r->pred, bp);
    vk_pipe_bind(vk, &r->resid, br_);
    VkBuf *refb = fr->intrabc ? &r->F->bpix : &r->atlas;   /* IntraBC : pas d'autre référence que l'image courante */
    VkBuf *bm[4] = { &r->F->bops, refb, &r->F->bpix, &r->F->bext };
    vk_pipe_bind(vk, &r->mc, bm);
    /* déblocage : arêtes verticales d'abord, puis horizontales */
    uint32_t nlf0 = 0;
    if (fr->n_lf) {     /* seuils, puis enregistrements des arêtes verticales, puis horizontales */
        const size_t lfw = 64 + (size_t)fr->n_lf * (fr->lf_masks ? 320 : 8);   /* entiers : seuils puis masques ou enregistrements */
        if (lfb == &r->F->blf) memcpy(lfb->map, fr->lf, lfw * 4);   /* enregistrements déjà triés par le pont */
        else lfb->size = (VkDeviceSize)lfw * 4;
        nlf0 = (uint32_t)fr->n_lf0;
        if (levb == &r->F->blev) memcpy(levb->map, fr->lflev, fr->n_lflev);
        else levb->size = fr->n_lflev ? fr->n_lflev : 4;
    } else {
        if (lfb != &r->F->blf) lfb->size = 4;
        if (levb != &r->F->blev) levb->size = 4;
    }
    if (cdb == &r->F->bcdef) { if (fr->n_cdef) memcpy(cdb->map, fr->cdef, (size_t)fr->n_cdef * 32); }
    else cdb->size = fr->n_cdef ? (VkDeviceSize)fr->n_cdef * 32 : 4;
    VkBuf *cbuf = fr->n_cdef ? &r->F->bpix2 : &r->F->bpix;
    VkBuf *dbuf = &r->F->bpix;      /* image déblocée, lue par la restauration */
    if (sr) {
        VkBuf *b1[2] = { cbuf, &r->F->bsr }, *b2[2] = { dbuf, &r->F->bsrd };
        vk_pipe_bind(vk, &r->resize, b1);
        vk_pipe_bind(vk, &r->resized, b2);
        cbuf = &r->F->bsr;
        dbuf = &r->F->bsrd;
    }
    r->F->bfin = fr->n_lr ? &r->F->bpix3 : cbuf;
    r->F->bfin->no_down = (r->want_out8 && !r->keep_full) || r->discard;
    /* grain de film : la référence reste sans grain, l'image rendue est une copie dans bgrain */
    const Dav1dFilmGrainData *fg = &fr->hdr->film_grain.data;
    r->F->grain = r->grain_on && av1_grain_needed(fg);
    if (r->F->grain) {
        if (vk_buf_reserve(vk, &r->F->bgrain, (sr ? uptotal : total) * 2)) { free(level); free(cls); free(partner); free(start); free(fill); return -1; }
        r->F->bgrain.no_up = 1;
        r->F->bgrain.no_down = r->F->bfin->no_down;
        r->F->bfin->no_down = 1;
    }
    /* CDEF dernière étape : il écrit directement dans l'atlas (pas de recopie de l'image) */
    const int direct = fr->n_cdef && fr->cdef_masks && !fr->n_lr && !sr;
    const int o8w = fw & ~1, o8h = fr->height & ~1;
    const size_t o8words = ((size_t)o8w * o8h * 3 / 2 + 3) / 4;
    if (r->want_out8) {
        if (vk_buf_reserve(vk, &r->F->bout8, o8words * 4)) { free(level); free(cls); free(partner); free(start); free(fill); return -1; }
        r->F->bout8.no_up = 1;
        r->F->bout8.no_down = 0;
        VkBuf *bo[2] = { r->F->grain ? &r->F->bgrain : direct ? &r->atlas : r->F->bfin, &r->F->bout8 };
        vk_pipe_bind(vk, &r->out8, bo);
        r->F->o8_w = o8w; r->F->o8_h = o8h;
    }
    if (fr->n_lr) memcpy(r->F->blr.map, fr->lr, (size_t)fr->n_lr * 64);
    VkBuf *blrb[4] = { &r->F->blr, cbuf, dbuf, &r->F->bpix3 };
    vk_pipe_bind(vk, &r->lr, blrb);
    VkBuf *bcp2[2] = { cbuf, &r->F->bpix3 };
    vk_pipe_bind(vk, &r->copy2, bcp2);
    VkBuf *bcd[3] = { cdb, &r->F->bpix, direct ? &r->atlas : &r->F->bpix2 };
    vk_pipe_bind(vk, fr->cdef_masks ? &r->cdefm : &r->cdef, bcd);
    VkBuf *bcp[2] = { &r->F->bpix, &r->F->bpix2 };
    vk_pipe_bind(vk, &r->copy, bcp);
    if (n_up) { VkBuf *bu[2] = { &r->F->bup, &r->atlas }; vk_pipe_bind(vk, &r->copyup, bu); }
    VkBuf *brc[2] = { r->F->bfin, &r->atlas };
    vk_pipe_bind(vk, &r->refcopy, brc);
    VkBuf *brb[2] = { &r->atlas, r->F->bfin };
    vk_pipe_bind(vk, &r->refback, brb);
    VkBuf *bl[3] = { lfb, levb, &r->F->bpix };
    vk_pipe_bind(vk, &r->lf, bl);
    vk_pipe_bind(vk, &r->lfm, bl);
    VkBuf *bc[6] = { &r->F->bops, refb, &r->F->bpix, &r->F->bpool, &r->F->bmask, &r->F->bext };
    vk_pipe_bind(vk, &r->comp, bc);
    if (r->fuse) {
        VkBuf *bf[10] = { &r->F->bops, refb, &r->F->bpix, &r->F->bpool, &r->F->bmask, &r->F->bext, &r->F->bac, cb, &r->scr, &r->scr };
        vk_pipe_bind(vk, &r->fused, bf);
        vk_pipe_bind(vk, &r->inter, bf);
        if ((r->clk || r->trc) && !vk_buf_reserve(vk, &r->F->bdbg, 2048)) {
            memset(r->F->bdbg.map, 0, 2048);
            r->F->clk_pending = 1;
            VkBuf *bfc[9] = { &r->F->bops, refb, &r->F->bpix, &r->F->bpool, &r->F->bmask, &r->F->bext, &r->F->bac, cb, &r->F->bdbg };
            vk_pipe_bind(vk, r->clk ? &r->fusedclk : &r->fusedtrc, bfc);
        }
    }

    /* étapes : une ou deux par niveau */
    const int bdmax = (1 << (fr->seq->hbd * 2 + 8)) - 1;
    size_t cap = 2 * (size_t)maxl + 16 + (size_t)n_up, ns = 0;
    VkStep *steps = malloc(cap * sizeof(VkStep));
    PC *pcs = malloc(cap * sizeof(PC));
    r->st.n_levels = maxl;
    /* AV1GPU_DUMMY=n : n dispatches vides + barrières après chaque niveau (mesure ; diagnostic) */
    const char *dummy_env = getenv("AV1GPU_DUMMY");
    const int dummy_lvl = dummy_env ? (atoi(dummy_env) > 0 ? atoi(dummy_env) : 1) : 0;
    if (dummy_lvl) { cap += (size_t)maxl * (size_t)dummy_lvl; steps = realloc(steps, cap * sizeof(VkStep)); pcs = realloc(pcs, cap * sizeof(PC)); }
    for (int u = 0; u < n_up; u++) {
        pcs[ns] = (PC){ { (int32_t)refsz, (int32_t)(u * refsz), (int32_t)(rslot[up_ref[u]] * refsz) } };
        steps[ns] = (VkStep){ &r->copyup, NULL, 1024, 1, 1 };
        ns++;
    }
    for (int l = 1; l <= maxl; l++) {
        const uint32_t np = start[NCLS * l + 1] - start[NCLS * l];
        uint32_t tot = np;
        for (int c = 1; c < 4; c++) tot += start[NCLS * l + c + 1] - start[NCLS * l + c];
        if (tot > (uint32_t)r->st.max_width) r->st.max_width = (int)tot;
        if (ns + 8 >= cap) { cap *= 2; steps = realloc(steps, cap * sizeof(VkStep)); pcs = realloc(pcs, cap * sizeof(PC)); }
        const size_t lvl_first = ns;     /* les opérations d'un même niveau sont indépendantes */
        if (r->fuse) {
            /* deux dispatches sans barrière entre eux (opérations indépendantes) :
             * recon_inter [MC][composées], léger, pour le gros niveau inter ;
             * recon_fused [prédictions + résidus joints][résidus] */
            const uint32_t pwg = np;   /* une prédiction par workgroup */
            const uint32_t nmc = start[NCLS * l + 2] - start[NCLS * l + 1];
            const uint32_t nres = start[NCLS * l + 3] - start[NCLS * l + 2];
            const uint32_t ncp = start[NCLS * l + 4] - start[NCLS * l + 3];
            /* AV1GPU_MAXWG=k (diagnostic) : au plus k workgroups par dispatch, barrière entre chaque lot */
            static int maxwg = -1;
            static int padwg = 0;   /* AV1GPU_PADWG=n : n workgroupes vides ajoutés à chaque dispatch du mode MAXWG */
            static const char *maxwg_only = NULL;   /* AV1GPU_MAXWG_ONLY=pmrc : classes plafonnées (défaut : toutes) */
            if (maxwg < 0) { const char *e = getenv("AV1GPU_MAXWG"); maxwg = e ? atoi(e) : 0; maxwg_only = getenv("AV1GPU_MAXWG_ONLY"); const char *pe = getenv("AV1GPU_PADWG"); padwg = pe ? atoi(pe) : 0; }
            if (maxwg > 0) {
                const uint32_t cn[4] = { np, nmc, nres, ncp };
                for (int c = 0; c < 4; c++) {
                    const uint32_t lim = !maxwg_only || strchr(maxwg_only, "pmrc"[c]) ? (uint32_t)maxwg : 0xffffffffu;
                    for (uint32_t a = 0; a < cn[c]; a += lim) {
                        const uint32_t cnt = cn[c] - a < lim ? cn[c] - a : lim;
                        if (ns + 8 >= cap) { cap *= 2; steps = realloc(steps, cap * sizeof(VkStep)); pcs = realloc(pcs, cap * sizeof(PC)); }
                        PC q = { { bdmax, r->poff[0], r->poff[1], r->poff[2], r->pst[0], r->pst[1], r->pst[2],
                                   fr->coef_bytes == 2, fr->coef_compact, 0, 0, 0, 0, 0, 0, 0, 0, 0 } };
                        q.i[9 + c * 2 + (c ? 1 : 0)] = (int32_t)(start[NCLS * l + c] + a);   /* base de la classe */
                        q.i[10 + c * 2 + (c ? 1 : 0)] = (int32_t)cnt;                        /* nombre */
                        if (c == 0) q.i[11] = (int32_t)cnt;                                  /* workgroups de prédiction */
                        pcs[ns] = q;
                        steps[ns] = (VkStep){ r->trc ? &r->fusedtrc : &r->fused, NULL, cnt + (uint32_t)padwg, 1, 1 };
                        steps[ns].aux = (int)cnt;
                        ns++;
                    }
                }
                continue;
            }
            const int split = r->split_inter;
            const uint32_t iwg = split ? nmc + ncp : 0;
            const uint32_t fwg = pwg + nres + (split ? 0 : nmc + ncp);
            if (!iwg && !fwg) continue;
            int first_in_level = 1;
            for (int pass = 0; pass < 2; pass++) {
                /* remplissage : la chaîne critique (fusionné) part avant l'inter ajouté au niveau */
                const int inter = (fill_min > 0) != (reverse > 0) ? pass == 1 : pass == 0;
                const uint32_t twg = inter ? iwg : fwg;
                if (!twg) continue;
                const uint32_t gx = twg < 65535 ? twg : 65535, gy = (twg + gx - 1) / gx;
                pcs[ns] = (PC){ { bdmax, r->poff[0], r->poff[1], r->poff[2], r->pst[0], r->pst[1], r->pst[2],
                                  fr->coef_bytes == 2, fr->coef_compact,
                                  (int32_t)start[NCLS * l], inter ? 0 : (int32_t)np, inter ? 0 : (int32_t)pwg,
                                  (int32_t)start[NCLS * l + 1], inter || !split ? (int32_t)nmc : 0,
                                  (int32_t)start[NCLS * l + 2], inter ? 0 : (int32_t)nres,
                                  (int32_t)start[NCLS * l + 3], inter || !split ? (int32_t)ncp : 0 } };
                steps[ns] = (VkStep){ inter ? &r->inter : r->clk ? &r->fusedclk : r->trc ? &r->fusedtrc : &r->fused, NULL, gx, gy, 1 };
                steps[ns].nobar = !first_in_level;
                steps[ns].aux = (int)twg;   /* profilage : largeur de ce dispatch */
                first_in_level = 0;
                ns++;
            }
            for (int dd = 0; dd < dummy_lvl; dd++) {   /* mesure : dispatches vides + barrières de plus par niveau */
                pcs[ns] = (PC){ { bdmax } };
                steps[ns] = (VkStep){ &r->fused, NULL, 1, 1, 1 };
                steps[ns].aux = 0;
                ns++;
            }
            continue;
        }
        /* AV1GPU_ONEOP : une opération par dispatch, barrière entre chacune (diagnostic) ;
         * =p : prédictions seulement, =r : résidus / MC / composées seulement, autre : tout */
        static int oneop = -1, oneop_p, oneop_r;
        if (oneop < 0) {
            const char *e = getenv("AV1GPU_ONEOP");
            oneop = e != NULL;
            oneop_p = e && (e[0] != 'r');
            oneop_r = e && (e[0] != 'p');
        }
        if (np && oneop_p) {
            for (uint32_t k = 0; k < np; k++) {
                if (ns + 4 >= cap) { cap *= 2; steps = realloc(steps, cap * sizeof(VkStep)); pcs = realloc(pcs, cap * sizeof(PC)); }
                pcs[ns] = (PC){ { bdmax, (int32_t)(start[NCLS * l] + k), 1, 0,
                                  r->poff[0], r->poff[1], r->poff[2], r->pst[0], r->pst[1], r->pst[2], 0, 0 } };
                steps[ns] = (VkStep){ &r->pred, NULL, 1, 1, 1 };
                ns++;
            }
        } else if (np) {
            pcs[ns] = (PC){ { bdmax, (int32_t)start[NCLS * l], (int32_t)np, 0,
                              r->poff[0], r->poff[1], r->poff[2], r->pst[0], r->pst[1], r->pst[2], 0, 0 } };
            steps[ns] = (VkStep){ &r->pred, NULL, (np + 63) / 64, 1, 1 };
            ns++;
        }
        for (int cls = 1; cls < 4; cls++) {
            const uint32_t cnt_all = start[NCLS * l + cls + 1] - start[NCLS * l + cls];
            const uint32_t first = start[NCLS * l + cls];
            VkPipe *pp = cls == 1 ? &r->mc : cls == 2 ? &r->resid : &r->comp;
            for (uint32_t done = 0; done < cnt_all; done += oneop_r ? 1 : 65535) {
                const uint32_t cnt = oneop_r ? 1 : cnt_all - done < 65535 ? cnt_all - done : 65535;
                if (ns + 2 >= cap) { cap *= 2; steps = realloc(steps, cap * sizeof(VkStep)); pcs = realloc(pcs, cap * sizeof(PC)); }
                pcs[ns] = (PC){ { bdmax, (int32_t)(first + done),
                                  r->poff[0], r->poff[1], r->poff[2], r->pst[0], r->pst[1], r->pst[2],
                                  cls == 2 && fr->coef_bytes == 2, cls == 2 && fr->coef_compact, 0, 0 } };
                steps[ns] = (VkStep){ pp, NULL, cnt, 1, 1 };
                ns++;
            }
        }
        if (!getenv("AV1GPU_ALLBAR") && !oneop)
            for (size_t k = lvl_first + 1; k < ns; k++) steps[k].nobar = 1;
    }
    for (int pass = 0; pass < 2 && fr->lf_masks && fr->n_lf; pass++) {
        /* déblocage par masques : [luma][u][v] x sb128w x 32 lignes par rangée de superblocs, 32 positions chacune */
        const int *q = fr->lf_p;
        const uint32_t slots = (uint32_t)q[0] * (uint32_t)(q[9] ? 3 : 1) * (uint32_t)q[1] * 32u;
        const uint32_t wg = (slots * 32u + 63u) / 64u;
        const uint32_t gx = wg < 65535 ? wg : 65535, gy = (wg + gx - 1) / gx;
        if (ns + 2 >= cap) { cap *= 2; steps = realloc(steps, cap * sizeof(VkStep)); pcs = realloc(pcs, cap * sizeof(PC)); }
        pcs[ns] = (PC){ { bdmax, pass, r->poff[0], r->poff[1], r->poff[2], r->pst[0], r->pst[1], r->pst[2],
                          q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7], q[8], q[9] } };
        steps[ns] = (VkStep){ &r->lfm, NULL, gx, gy, 1 };
        ns++;
    }
    for (int pass = 0; pass < 2 && !fr->lf_masks; pass++) {
        const uint32_t base = pass ? nlf0 : 0;
        const uint32_t cnt = pass ? (uint32_t)fr->n_lf - nlf0 : nlf0;
        if (!cnt) continue;
        if (ns + 2 >= cap) { cap *= 2; steps = realloc(steps, cap * sizeof(VkStep)); pcs = realloc(pcs, cap * sizeof(PC)); }
        pcs[ns] = (PC){ { bdmax, (int32_t)base, (int32_t)cnt,
                          r->poff[0], r->poff[1], r->poff[2], r->pst[0], r->pst[1], r->pst[2], 0, 0, 0 } };
        steps[ns] = (VkStep){ &r->lf, NULL, (cnt * 32 + 63) / 64, 1, 1 };   /* 32 positions par enregistrement */
        ns++;
    }
    if (fr->n_cdef) {
        if (ns + 4 >= cap) { cap *= 2; steps = realloc(steps, cap * sizeof(VkStep)); pcs = realloc(pcs, cap * sizeof(PC)); }
        if (!fr->cdef_masks) {
            pcs[ns] = (PC){ { (int32_t)total, 0, 0 } };
            steps[ns] = (VkStep){ &r->copy, NULL, 4096, 1, 1 };
            ns++;
        }
        if (fr->cdef_masks) {   /* un superbloc 64x64 par workgroup ; recopie des blocs non filtrés dans le shader */
            const int *q = fr->cdef_p;
            const uint32_t wg = (uint32_t)((q[0] + 15) >> 4) * (uint32_t)((q[1] + 15) >> 4);
            const uint32_t gx = wg < 65535 ? wg : 65535, gy = (wg + gx - 1) / gx;
            pcs[ns] = (PC){ { bdmax, r->poff[0], r->poff[1], r->poff[2], r->pst[0], r->pst[1], r->pst[2],
                              q[0], q[1], q[2], q[3], q[4],
                              direct ? (int32_t)(cur_slot * refsz + tpoff[0]) : r->poff[0],
                              direct ? (int32_t)(cur_slot * refsz + tpoff[1]) : r->poff[1],
                              direct ? (int32_t)tpcw[0] : r->pst[0], direct ? (int32_t)tpcw[1] : r->pst[1],
                              direct ? fh : r->ph[0], direct ? (fh + ssv) >> ssv : r->ph[1] } };
            steps[ns] = (VkStep){ &r->cdefm, NULL, gx, gy, 1 };
            ns++;
        }
        for (uint32_t done = 0; !fr->cdef_masks && done < (uint32_t)fr->n_cdef; done += 65535) {
            const uint32_t cnt = (uint32_t)fr->n_cdef - done < 65535 ? (uint32_t)fr->n_cdef - done : 65535;
            if (ns + 2 >= cap) { cap *= 2; steps = realloc(steps, cap * sizeof(VkStep)); pcs = realloc(pcs, cap * sizeof(PC)); }
            pcs[ns] = (PC){ { bdmax, (int32_t)done, r->poff[0], r->poff[1], r->poff[2],
                              r->pst[0], r->pst[1], r->pst[2], 0, 0, 0, 0 } };
            steps[ns] = (VkStep){ &r->cdef, NULL, cnt, 1, 1 };
            ns++;
        }
    }
    if (sr) {
        if (ns + 8 >= cap) { cap = ns + 16; steps = realloc(steps, cap * sizeof(VkStep)); pcs = realloc(pcs, cap * sizeof(PC)); }
        int first = 1;
        for (int k = 0; k < (fr->n_lr ? 2 : 1); k++)
            for (int p = 0; p < r->nplanes; p++) {
                const int cw = (int)tpcw[p], ch = p ? (fh + ssv) >> ssv : fh;
                pcs[ns] = (PC){ { r->poff[p], r->pst[p], upoff[p], upst[p], cw, ch, fr->rz_src_w[p > 0],
                                  fr->rz_step[p > 0], fr->rz_start[p > 0], bdmax } };
                steps[ns] = (VkStep){ k ? &r->resized : &r->resize, NULL, (uint32_t)(cw + 255) / 256, (uint32_t)(ch < 512 ? ch : 512), 1 };
                steps[ns].nobar = !first;       /* plans et images indépendants */
                first = 0;
                ns++;
            }
        /* la suite (restauration, référence, affichage) travaille sur l'image agrandie */
        for (int p = 0; p < r->nplanes; p++) { r->poff[p] = upoff[p]; r->pst[p] = r->pw[p] = upst[p]; }
        total = uptotal;
    }
    if (fr->n_lr) {
        if (ns + 4 >= cap) { cap *= 2; steps = realloc(steps, cap * sizeof(VkStep)); pcs = realloc(pcs, cap * sizeof(PC)); }
        pcs[ns] = (PC){ { (int32_t)total, 0, 0 } };
        steps[ns] = (VkStep){ &r->copy2, NULL, 4096, 1, 1 };
        ns++;
        uint32_t maxc = 1;
        for (int i = 0; i < fr->n_lr; i++) {
            const uint32_t px = (uint32_t)(fr->lr[16 * i + 3] * fr->lr[16 * i + 4]);
            if ((px + 63) / 64 > maxc) maxc = (px + 63) / 64;
        }
        for (uint32_t done = 0; done < (uint32_t)fr->n_lr; done += 65535) {
            const uint32_t cnt = (uint32_t)fr->n_lr - done < 65535 ? (uint32_t)fr->n_lr - done : 65535;
            if (ns + 2 >= cap) { cap *= 2; steps = realloc(steps, cap * sizeof(VkStep)); pcs = realloc(pcs, cap * sizeof(PC)); }
            pcs[ns] = (PC){ { bdmax, (int32_t)done, r->poff[0], r->poff[1], r->poff[2],
                              r->pst[0], r->pst[1], r->pst[2], 0, 0, 0, 0 } };
            steps[ns] = (VkStep){ &r->lr, NULL, cnt, maxc, 1 };
            ns++;
        }
    }
    if (ns + 12 >= cap) { cap = ns + 16; steps = realloc(steps, cap * sizeof(VkStep)); pcs = realloc(pcs, cap * sizeof(PC)); }
    /* la trame finale devient une référence de l'atlas */
    for (int p = 0; p < r->nplanes; p++) {
        const int cw = (int)tpcw[p], ch = p ? (fh + ssv) >> ssv : fh;
        if (direct) {   /* déjà dans l'atlas ; recopie inverse seulement si le CPU relit l'image */
            if (r->F->bfin->no_down) break;
            pcs[ns] = (PC){ { (int32_t)(cur_slot * refsz + tpoff[p]), cw, r->poff[p], r->pst[p], cw, ch } };
            steps[ns] = (VkStep){ &r->refback, NULL, (uint32_t)(cw + 255) / 256, (uint32_t)(ch < 512 ? ch : 512), 1 };
            steps[ns].nobar = p > 0;
            ns++;
            continue;
        }
        pcs[ns] = (PC){ { r->poff[p], r->pst[p], (int32_t)(cur_slot * refsz + tpoff[p]), cw, cw, ch } };
        steps[ns] = (VkStep){ &r->refcopy, NULL, (uint32_t)(cw + 255) / 256, (uint32_t)(ch < 512 ? ch : 512), 1 };
        steps[ns].nobar = p > 0;   /* plans indépendants */
        ns++;
    }
    if (r->F->grain) {
        const int k = grain_steps(r, fg, fw, fh, layout, fr->seq->hbd, fr->seq->mtrx == DAV1D_MC_IDENTITY, cur_slot * refsz,
                                  tpoff, tpcw, &r->F->bgtab, &r->F->bgrain, r->poff, r->pst, &steps[ns], &pcs[ns]);
        if (k < 0) { free(steps); free(pcs); free(level); free(cls); free(partner); free(start); free(fill); return -1; }
        ns += (size_t)k;
    }
    if (r->want_out8) {
        const int lay = fr->seq->layout;
        const int flags = (fr->seq->hbd ? 2 : 0) | (lay == DAV1D_PIXEL_LAYOUT_I400 ? 16 : 0) |
                          (lay != DAV1D_PIXEL_LAYOUT_I444 ? 32 : 0) | (lay == DAV1D_PIXEL_LAYOUT_I420 ? 64 : 0);
        pcs[ns] = (PC){ { o8w, o8h, o8w / 2, o8h / 2, r->poff[0], r->poff[1], r->poff[2],
                          r->pst[0], r->pst[1], r->pst[2], flags, (int32_t)o8words } };
        for (int p = 0; p < 3 && direct && !r->F->grain; p++) {   /* lue dans l'atlas */
            pcs[ns].i[4 + p] = (int32_t)(cur_slot * refsz + tpoff[p]);
            pcs[ns].i[7 + p] = (int32_t)tpcw[p];
        }
        steps[ns] = (VkStep){ &r->out8, NULL, 1024, 1, 1 };
        ns++;
    }
    /* les pointeurs de constantes doivent rester valides : pcs ne bouge plus ici */
    for (size_t k = 0; k < ns; k++) {
        steps[k].pc = &pcs[k];
        const VkPipe *pp = steps[k].pipe;   /* catégories du profilage GPU */
        steps[k].tag = pp == &r->inter ? 8 : pp == &r->pred ? 9 : pp == &r->mc ? 10 : pp == &r->resid ? 11 : pp == &r->comp ? 12 :
                       pp == &r->fused || pp == &r->fusedclk || pp == &r->fusedtrc ? 1 :
                       pp == &r->lf || pp == &r->lfm ? 2 : pp == &r->cdef || pp == &r->cdefm || pp == &r->copy ? 3 : pp == &r->lr || pp == &r->copy2 ? 4 :
                       pp == &r->refcopy || pp == &r->refback ? 5 : pp == &r->out8 || pp == &r->grain ? 6 : 7;
    }
    r->st.plan_us = now_us() - t0;
    { static double a, b, cc, d1, d2, d3, d4; static int k; a += tq0 - t0; b += tq1 - tq0; cc += tq2 - tq1;
      d1 += tq3 - tq2; d2 += tq4 - tq3; d3 += tq5 - tq4; d4 += now_us() - tq5;
      if (getenv("AV1GPU_PT") && ++k % 20 == 0) fprintf(stderr, "planif (µs/trame) : cartes %.0f, niveaux %.0f, tri+refs %.0f, réserve %.0f, ops %.0f, copies %.0f, liaisons+étapes %.0f\n", a / k, b / k, cc / k, d1 / k, d2 / k, d3 / k, d4 / k); }
    memcpy(r->F->poff, r->poff, sizeof(r->poff));
    memcpy(r->F->pst, r->pst, sizeof(r->pst));
    r->st.gpu_us = vk_run_steps(vk, steps, ns);
    if (vk->async) r->pq[r->npq++] = myslot;
    else r->rd = r->F;
    r->cur = (myslot + 1) % (VK_SLOTS - 1);   /* le dernier emplacement sert à l'affichage */
    r->slot[cur_slot].key = fr->cur_key;
    r->slot[cur_slot].valid = 1;
    r->slot[cur_slot].w = fw; r->slot[cur_slot].h = fh;
    r->slot[cur_slot].stamp = ++r->clock;
    free(steps); free(pcs); free(level); free(cls); free(partner); free(start); free(fill);
    return 0;
}
