#include <pthread.h>
/* av1gpu — pont vers la 1re passe de dav1d. Seul fichier d'av1gpu qui
 * inclut les en-têtes internes de dav1d (version épinglée + patch).
 *
 * Fonctionnement, pour chaque trame :
 *   1. dav1d fait la 1re passe (entropie) puis appelle on_pass1() ;
 *   2. on lance dav1d_av1gpu_walk() avec un f->dsp « enregistreur » :
 *      dav1d parcourt les blocs exactement comme pour reconstruire, mais
 *      chaque appel de transformée est noté au lieu d'être calculé, et les
 *      autres fonctions de pixels ne font rien ;
 *   3. les notes deviennent une liste de jobs GPU + un tampon de coefficients.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "src/internal.h"
#include "src/tables.h"
#include "src/scan.h"

#include "av1_pass1.h"

/* mêmes valeurs que ss_size_mul dans dav1d/src/decode.c */
static const uint8_t SIZE_MUL[4][2] = {
    [DAV1D_PIXEL_LAYOUT_I400] = {  4, 4 },
    [DAV1D_PIXEL_LAYOUT_I420] = {  6, 5 },
    [DAV1D_PIXEL_LAYOUT_I422] = {  8, 6 },
    [DAV1D_PIXEL_LAYOUT_I444] = { 12, 8 },
};

typedef struct Rec {
    const void *dst, *cf;
    int tx, txtp, eob;
    int op_idx;            /* opération RESID correspondante */
} Rec;

/* arguments de la dernière préparation de bords de dav1d (voir le hook) */
typedef struct Pend {
    int valid, x, hl, y, ht, w, h, ef, angle, mode, tw, th, fe;
} Pend;

typedef void (*itx_any_fn)(void *dst, ptrdiff_t stride, void *cf, int eob, int bdmax);

typedef struct Bridge {
    Av1P1Callback cb;
    void *opaque;
    int flags;

    /* contextes DSP de remplacement, par profondeur (0 = 8 bits, 1 = haute) */
    int split;                /* fils multiples : la validation se fait dans on_commit */
    int dsp_ready[2];
    Dav1dDSPContext walk_dsp[2], cap_dsp[2];
    itx_any_fn orig_itx[2][N_RECT_TX_SIZES][N_TX_TYPES_PLUS_LL];
    const Dav1dDSPContext *saved_dsp;
    int hbd;

    /* enregistrement du parcours */
    Rec *rec;
    size_t n_rec, cap_rec;

    /* trame courante, au format av1gpu */
    Av1P1Frame fr;
    int32_t *lfe;
    size_t lfe_n, lfe_cap;
    uint8_t *lvb;             /* copie des niveaux de déblocage */
    int zeroed;               /* coefficients déjà remis à zéro par build_jobs */
    /* tables d'adresses de la trame en cours (locate, find_src) */
    struct { const uint8_t *base, *end; uint32_t stride; int slot, pl, id; uint64_t rcp; } sm[21];
    int nsm, sm_last;
    const uint8_t *cbase[3], *cend[3];
    uint32_t cstride[3];
    uint64_t crcp[3];          /* ceil(2^42 / cstride), 0 : division ordinaire */
    int bps_shift;
    size_t lvb_cap;
    void *lfs; size_t lfs_cap;   /* tri des enregistrements de déblocage */
    int32_t *lre;
    size_t lre_n, lre_cap;
    int32_t *cdefe;
    size_t cdefe_n, cdefe_cap;
    Av1TxJob *jobs;
    size_t jobs_cap;
    int32_t *coefs;
    size_t coefs_cap;

    /* capture de vérification */
    uint16_t *cap_pred, *cap_recon;
    size_t cap_pix_n, cap_pix_cap, cap_recon_cap;
    int32_t *cap_coefs;
    size_t cap_coefs_n, cap_coefs_cap;

    /* capture des prédictions */
    Av1IpredCap *ip;
    size_t n_ip, cap_ip;
    int32_t *ip_pool;
    size_t ip_pool_n, ip_pool_cap;
    void (*orig_intra[2][N_IMPL_INTRA_PRED_MODES])(void);
    void (*orig_cfl_pred[2][DC_128_PRED + 1])(void);
    void (*orig_cfl_ac[2][3])(void);
    void (*orig_pal[2])(void);

    /* opérations de reconstruction (parcours) */
    Dav1dFrameContext *cur_f;
    Av1Op *ops;
    size_t n_ops, cap_ops;
    int32_t *opool;
    size_t opool_n, opool_cap;
    size_t ac_n;
    int cur_ac_op, cur_ac_off;
    Pend pend;
    long pair_err;

    /* inter : références vues pendant le parcours, dernier emu_edge, fonctions non gérées */
    Av1RefPic refs[8];
    int n_refs;
    long n_unsup;
    long unsup_kind[8];
    /* prédiction composée : sources « prep » en attente (par pointeur de tampon), masque calculé */
    struct { const void *ptr; int valid, id, pl, sx, sy, cw, ch, mx, my, f2d, w, h; } pend_mct[4];
    int n_pend_mct;
    /* OBMC : compensation vers un tampon de travail, en attente de blend_h / blend_v */
    Av1Op ob; const void *ob_ptr;
    /* inter-intra : prédiction intra vers un tampon, en attente de blend */
    Av1Op ii; Pend ii_pend; const void *ii_ptr;
    /* warp composé en cours : blocs 8x8 successifs d'une même source */
    const int16_t *wt_base; int wt_n, wt_nx;
    const void *seg_ptr;
    int seg_off, seg_op;
    size_t mask_n;
    struct {
        const void *dst, *src;
        ptrdiff_t dst_stride, src_stride;
        int bw, bh, iw, ih, x, y;
    } emu;
    const void *live[8];      /* image de chacun des 8 emplacements de référence */
} Bridge;

extern int (*dav1d_av1gpu_edge_hook)(int, int, int, int, int, int, int, int, int, int, int, int);

/* Pont du fil courant : avec plusieurs fils consommateurs (av1p1_set_workers),
 * chaque fil a son propre pont (état du parcours, tampons de la trame). */
static __thread Bridge *g_br;
static __thread int g_walking;   /* crochet de bords actif (parcours en cours sur ce fil) */
static Bridge *g_master;          /* pont créé par av1p1_attach */
static const void *g_live[8];     /* emplacements de référence : mis à jour dans l'ordre (commit) */
static pthread_mutex_t g_mtx = PTHREAD_MUTEX_INITIALIZER;
static int g_master_used;
static int g_gen;                 /* incrémenté à chaque av1p1_attach (nouveau décodeur) */
static __thread int g_br_gen;

/* causes des fonctions non gérées (voir Av1P1Frame.unsup_kind) */
enum { UK_OTHER, UK_BLEND, UK_BLEND_DIR, UK_WARP, UK_SCALED, UK_INTRA_BUF, UK_COUNT };
static void unsup(int k) { g_br->n_unsup++; g_br->unsup_kind[k]++; }

int av1p1_tx_w(int tx) { return dav1d_txfm_dimensions[tx].w * 4; }
int av1p1_tx_h(int tx) { return dav1d_txfm_dimensions[tx].h * 4; }

static void *grow(void *p, size_t *cap, size_t need, size_t elem)
{
    if (need <= *cap) return p;
    size_t n = *cap ? *cap : 1024;
    while (n < need) n *= 2;
    p = realloc(p, n * elem);
    if (!p) abort();
    *cap = n;
    return p;
}

static Av1P1Realloc coef_re;
static void *coef_op;
void av1p1_set_coef_alloc(Av1P1Realloc fn, void *opaque) { coef_re = fn; coef_op = opaque; }
/* Tampons lus par le GPU (coefficients, déblocage, niveaux, CDEF) : alloués
 * par le crochet quand il est installé (mémoire Vulkan, sans copie) ;
 * cap en éléments de elem octets. */
static void *grow_gpu(void *p, size_t *cap, size_t need, size_t elem)
{
    if (!coef_re) return grow(p, cap, need, elem);
    if (need <= *cap) return p;
    size_t n = *cap ? *cap : (65536 + elem - 1) / elem;
    while (n < need) n *= 2;
    p = coef_re(coef_op, p, *cap * elem, n * elem);
    if (!p) abort();
    *cap = n;
    return p;
}

/* ---- enregistreur (parcours) -------------------------------------------- */

static inline int rd_px_(const void *p, ptrdiff_t idx, int hbd)
{
    return hbd ? ((const uint16_t *)p)[idx] : ((const uint8_t *)p)[idx];
}

/* Plan et position d'un pointeur de pixel dans l'image courante de dav1d.
 * Les plans sont dans des allocations distinctes : c'est le plan dont le
 * début est le plus proche en dessous du pointeur. */
static int locate(const Dav1dFrameContext *f, const void *dst, int *plane, int *x, int *y)
{
    const Bridge *br = g_br;
    const uint8_t *d = dst;
    (void)f;
    for (int pl = 0; pl < 3; pl++)
        if (d >= br->cbase[pl] && d < br->cend[pl]) {
            const uint32_t off = (uint32_t)(d - br->cbase[pl]);
            *plane = pl;
            *y = br->crcp[pl] ? (int)(((uint64_t)off * br->crcp[pl]) >> 42) : (int)(off / br->cstride[pl]);
            *x = (int)((off - (uint32_t)*y * br->cstride[pl]) >> br->bps_shift);
            return 1;
        }
    *plane = 0; *x = *y = 0;
    return 0;   /* tampon de travail de dav1d, pas l'image */
}

static Av1Op *new_op(Bridge *br, int kind)
{
    br->ops = grow(br->ops, &br->cap_ops, br->n_ops + 1, sizeof(Av1Op));
    Av1Op *o = &br->ops[br->n_ops++];
    memset(o, 0, sizeof(*o));
    o->kind = kind;
    return o;
}

static uint32_t opool_alloc(Bridge *br, size_t n)
{
    br->opool = grow(br->opool, &br->opool_cap, br->opool_n + n, 4);
    uint32_t off = (uint32_t)br->opool_n;
    br->opool_n += n;
    return off;
}

static void record(int tx, int txtp, void *dst, void *cf, int eob)
{
    Bridge *br = g_br;
    br->rec = grow(br->rec, &br->cap_rec, br->n_rec + 1, sizeof(Rec));
    br->rec[br->n_rec++] = (Rec){ dst, cf, tx, txtp, eob, (int)br->n_ops };
    Av1Op *o = new_op(br, AV1_OP_RESID);
    int pl, x, y;
    locate(br->cur_f, dst, &pl, &x, &y);
    o->plane = pl; o->x = x; o->y = y;
    o->w = av1p1_tx_w(tx); o->h = av1p1_tx_h(tx);
    o->mode = tx; o->angle = txtp; o->a = eob;
}

/* rend 1 : dav1d peut sauter la copie des pixels de bord (parcours seulement) */
static int edge_hook(int x, int hl, int y, int ht, int w, int h, int ef, int angle,
                     int mode, int tw, int th, int fe)
{
    if (!g_walking) return 0;
    g_br->pend = (Pend){ 1, x, hl, y, ht, w, h, ef, angle, mode, tw, th, fe };
    return !(g_br->flags & AV1P1_CAPTURE);
}

static void fill_edge(Bridge *br, Av1Op *o, int px, int py)
{
    const Pend *p = &br->pend;
    if (!p->valid || p->x * 4 != px || p->y * 4 != py) br->pair_err++;
    o->flags = (p->hl ? AV1_OPF_LEFT : 0) | (p->ht ? AV1_OPF_TOP : 0) |
               ((p->ef & 1) ? AV1_OPF_TR : 0) | ((p->ef & 8) ? AV1_OPF_BL : 0) |
               (p->fe ? AV1_OPF_FEDGE : 0);
    o->tile_w4 = p->w;
    o->tile_h4 = p->h;
    br->pend.valid = 0;
}

/* ---- enregistreurs de prédictions (parcours) ---------------------------- */

static void walk_intra(int m, void *dst, int w, int h, int angle, int mw, int mh)
{
    Bridge *br = g_br;
    Av1Op *o = new_op(br, AV1_OP_INTRA);
    int pl, x, y;
    if (!locate(br->cur_f, dst, &pl, &x, &y)) {   /* inter-intra : suite dans walk_blend */
        br->n_ops--;
        br->ii = (Av1Op){ .kind = AV1_OP_INTRA, .w = w, .h = h, .mode = m, .angle = angle, .a = mw, .b = mh };
        br->ii_pend = br->pend;
        br->ii_ptr = dst;
        br->pend.valid = 0;
        return;
    }
    o->plane = pl; o->x = x; o->y = y; o->w = w; o->h = h;
    o->mode = m; o->angle = angle; o->a = mw; o->b = mh;
    fill_edge(br, o, x, y);
}

static void walk_cflp(int m, void *dst, int w, int h, int alpha)
{
    Bridge *br = g_br;
    Av1Op *o = new_op(br, AV1_OP_CFL_PRED);
    int pl, x, y;
    if (!locate(br->cur_f, dst, &pl, &x, &y)) { br->n_ops--; unsup(UK_INTRA_BUF); br->pend.valid = 0; return; }
    o->plane = pl; o->x = x; o->y = y; o->w = w; o->h = h;
    o->mode = m; o->angle = alpha;
    o->aux0 = br->cur_ac_off; o->aux2 = br->cur_ac_op;
    fill_edge(br, o, x, y);
}

static void walk_cfla(int m, const void *ypx, int w_pad, int h_pad, int cw, int ch)
{
    static const uint8_t ss[3][2] = { { 1, 1 }, { 1, 0 }, { 0, 0 } }; /* 420, 422, 444 */
    Bridge *br = g_br;
    int pl, lx, ly;
    locate(br->cur_f, ypx, &pl, &lx, &ly);
    br->cur_ac_op = (int)br->n_ops;
    Av1Op *o = new_op(br, AV1_OP_CFL_AC);
    o->plane = 1; o->x = lx >> ss[m][0]; o->y = ly >> ss[m][1]; o->w = cw; o->h = ch;
    o->mode = lx; o->angle = ly; o->a = w_pad; o->b = h_pad;
    o->flags = ss[m][0] | (ss[m][1] << 1);
    o->aux0 = br->cur_ac_off = (int)br->ac_n;
    br->ac_n += (size_t)cw * ch;
}

static void walk_pal(void *dst, const void *pal, const uint8_t *idx, int w, int h)
{
    Bridge *br = g_br;
    int pl, x, y;
    locate(br->cur_f, dst, &pl, &x, &y);
    const uint32_t po = opool_alloc(br, 8);
    for (int i = 0; i < 8; i++) br->opool[po + i] = rd_px_(pal, i, br->hbd);
    const uint32_t io = opool_alloc(br, (size_t)w * h / 2);
    for (int i = 0; i < w * h / 2; i++) br->opool[io + i] = idx[i];
    Av1Op *o = new_op(br, AV1_OP_PAL);
    o->plane = pl; o->x = x; o->y = y; o->w = w; o->h = h;
    o->aux0 = (int32_t)po; o->aux1 = (int32_t)io;
}

/* ---- inter : compensation de mouvement simple ------------------------------ */



static int ref_id(Bridge *br, const Dav1dFrameContext *f, int slot)
{
    const Dav1dThreadPicture *rp = &f->refp[slot];
    for (int i = 0; i < br->n_refs; i++)
        if (br->refs[i].data[0] == rp->p.data[0]) return i;
    if (br->n_refs >= 8) return -1;
    Av1RefPic *r = &br->refs[br->n_refs];
    for (int p = 0; p < 3; p++) {
        r->data[p] = rp->p.data[p];
        r->stride[p] = rp->p.stride[p ? 1 : 0];
    }
    r->w = rp->p.p.w;
    r->h = rp->p.p.h;
    return br->n_refs++;
}

/* Retrouve la référence, le plan et la position que désigne un pointeur de source */
static int find_src(Bridge *br, const Dav1dFrameContext *f, const uint8_t *src,
                    int *id, int *pl_out, int *sx, int *sy)
{
    int k = br->sm_last;
    if (!(k < br->nsm && src >= br->sm[k].base && src < br->sm[k].end)) {
        for (k = 0; k < br->nsm; k++)
            if (src >= br->sm[k].base && src < br->sm[k].end) break;
        if (k == br->nsm) {     /* IntraBC : la source est l'image courante (référence -1) */
            if (!f->frame_hdr->allow_intrabc || !locate(f, src, pl_out, sx, sy)) return 0;
            *id = -1;
            return 1;
        }
        br->sm_last = k;
    }
    if (br->sm[k].id == -2) br->sm[k].id = ref_id(br, f, br->sm[k].slot);
    const uint32_t off = (uint32_t)(src - br->sm[k].base);
    *id = br->sm[k].id;
    *pl_out = br->sm[k].pl;
    /* division par multiplication : exacte tant que off * stride < 2^42 */
    *sy = br->sm[k].rcp ? (int)(((uint64_t)off * br->sm[k].rcp) >> 42) : (int)(off / br->sm[k].stride);
    *sx = (int)((off - (uint32_t)*sy * br->sm[k].stride) >> br->bps_shift);
    return *id >= 0;
}

/* image dans laquelle locate() cherche les destinations */
static void set_cur_map(Bridge *br, const Dav1dPicture *pic)
{
    for (int pl = 0; pl < 3; pl++) {
        const ptrdiff_t stride = pic->stride[pl ? 1 : 0];
        const int ssv = pl && pic->p.layout == DAV1D_PIXEL_LAYOUT_I420;
        const int rows = ((pic->p.h + 127) & ~127) >> ssv;
        br->cbase[pl] = pic->data[pl];
        br->cend[pl] = pic->data[pl] ? (const uint8_t *)pic->data[pl] + stride * rows : NULL;
        br->cstride[pl] = (uint32_t)stride;
        br->crcp[pl] = stride > 0 && (uint64_t)stride * stride * rows < (1ull << 42) ?
            ((1ull << 42) + (uint64_t)stride - 1) / (uint64_t)stride : 0;
    }
}

/* tables d'adresses de la trame : plans de l'image courante et des références */
static void build_addr_maps(Bridge *br, const Dav1dFrameContext *f)
{
    br->bps_shift = f->seq_hdr->hbd ? 1 : 0;
    set_cur_map(br, &f->cur);
    br->nsm = 0;
    br->sm_last = 0;
    for (int pl = 0; pl < 3; pl++)
        for (int slot = 0; slot < 7; slot++) {
            const Dav1dThreadPicture *rp = &f->refp[slot];
            const uint8_t *base = rp->p.data[pl];
            if (!base || base == f->cur.data[pl]) continue;
            const ptrdiff_t stride = rp->p.stride[pl ? 1 : 0];
            const int ssv = pl && f->cur.p.layout == DAV1D_PIXEL_LAYOUT_I420;
            const int rows = (((rp->p.p.h + 127) & ~127) >> ssv);
            br->sm[br->nsm].base = base;
            br->sm[br->nsm].end = base + stride * rows;
            br->sm[br->nsm].stride = (uint32_t)stride;
            /* ceil(2^42 / stride), si la division par multiplication reste exacte sur tout le plan */
            br->sm[br->nsm].rcp = (uint64_t)stride * stride * rows < (1ull << 42) ?
                ((1ull << 42) + (uint64_t)stride - 1) / (uint64_t)stride : 0;
            br->sm[br->nsm].slot = slot;
            br->sm[br->nsm].pl = pl;
            br->sm[br->nsm].id = -2;
            br->nsm++;
        }
}

static void walk_emu(intptr_t bw, intptr_t bh, intptr_t iw, intptr_t ih, intptr_t x, intptr_t y,
                     void *dst, ptrdiff_t dst_stride, const void *src, ptrdiff_t src_stride)
{
    Bridge *br = g_br;
    br->emu.dst = dst; br->emu.src = src;
    br->emu.dst_stride = dst_stride; br->emu.src_stride = src_stride;
    br->emu.bw = (int)bw; br->emu.bh = (int)bh; br->emu.iw = (int)iw; br->emu.ih = (int)ih;
    br->emu.x = (int)x; br->emu.y = (int)y;
}

typedef struct SrcDesc { int id, pl, sx, sy, cw, ch; } SrcDesc;

/* Source d'une compensation de mouvement : référence, plan, position, taille du plan */
static int resolve_src(Bridge *br, const void *src, SrcDesc *d)
{
    const Dav1dFrameContext *f = br->cur_f;
    const int bps = f->seq_hdr->hbd ? 2 : 1;
    const uint8_t *sp = src, *eb = br->emu.dst;
    const int in_emu = eb && sp >= eb && sp - eb < br->emu.dst_stride * br->emu.bh;
    int pl, id, sx, sy;
    if (in_emu) {
        const ptrdiff_t off = sp - eb;
        const int ex = (int)((off % br->emu.dst_stride) / bps), ey = (int)(off / br->emu.dst_stride);
        int dx, dy;
        if (!find_src(br, f, br->emu.src, &id, &pl, &dx, &dy)) return 0;
        sx = br->emu.x + ex;
        sy = br->emu.y + ey;
        d->cw = br->emu.iw;
        d->ch = br->emu.ih;
    } else {
        if (!find_src(br, f, sp, &id, &pl, &sx, &sy)) return 0;
        const int ssh = pl && f->cur.p.layout != DAV1D_PIXEL_LAYOUT_I444;
        const int ssv = pl && f->cur.p.layout == DAV1D_PIXEL_LAYOUT_I420;
        d->cw = id < 0 ? (f->bw * 4) >> ssh : (br->refs[id].w + ssh) >> ssh;
        d->ch = id < 0 ? (f->bh * 4) >> ssv : (br->refs[id].h + ssv) >> ssv;
    }
    d->id = id; d->pl = pl; d->sx = sx; d->sy = sy;
    return 1;
}

/* dx, dy : pas en 1/1024 de pixel si la référence a une autre taille, 0 sinon */
static void walk_mc(int f2d, void *dst, const void *src, int w, int h, int mx, int my, int dx, int dy)
{
    Bridge *br = g_br;
    int pl, x, y;
    SrcDesc d;
    const int direct = locate(br->cur_f, dst, &pl, &x, &y);
    if (!resolve_src(br, src, &d)) { br->ob_ptr = NULL; unsup(UK_OTHER); return; }
    Av1Op *o = direct ? new_op(br, AV1_OP_MC) : &br->ob;
    if (!direct) {      /* tampon de travail : OBMC, suite dans walk_blend_dir */
        memset(o, 0, sizeof(*o));
        o->kind = AV1_OP_MC;
        br->ob_ptr = dst;
        pl = d.pl;
    }
    if (dx) { f2d += 16; o->e[0] = dx; o->e[1] = dy; }
    o->plane = pl; o->x = x; o->y = y; o->w = w; o->h = h;
    o->mode = f2d; o->angle = mx; o->a = my;
    o->b = d.sx; o->flags = d.sy;
    o->tile_w4 = d.id;         /* numéro de référence ; remplacé par la position dans le tampon */
    o->aux0 = d.cw; o->aux1 = d.ch;
}

/* OBMC : mélange du tampon avec l'image ; dir 0 = voisin du haut (poids par ligne), 1 = gauche */
static void walk_blend_dir(void *dst, const void *tmp, int w, int h, int dir)
{
    Bridge *br = g_br;
    int pl, x, y;
    if (br->ob_ptr != tmp || !locate(br->cur_f, dst, &pl, &x, &y) || pl != br->ob.plane) { unsup(UK_BLEND_DIR); return; }
    br->ob_ptr = NULL;
    Av1Op *o = new_op(br, AV1_OP_MC);
    *o = br->ob;
    o->x = x; o->y = y;
    o->aux2 = dir ? w | 256 : h;
    memcpy(&o->e[4], &dav1d_obmc_masks[dir ? w : h], (size_t)(dir ? w : h));    /* poids, 32 octets au plus */
}
static void walk_blend_v(void *dst, ptrdiff_t ds, const void *tmp, int w, int h) { (void)ds; walk_blend_dir(dst, tmp, w, h, 1); }
static void walk_blend_h(void *dst, ptrdiff_t ds, const void *tmp, int w, int h) { (void)ds; walk_blend_dir(dst, tmp, w, h, 0); }

/* inter-intra : la prédiction intra en attente devient une opération qui se mélange à l'image */
static void walk_blend(void *dst, ptrdiff_t ds, const void *tmp, int w, int h, const uint8_t *mask)
{
    (void)ds;
    Bridge *br = g_br;
    int pl, x, y;
    if (br->ii_ptr != tmp || !locate(br->cur_f, dst, &pl, &x, &y) || w != br->ii.w || h != br->ii.h) { unsup(UK_BLEND); return; }
    br->ii_ptr = NULL;
    const uint32_t po = opool_alloc(br, (size_t)w * h);
    for (int i = 0; i < w * h; i++) br->opool[po + i] = mask[i];
    Av1Op *o = new_op(br, AV1_OP_INTRA);
    *o = br->ii;
    o->plane = pl; o->x = x; o->y = y;
    o->aux1 = (int32_t)po + 1;
    br->pend = br->ii_pend;
    fill_edge(br, o, x, y);
}

/* warp8x8 : bloc 8x8 ; mode 10, abcd dans e[0..3] ; la source désigne le pixel (dx, dy) */
static void walk_warp8x8(void *dst, ptrdiff_t ds, const void *src, ptrdiff_t ss,
                         const int16_t *abcd, int mx, int my, int bdmax)
{
    (void)ds; (void)ss; (void)bdmax;
    Bridge *br = g_br;
    int pl, x, y;
    SrcDesc d;
    if (!locate(br->cur_f, dst, &pl, &x, &y) || !resolve_src(br, src, &d)) { unsup(UK_WARP); return; }
    Av1Op *o = new_op(br, AV1_OP_MC);
    o->plane = pl; o->x = x; o->y = y; o->w = 8; o->h = 8;
    o->mode = 10; o->angle = mx; o->a = my;
    o->b = d.sx; o->flags = d.sy;
    o->tile_w4 = d.id;
    o->aux0 = d.cw; o->aux1 = d.ch;
    for (int i = 0; i < 4; i++) o->e[i] = abcd[i];
}

/* ---- déblocage : chaque appel de dav1d devient une liste d'arêtes de 4 pixels ---- */

/* Un enregistrement par appel : le GPU retrouve lui-même les arêtes (bits des
 * masques), leur niveau (copie des niveaux de dav1d) et la largeur du filtre. */
static void lf_rec(int dir, int uv, void *dst, const uint32_t *vmask, const uint8_t (*l)[2],
                   ptrdiff_t b4s, const Av1FilterLUT *lut)
{
    Bridge *br = g_br;
    const Dav1dFrameContext *f = br->cur_f;
    int pl, x0, y0;
    if (!locate(f, dst, &pl, &x0, &y0)) { unsup(UK_OTHER); return; }
    const unsigned vm = vmask[0] | vmask[1] | (uv ? 0 : vmask[2]);
    if (!vm) return;
    if (br->lfe_n + 8 > br->lfe_cap) br->lfe = grow_gpu(br->lfe, &br->lfe_cap, br->lfe_n + 8, 4);
    if (br->lfe_n == 0) {          /* seuils de la trame, en tête */
        for (int L = 0; L < 64; L++) br->lfe[L] = lut->e[L] | (lut->i[L] << 8);
        br->lfe_n = 64;
    }
    int32_t *e = &br->lfe[br->lfe_n];
    br->lfe_n += 8;
    e[0] = x0; e[1] = y0; e[2] = dir | (uv << 1) | (pl << 2);
    e[3] = (int32_t)vmask[0]; e[4] = (int32_t)vmask[1]; e[5] = uv ? 0 : (int32_t)vmask[2];
    e[6] = (int32_t)((const uint8_t *)l - (const uint8_t *)f->lf.level[0]);
    e[7] = (int32_t)b4s;
}

#define LF_FN(name, dir, uv) \
    static void name(void *dst, ptrdiff_t st, const uint32_t *m, const uint8_t (*l)[2], \
                     ptrdiff_t b4s, const Av1FilterLUT *lut, int n, int bd) \
    { (void)st; (void)n; (void)bd; lf_rec(dir, uv, dst, m, l, b4s, lut); }
LF_FN(walk_lf_hy, 0, 0)
LF_FN(walk_lf_vy, 1, 0)
LF_FN(walk_lf_huv, 0, 1)
LF_FN(walk_lf_vuv, 1, 1)

/* ---- CDEF : chaque appel de dav1d (un bloc) est enregistré ; direction et
 * variance sont calculées par le GPU, pas par le CPU (pas de pixels ici) ---- */

static int cdef_dir_fake(const void *img, ptrdiff_t stride, unsigned *var, int bd)
{
    (void)img; (void)stride; (void)bd;
    *var = 1u << 30;     /* force maximale : adjust_strength rend la force inchangée */
    return 0;
}

static void cdef_rec(int w, int h, void *dst, int pri, int sec, int damping, int edges)
{
    Bridge *br = g_br;
    int pl, x, y;
    if (!locate(br->cur_f, dst, &pl, &x, &y)) { unsup(UK_OTHER); return; }
    const Dav1dFrameContext *f = br->cur_f;
    if (br->cdefe_n + 8 > br->cdefe_cap) br->cdefe = grow_gpu(br->cdefe, &br->cdefe_cap, br->cdefe_n + 8, 4);
    int32_t *e = &br->cdefe[br->cdefe_n];
    br->cdefe_n += 8;
    e[0] = x; e[1] = y; e[2] = pl;
    e[3] = w | (h << 8) | ((f->cur.p.layout != DAV1D_PIXEL_LAYOUT_I444) << 16) |
           ((f->cur.p.layout == DAV1D_PIXEL_LAYOUT_I420) << 17) |
           ((f->cur.p.layout == DAV1D_PIXEL_LAYOUT_I422) << 18);
    e[4] = pri; e[5] = sec; e[6] = damping; e[7] = edges;
}

/* Enregistrement direct (même format que cdef_rec), position connue */
static void cdef_put(Bridge *br, int x, int y, int pl, int w, int h, int pri, int sec, int damping, int edges)
{
    const Dav1dFrameContext *f = br->cur_f;
    if (br->cdefe_n + 8 > br->cdefe_cap) br->cdefe = grow_gpu(br->cdefe, &br->cdefe_cap, br->cdefe_n + 8, 4);
    int32_t *e = &br->cdefe[br->cdefe_n];
    br->cdefe_n += 8;
    e[0] = x; e[1] = y; e[2] = pl;
    e[3] = w | (h << 8) | ((f->cur.p.layout != DAV1D_PIXEL_LAYOUT_I444) << 16) |
           ((f->cur.p.layout == DAV1D_PIXEL_LAYOUT_I420) << 17) |
           ((f->cur.p.layout == DAV1D_PIXEL_LAYOUT_I422) << 18);
    e[4] = pri; e[5] = sec; e[6] = damping; e[7] = edges;
}

/* Décisions de dav1d_cdef_brow (cdef_apply_tmpl.c) pour toute la trame, sans
 * toucher aux pixels : blocs sautés, forces, bords disponibles. La direction et
 * la variance (donc l'ajustement de force) sont calculées par le GPU. */
static void cdef_frame(Bridge *br, const Dav1dFrameContext *f)
{
    const int bm8 = f->cur.p.bpc - 8;
    const int damping = f->frame_hdr->cdef.damping + bm8;
    const enum Dav1dPixelLayout layout = f->cur.p.layout;
    const int ss_hor = layout != DAV1D_PIXEL_LAYOUT_I444, ss_ver = layout == DAV1D_PIXEL_LAYOUT_I420;
    const int uvw = layout == DAV1D_PIXEL_LAYOUT_I444 ? 8 : 4;
    const int uvh = layout == DAV1D_PIXEL_LAYOUT_I420 ? 4 : 8;
    const int sb64w = f->sb128w << 1;
    for (int by = 0; by < f->bh; by += 2) {
        const Av1Filter *lflvl = f->lf.mask + (by >> 5) * f->sb128w;
        const int by_idx = (by & 30) >> 1;
        const int etb = (by > 0 ? CDEF_HAVE_TOP : 0) | (by + 2 < f->bh ? CDEF_HAVE_BOTTOM : 0);
        for (int sbx = 0; sbx < sb64w; sbx++) {
            const int sb128x = sbx >> 1;
            const int sb64_idx = ((by & 16) >> 3) + (sbx & 1);
            const int cdef_idx = lflvl[sb128x].cdef_idx[sb64_idx];
            if (cdef_idx == -1) continue;
            const int y_lvl = f->frame_hdr->cdef.y_strength[cdef_idx];
            const int uv_lvl = f->frame_hdr->cdef.uv_strength[cdef_idx];
            if (!y_lvl && !uv_lvl) continue;
            const uint16_t (*noskip_row)[2] = &lflvl[sb128x].noskip_mask[by_idx];
            const unsigned noskip = (unsigned)noskip_row[0][1] << 16 | noskip_row[0][0];
            const int y_pri = (y_lvl >> 2) << bm8;
            int y_sec = y_lvl & 3;
            y_sec += y_sec == 3;
            y_sec <<= bm8;
            const int uv_pri = (uv_lvl >> 2) << bm8;
            int uv_sec = uv_lvl & 3;
            uv_sec += uv_sec == 3;
            uv_sec <<= bm8;
            const int bx_end = imin((sbx + 1) * 16, f->bw);
            for (int bx = sbx * 16; bx < bx_end; bx += 2) {
                if (!(noskip & (3U << (bx & 30)))) continue;
                const int edges = etb | (bx > 0 ? CDEF_HAVE_LEFT : 0) | (bx + 2 < f->bw ? CDEF_HAVE_RIGHT : 0);
                if (y_pri || y_sec)
                    cdef_put(br, bx * 4, by * 4, 0, 8, 8, y_pri, y_sec, damping, edges);
                if (uv_lvl && layout != DAV1D_PIXEL_LAYOUT_I400)
                    for (int pl = 1; pl <= 2; pl++)
                        cdef_put(br, bx * 4 >> ss_hor, by * 4 >> ss_ver, pl, uvw, uvh, uv_pri, uv_sec, damping - 1, edges);
            }
        }
    }
}

/* CDEF par masques : le GPU refait les décisions de cdef_frame à partir des
 * données brutes de dav1d (cdef_idx, noskip_mask) ; renvoie 0 s'il n'y a rien à filtrer. */
static int cdef_masks_frame(Bridge *br, const Dav1dFrameContext *f)
{
    const int na = f->sb128w * f->sb128h;
    int any = 0;
    for (int i = 0; i < na && !any; i++)
        for (int k = 0; k < 4; k++) {
            const int ci = f->lf.mask[i].cdef_idx[k];
            if (ci != -1 && (f->frame_hdr->cdef.y_strength[ci] || f->frame_hdr->cdef.uv_strength[ci])) { any = 1; break; }
        }
    if (!any) return 0;
    const size_t n = 8 + (size_t)na * 17, n8 = (n + 7) & ~(size_t)7;
    br->cdefe = grow_gpu(br->cdefe, &br->cdefe_cap, n8, 4);
    for (int i = 0; i < 8; i++)
        br->cdefe[i] = f->frame_hdr->cdef.y_strength[i] | (f->frame_hdr->cdef.uv_strength[i] << 8);
    int32_t *o = br->cdefe + 8;
    for (int i = 0; i < na; i++, o += 17) {
        memcpy(o, f->lf.mask[i].cdef_idx, 4);
        memcpy(o + 1, f->lf.mask[i].noskip_mask, 64);
    }
    for (size_t i = n; i < n8; i++) br->cdefe[i] = 0;
    br->cdefe_n = n8;
    br->fr.cdef_masks = 1;
    const int p[5] = { f->bw, f->bh, f->sb128w, (int)f->cur.p.layout,
                       f->frame_hdr->cdef.damping + f->cur.p.bpc - 8 };
    memcpy(br->fr.cdef_p, p, sizeof(p));
    return 1;
}

static int cmp8(const void *a, const void *b) { return memcmp(a, b, 32); }

#define CDEF_FN(name, w, h) \
    static void name(void *dst, ptrdiff_t st, const void *l, const void *t, const void *b, \
                     int pri, int sec, int dir, int damping, int edges, int bd) \
    { (void)st; (void)l; (void)t; (void)b; (void)dir; (void)bd; cdef_rec(w, h, dst, pri, sec, damping, edges); }
CDEF_FN(walk_cdef88, 8, 8)
CDEF_FN(walk_cdef48, 4, 8)
CDEF_FN(walk_cdef44, 4, 4)

/* ---- restauration de boucle : un appel de dav1d = un segment (unité x bande) ---- */

static int32_t *lr_new(void *p, int w, int h, int type)
{
    Bridge *br = g_br;
    int pl, x, y;
    if (!locate(br->cur_f, p, &pl, &x, &y)) { unsup(UK_OTHER); return NULL; }
    const Dav1dFrameContext *f = br->cur_f;
    if (br->lre_n + 16 > br->lre_cap) {
        br->lre_cap = br->lre_cap ? br->lre_cap * 2 : 1 << 14;
        br->lre = realloc(br->lre, br->lre_cap * sizeof(int32_t));
    }
    int32_t *e = &br->lre[br->lre_n];
    br->lre_n += 16;
    memset(e, 0, 16 * sizeof(int32_t));
    const int ssh = pl && f->cur.p.layout != DAV1D_PIXEL_LAYOUT_I444;
    const int ssv = pl && f->cur.p.layout == DAV1D_PIXEL_LAYOUT_I420;
    e[0] = x; e[1] = y; e[2] = pl; e[3] = w; e[4] = h; e[5] = type | (ssv << 8);
    e[14] = (f->sr_cur.p.p.w + ssh) >> ssh;
    e[15] = (f->sr_cur.p.p.h + ssv) >> ssv;
    return e;
}

#define LR_WIENER_FN(name) \
    static void name(void *p, ptrdiff_t st, const void *l, const void *lpf, int w, int h, \
                     const LooprestorationParams *par, int edges, int bd) \
    { \
        (void)st; (void)l; (void)lpf; (void)edges; (void)bd; \
        int32_t *e = lr_new(p, w, h, 0); \
        if (!e) return; \
        for (int i = 0; i < 4; i++) { e[6 + i] = par->filter[0][i]; e[10 + i] = par->filter[1][i]; } \
    }
LR_WIENER_FN(walk_lr_wiener7)
LR_WIENER_FN(walk_lr_wiener5)

#define LR_SGR_FN(name, mode) \
    static void name(void *p, ptrdiff_t st, const void *l, const void *lpf, int w, int h, \
                     const LooprestorationParams *par, int edges, int bd) \
    { \
        (void)st; (void)l; (void)lpf; (void)edges; (void)bd; \
        int32_t *e = lr_new(p, w, h, 1); \
        if (!e) return; \
        e[6] = (int32_t)par->sgr.s0; e[7] = (int32_t)par->sgr.s1; \
        e[8] = par->sgr.w0; e[9] = par->sgr.w1; e[10] = mode; \
    }
LR_SGR_FN(walk_lr_sgr5, 0)
LR_SGR_FN(walk_lr_sgr3, 1)
LR_SGR_FN(walk_lr_sgrmix, 2)

/* ---- prédiction composée : sources « prep » puis combinaison ---------------- */

static void walk_mct(int f2d, void *tmp, const void *src, int w, int h, int mx, int my, int dx, int dy)
{
    Bridge *br = g_br;
    SrcDesc d;
    if (!resolve_src(br, src, &d)) { br->n_unsup++; return; }
    if (dx) f2d |= 32 | dx << 6 | dy << 18;
    int k = -1;
    for (int i = 0; i < br->n_pend_mct; i++) if (br->pend_mct[i].ptr == tmp) k = i;
    if (k < 0) {
        if (br->n_pend_mct == 4) br->n_pend_mct = 0;   /* ne devrait pas arriver : 2 en vol */
        k = br->n_pend_mct++;
    }
    br->pend_mct[k].ptr = tmp;
    br->pend_mct[k].id = d.id; br->pend_mct[k].pl = d.pl; br->pend_mct[k].sx = d.sx;
    br->pend_mct[k].sy = d.sy; br->pend_mct[k].cw = d.cw; br->pend_mct[k].ch = d.ch;
    br->pend_mct[k].mx = mx; br->pend_mct[k].my = my; br->pend_mct[k].f2d = f2d;
    br->pend_mct[k].w = w; br->pend_mct[k].h = h;
    br->pend_mct[k].valid = 1;
}

/* source « prep » warpée : un appel par bloc 8x8, lignes de ts échantillons (= largeur du bloc) */
static void walk_warp8x8t(int16_t *tmp, ptrdiff_t ts, const void *src, ptrdiff_t ss,
                          const int16_t *abcd, int mx, int my, int bdmax)
{
    (void)ss; (void)bdmax;
    Bridge *br = g_br;
    const int16_t *next = br->wt_base && br->wt_n ?
        br->wt_base + (br->wt_n % br->wt_nx) * 8 + (ptrdiff_t)(br->wt_n / br->wt_nx) * 8 * ts : NULL;
    SrcDesc d;
    if (!resolve_src(br, src, &d)) { unsup(UK_WARP); return; }
    const uint32_t po = opool_alloc(br, 8);
    if (tmp != next || br->wt_nx != (int)(ts >> 3) || next - br->wt_base >= 128 * 128) {   /* nouvelle source */
        walk_mct(10, tmp, src, (int)ts, 0, (int)po, 0, 0, 0);
        br->wt_base = tmp; br->wt_nx = (int)(ts >> 3); br->wt_n = 0;
    }
    br->wt_n++;
    int32_t *p = (int32_t *)&br->opool[po];
    p[0] = mx; p[1] = my; p[2] = d.sx; p[3] = d.sy;
    for (int i = 0; i < 4; i++) p[4 + i] = abcd[i];
}

static int find_mct(Bridge *br, const void *p)
{
    for (int i = 0; i < br->n_pend_mct; i++)
        if (br->pend_mct[i].ptr == p && br->pend_mct[i].valid) return i;
    return -1;
}

/* Crée l'opération COMP à partir des deux sources en attente ; NULL si impossible */
static Av1Op *comp_op(Bridge *br, void *dst, const void *t1, const void *t2, int w, int h)
{
    int pl, x, y;
    const int a = find_mct(br, t1), b = find_mct(br, t2);
    if (a < 0 || b < 0 || !locate(br->cur_f, dst, &pl, &x, &y) ||
        br->pend_mct[a].pl != pl || br->pend_mct[b].pl != pl) {
        br->n_unsup++;
        return NULL;
    }
    Av1Op *o = new_op(br, AV1_OP_COMP);
    o->plane = pl; o->x = x; o->y = y; o->w = w; o->h = h;
    const int idx[2] = { a, b };
    for (int k = 0; k < 2; k++) {
        const typeof(br->pend_mct[0]) *m = &br->pend_mct[idx[k]];
        int32_t *e = &o->e[k * 8];
        e[0] = m->id; e[1] = m->cw; e[2] = m->ch; e[3] = m->sx; e[4] = m->sy;
        e[5] = m->mx; e[6] = m->my; e[7] = m->f2d;
    }
    o->aux2 = -1;
    return o;
}

static void walk_avg(void *dst, const void *t1, const void *t2, int w, int h)
{
    Av1Op *o = comp_op(g_br, dst, t1, t2, w, h);
    if (o) o->mode = 0;
}

static void walk_wavg(void *dst, const void *t1, const void *t2, int w, int h, int weight)
{
    Av1Op *o = comp_op(g_br, dst, t1, t2, w, h);
    if (o) { o->mode = 1; o->angle = weight; }
}

static void walk_mask(void *dst, const void *t1, const void *t2, int w, int h, const uint8_t *mask)
{
    Bridge *br = g_br;
    Av1Op *o = comp_op(br, dst, t1, t2, w, h);
    if (!o) return;
    o->mode = 2;
    if (mask == br->seg_ptr && br->seg_ptr) {          /* masque calculé par le luma */
        o->tile_w4 = 1; o->a = br->seg_off; o->aux2 = br->seg_op;
    } else {                                           /* masque de cale (table de dav1d) */
        const uint32_t po = opool_alloc(br, (size_t)w * h);
        for (int i = 0; i < w * h; i++) br->opool[po + i] = mask[i];
        o->tile_w4 = 0; o->a = (int32_t)po;
    }
}

static void walk_wmask(int ss, void *dst, const void *t1, const void *t2, int w, int h,
                       uint8_t *mask, int sign)
{
    Bridge *br = g_br;
    Av1Op *o = comp_op(br, dst, t1, t2, w, h);
    if (!o) return;
    const int mw = ss == 0 ? w : w >> 1, mh = ss == 2 ? h >> 1 : h;
    o->mode = 3; o->angle = sign; o->flags = ss;
    o->b = (int32_t)br->mask_n;
    br->seg_ptr = mask;
    br->seg_off = (int)br->mask_n;
    br->seg_op = (int)(br->n_ops - 1);
    br->mask_n += (size_t)mw * mh;
}

#define WALK_MCT(k) static void walk_mct_##k(void *t, const void *s, ptrdiff_t ss, int w, int h, \
    int mx, int my, int b) { walk_mct(k, t, s, w, h, mx, my, 0, 0); } \
static void walk_mcts_##k(void *t, const void *s, ptrdiff_t ss, int w, int h, \
    int mx, int my, int dx, int dy, int b) { walk_mct(k, t, s, w, h, mx, my, dx, dy); }
WALK_MCT(0) WALK_MCT(1) WALK_MCT(2) WALK_MCT(3) WALK_MCT(4) WALK_MCT(5) WALK_MCT(6) WALK_MCT(7) WALK_MCT(8) WALK_MCT(9)
static void walk_avg_fn(void *d, ptrdiff_t ds, const void *t1, const void *t2, int w, int h, int b)
{ walk_avg(d, t1, t2, w, h); }
static void walk_wavg_fn(void *d, ptrdiff_t ds, const void *t1, const void *t2, int w, int h,
                         int wt, int b)
{ walk_wavg(d, t1, t2, w, h, wt); }
static void walk_mask_fn(void *d, ptrdiff_t ds, const void *t1, const void *t2, int w, int h,
                         const uint8_t *m, int b)
{ walk_mask(d, t1, t2, w, h, m); }
#define WALK_WMASK(k) static void walk_wmask_##k(void *d, ptrdiff_t ds, const void *t1, \
    const void *t2, int w, int h, uint8_t *m, int sign, int b) { walk_wmask(k, d, t1, t2, w, h, m, sign); }
WALK_WMASK(0) WALK_WMASK(1) WALK_WMASK(2)

#define WALK_MC(k) static void walk_mc_##k(void *d, ptrdiff_t ds, const void *s, ptrdiff_t ss, \
    int w, int h, int mx, int my, int b) { walk_mc(k, d, s, w, h, mx, my, 0, 0); } \
static void walk_mcs_##k(void *d, ptrdiff_t ds, const void *s, ptrdiff_t ss, \
    int w, int h, int mx, int my, int dx, int dy, int b) { walk_mc(k, d, s, w, h, mx, my, dx, dy); }
WALK_MC(0) WALK_MC(1) WALK_MC(2) WALK_MC(3) WALK_MC(4) WALK_MC(5) WALK_MC(6) WALK_MC(7) WALK_MC(8) WALK_MC(9)

#define WALK_INTRA(m) static void walk_intra_##m(void *d, ptrdiff_t s, const void *t, int w, \
    int h, int a, int mw, int mh, int b) { walk_intra(m, d, w, h, a, mw, mh); }
WALK_INTRA(0) WALK_INTRA(1) WALK_INTRA(2) WALK_INTRA(3) WALK_INTRA(4) WALK_INTRA(5) WALK_INTRA(6)
WALK_INTRA(7) WALK_INTRA(8) WALK_INTRA(9) WALK_INTRA(10) WALK_INTRA(11) WALK_INTRA(12) WALK_INTRA(13)
#define WALK_CFLP(m) static void walk_cflp_##m(void *d, ptrdiff_t s, const void *t, int w, int h, \
    const int16_t *ac, int al, int b) { walk_cflp(m, d, w, h, al); }
WALK_CFLP(0) WALK_CFLP(1) WALK_CFLP(2) WALK_CFLP(3) WALK_CFLP(4) WALK_CFLP(5)
#define WALK_CFLA(m) static void walk_cfla_##m(int16_t *ac, const void *y, ptrdiff_t s, int wp, \
    int hp, int cw, int ch) { walk_cfla(m, y, wp, hp, cw, ch); }
WALK_CFLA(0) WALK_CFLA(1) WALK_CFLA(2)
static void walk_pal_fn(void *d, ptrdiff_t s, const void *pal, const uint8_t *idx, int w, int h)
{ walk_pal(d, pal, idx, w, h); }

/* ---- capture (vérification pendant la 2e passe CPU de dav1d) ------------- */

static void capture(int tx, int txtp, void *dst, ptrdiff_t stride, void *cf, int eob, int bdmax)
{
    Bridge *br = g_br;
    const int w = av1p1_tx_w(tx), h = av1p1_tx_h(tx);
    const int ncf = imin(w, 32) * imin(h, 32);
    const size_t need = br->cap_pix_n + (size_t)w * h;
    br->cap_pred = grow(br->cap_pred, &br->cap_pix_cap, need, 2);
    br->cap_recon = grow(br->cap_recon, &br->cap_recon_cap, need, 2);
    br->cap_coefs = grow(br->cap_coefs, &br->cap_coefs_cap, br->cap_coefs_n + ncf, 4);
    uint16_t *pp = br->cap_pred + br->cap_pix_n, *pr = br->cap_recon + br->cap_pix_n;
    int32_t *pc = br->cap_coefs + br->cap_coefs_n;
    for (int k = 0; k < ncf; k++)
        pc[k] = br->hbd ? ((int32_t *)cf)[k] : ((int16_t *)cf)[k];
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            pp[y * w + x] = br->hbd ? ((uint16_t *)((uint8_t *)dst + y * stride))[x]
                                    : ((uint8_t *)dst)[y * stride + x];
    br->orig_itx[br->hbd][tx][txtp](dst, stride, cf, eob, bdmax);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            pr[y * w + x] = br->hbd ? ((uint16_t *)((uint8_t *)dst + y * stride))[x]
                                    : ((uint8_t *)dst)[y * stride + x];
    br->cap_pix_n = need;
    br->cap_coefs_n += ncf;
}

/* 19 x 17 petites fonctions : une par case de la table itxfm_add */
#define WRAP(tx, tp) \
    static void rec_##tx##_##tp(void *d, ptrdiff_t s, void *c, int e, int b) \
    { (void)s; (void)b; record(tx, tp, d, c, e); } \
    static void cap_##tx##_##tp(void *d, ptrdiff_t s, void *c, int e, int b) \
    { capture(tx, tp, d, s, c, e, b); }
#define WRAP17(tx) WRAP(tx,0) WRAP(tx,1) WRAP(tx,2) WRAP(tx,3) WRAP(tx,4) WRAP(tx,5) \
    WRAP(tx,6) WRAP(tx,7) WRAP(tx,8) WRAP(tx,9) WRAP(tx,10) WRAP(tx,11) WRAP(tx,12) \
    WRAP(tx,13) WRAP(tx,14) WRAP(tx,15) WRAP(tx,16)
WRAP17(0) WRAP17(1) WRAP17(2) WRAP17(3) WRAP17(4) WRAP17(5) WRAP17(6) WRAP17(7) WRAP17(8)
WRAP17(9) WRAP17(10) WRAP17(11) WRAP17(12) WRAP17(13) WRAP17(14) WRAP17(15) WRAP17(16)
WRAP17(17) WRAP17(18)

#define ROW(tx, pfx) { pfx##_##tx##_0, pfx##_##tx##_1, pfx##_##tx##_2, pfx##_##tx##_3, \
    pfx##_##tx##_4, pfx##_##tx##_5, pfx##_##tx##_6, pfx##_##tx##_7, pfx##_##tx##_8, \
    pfx##_##tx##_9, pfx##_##tx##_10, pfx##_##tx##_11, pfx##_##tx##_12, pfx##_##tx##_13, \
    pfx##_##tx##_14, pfx##_##tx##_15, pfx##_##tx##_16 }
#define TABLE(pfx) { ROW(0,pfx), ROW(1,pfx), ROW(2,pfx), ROW(3,pfx), ROW(4,pfx), ROW(5,pfx), \
    ROW(6,pfx), ROW(7,pfx), ROW(8,pfx), ROW(9,pfx), ROW(10,pfx), ROW(11,pfx), ROW(12,pfx), \
    ROW(13,pfx), ROW(14,pfx), ROW(15,pfx), ROW(16,pfx), ROW(17,pfx), ROW(18,pfx) }
static const itx_any_fn REC_TABLE[N_RECT_TX_SIZES][N_TX_TYPES_PLUS_LL] = TABLE(rec);
static const itx_any_fn CAP_TABLE[N_RECT_TX_SIZES][N_TX_TYPES_PLUS_LL] = TABLE(cap);


/* ---- capture des prédictions (vérification) ------------------------------ */

static inline int rd_px(const void *p, ptrdiff_t idx, int hbd)
{
    return hbd ? ((const uint16_t *)p)[idx] : ((const uint8_t *)p)[idx];
}

static uint32_t pool_alloc(Bridge *br, size_t n)
{
    br->ip_pool = grow(br->ip_pool, &br->ip_pool_cap, br->ip_pool_n + n, 4);
    uint32_t off = (uint32_t)br->ip_pool_n;
    br->ip_pool_n += n;
    return off;
}

static Av1IpredCap *new_cap(Bridge *br)
{
    br->ip = grow(br->ip, &br->cap_ip, br->n_ip + 1, sizeof(Av1IpredCap));
    Av1IpredCap *c = &br->ip[br->n_ip++];
    memset(c, 0, sizeof(*c));
    return c;
}

static uint32_t save_edge(Bridge *br, const void *topleft)
{
    uint32_t off = pool_alloc(br, 257);
    const uint8_t *base = (const uint8_t *)topleft - 128 * (br->hbd ? 2 : 1);
    for (int i = 0; i < 257; i++) br->ip_pool[off + i] = rd_px(base, i, br->hbd);
    return off;
}

static uint32_t save_block(Bridge *br, const void *dst, ptrdiff_t stride, int w, int h)
{
    uint32_t off = pool_alloc(br, (size_t)w * h);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            br->ip_pool[off + y * w + x] = rd_px((const uint8_t *)dst + y * stride, x, br->hbd);
    return off;
}

typedef void (*intra_any_fn)(void *, ptrdiff_t, const void *, int, int, int, int, int, int);
typedef void (*cflp_any_fn)(void *, ptrdiff_t, const void *, int, int, const int16_t *, int, int);
typedef void (*cfla_any_fn)(int16_t *, const void *, ptrdiff_t, int, int, int, int);
typedef void (*pal_any_fn)(void *, ptrdiff_t, const void *, const uint8_t *, int, int);

static void cap_intra(int m, void *dst, ptrdiff_t stride, const void *tl, int w, int h,
                      int angle, int mw, int mh, int bdmax)
{
    Bridge *br = g_br;
    Av1IpredCap *c = new_cap(br);
    c->kind = AV1_CAP_INTRA; c->mode = (uint8_t)m; c->w = (uint8_t)w; c->h = (uint8_t)h;
    c->angle = angle; c->a = (int16_t)mw; c->b = (int16_t)mh;
    c->in_off = save_edge(br, tl);
    ((intra_any_fn)br->orig_intra[br->hbd][m])(dst, stride, tl, w, h, angle, mw, mh, bdmax);
    c = &br->ip[br->n_ip - 1];
    c->out_off = save_block(br, dst, stride, w, h);
}

static void cap_cflp(int m, void *dst, ptrdiff_t stride, const void *tl, int w, int h,
                     const int16_t *ac, int alpha, int bdmax)
{
    Bridge *br = g_br;
    Av1IpredCap *c = new_cap(br);
    c->kind = AV1_CAP_CFL_PRED; c->mode = (uint8_t)m; c->w = (uint8_t)w; c->h = (uint8_t)h;
    c->angle = alpha;
    c->in_off = save_edge(br, tl);
    uint32_t aoff = pool_alloc(br, (size_t)w * h);
    for (int i = 0; i < w * h; i++) br->ip_pool[aoff + i] = ac[i];
    ((cflp_any_fn)br->orig_cfl_pred[br->hbd][m])(dst, stride, tl, w, h, ac, alpha, bdmax);
    c = &br->ip[br->n_ip - 1];
    c->in2_off = aoff;
    c->out_off = save_block(br, dst, stride, w, h);
}

static void cap_cfla(int m, int16_t *ac, const void *ypx, ptrdiff_t stride,
                     int w_pad, int h_pad, int cw, int ch)
{
    Bridge *br = g_br;
    static const uint8_t ss[3][2] = { { 1, 1 }, { 1, 0 }, { 0, 0 } }; /* 420, 422, 444 */
    const int ssh = ss[m][0], ssv = ss[m][1];
    const int lw = cw << ssh, lh = ch << ssv;
    Av1IpredCap *c = new_cap(br);
    c->kind = AV1_CAP_CFL_AC; c->mode = (uint8_t)m; c->w = (uint8_t)cw; c->h = (uint8_t)ch;
    c->a = (int16_t)w_pad; c->b = (int16_t)h_pad; c->ss_hor = (uint8_t)ssh; c->ss_ver = (uint8_t)ssv;
    uint32_t in = pool_alloc(br, (size_t)lw * lh);
    /* ne lire que la zone que dav1d lit (le reste peut sortir de l'image) */
    const int vw = (cw - 4 * w_pad) << ssh, vh = (ch - 4 * h_pad) << ssv;
    for (int y = 0; y < lh; y++)
        for (int x = 0; x < lw; x++)
            br->ip_pool[in + y * lw + x] = (x < vw && y < vh)
                ? rd_px((const uint8_t *)ypx + y * stride, x, br->hbd) : 0;
    ((cfla_any_fn)br->orig_cfl_ac[br->hbd][m])(ac, ypx, stride, w_pad, h_pad, cw, ch);
    uint32_t out = pool_alloc(br, (size_t)cw * ch);
    for (int i = 0; i < cw * ch; i++) br->ip_pool[out + i] = ac[i];
    c = &br->ip[br->n_ip - 1];
    c->in_off = in;
    c->out_off = out;
}

static void cap_pal(void *dst, ptrdiff_t stride, const void *pal, const uint8_t *idx, int w, int h)
{
    Bridge *br = g_br;
    Av1IpredCap *c = new_cap(br);
    c->kind = AV1_CAP_PAL; c->w = (uint8_t)w; c->h = (uint8_t)h;
    uint32_t po = pool_alloc(br, 8);
    for (int i = 0; i < 8; i++) br->ip_pool[po + i] = rd_px(pal, i, br->hbd);
    uint32_t io = pool_alloc(br, (size_t)w * h / 2);
    for (int i = 0; i < w * h / 2; i++) br->ip_pool[io + i] = idx[i];
    ((pal_any_fn)br->orig_pal[br->hbd])(dst, stride, pal, idx, w, h);
    c = &br->ip[br->n_ip - 1];
    c->in_off = po;
    c->in2_off = io;
    c->out_off = save_block(br, dst, stride, w, h);
}

#define CAP_INTRA(m) static void cap_intra_##m(void *d, ptrdiff_t s, const void *t, int w, int h, \
    int a, int mw, int mh, int b) { cap_intra(m, d, s, t, w, h, a, mw, mh, b); }
CAP_INTRA(0) CAP_INTRA(1) CAP_INTRA(2) CAP_INTRA(3) CAP_INTRA(4) CAP_INTRA(5) CAP_INTRA(6)
CAP_INTRA(7) CAP_INTRA(8) CAP_INTRA(9) CAP_INTRA(10) CAP_INTRA(11) CAP_INTRA(12) CAP_INTRA(13)
static const intra_any_fn CAP_INTRA_TABLE[14] = {
    cap_intra_0, cap_intra_1, cap_intra_2, cap_intra_3, cap_intra_4, cap_intra_5, cap_intra_6,
    cap_intra_7, cap_intra_8, cap_intra_9, cap_intra_10, cap_intra_11, cap_intra_12, cap_intra_13 };
#define CAP_CFLP(m) static void cap_cflp_##m(void *d, ptrdiff_t s, const void *t, int w, int h, \
    const int16_t *ac, int al, int b) { cap_cflp(m, d, s, t, w, h, ac, al, b); }
CAP_CFLP(0) CAP_CFLP(1) CAP_CFLP(2) CAP_CFLP(3) CAP_CFLP(4) CAP_CFLP(5)
static const cflp_any_fn CAP_CFLP_TABLE[6] = {
    cap_cflp_0, cap_cflp_1, cap_cflp_2, cap_cflp_3, cap_cflp_4, cap_cflp_5 };
#define CAP_CFLA(m) static void cap_cfla_##m(int16_t *ac, const void *y, ptrdiff_t s, int wp, \
    int hp, int cw, int ch) { cap_cfla(m, ac, y, s, wp, hp, cw, ch); }
CAP_CFLA(0) CAP_CFLA(1) CAP_CFLA(2)
static const cfla_any_fn CAP_CFLA_TABLE[3] = { cap_cfla_0, cap_cfla_1, cap_cfla_2 };

/* Ne fait rien. Remplace les fonctions de prédiction et de compensation de
 * mouvement pendant le parcours. Toutes renvoient void ; les arguments en
 * trop sont ignorés par les conventions d'appel x86-64 et AArch64. */
static void noop(void) {}

static void setup_dsp(Bridge *br, const Dav1dDSPContext *real, int hbd)
{
    if (br->dsp_ready[hbd]) return;
    br->dsp_ready[hbd] = 1;
    br->walk_dsp[hbd] = *real;
    br->cap_dsp[hbd] = *real;
    Dav1dDSPContext *w = &br->walk_dsp[hbd];

    void (**fp)(void);
#define NOOP_ARRAY(arr) \
    for (size_t i_ = 0; i_ < sizeof(arr) / sizeof((arr)[0]); i_++) { \
        fp = (void (**)(void))&(arr)[i_]; *fp = noop; }
#define NOOP_ONE(f) do { fp = (void (**)(void))&(f); *fp = noop; } while (0)
    NOOP_ARRAY(w->ipred.intra_pred);
    NOOP_ARRAY(w->ipred.cfl_ac);
    NOOP_ARRAY(w->ipred.cfl_pred);
    NOOP_ONE(w->ipred.pal_pred);
    NOOP_ARRAY(w->mc.mc);
    NOOP_ARRAY(w->mc.mc_scaled);
    NOOP_ARRAY(w->mc.mct);
    NOOP_ARRAY(w->mc.mct_scaled);
    NOOP_ONE(w->mc.avg);
    NOOP_ONE(w->mc.w_avg);
    NOOP_ONE(w->mc.mask);
    NOOP_ARRAY(w->mc.w_mask);
    NOOP_ONE(w->mc.blend);
    NOOP_ONE(w->mc.blend_v);
    NOOP_ONE(w->mc.blend_h);
    NOOP_ONE(w->mc.warp8x8);
    NOOP_ONE(w->mc.warp8x8t);
    NOOP_ONE(w->mc.emu_edge);

    /* capture des prédictions pendant la 2e passe CPU de vérification */
    Dav1dDSPContext *cd = &br->cap_dsp[hbd];
    for (int m = 0; m < N_IMPL_INTRA_PRED_MODES; m++) {
        br->orig_intra[hbd][m] = (void (*)(void))real->ipred.intra_pred[m];
        if (real->ipred.intra_pred[m])
            cd->ipred.intra_pred[m] = (angular_ipred_fn)(void (*)(void))CAP_INTRA_TABLE[m];
    }
    for (int m = 0; m <= DC_128_PRED; m++) {
        br->orig_cfl_pred[hbd][m] = (void (*)(void))real->ipred.cfl_pred[m];
        if (real->ipred.cfl_pred[m])
            cd->ipred.cfl_pred[m] = (cfl_pred_fn)(void (*)(void))CAP_CFLP_TABLE[m];
    }
    for (int m = 0; m < 3; m++) {
        br->orig_cfl_ac[hbd][m] = (void (*)(void))real->ipred.cfl_ac[m];
        cd->ipred.cfl_ac[m] = (cfl_ac_fn)(void (*)(void))CAP_CFLA_TABLE[m];
    }
    br->orig_pal[hbd] = (void (*)(void))real->ipred.pal_pred;
    cd->ipred.pal_pred = (pal_pred_fn)(void (*)(void))cap_pal;

    /* parcours : enregistreurs de prédictions */
#define SETFN(dst, fn) do { fp = (void (**)(void))&(dst); *fp = (void (*)(void))(fn); } while (0)
    static void (*const WI[14])(void) = {
        (void (*)(void))walk_intra_0, (void (*)(void))walk_intra_1, (void (*)(void))walk_intra_2,
        (void (*)(void))walk_intra_3, (void (*)(void))walk_intra_4, (void (*)(void))walk_intra_5,
        (void (*)(void))walk_intra_6, (void (*)(void))walk_intra_7, (void (*)(void))walk_intra_8,
        (void (*)(void))walk_intra_9, (void (*)(void))walk_intra_10, (void (*)(void))walk_intra_11,
        (void (*)(void))walk_intra_12, (void (*)(void))walk_intra_13 };
    static void (*const WC[6])(void) = {
        (void (*)(void))walk_cflp_0, (void (*)(void))walk_cflp_1, (void (*)(void))walk_cflp_2,
        (void (*)(void))walk_cflp_3, (void (*)(void))walk_cflp_4, (void (*)(void))walk_cflp_5 };
    static void (*const WA[3])(void) = {
        (void (*)(void))walk_cfla_0, (void (*)(void))walk_cfla_1, (void (*)(void))walk_cfla_2 };
    for (int m = 0; m < N_IMPL_INTRA_PRED_MODES; m++)
        if (real->ipred.intra_pred[m]) SETFN(w->ipred.intra_pred[m], WI[m]);
    for (int m = 0; m <= DC_128_PRED; m++)
        if (real->ipred.cfl_pred[m]) SETFN(w->ipred.cfl_pred[m], WC[m]);
    for (int m = 0; m < 3; m++) SETFN(w->ipred.cfl_ac[m], WA[m]);
    SETFN(w->ipred.pal_pred, walk_pal_fn);

    /* inter : seule la compensation de mouvement simple est gérée */
    static void (*const WM[10])(void) = {
        (void (*)(void))walk_mc_0, (void (*)(void))walk_mc_1, (void (*)(void))walk_mc_2,
        (void (*)(void))walk_mc_3, (void (*)(void))walk_mc_4, (void (*)(void))walk_mc_5,
        (void (*)(void))walk_mc_6, (void (*)(void))walk_mc_7, (void (*)(void))walk_mc_8,
        (void (*)(void))walk_mc_9 };
    static void (*const WMT[10])(void) = {
        (void (*)(void))walk_mct_0, (void (*)(void))walk_mct_1, (void (*)(void))walk_mct_2,
        (void (*)(void))walk_mct_3, (void (*)(void))walk_mct_4, (void (*)(void))walk_mct_5,
        (void (*)(void))walk_mct_6, (void (*)(void))walk_mct_7, (void (*)(void))walk_mct_8,
        (void (*)(void))walk_mct_9 };
    static void (*const WMS[10])(void) = { (void (*)(void))walk_mcs_0, (void (*)(void))walk_mcs_1, (void (*)(void))walk_mcs_2, (void (*)(void))walk_mcs_3, (void (*)(void))walk_mcs_4, (void (*)(void))walk_mcs_5, (void (*)(void))walk_mcs_6, (void (*)(void))walk_mcs_7, (void (*)(void))walk_mcs_8, (void (*)(void))walk_mcs_9 };
    static void (*const WMTS[10])(void) = { (void (*)(void))walk_mcts_0, (void (*)(void))walk_mcts_1, (void (*)(void))walk_mcts_2, (void (*)(void))walk_mcts_3, (void (*)(void))walk_mcts_4, (void (*)(void))walk_mcts_5, (void (*)(void))walk_mcts_6, (void (*)(void))walk_mcts_7, (void (*)(void))walk_mcts_8, (void (*)(void))walk_mcts_9 };
    static void (*const WW[3])(void) = {
        (void (*)(void))walk_wmask_0, (void (*)(void))walk_wmask_1, (void (*)(void))walk_wmask_2 };
    for (int i = 0; i < N_2D_FILTERS; i++) {
        SETFN(w->mc.mc[i], WM[i]);
        SETFN(w->mc.mc_scaled[i], WMS[i]);
        SETFN(w->mc.mct[i], WMT[i]);
        SETFN(w->mc.mct_scaled[i], WMTS[i]);
    }
    SETFN(w->mc.avg, walk_avg_fn);
    SETFN(w->mc.w_avg, walk_wavg_fn);
    SETFN(w->mc.mask, walk_mask_fn);
    for (int i = 0; i < 3; i++) SETFN(w->mc.w_mask[i], WW[i]);
    SETFN(w->mc.blend, walk_blend);
    SETFN(w->mc.blend_v, walk_blend_v);
    SETFN(w->mc.blend_h, walk_blend_h);
    SETFN(w->mc.warp8x8, walk_warp8x8);
    SETFN(w->mc.warp8x8t, walk_warp8x8t);
    SETFN(w->mc.emu_edge, walk_emu);
    SETFN(w->lr.wiener[0], walk_lr_wiener7);
    SETFN(w->lr.wiener[1], walk_lr_wiener5);
    SETFN(w->lr.sgr[0], walk_lr_sgr5);
    SETFN(w->lr.sgr[1], walk_lr_sgr3);
    SETFN(w->lr.sgr[2], walk_lr_sgrmix);
    SETFN(w->cdef.dir, cdef_dir_fake);
    SETFN(w->cdef.fb[0], walk_cdef88);
    SETFN(w->cdef.fb[1], walk_cdef48);
    SETFN(w->cdef.fb[2], walk_cdef44);
    SETFN(w->lf.loop_filter_sb[0][0], walk_lf_hy);
    SETFN(w->lf.loop_filter_sb[0][1], walk_lf_vy);
    SETFN(w->lf.loop_filter_sb[1][0], walk_lf_huv);
    SETFN(w->lf.loop_filter_sb[1][1], walk_lf_vuv);

    /* référence sans filtres : la 2e passe de dav1d ne filtre rien */
    if (br->flags & AV1P1_NO_FILTERS) {
        if (!(br->flags & AV1P1_DEBLOCK))
            for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) NOOP_ONE(cd->lf.loop_filter_sb[i][j]);
        if (!(br->flags & AV1P1_CDEF)) NOOP_ARRAY(cd->cdef.fb);
        if (!(br->flags & AV1P1_LR)) {
            NOOP_ARRAY(cd->lr.wiener);
            NOOP_ARRAY(cd->lr.sgr);
        }
    }

    for (int tx = 0; tx < N_RECT_TX_SIZES; tx++)
        for (int tp = 0; tp < N_TX_TYPES_PLUS_LL; tp++) {
            if (!real->itx.itxfm_add[tx][tp]) continue;
            br->orig_itx[hbd][tx][tp] = (itx_any_fn)(void (*)(void))real->itx.itxfm_add[tx][tp];
            w->itx.itxfm_add[tx][tp] = (itxfm_fn)(void (*)(void))REC_TABLE[tx][tp];
            br->cap_dsp[hbd].itx.itxfm_add[tx][tp] = (itxfm_fn)(void (*)(void))CAP_TABLE[tx][tp];
        }
}

/* ---- notes du parcours -> jobs GPU -------------------------------------- */

/* borne[tx][classe][eob] = 1 + position de stockage maximale des indices de
 * parcours 0..eob, selon decode_coefs (recon_tmpl.c) */
static uint16_t *g_cbound[N_RECT_TX_SIZES][3];
static int coef_bound(int tx, int txtp, int eob)
{
    const int cls = dav1d_tx_type_class[txtp];
    uint16_t *p = __atomic_load_n(&g_cbound[tx][cls], __ATOMIC_ACQUIRE);
    if (!p) {
        pthread_mutex_lock(&g_mtx);
        p = g_cbound[tx][cls];
    }
    if (!p) {
        const TxfmInfo *t = &dav1d_txfm_dimensions[tx];
        const int slw = imin(t->lw, TX_32X32), slh = imin(t->lh, TX_32X32);
        const int n = (4 << slw) * (4 << slh);
        p = malloc((size_t)n * sizeof(*p));
        unsigned m = 0;
        for (int i = 0; i < n; i++) {
            unsigned rc;
            if (cls == TX_CLASS_2D) rc = dav1d_scans[tx][i];
            else if (cls == TX_CLASS_H) rc = (unsigned)i;
            else rc = ((unsigned)(i & ((4 << slw) - 1)) << (slh + 2)) | (unsigned)(i >> (slw + 2));
            if (rc > m) m = rc;
            p[i] = (uint16_t)(m + 1);
        }
        __atomic_store_n(&g_cbound[tx][cls], p, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&g_mtx);
       
    }
    return p[eob];
}

static void build_jobs(Bridge *br, Dav1dFrameContext *f)
{
    const int hbd = !!f->seq_hdr->hbd;
    const int light = !!(br->flags & AV1P1_LIGHT);
    const int compact = !!(br->flags & AV1P1_COMPACT);
    const int esz = compact && !hbd ? 2 : 4;
    static int chk = -1;
    if (chk < 0) chk = getenv("AV1GPU_COEF_CHECK") != NULL;
    /* remise à zéro limitée aux zones copiées : sans passe 2 CPU, et si tout a été enregistré */
    const int zero_after = compact && !(br->flags & AV1P1_CPU_PASS2) && !br->n_unsup && !chk;
    br->zeroed = zero_after;
    br->jobs = grow(br->jobs, &br->jobs_cap, br->n_rec + 1, sizeof(Av1TxJob));
    size_t ncf = 0;
    for (size_t i = 0; i < br->n_rec; i++) {
        const Rec *r = &br->rec[i];
        const int cnt = imin(av1p1_tx_w(r->tx), 32) * imin(av1p1_tx_h(r->tx), 32);
        if (compact) {
            /* jusqu'au dernier coefficient non nul (ordre de stockage) */
            br->coefs = grow_gpu(br->coefs, &br->coefs_cap, (ncf + cnt) * esz / 4 + 1, 4);
            /* borne déduite de eob : position de stockage maximale parmi les indices
             * de parcours 0..eob (dav1d n'écrit que là) ; pas de relecture des zéros */
            const int last = r->eob >= 0 ? coef_bound(r->tx, r->txtp, r->eob) : 0;
            if (chk) {
                const uint8_t *eb = (const uint8_t *)r->cf;
                int real = cnt;
                while (real > 0 && !(esz == 2 ? ((const int16_t *)eb)[real - 1] : ((const int32_t *)eb)[real - 1])) real--;
                if (real > last) {
                    fprintf(stderr, "coefficients : borne %d < dernier non nul %d (tx %d, txtp %d, eob %d)\n", last, real, r->tx, r->txtp, r->eob);
                    abort();
                }
            }
            if (last) {
                memcpy((uint8_t *)br->coefs + ncf * esz, r->cf, (size_t)last * esz);
                if (zero_after) memset((void *)r->cf, 0, (size_t)last * esz);   /* seule zone écrite par dav1d */
            }
            br->ops[r->op_idx].aux0 = (int32_t)ncf;
            br->ops[r->op_idx].aux1 = last;
            ncf += last;
            continue;
        }
        br->coefs = grow_gpu(br->coefs, &br->coefs_cap, ncf + cnt, 4);
        int32_t *dst = br->coefs + ncf;
        if (hbd) memcpy(dst, r->cf, (size_t)cnt * 4);
        else { const int16_t *s = r->cf; for (int k = 0; k < cnt; k++) dst[k] = s[k]; }
        br->ops[r->op_idx].aux0 = (int32_t)ncf;
        if (light) { ncf += cnt; continue; }   /* lecture : la liste des jobs ne sert qu'aux tests */
        /* plan et position, depuis l'adresse de destination */
        int plane, x, y;
        locate(f, r->dst, &plane, &x, &y);
        br->jobs[i] = (Av1TxJob){
            .coef_off = (uint32_t)ncf, .plane = (uint8_t)plane, .tx = (uint8_t)r->tx,
            .txtp = (uint8_t)r->txtp, .eob = (int16_t)r->eob, .x = (uint16_t)x, .y = (uint16_t)y,
        };
        ncf += cnt;
    }
    br->fr.n_jobs = light || compact ? 0 : (int)br->n_rec;
    br->fr.coef_bytes = esz;
    br->fr.coef_compact = compact;
    br->fr.jobs = br->jobs;
    br->fr.coefs = br->coefs;
    br->fr.n_coefs = ncf;
}

static void zero_coefs(Dav1dFrameContext *f)
{
    const uint8_t *mul = SIZE_MUL[f->cur.p.layout];
    const int hbd = !!f->seq_hdr->hbd;
    for (int i = 0; i < f->n_ts; i++) {
        const size_t off = f->frame_thread.tile_start_off[i];
        uint8_t *cf0 = (uint8_t *)f->frame_thread.cf + ((off * mul[0]) >> !hbd);
        memset(cf0, 0, (uint8_t *)f->ts[i].frame_thread[1].cf - cf0);
    }
}

#include <time.h>
static double p1_t[8];
static long p1_nf;
static void p1_ft(void) { if (p1_nf) fprintf(stderr, "filtres (ms/trame) : déblocage %.2f, cdef %.2f, lr %.2f\n", p1_t[5] / p1_nf, p1_t[6] / p1_nf, p1_t[7] / p1_nf); }      /* statistiques, parcours, filtres, build_jobs, remise à zéro (ms) */
static double p1_now(void) { struct timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec * 1e3 + s.tv_nsec / 1e6; }
const double *av1p1_timers(void) { return p1_t; }

/* ---- déblocage par masques : seules les corrections aux frontières de tuiles
 * de dav1d_loopfilter_sbrow_cols (lf_apply_tmpl.c, BSD-2) restent sur le CPU ;
 * les masques corrigés partent tels quels au GPU (recon_lfm), qui refait les
 * boucles de dav1d. ---- */
static void lf_fixups(Dav1dFrameContext *f, int sby)
{
    Av1Filter *const lflvl = f->lf.mask + (sby >> !f->seq_hdr->sb128) * f->sb128w;
    const int start_of_tile_row = f->lf.start_of_tile_row[sby];
    int x;
    const int is_sb64 = !f->seq_hdr->sb128;
    const int starty4 = (sby & is_sb64) << 4;
    const int sbsz = 32 >> is_sb64;
    const int sbl2 = 5 - is_sb64;
    const int halign = (f->bh + 31) & ~31;
    const int ss_ver = f->cur.p.layout == DAV1D_PIXEL_LAYOUT_I420;
    const int ss_hor = f->cur.p.layout != DAV1D_PIXEL_LAYOUT_I444;
    const int vmask = 16 >> ss_ver, hmask = 16 >> ss_hor;
    const unsigned vmax = 1U << vmask, hmax = 1U << hmask;
    const unsigned endy4 = starty4 + imin(f->h4 - sby * sbsz, sbsz);
    const unsigned uv_endy4 = (endy4 + ss_ver) >> ss_ver;

    const uint8_t *lpf_y = &f->lf.tx_lpf_right_edge[0][sby << sbl2];
    const uint8_t *lpf_uv = &f->lf.tx_lpf_right_edge[1][sby << (sbl2 - ss_ver)];
    for (int tile_col = 1;; tile_col++) {
        x = f->frame_hdr->tiling.col_start_sb[tile_col];
        if ((x << sbl2) >= f->bw) break;
        const int bx4 = x & is_sb64 ? 16 : 0, cbx4 = bx4 >> ss_hor;
        x >>= is_sb64;
        uint16_t (*const y_hmask)[2] = lflvl[x].filter_y[0][bx4];
        for (unsigned y = starty4, mask = 1 << y; y < endy4; y++, mask <<= 1) {
            const int sidx = mask >= 0x10000U;
            const unsigned smask = mask >> (sidx << 4);
            const int idx = 2 * !!(y_hmask[2][sidx] & smask) + !!(y_hmask[1][sidx] & smask);
            y_hmask[2][sidx] &= ~smask;
            y_hmask[1][sidx] &= ~smask;
            y_hmask[0][sidx] &= ~smask;
            y_hmask[imin(idx, lpf_y[y - starty4])][sidx] |= smask;
        }
        if (f->cur.p.layout != DAV1D_PIXEL_LAYOUT_I400) {
            uint16_t (*const uv_hmask)[2] = lflvl[x].filter_uv[0][cbx4];
            for (unsigned y = starty4 >> ss_ver, uv_mask = 1 << y; y < uv_endy4; y++, uv_mask <<= 1) {
                const int sidx = uv_mask >= vmax;
                const unsigned smask = uv_mask >> (sidx << (4 - ss_ver));
                const int idx = !!(uv_hmask[1][sidx] & smask);
                uv_hmask[1][sidx] &= ~smask;
                uv_hmask[0][sidx] &= ~smask;
                uv_hmask[imin(idx, lpf_uv[y - (starty4 >> ss_ver)])][sidx] |= smask;
            }
        }
        lpf_y  += halign;
        lpf_uv += halign >> ss_ver;
    }

    if (start_of_tile_row) {
        const BlockContext *a;
        for (x = 0, a = &f->a[f->sb128w * (start_of_tile_row - 1)]; x < f->sb128w; x++, a++) {
            uint16_t (*const y_vmask)[2] = lflvl[x].filter_y[1][starty4];
            const unsigned w = imin(32, f->w4 - (x << 5));
            for (unsigned mask = 1, i = 0; i < w; mask <<= 1, i++) {
                const int sidx = mask >= 0x10000U;
                const unsigned smask = mask >> (sidx << 4);
                const int idx = 2 * !!(y_vmask[2][sidx] & smask) + !!(y_vmask[1][sidx] & smask);
                y_vmask[2][sidx] &= ~smask;
                y_vmask[1][sidx] &= ~smask;
                y_vmask[0][sidx] &= ~smask;
                y_vmask[imin(idx, a->tx_lpf_y[i])][sidx] |= smask;
            }
            if (f->cur.p.layout != DAV1D_PIXEL_LAYOUT_I400) {
                const unsigned cw = (w + ss_hor) >> ss_hor;
                uint16_t (*const uv_vmask)[2] = lflvl[x].filter_uv[1][starty4 >> ss_ver];
                for (unsigned uv_mask = 1, i = 0; i < cw; uv_mask <<= 1, i++) {
                    const int sidx = uv_mask >= hmax;
                    const unsigned smask = uv_mask >> (sidx << (4 - ss_hor));
                    const int idx = !!(uv_vmask[1][sidx] & smask);
                    uv_vmask[1][sidx] &= ~smask;
                    uv_vmask[0][sidx] &= ~smask;
                    uv_vmask[imin(idx, a->tx_lpf_uv[i])][sidx] |= smask;
                }
            }
        }
    }
}

static void lf_masks_frame(Bridge *br, Dav1dFrameContext *f)
{
    for (int sby = 0; sby < f->sbh; sby++) lf_fixups(f, sby);
    const int na = f->sb128w * f->sb128h;
    br->lfe = grow_gpu(br->lfe, &br->lfe_cap, 64 + (size_t)na * 320, 4);
    for (int L = 0; L < 64; L++) br->lfe[L] = f->lf.lim_lut.e[L] | (f->lf.lim_lut.i[L] << 8);
    int32_t *o = br->lfe + 64;
    for (int i = 0; i < na; i++, o += 320) {   /* filter_y puis filter_uv : 1280 octets contigus */
        memcpy(o, f->lf.mask[i].filter_y, sizeof(f->lf.mask[i].filter_y));
        memcpy((uint8_t *)o + sizeof(f->lf.mask[i].filter_y), f->lf.mask[i].filter_uv, sizeof(f->lf.mask[i].filter_uv));
    }
    br->lfe_n = 64 + (size_t)na * 320;
    br->fr.lf_masks = 1;
    const int ss_ver = f->cur.p.layout == DAV1D_PIXEL_LAYOUT_I420;
    const int ss_hor = f->cur.p.layout != DAV1D_PIXEL_LAYOUT_I444;
    const int uvon = f->cur.p.layout != DAV1D_PIXEL_LAYOUT_I400 &&
                     (f->frame_hdr->loopfilter.level_u || f->frame_hdr->loopfilter.level_v);
    const int lbytes = (int)((uint8_t *)f->lf.level[1] - (uint8_t *)f->lf.level[0]);
    const int p[10] = { f->sbh, f->sb128w, f->w4, f->h4, !f->seq_hdr->sb128, ss_hor, ss_ver,
                        (int)f->b4_stride, lbytes, uvon };
    memcpy(br->fr.lf_p, p, sizeof(p));
}

static void on_commit_br(Bridge *br, Dav1dFrameContext *f);
static void on_pass1(void *cookie, Dav1dFrameContext *f)
{
    double tm0 = p1_now(), tm1;
    Bridge *br = g_br;
    if (br && g_br_gen != __atomic_load_n(&g_gen, __ATOMIC_ACQUIRE)) br = NULL;   /* pont d'un décodeur précédent */
    if (!br) {   /* premier passage sur ce fil : le pont d'origine, ou une copie vide */
        Bridge *m = cookie;
        pthread_mutex_lock(&g_mtx);
        if (!g_master_used) { g_master_used = 1; br = m; }
        pthread_mutex_unlock(&g_mtx);
        if (!br) {
            br = calloc(1, sizeof(*br));
            if (!br) abort();
            br->cb = m->cb; br->opaque = m->opaque; br->flags = m->flags; br->split = m->split;
        }
        g_br = br;
        g_br_gen = __atomic_load_n(&g_gen, __ATOMIC_ACQUIRE);
    }
    br->fr = (Av1P1Frame){
        .seq = f->seq_hdr, .hdr = f->frame_hdr,
        .width = f->frame_hdr->width[0], .height = f->frame_hdr->height,
        .out_width = f->sr_cur.p.p.w,
        .rz_step = { f->resize_step[0], f->resize_step[1] }, .rz_start = { f->resize_start[0], f->resize_start[1] },
        .rz_src_w = { 4 * f->bw, (4 * f->bw + (f->cur.p.layout != DAV1D_PIXEL_LAYOUT_I444)) >> (f->cur.p.layout != DAV1D_PIXEL_LAYOUT_I444) },
        .n_tiles = f->n_ts, .internal = f,
    };
    const uint8_t *mul = SIZE_MUL[f->cur.p.layout];
    const int hbd = !!f->seq_hdr->hbd;
    br->hbd = hbd;

    /* Statistiques : chaque tuile écrit ses blocs à partir de sa position de
     * départ, la différence avec la position finale donne ce qui a été lu. */
    for (int i = 0; i < f->n_ts && !(br->flags & AV1P1_LIGHT); i++) {
        const Dav1dTileState *ts = &f->ts[i];
        const size_t off = f->frame_thread.tile_start_off[i];
        const int16_t *cbi0 = &f->frame_thread.cbi[off * mul[0] / 64];
        const uint8_t *cf0 = (const uint8_t *)f->frame_thread.cf + ((off * mul[0]) >> !hbd);
        br->fr.n_txb += ts->frame_thread[1].cbi - cbi0;
        const size_t bytes = (const uint8_t *)ts->frame_thread[1].cf - cf0;
        const size_t n = bytes >> (hbd ? 2 : 1);
        for (size_t k = 0; k < n; k++)
            br->fr.n_nonzero += hbd ? ((const int32_t *)cf0)[k] != 0 : ((const int16_t *)cf0)[k] != 0;
        br->fr.n_coef += n;
    }

    tm1 = p1_now(); p1_t[0] += tm1 - tm0; tm0 = tm1;
    /* Parcours avec enregistreurs */
    setup_dsp(br, f->dsp, hbd);
    br->saved_dsp = f->dsp;
    br->n_rec = 0;
    br->n_ops = br->opool_n = br->ac_n = 0;
    br->cur_ac_op = -1;
    br->cur_ac_off = 0;
    br->pend.valid = 0;
    br->n_unsup = 0;
    memset(br->unsup_kind, 0, sizeof(br->unsup_kind));
    br->n_refs = 0;
    br->n_pend_mct = 0;
    br->seg_ptr = NULL;
    br->mask_n = 0;
    memset(&br->emu, 0, sizeof(br->emu));
    br->cur_f = f;
    build_addr_maps(br, f);
    f->dsp = &br->walk_dsp[hbd];
    dav1d_av1gpu_edge_hook = edge_hook;   /* reste installé : ne réagit que pendant un parcours */
    g_walking = 1;
    dav1d_av1gpu_walk(f);
    g_walking = 0;
    tm1 = p1_now(); p1_t[1] += tm1 - tm0; tm0 = tm1;
    br->lfe_n = 0;
    br->fr.lf_masks = 0;
    br->fr.cdef_masks = 0;
    if ((br->flags & AV1P1_DEBLOCK) && (f->frame_hdr->loopfilter.level_y[0] || f->frame_hdr->loopfilter.level_y[1])) {
        static int lf_rec_mode = -1;   /* 1 : anciens enregistrements par appel (AV1GPU_LF_REC) */
        if (lf_rec_mode < 0) lf_rec_mode = getenv("AV1GPU_LF_REC") != NULL;
        if (lf_rec_mode) {
            for (int sby = 0; sby < f->sbh; sby++) {
                f->bd_fn.filter_sbrow_deblock_cols(f, sby);
                f->bd_fn.filter_sbrow_deblock_rows(f, sby);
            }
        } else {
            lf_masks_frame(br, f);
        }
    }
    { double tq = p1_now(); p1_t[5] += tq - tm0; p1_t[2] += tq - tm0; tm0 = tq; }
    br->cdefe_n = 0;
    if ((br->flags & AV1P1_CDEF) && f->seq_hdr->cdef) {
        static int mode = -1;   /* 0 : boucle maison ; 1 : boucle de dav1d ; 2 : les deux, comparées */
        if (mode < 0) mode = getenv("AV1GPU_CDEF_CHECK") ? 2 : getenv("AV1GPU_CDEF_DAV1D") ? 1 :
                             getenv("AV1GPU_CDEF_REC") ? 0 : 3;
        if (mode == 3) cdef_masks_frame(br, f);
        else if (mode) {
            Dav1dTaskContext *const tc = dav1d_av1gpu_taskctx(f);
            for (int sby = 0; sby < f->sbh; sby++) f->bd_fn.filter_sbrow_cdef(tc, sby);
        }
        if (mode != 1 && mode != 3) {
            const size_t n_ref = br->cdefe_n;
            cdef_frame(br, f);
            if (mode == 2) {
                const size_t n_own = br->cdefe_n - n_ref;
                int32_t *a = br->cdefe, *b = br->cdefe + n_ref;
                qsort(a, n_ref / 8, 32, cmp8);
                qsort(b, n_own / 8, 32, cmp8);
                if (n_own != n_ref || memcmp(a, b, n_ref * 4)) {
                    fprintf(stderr, "CDEF : enregistrements différents (dav1d %zu, maison %zu)\n", n_ref / 8, n_own / 8);
                    abort();
                }
                br->cdefe_n = n_ref;
            }
        }
    }
    { double tq = p1_now(); p1_t[6] += tq - tm0; p1_t[2] += tq - tm0; tm0 = tq; }
    br->lre_n = 0;
    if ((br->flags & AV1P1_LR) && f->lf.restore_planes) {
        set_cur_map(br, &f->sr_cur.p);      /* la restauration travaille sur l'image agrandie */
        for (int sby = 0; sby < f->sbh; sby++) f->bd_fn.filter_sbrow_lr(f, sby);
    }
    { double tq = p1_now(); p1_t[7] += tq - tm0; p1_t[2] += tq - tm0; tm0 = tq; if (!p1_nf++ && getenv("AV1GPU_FT")) atexit(p1_ft); }
    br->fr.n_lr = (int)(br->lre_n / 16);
    br->fr.lr = br->lre;
    br->fr.n_cdef = (int)(br->cdefe_n / 8);
    br->fr.cdef = br->cdefe;
    br->fr.n_lf = !br->lfe_n ? 0 : br->fr.lf_masks ? (int)((br->lfe_n - 64) / 320) : (int)((br->lfe_n - 64) / 8);
    br->fr.lf = br->lfe;
    br->fr.n_lf0 = 0;
    if (br->fr.n_lf && !br->fr.lf_masks) {   /* arêtes verticales d'abord, puis horizontales (ordre stable), pour le GPU */
        int32_t *rec = br->lfe + 64;
        br->lfs = grow(br->lfs, &br->lfs_cap, (size_t)br->fr.n_lf * 8, 4);
        size_t nv = 0, nhz = 0;
        for (int i = 0; i < br->fr.n_lf; i++) {
            const int32_t *e = rec + 8 * i;
            if (e[2] & 1) memcpy((int32_t *)br->lfs + 8 * nhz++, e, 32);
            else { if (nv != (size_t)i) memmove(rec + 8 * nv, e, 32); nv++; }
        }
        memcpy(rec + 8 * nv, br->lfs, nhz * 32);
        br->fr.n_lf0 = (int)nv;
    }
    br->fr.lflev = NULL;
    br->fr.n_lflev = 0;
    if (br->fr.n_lf) {             /* niveaux copiés : dav1d les réutilise pour la trame suivante */
        const size_t lb = (size_t)f->sb128w * f->sb128h * 32 * 32 * 2;
        const size_t n = (2 * lb + 3 + 3) & ~(size_t)3;
        br->lvb = grow_gpu(br->lvb, &br->lvb_cap, n, 1);
        memcpy(br->lvb, f->lf.level[0], 2 * lb + 3);
        br->fr.lflev = br->lvb;
        br->fr.n_lflev = n;
    }
    f->dsp = br->saved_dsp;
    tm1 = p1_now(); p1_t[2] += tm1 - tm0; tm0 = tm1;
    build_jobs(br, f);
    tm1 = p1_now(); p1_t[3] += tm1 - tm0;
    br->fr.n_ops = (int)br->n_ops;
    br->fr.ops = br->ops;
    br->fr.op_pool = br->opool;
    br->fr.n_op_pool = br->opool_n;
    br->fr.n_ac = br->ac_n;
    br->fr.intrabc = f->frame_hdr->allow_intrabc;
    br->fr.n_unsup = br->n_unsup;
    memcpy(br->fr.unsup_kind, br->unsup_kind, sizeof(br->fr.unsup_kind));
    br->fr.n_mask = br->mask_n;
    br->fr.n_refs = br->n_refs;
    memcpy(br->fr.refs, br->refs, sizeof(br->refs));
    br->fr.n_pair_err = br->pair_err;
    br->fr.cur_key = f->sr_cur.p.data[0];   /* identité de la référence : image après superres */

    if (br->flags & AV1P1_CAPTURE) {
        memcpy(br->fr.live, g_live, sizeof(g_live));
        for (int i = 0; i < 8; i++)
            if (f->frame_hdr->refresh_frame_flags & (1 << i)) g_live[i] = f->sr_cur.p.data[0];
        /* la 2e passe CPU de dav1d suit : on capture ses transformées,
         * et le rappel utilisateur aura lieu dans on_post() */
        br->cap_pix_n = br->cap_coefs_n = 0;
        br->n_ip = br->ip_pool_n = 0;
        f->dsp = &br->cap_dsp[hbd];
        return;
    }
    if (!br->split) on_commit_br(br, f);
}

/* Validation d'une trame, dans l'ordre de décodage : emplacements de
 * référence vivants, remise au rappel utilisateur, remise à zéro. */
static void on_commit_br(Bridge *br, Dav1dFrameContext *f)
{
    if (!(br->flags & AV1P1_CAPTURE)) {
        memcpy(br->fr.live, g_live, sizeof(g_live));
        for (int i = 0; i < 8; i++)
            if (f->frame_hdr->refresh_frame_flags & (1 << i)) g_live[i] = f->sr_cur.p.data[0];
    }
    if (br->flags & AV1P1_CAPTURE) return;
    br->cb(br->opaque, &br->fr);

    /* La 1re passe n'écrit que les coefficients non nuls et suppose le tampon
     * à zéro ; c'est d'habitude la 2e passe de dav1d qui le remet à zéro.
     * Sans elle, on le fait ici, une fois les données consommées. */
    if (!(br->flags & AV1P1_CPU_PASS2) && !br->zeroed) {
        const double tz = p1_now();
        zero_coefs(f);
        p1_t[4] += p1_now() - tz;
    }
}

static void on_commit(void *cookie, Dav1dFrameContext *f)
{
    (void)cookie;
    on_commit_br(g_br, f);
}

static void on_post(void *cookie, Dav1dFrameContext *f)
{
    Bridge *br = cookie;
    if (!(br->flags & AV1P1_CAPTURE)) return;
    f->dsp = br->saved_dsp;
    br->fr.has_capture = 1;
    br->fr.cap_pred = br->cap_pred;
    br->fr.cap_recon = br->cap_recon;
    br->fr.cap_coefs = br->cap_coefs;
    br->fr.n_ipred = (int)br->n_ip;
    br->fr.ipred = br->ip;
    br->fr.ip_pool = br->ip_pool;
    for (int i = 0; i < 3; i++) {
        br->fr.ref_data[i] = f->sr_cur.p.data[i];
        br->fr.ref_stride[i] = f->sr_cur.p.stride[i ? 1 : 0];
    }
    br->fr.cur_key = f->sr_cur.p.data[0];   /* identité de la référence : image après superres */
    br->fr.ref_w4 = f->bw;
    br->fr.ref_h4 = f->bh;
    br->cb(br->opaque, &br->fr);
}

void av1p1_swap_buffers(Av1P1Bufs *b)
{
    Bridge *br = g_br;
#define SW(k, PTR, CAPF) do { void *tp = (void *)br->PTR; size_t tc = br->CAPF; \
        br->PTR = b->p[k]; br->CAPF = b->cap[k]; b->p[k] = tp; b->cap[k] = tc; } while (0)
    SW(0, ops, cap_ops);
    SW(1, opool, opool_cap);
    SW(2, coefs, coefs_cap);
    SW(3, lre, lre_cap);
    SW(4, cdefe, cdefe_cap);
    SW(5, lfe, lfe_cap);
    SW(6, lvb, lvb_cap);
#undef SW
}

int av1p1_attach(Dav1dContext *c, Av1P1Callback cb, void *opaque, int flags)
{
    Bridge *br = calloc(1, sizeof(*br));
    if (!br) return -1;
    br->cb = cb;
    br->opaque = opaque;
    if (flags & AV1P1_CAPTURE) flags |= AV1P1_CPU_PASS2;
    if (!(flags & AV1P1_CAPTURE)) flags &= ~AV1P1_NO_FILTERS;
    br->flags = flags;
    /* br vit autant que le processus (un par décodeur ouvert) */
    if (flags & AV1P1_CAPTURE) dav1d_av1gpu_set_post_cb(c, on_post);
    g_master = br;
    g_master_used = 0;
    __atomic_add_fetch(&g_gen, 1, __ATOMIC_RELEASE);
    memset(g_live, 0, sizeof(g_live));
    return dav1d_av1gpu_set_pass1_cb(c, on_pass1, br, !!(flags & AV1P1_CPU_PASS2));
}

int av1p1_set_workers(Dav1dContext *c, int n)
{
    if (!g_master || (g_master->flags & AV1P1_CAPTURE) || n < 1) return -1;
    g_master->split = 1;
    if (dav1d_av1gpu_set_workers(c, n, on_commit)) { g_master->split = 0; return -1; }
    return 0;
}
