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
} Rec;

typedef void (*itx_any_fn)(void *dst, ptrdiff_t stride, void *cf, int eob, int bdmax);

typedef struct Bridge {
    Av1P1Callback cb;
    void *opaque;
    int flags;

    /* contextes DSP de remplacement, par profondeur (0 = 8 bits, 1 = haute) */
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
} Bridge;

static Bridge *g_br; /* décodeur mono-thread : un seul pont actif à la fois */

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

/* ---- enregistreur (parcours) -------------------------------------------- */

static void record(int tx, int txtp, void *dst, void *cf, int eob)
{
    Bridge *br = g_br;
    br->rec = grow(br->rec, &br->cap_rec, br->n_rec + 1, sizeof(Rec));
    br->rec[br->n_rec++] = (Rec){ dst, cf, tx, txtp, eob };
}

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

    for (int tx = 0; tx < N_RECT_TX_SIZES; tx++)
        for (int tp = 0; tp < N_TX_TYPES_PLUS_LL; tp++) {
            if (!real->itx.itxfm_add[tx][tp]) continue;
            br->orig_itx[hbd][tx][tp] = (itx_any_fn)(void (*)(void))real->itx.itxfm_add[tx][tp];
            w->itx.itxfm_add[tx][tp] = (itxfm_fn)(void (*)(void))REC_TABLE[tx][tp];
            br->cap_dsp[hbd].itx.itxfm_add[tx][tp] = (itxfm_fn)(void (*)(void))CAP_TABLE[tx][tp];
        }
}

/* ---- notes du parcours -> jobs GPU -------------------------------------- */

static void build_jobs(Bridge *br, Dav1dFrameContext *f)
{
    const int hbd = !!f->seq_hdr->hbd;
    const int bps = hbd ? 2 : 1;
    br->jobs = grow(br->jobs, &br->jobs_cap, br->n_rec + 1, sizeof(Av1TxJob));
    size_t ncf = 0;
    for (size_t i = 0; i < br->n_rec; i++) {
        const Rec *r = &br->rec[i];
        const int cnt = imin(av1p1_tx_w(r->tx), 32) * imin(av1p1_tx_h(r->tx), 32);
        br->coefs = grow(br->coefs, &br->coefs_cap, ncf + cnt, 4);
        for (int k = 0; k < cnt; k++)
            br->coefs[ncf + k] = hbd ? ((const int32_t *)r->cf)[k] : ((const int16_t *)r->cf)[k];

        /* plan et position, depuis l'adresse de destination */
        int plane = 0, x = 0, y = 0;
        for (int pl = 0; pl < 3; pl++) {
            const uint8_t *base = f->cur.data[pl];
            const ptrdiff_t stride = f->cur.stride[pl ? 1 : 0];
            if (!base) continue;
            const int ph = pl && f->cur.p.layout == DAV1D_PIXEL_LAYOUT_I420
                           ? (f->cur.p.h + 1) >> 1 : f->cur.p.h;
            const uint8_t *d = r->dst;
            if (d >= base && d < base + stride * (ph + 128)) {
                const ptrdiff_t off = d - base;
                plane = pl;
                y = (int)(off / stride);
                x = (int)((off % stride) / bps);
                break;
            }
        }
        br->jobs[i] = (Av1TxJob){
            .coef_off = (uint32_t)ncf, .plane = (uint8_t)plane, .tx = (uint8_t)r->tx,
            .txtp = (uint8_t)r->txtp, .eob = (int16_t)r->eob, .x = (uint16_t)x, .y = (uint16_t)y,
        };
        ncf += cnt;
    }
    br->fr.n_jobs = (int)br->n_rec;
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

static void on_pass1(void *cookie, Dav1dFrameContext *f)
{
    Bridge *br = cookie;
    g_br = br;
    br->fr = (Av1P1Frame){
        .seq = f->seq_hdr, .hdr = f->frame_hdr,
        .width = f->frame_hdr->width[0], .height = f->frame_hdr->height,
        .n_tiles = f->n_ts, .internal = f,
    };
    const uint8_t *mul = SIZE_MUL[f->cur.p.layout];
    const int hbd = !!f->seq_hdr->hbd;
    br->hbd = hbd;

    /* Statistiques : chaque tuile écrit ses blocs à partir de sa position de
     * départ, la différence avec la position finale donne ce qui a été lu. */
    for (int i = 0; i < f->n_ts; i++) {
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

    /* Parcours avec enregistreurs */
    setup_dsp(br, f->dsp, hbd);
    br->saved_dsp = f->dsp;
    br->n_rec = 0;
    f->dsp = &br->walk_dsp[hbd];
    dav1d_av1gpu_walk(f);
    f->dsp = br->saved_dsp;
    build_jobs(br, f);

    if (br->flags & AV1P1_CAPTURE) {
        /* la 2e passe CPU de dav1d suit : on capture ses transformées,
         * et le rappel utilisateur aura lieu dans on_post() */
        br->cap_pix_n = br->cap_coefs_n = 0;
        br->n_ip = br->ip_pool_n = 0;
        f->dsp = &br->cap_dsp[hbd];
        return;
    }
    br->cb(br->opaque, &br->fr);

    /* La 1re passe n'écrit que les coefficients non nuls et suppose le tampon
     * à zéro ; c'est d'habitude la 2e passe de dav1d qui le remet à zéro.
     * Sans elle, on le fait ici, une fois les données consommées. */
    if (!(br->flags & AV1P1_CPU_PASS2))
        zero_coefs(f);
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
    br->cb(br->opaque, &br->fr);
}

int av1p1_attach(Dav1dContext *c, Av1P1Callback cb, void *opaque, int flags)
{
    Bridge *br = calloc(1, sizeof(*br));
    if (!br) return -1;
    br->cb = cb;
    br->opaque = opaque;
    if (flags & AV1P1_CAPTURE) flags |= AV1P1_CPU_PASS2;
    br->flags = flags;
    /* br vit autant que le processus (un par décodeur ouvert) */
    if (flags & AV1P1_CAPTURE) dav1d_av1gpu_set_post_cb(c, on_post);
    return dav1d_av1gpu_set_pass1_cb(c, on_pass1, br, !!(flags & AV1P1_CPU_PASS2));
}
