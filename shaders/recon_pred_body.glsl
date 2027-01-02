#ifndef TCONST
#define TCONST   /* vide : globales initialisées (défaut) ; -DTCONST=const : tableaux const */
#endif
#ifndef BAR
#define BAR() barrier()
#endif
#ifndef PIX_WR
#define PIX_WR(i, v) pix[i] = uint16_t(uint(v))
#endif
/*
 * av1gpu — prédictions de la reconstruction d'une trame entière.
 *
 * Une invocation = une opération Av1Op (voir src/av1_pass1.h) de prédiction :
 * intra (bords construits ici, depuis les pixels déjà reconstruits de
 * l'image), CFL (AC + prédiction) ou palette. Les opérations d'un même
 * niveau sont indépendantes ; le CPU lance les niveaux dans l'ordre.
 *
 * La construction des bords est le portage de dav1d_prepare_intra_edges()
 * (dav1d/src/ipred_prepare_tmpl.c, BSD-2).
 */
#ifndef FUSED
#ifndef PIX_Q
#ifdef PIX_COHERENT
#define PIX_Q coherent
#else
#define PIX_Q
#endif
#endif
layout(local_size_x = 64) in;

layout(std430, set = 0, binding = 0) readonly buffer Ops  { int opv[]; };
layout(std430, set = 0, binding = 1) readonly buffer Pool { int pool[]; };
layout(std430, set = 0, binding = 2) PIX_Q buffer Pix { uint16_t pix[]; };
layout(std430, set = 0, binding = 3) buffer Ac  { int ac[]; };

layout(push_constant) uniform PC {
    int bitdepth_max;
    uint base;     // première opération de ce dispatch
    uint count;
    int pad;
    int poff0, poff1, poff2;
    int pst0, pst1, pst2;
    int pad1, pad2;
} pc;
#endif
#ifndef WG_X
#define WG_X gl_WorkGroupID.x
#endif
#ifndef GID_X
#define GID_X gl_GlobalInvocationID.x
#endif

int g_dst, g_stride;       // pixel (0,0) du bloc dans pix[], pas d'une ligne
int g_ac;                  // AC de CFL
int g_pal, g_pidx;         // palette : couleurs et indices dans pool[]
int g_ysrc, g_ystride;     // CFL : luma

// Inter-intra : la prédiction intra est mélangée à la prédiction inter déjà dans l'image,
// poids (0..64) dans pool[g_ii ..] ; g_ii < 0 : prédiction intra ordinaire
int g_ii = -1, g_iw;
int ii_mix(int x, int y, int v)
{
    if (g_ii < 0) return v;
    const int m = pool[g_ii + y * g_iw + x];
    return (int(uint(pix[g_dst + y * g_stride + x])) * (64 - m) + v * m + 32) >> 6;
}

#ifdef PRED_PAR
// Prédiction suivie d'un résidu joint (même workgroup) : gardée dans T[PR_BASE..]
// (blocs de 1024 pixels au plus) au lieu d'être écrite puis relue dans l'image ;
// le résidu y lit la prédiction et écrit le pixel final une seule fois.
#define PR_BASE 3072
bool g_pr;
int g_pw;
void ipred_put(int x, int y, int v)
{
    v = ii_mix(x, y, v);
    if (g_pr) T_(PR_BASE + y * g_pw + x) = v;
    else {
#ifdef FZ_TRACE
        trc_w(g_dst + y * g_stride + x, v, 1u);
#endif
        PIX_WR(g_dst + y * g_stride + x, v);
    }
}
int ipred_get(int x, int y)
{
    return g_pr ? T_(PR_BASE + y * g_pw + x) : int(uint(pix[g_dst + y * g_stride + x]));
}
#define IPRED_PUT(x, y, v)  ipred_put(x, y, v)
#define IPRED_GET(x, y)     ipred_get(x, y)
#else
#define IPRED_PUT(x, y, v)  pix[g_dst + (y) * g_stride + (x)] = uint16_t(uint(ii_mix(x, y, int(v))))
#define IPRED_GET(x, y)     int(uint(pix[g_dst + (y) * g_stride + (x)]))
#endif
#define PAL_COLOR(i)        pool[g_pal + (i)]
#define PAL_IDX_BYTE(i)     pool[g_pidx + (i)]
#define CFL_Y(x, y)         int(uint(pix[g_ysrc + (y) * g_ystride + (x)]))
#define AC_SET(i, v)        ac[g_ac + (i)] = (v)
#define AC_GET(i)           ac[g_ac + (i)]

#include "ipred.glsl"

// Bords nécessaires selon le mode (bits : 1 gauche, 2 haut, 4 coin,
// 8 haut-droite, 16 bas-gauche), comme av1_intra_prediction_edges de dav1d.
TCONST int NEEDS[14] = int[](3, 2, 1, 1, 2, 0, 14, 7, 21, 3, 3, 3, 7, 7);

// x4, y4 : position du bloc ; w4, h4 : fin de la tuile ; tw, th : taille du
// bloc de transformée ; toutes ces valeurs en unités de 4 pixels du plan.
#ifndef PIX_RD
#define PIX_RD(i) int(uint(pix[i]))
#endif
void build_edges(int m, int dst, int stride, int x4, int y4, int w4, int h4,
                 int flags, int tw, int th)
{
    int need = NEEDS[m];
    bool hl = (flags & 1) != 0, ht = (flags & 2) != 0;
    bool tr = (flags & 4) != 0, bl = (flags & 8) != 0, fe = (flags & 16) != 0;
    bool need_left = (need & 1) != 0, need_top = (need & 2) != 0;
    bool need_tl = (need & 4) != 0, need_tr = (need & 8) != 0, need_bl = (need & 16) != 0;
    int dtop = dst - stride;   // ligne au-dessus, valable si ht
#if defined(EDGE_FENCE)
#if EDGE_FENCE == 1
    memoryBarrierBuffer();
#elif EDGE_FENCE == 2
    memoryBarrier();
#elif EDGE_FENCE == 3
    memoryBarrierBuffer(); BAR();
#endif
#endif
    int hmid = (ipred_bdmax + 1) >> 1;

    if (need_left) {
        int sz = th << 2;
        if (hl) {
            int px_have = min(sz, (h4 - y4) << 2);
            for (int i = IP_R0; i < px_have; i += IP_RS)
                E_(TL - 1 - i) = PIX_RD(dst + stride * i - 1);
            IP_SYNC();
            if (px_have < sz) {
                int v = E_(TL - px_have);
                for (int i = px_have + IP_R0; i < sz; i += IP_RS) E_(TL - 1 - i) = v;
            }
        } else {
            int v = ht ? PIX_RD(dtop) : hmid + 1;
            for (int i = IP_R0; i < sz; i += IP_RS) E_(TL - 1 - i) = v;
        }
        IP_SYNC();
        if (need_bl) {
            bool hbl = (!hl || y4 + th >= h4) ? false : bl;
            if (hbl) {
                int px_have = min(sz, (h4 - y4 - th) << 2);
                for (int i = IP_R0; i < px_have; i += IP_RS)
                    E_(TL - sz - 1 - i) = PIX_RD(dst + (sz + i) * stride - 1);
                IP_SYNC();
                if (px_have < sz) {
                    int v = E_(TL - sz - px_have);
                    for (int i = px_have + IP_R0; i < sz; i += IP_RS) E_(TL - sz - 1 - i) = v;
                }
            } else {
                int v = E_(TL - sz);
                for (int i = IP_R0; i < sz; i += IP_RS) E_(TL - sz - 1 - i) = v;
            }
            IP_SYNC();
        }
    }

    if (need_top) {
        int sz = tw << 2;
        if (ht) {
            int px_have = min(sz, (w4 - x4) << 2);
#ifdef FZ_TRACE
            const bool trb = (dst == fpc.poff0 + TRACE_Y * fpc.pst0 + TRACE_X);
            for (int i = IP_R0; i < px_have; i += IP_RS) {
                const int v = PIX_RD(dtop + i);
                E_(TL + 1 + i) = v;
                if (trb && i < 64) dbg[300 + i] = uint(v & 0xff) | (uint(E_(TL + 1 + i) & 0xff) << 8);
            }
            IP_SYNC();
            if (trb) for (int i = IP_R0; i < px_have && i < 64; i += IP_RS)
                atomicOr(dbg[300 + i], (uint(E_(TL + 1 + i) & 0xff) << 16) | ((uint(pix[dtop + i]) & 0xffu) << 24));
#else
            for (int i = IP_R0; i < px_have; i += IP_RS) E_(TL + 1 + i) = PIX_RD(dtop + i);
            IP_SYNC();
#endif
            if (px_have < sz) {
                int v = E_(TL + px_have);
                for (int i = px_have + IP_R0; i < sz; i += IP_RS) E_(TL + 1 + i) = v;
            }
        } else {
            int v = hl ? PIX_RD(dst - 1) : hmid - 1;
            for (int i = IP_R0; i < sz; i += IP_RS) E_(TL + 1 + i) = v;
        }
        IP_SYNC();
        if (need_tr) {
            bool htr = (!ht || x4 + tw >= w4) ? false : tr;
            if (htr) {
                int px_have = min(sz, (w4 - x4 - tw) << 2);
                for (int i = IP_R0; i < px_have; i += IP_RS) E_(TL + 1 + sz + i) = PIX_RD(dtop + sz + i);
                IP_SYNC();
                if (px_have < sz) {
                    int v = E_(TL + sz + px_have);
                    for (int i = px_have + IP_R0; i < sz; i += IP_RS) E_(TL + 1 + sz + i) = v;
                }
            } else {
                int v = E_(TL + sz);
                for (int i = IP_R0; i < sz; i += IP_RS) E_(TL + 1 + sz + i) = v;
            }
            IP_SYNC();
        }
    }

    if (need_tl) {
        if (IP_R0 == 0) {
            int c;
            if (hl) c = ht ? PIX_RD(dtop - 1) : PIX_RD(dst - 1);
            else    c = ht ? PIX_RD(dtop) : hmid;
            if (m == IP_Z2 && tw + th >= 6 && fe)
                c = ((E_(TL - 1) + E_(TL + 1)) * 5 + c * 6 + 8) >> 4;
            E_(TL) = c;
        }
        IP_SYNC();
    }
}

void main()
{
#ifdef PRED_PAR
    // une opération par workgroup, lignes réparties entre les invocations
    uint gi = WG_X;
    IP_R0 = int(gl_LocalInvocationID.x);
    IP_RS = 64;
#else
    uint gi = GID_X;
#endif
    if (gi >= pc.count) return;
    int o = int(pc.base + gi) * 16;
#ifdef PRED_PAR
    g_pr = opv[o + 15] >= 0;
    g_pw = opv[o + 4];
#endif
    int kind = opv[o], plane = opv[o + 1];
    int x = opv[o + 2], y = opv[o + 3], w = opv[o + 4], h = opv[o + 5];
    int mode = opv[o + 6], angle = opv[o + 7], a = opv[o + 8], b = opv[o + 9];
    int flags = opv[o + 10], tw4 = opv[o + 11], th4 = opv[o + 12];
    int aux0 = opv[o + 13], aux1 = opv[o + 14];

    ipred_bdmax = pc.bitdepth_max;
    int st = plane == 0 ? pc.pst0 : plane == 1 ? pc.pst1 : pc.pst2;
    int po = plane == 0 ? pc.poff0 : plane == 1 ? pc.poff1 : pc.poff2;
    g_dst = po + y * st + x;
    g_stride = st;

    g_ii = kind == 0 ? aux1 - 1 : -1;
    g_iw = w;
    if (kind == 0) {
        build_edges(mode, g_dst, st, x >> 2, y >> 2, tw4, th4, flags, w >> 2, h >> 2);
#ifdef FZ_TRACE
        if (plane == 0 && x == TRACE_X && y == TRACE_Y) {
            g_trc = true;
            if (gl_LocalInvocationID.x == 0u) {
                dbg[0] = uint(WG_X); dbg[1] = uint(mode); dbg[2] = uint(flags); dbg[3] = uint(g_dst);
                uint st_ = 0u, sl_ = 0u, dt_ = 0u, dl_ = 0u;
                for (int i = 0; i < 4; i++) {
                    dbg[4 + i] = uint(E_(TL + 1 + i));  dbg[8 + i] = uint(E_(TL - 1 - i));
                    dbg[12 + i] = uint(pix[g_dst - st + i]);  dbg[16 + i] = uint(pix[g_dst + st * i - 1]);
                }
                for (int i = 0; i < w; i++) { st_ += uint(E_(TL + 1 + i)); dt_ += uint(pix[g_dst - st + i]); }
                for (int i = 0; i < h; i++) { sl_ += uint(E_(TL - 1 - i)); dl_ += uint(pix[g_dst + st * i - 1]); }
                dbg[20] = st_; dbg[21] = sl_; dbg[22] = dt_; dbg[23] = dl_;
                dbg[96] = 0x7ace7aceu;
                trc_w(g_dst - st, E_(TL + 1), 5u);
                trc_w(g_dst - st, int(uint(pix[g_dst - st])), 6u);
            }
            // chaque invocation (0..63) compare E[TL+1+lane] à la source, deux fois, avec une attente entre les deux
            {
                const uint ln = gl_LocalInvocationID.x;
                const int exp_ = ln < uint(w) ? int(uint(pix[g_dst - st + int(ln)])) : 0;
                const int e1 = E_(TL + 1 + int(ln));
                uint acc = ln;
                for (int k = 0; k < 40000; k++) acc = acc * 1664525u + 1013904223u + uint(k);
                const int e2 = E_(TL + 1 + int(ln));
                dbg[100u + ln] = (ln < uint(w) ? ((e1 != exp_ ? 1u : 0u) | (e2 != exp_ ? 2u : 0u)) : 0u) | (uint(e1 & 0xff) << 8) | (uint(e2 & 0xff) << 16) | ((acc & 1u) << 31);
            }
        }
#endif
        intra_pred(mode, w, h, angle, a, b);
    } else if (kind == 1) {
        build_edges(mode, g_dst, st, x >> 2, y >> 2, tw4, th4, flags, w >> 2, h >> 2);
        g_ac = aux0;
        cfl_pred(mode, w, h, angle);
    } else if (kind == 2) {
        if (IP_R0 != 0) return;   // moyenne sur tout le bloc : une seule invocation
        g_ac = aux0;
        g_ystride = pc.pst0;
        g_ysrc = pc.poff0 + angle * pc.pst0 + mode;   // luma : (x, y) en pixels
        cfl_ac(a, b, w, h, flags & 1, (flags >> 1) & 1);
    } else {
        g_pal = aux0;
        g_pidx = aux1;
        pal_pred(w, h);
    }
}
