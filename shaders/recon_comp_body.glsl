#ifndef TCONST
#define TCONST   /* vide : globales initialisées (défaut) ; -DTCONST=const : tableaux const */
#endif
#ifndef BAR
#define BAR() barrier()
#endif
#ifndef PIX_WR
#define PIX_WR(i, v) pix[i] = uint16_t(uint(v))
#endif
#ifndef TRCW
#define TRCW(i, v, e)
#endif
/*
 * av1gpu — prédiction inter composée d'un bloc (un plan) : deux
 * compensations de mouvement « prep » (prep_8tap_c / prep_bilin_c de
 * dav1d/src/mc_tmpl.c, BSD-2) combinées par avg_c, w_avg_c, mask_c ou
 * w_mask_c. Les valeurs « prep » ne sont pas mémorisées : chaque pixel
 * recalcule les deux sources, ce qui évite le tampon int16 de dav1d.
 *
 * Un workgroup = une opération (kind AV1_OP_COMP).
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

layout(std430, set = 0, binding = 0) readonly buffer Ops    { int opv[]; };
layout(std430, set = 0, binding = 1) readonly buffer RefPix { uint16_t refpix[]; };
layout(std430, set = 0, binding = 1) readonly buffer RefPix32 { uint refpix32[]; };   // même tampon, 2 pixels par chargement
#define REF32 1
layout(std430, set = 0, binding = 2) PIX_Q buffer Pix { uint16_t pix[]; };
layout(std430, set = 0, binding = 3) readonly buffer Pool { int pool[]; };
layout(std430, set = 0, binding = 4) buffer MaskBuf { int maskbuf[]; };
layout(std430, set = 0, binding = 5) readonly buffer Ext { int extv[]; };   // e[] des opérations

layout(push_constant) uniform PC {
    int bitdepth_max;
    uint base;
    int poff0, poff1, poff2;
    int pst0, pst1, pst2;
    int pad0, pad1, pad2, pad3;
} pc;
#endif
#ifndef WG_X
#define WG_X gl_WorkGroupID.x
#endif
#ifndef GID_X
#define GID_X gl_GlobalInvocationID.x
#endif

#include "mc_tables.glsl"
#ifndef HAVE_T
#define HAVE_T
#ifndef TSIZE
#define TSIZE 4160   /* 64 lignes de 65 (itx) */
#endif
#include "tmem.glsl"
#endif

// source en cours : référence (début, largeur, hauteur du plan) et position
int g_ro, g_cw, g_ch, g_sx, g_sy;
int g_bw, g_bh;     // taille du bloc (choix des filtres courts)

#ifndef MC_ABL
#define MC_ABL 0
#endif
#if (MC_ABL & 1) != 0
#undef PIX_WR
#define PIX_WR(i, v) pix[i] = uint16_t(0u)
#endif
int S(int x, int y)
{
#if (MC_ABL & 2) != 0
    return (x * 7 + y * 13 + g_sx) & 255;
#endif
    return int(uint(refpix[g_ro + clamp(g_sy + y, 0, g_ch - 1) * g_cw + clamp(g_sx + x, 0, g_cw - 1)]));
}

TCONST int F2D_H[9] = int[](0, 0, 0, 2, 2, 2, 1, 1, 1);
TCONST int F2D_V[9] = int[](0, 1, 2, 0, 1, 2, 0, 1, 2);

int filter_base(int type, int m, int small)
{
    int t = small != 0 ? 3 + (type & 1) : type & 3;
    return (t * 15 + (m - 1)) * 8;
}

int rnd_sh(int v, int sh) { return (v + ((1 << sh) >> 1)) >> sh; }

int hfilt(int x, int y, int fb, int sh)
{
    int s = 0;
    for (int k = 0; k < 8; k++) s += SUBPEL[fb + k] * S(x + k - 3, y);
    return rnd_sh(s, sh);
}

// valeur « prep » au pixel (x, y) de la source e[0..7] de l'opération en o
int prep_px(int o, int k, int x, int y, int ib, int bias)
{
    int e = (o / 16) * 16 + k * 8;   // e[] de l'opération o (même indice dans Ext)
    g_ro = extv[e]; g_cw = extv[e + 1]; g_ch = extv[e + 2]; g_sx = extv[e + 3]; g_sy = extv[e + 4];
    int mx = extv[e + 5], my = extv[e + 6], f2d = extv[e + 7];
    if (f2d == 10) {
        // warp composé (warp_affine_8x8t_c) : 8 entiers par bloc 8x8 dans pool[mx ..] :
        // mx, my, x source, y source, puis les 4 coefficients
        const int b = mx + ((y >> 3) * (g_bw >> 3) + (x >> 3)) * 8;
        const int lx = x & 7, ly = y & 7;
        g_sx = pool[b + 2]; g_sy = pool[b + 3];
        const int fy = 64 + ((pool[b + 1] + ly * pool[b + 7] + lx * pool[b + 6] + 512) >> 10);
        int s = 0;
        for (int j = 0; j < 8; j++) {
            const int r = ly + j;
            const int fx = 64 + ((pool[b] + r * pool[b + 5] + lx * pool[b + 4] + 512) >> 10);
            int m = 0;
            for (int t = 0; t < 8; t++) m += WARP[fx * 8 + t] * S(lx + t - 3, r - 3);
            s += WARP[fy * 8 + j] * rnd_sh(m, 7 - ib);
        }
        return rnd_sh(s, 7) - bias;
    }
    if (f2d >= 32) {
        // référence d'une autre taille (prep_8tap_scaled_c / prep_bilin_scaled_c) :
        // pas horizontal et vertical dans les bits 6.. et 18..
        const int px = mx + x * ((f2d >> 6) & 4095), py = my + y * (f2d >> 18);
        const int fx = (px & 1023) >> 6, fy = (py & 1023) >> 6, ix = px >> 10, iy = py >> 10;
        f2d &= 31;
        if (f2d == 9) {
            const int a0 = S(ix, iy), a1 = S(ix, iy + 1);
            const int m0 = rnd_sh(16 * a0 + fx * (S(ix + 1, iy) - a0), 4 - ib);
            const int m1 = rnd_sh(16 * a1 + fx * (S(ix + 1, iy + 1) - a1), 4 - ib);
            return rnd_sh(16 * m0 + fy * (m1 - m0), 4) - bias;
        }
        const int hb = fx != 0 ? filter_base(F2D_H[f2d], fx, g_bw > 4 ? 0 : 1) : 0;
        if (fy == 0) return (fx != 0 ? hfilt(ix, iy, hb, 6 - ib) : S(ix, iy) << ib) - bias;
        const int vb = filter_base(F2D_V[f2d], fy, g_bh > 4 ? 0 : 1);
        int s = 0;
        for (int j = 0; j < 8; j++)
            s += SUBPEL[vb + j] * (fx != 0 ? hfilt(ix, iy + j - 3, hb, 6 - ib) : S(ix, iy + j - 3) << ib);
        return rnd_sh(s, 6) - bias;
    }
    if (f2d == 9) {
        if (mx != 0) {
            if (my != 0) {
                int m0 = rnd_sh(16 * S(x, y) + mx * (S(x + 1, y) - S(x, y)), 4 - ib);
                int m1 = rnd_sh(16 * S(x, y + 1) + mx * (S(x + 1, y + 1) - S(x, y + 1)), 4 - ib);
                return rnd_sh(16 * m0 + my * (m1 - m0), 4) - bias;
            }
            return rnd_sh(16 * S(x, y) + mx * (S(x + 1, y) - S(x, y)), 4 - ib) - bias;
        } else if (my != 0) {
            return rnd_sh(16 * S(x, y) + my * (S(x, y + 1) - S(x, y)), 4 - ib) - bias;
        }
        return (S(x, y) << ib) - bias;
    }
    int th = F2D_H[f2d], tv = F2D_V[f2d];
    bool fh = mx != 0, fv = my != 0;
    int hb = fh ? filter_base(th, mx, g_bw > 4 ? 0 : 1) : 0;
    int vb = fv ? filter_base(tv, my, g_bh > 4 ? 0 : 1) : 0;
    if (fh && fv) {
        int s = 0;
        for (int j = 0; j < 8; j++) s += SUBPEL[vb + j] * hfilt(x, y + j - 3, hb, 6 - ib);
        return rnd_sh(s, 6) - bias;
    } else if (fh) {
        return hfilt(x, y, hb, 6 - ib) - bias;
    } else if (fv) {
        int s = 0;
        for (int j = 0; j < 8; j++) s += SUBPEL[vb + j] * S(x, y + j - 3);
        return rnd_sh(s, 6 - ib) - bias;
    }
    return (S(x, y) << ib) - bias;
}

// valeurs « prep » de la source k pour les lignes [yc, yc + rc) dans T[out..] ;
// filtres 2D : passe horizontale dans T[tmp..] puis verticale. Appelée de
// façon uniforme par tout le workgroup (barrières).
void prep_rows(int o, int k, int yc, int rc, int w, int out_off, int tmp_off, int ib, int bias)
{
    int e = (o / 16) * 16 + k * 8;
    int mx = extv[e + 5], my = extv[e + 6], f2d = extv[e + 7];
    const int lw = findLSB(w);   // w : puissance de 2
    if (f2d < 9 && mx != 0 && my != 0) {
        g_ro = extv[e]; g_cw = extv[e + 1]; g_ch = extv[e + 2]; g_sx = extv[e + 3]; g_sy = extv[e + 4];
        int hb = filter_base(F2D_H[f2d], mx, g_bw > 4 ? 0 : 1);
        int vb = filter_base(F2D_V[f2d], my, g_bh > 4 ? 0 : 1);
        for (int i = int(gl_LocalInvocationID.x); i < (rc + 7) * w; i += 64) {
            int x = i & (w - 1), r = i >> lw;
            T_(tmp_off + i) = hfilt(x, yc + r - 3, hb, 6 - ib);
        }
        BAR();
        for (int i = int(gl_LocalInvocationID.x); i < rc * w; i += 64) {
            int x = i & (w - 1), y = i >> lw;
            int s = 0;
            for (int j = 0; j < 8; j++) s += SUBPEL[vb + j] * T_(tmp_off + (y + j) * w + x);
            T_(out_off + i) = rnd_sh(s, 6) - bias;
        }
    } else {
        for (int i = int(gl_LocalInvocationID.x); i < rc * w; i += 64)
            T_(out_off + i) = prep_px(o, k, i & (w - 1), yc + (i >> lw), ib, bias);
    }
    BAR();
}

void main()
{
    int o = int(pc.base + WG_X) * 16;
    int plane = opv[o + 1];
    int x0 = opv[o + 2], y0 = opv[o + 3], w = opv[o + 4], h = opv[o + 5];
    int mode = opv[o + 6], angle = opv[o + 7], mbase = opv[o + 8];
    int flags = opv[o + 10], morg = opv[o + 11], mout = opv[o + 9];
    g_bw = w; g_bh = h;
    int st = plane == 0 ? pc.pst0 : plane == 1 ? pc.pst1 : pc.pst2;
    int po = plane == 0 ? pc.poff0 : plane == 1 ? pc.poff1 : pc.poff2;
    int dst = po + y0 * st + x0;

    int bdmax = pc.bitdepth_max;
    int ib = bdmax == 4095 ? 2 : 4;
    int bias = bdmax == 255 ? 0 : 8192;
    int bitdepth = bdmax == 255 ? 8 : bdmax == 1023 ? 10 : 12;

    // bandes de lignes paires : A (source 0), B (source 1) et la passe
    // horizontale d'un filtre 2D tiennent dans T
    const int lw = findLSB(w);
    int rows = min(h, max(2, (TSIZE / w - 7) / 3) & ~1);
    int mask_sh = bitdepth + ib - 4;
    int mask_rnd = 1 << (mask_sh - 5);
    for (int yc = 0; yc < h; yc += rows) {
        int rc = min(rows, h - yc);
        int A = 0, B = rc * w, TMP = 2 * rc * w;
        prep_rows(o, 0, yc, rc, w, A, TMP, ib, bias);
        prep_rows(o, 1, yc, rc, w, B, TMP, ib, bias);
        for (int i = int(gl_LocalInvocationID.x); i < rc * w; i += 64) {
            int x = i & (w - 1), y = i >> lw;
            int a = T_(A + i), b = T_(B + i);
            int v;
            if (mode == 0) {
                v = (a + b + (1 << ib) + bias * 2) >> (ib + 1);
            } else if (mode == 1) {
                v = (a * angle + b * (16 - angle) + (8 << ib) + bias * 16) >> (ib + 4);
            } else if (mode == 2) {
                int gi = (yc + y) * w + x;
                int m = morg == 0 ? pool[mbase + gi] : maskbuf[mbase + gi];
                v = (a * m + b * (64 - m) + (32 << ib) + bias * 64) >> (ib + 6);
            } else {
                int diff = a - b;
                int m = min(38 + ((abs(diff) + mask_rnd) >> mask_sh), 64);
                v = (diff * m + b * 64 + (32 << ib) + bias * 64) >> (ib + 6);
            }
            { const int nv_ = clamp(v, 0, bdmax); TRCW(dst + (yc + y) * st + x, nv_, 4u); PIX_WR(dst + (yc + y) * st + x, nv_); }
        }
        if (mode == 3) {
            // masque calculé pour les lignes de la bande, à la résolution demandée
            // (flags : 0 = 4:4:4, 1 = 4:2:2, 2 = 4:2:0)
            int sign = angle;
            int xs = flags == 0 ? 1 : 2, ys = flags == 2 ? 2 : 1;
            int mw = w / xs;
            const int lmw = findLSB(mw);
            int cy0 = yc / ys, ncy = rc / ys;
            for (int i = int(gl_LocalInvocationID.x); i < mw * ncy; i += 64) {
                int cx = i & (mw - 1), cyl = i >> lmw;
                int sum = 0;
                for (int dy = 0; dy < ys; dy++)
                    for (int dx = 0; dx < xs; dx++) {
                        int li = (cyl * ys + dy) * w + cx * xs + dx;
                        int diff = T_(A + li) - T_(B + li);
                        sum += min(38 + ((abs(diff) + mask_rnd) >> mask_sh), 64);
                    }
                int m;
                if (flags == 0)      m = sum;
                else if (flags == 1) m = (sum + 1 - sign) >> 1;
                else                 m = (sum + 2 - sign) >> 2;
                maskbuf[mout + (cy0 + cyl) * mw + cx] = m;
            }
        }
        BAR();
    }
}
