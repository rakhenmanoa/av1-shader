#ifndef MC_ABL
#define MC_ABL 0   /* diagnostic (AV1GPU_MC_ABL) : bit 0 = écritures finales constantes, bit 1 = lectures de référence supprimées */
#endif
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
 * av1gpu — compensation de mouvement (prédiction inter simple, sans mise à
 * l'échelle) d'un bloc : portage de put_8tap_c et put_bilin_c de
 * dav1d/src/mc_tmpl.c (BSD-2).
 *
 * Un workgroup = une opération (kind AV1_OP_MC), 64 invocations qui se
 * partagent les pixels. L'extension des bords (emu_edge) de dav1d est
 * remplacée par un écrêtage des coordonnées dans l'image de référence, ce
 * qui donne les mêmes pixels. Filtres 2D : la passe horizontale est
 * calculée une fois par ligne dans la mémoire partagée T (bandes de lignes),
 * puis la passe verticale la lit.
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
layout(std430, set = 0, binding = 2) PIX_Q buffer Pix { uint16_t pix[]; };
layout(std430, set = 0, binding = 3) readonly buffer Ext { int extv[]; };   // e[] des opérations (warp)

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

int g_ro, g_rs, g_cw, g_ch, g_sx, g_sy;

bool g_fast;   // tout le bloc (taps compris) est dans l'image de référence : pas de bornage
int S(int x, int y)
{
#if (MC_ABL & 2) != 0
    return (x * 7 + y * 13 + g_sx) & 255;
#endif
    if (g_fast) return int(uint(refpix[g_ro + (g_sy + y) * g_rs + g_sx + x]));
    return int(uint(refpix[g_ro + clamp(g_sy + y, 0, g_ch - 1) * g_rs + clamp(g_sx + x, 0, g_cw - 1)]));
}

#if (MC_ABL & 1) != 0
#undef PIX_WR
#define PIX_WR(i, v) pix[i] = uint16_t(0u)
#endif
int clip_px(int v) { return clamp(v, 0, pc.bitdepth_max); }

#ifndef PIX_RD
#define PIX_RD(i) int(uint(pix[i]))
#endif
// poids de l'OBMC (dav1d_obmc_masks), rangés par taille : [n .. 2n-1] pour n = 2, 4, 8, 16, 32
TCONST int OBMC[64] = int[](
     0,  0, 19,  0, 25, 14,  5,  0, 28, 22, 16, 11,  7,  3,  0,  0,
    30, 27, 24, 21, 18, 15, 12, 10,  8,  6,  4,  3,  0,  0,  0,  0,
    31, 29, 28, 26, 24, 23, 21, 20, 19, 17, 16, 14, 13, 12, 11,  9,
     8,  7,  6,  5,  4,  4,  3,  2,  0,  0,  0,  0,  0,  0,  0,  0);

// type de filtre horizontal / vertical selon l'énumération FILTER_2D de dav1d
TCONST int F2D_H[9] = int[](0, 0, 0, 2, 2, 2, 1, 1, 1);
TCONST int F2D_V[9] = int[](0, 1, 2, 0, 1, 2, 0, 1, 2);

int filter_base(int type, int m, int small)
{
    int t = small != 0 ? 3 + (type & 1) : type & 3;
    return (t * 15 + (m - 1)) * 8;
}

// filtre horizontal d'une ligne (arrondi de 6 - ib bits)
int hfilt(int x, int y, int fb, int sh)
{
    int s = 0;
    for (int k = 0; k < 8; k++) s += SUBPEL[fb + k] * S(x + k - 3, y);
    return (s + ((1 << sh) >> 1)) >> sh;
}

// 11 pixels consécutifs d'une ligne de la référence (x-3 .. x+7) ; avec le chemin
// rapide : 6 chargements de 32 bits au lieu de 11 de 16 bits
void load11(int x, int y, out int p[11])
{
#if defined(REF32) && (MC_ABL & 2) == 0
    if (g_fast) {
        const int idx = g_ro + (g_sy + y) * g_rs + g_sx + x - 3;
        const int a = idx >> 1;
        uint wd[6];
        for (int k = 0; k < 6; k++) wd[k] = refpix32[a + k];
        if ((idx & 1) == 0) {
            for (int k = 0; k < 11; k++) p[k] = int((wd[k >> 1] >> uint((k & 1) * 16)) & 0xffffu);
        } else {
            for (int k = 0; k < 11; k++) p[k] = int((wd[(k + 1) >> 1] >> uint(((k + 1) & 1) * 16)) & 0xffffu);
        }
        return;
    }
#endif
    for (int k = 0; k < 11; k++) p[k] = S(x + k - 3, y);
}

// Fenêtre glissante : 4 sorties consécutives pour 11 chargements (au lieu de 32)
// et les 8 coefficients lus une seule fois. Utilisée seulement quand cela réduit
// le nombre d'itérations de chargement du workgroup (voir use4).
bool use4(int n)   // n : nombre de sorties à produire (multiple de 4)
{
    return (((n >> 2) + 63) >> 6) * 11 < ((n + 63) >> 6) * 8;
}
ivec4 hfilt4(int x, int y, int fb, int sh)
{
    int f[8], p[11];
    for (int k = 0; k < 8; k++) f[k] = SUBPEL[fb + k];
    load11(x, y, p);
    ivec4 r;
    for (int o = 0; o < 4; o++) {
        int s = 0;
        for (int k = 0; k < 8; k++) s += f[k] * p[o + k];
        r[o] = (s + ((1 << sh) >> 1)) >> sh;
    }
    return r;
}

void main()
{
    int o = int(pc.base + WG_X) * 16;
    int plane = opv[o + 1];
    int x0 = opv[o + 2], y0 = opv[o + 3], w = opv[o + 4], h = opv[o + 5];
    int f2d = opv[o + 6], mx = opv[o + 7], my = opv[o + 8];
    g_sx = opv[o + 9];
    g_sy = opv[o + 10];
    g_ro = opv[o + 11];
    g_rs = opv[o + 12];
    g_cw = opv[o + 13];
    g_ch = opv[o + 14];
    int st = plane == 0 ? pc.pst0 : plane == 1 ? pc.pst1 : pc.pst2;
    int po = plane == 0 ? pc.poff0 : plane == 1 ? pc.poff1 : pc.poff2;
    int dst = po + y0 * st + x0;
    // les largeurs sont des puissances de 2 : décalages et masques au lieu de divisions
    const int lw = findLSB(w);
    // cas rares, traités seulement par la boucle générique de la fin :
    //   ob : OBMC, mélange avec l'image (taille du poids | 256 si horizontal, côté gauche)
    //   sc : référence d'une autre taille (pas dx, dy dans e[0..1], en 1/1024 de pixel)
    const int ob = opv[o + 15];
    const bool sc = f2d >= 16;
    int sdx = 0, sdy = 0;
    if (sc) { f2d -= 16; sdx = extv[o]; sdy = extv[o + 1]; }
    const bool plain = ob == 0 && !sc;
    g_fast = f2d != 10 && !sc && g_sx >= 3 && g_sy >= 3 && g_sx + w + 4 <= g_cw && g_sy + h + 4 <= g_ch;

    int ib = pc.bitdepth_max == 4095 ? 2 : 4;
    if (f2d == 10) {
        // warp 8x8 (warp_affine_8x8_c) : abcd dans e[0..3] ; la ligne
        // intermédiaire r (0..14) lit la ligne source r - 3
        int xo = int(pc.base + WG_X) * 16;
        int al = extv[xo], be = extv[xo + 1], ga = extv[xo + 2], de = extv[xo + 3];
        // passe horizontale : 15 lignes x 8 colonnes, une fois chacune (ne dépend que de x et r)
        for (int i = int(gl_LocalInvocationID.x); i < 15 * 8; i += 64) {
            int x = i & 7, r = i >> 3;
            int tmx = mx + r * be + x * al;
            int fx = 64 + ((tmx + 512) >> 10);
            int m = 0;
            for (int t = 0; t < 8; t++) m += WARP[fx * 8 + t] * S(x + t - 3, r - 3);
            T_(i) = (m + ((1 << (7 - ib)) >> 1)) >> (7 - ib);
        }
        BAR();
        {
            int i = int(gl_LocalInvocationID.x);
            int x = i & 7, y = i >> 3;
            int tmy = my + y * de + x * ga;
            int fy = 64 + ((tmy + 512) >> 10);
            int s = 0;
            for (int k = 0; k < 8; k++) s += WARP[fy * 8 + k] * T_((y + k) * 8 + x);
            { const int nv_ = clip_px((s + ((1 << (7 + ib)) >> 1)) >> (7 + ib)); TRCW(dst + y * st + x, nv_, 3u); PIX_WR(dst + y * st + x, nv_); }
        }
        return;
    }
    int irnd = 32 + ((1 << (6 - ib)) >> 1);

    if (plain && f2d != 9 && mx != 0 && my != 0) {
        // 2D : bandes de lignes ; passe horizontale dans T, puis verticale
        int hb = filter_base(F2D_H[f2d], mx, w > 4 ? 0 : 1);
        int vb = filter_base(F2D_V[f2d], my, h > 4 ? 0 : 1);
        int rows = min(h, TSIZE / w - 7);
        if (rows >= 4) rows &= ~3;
        int vf[8];
        for (int k = 0; k < 8; k++) vf[k] = SUBPEL[vb + k];
        for (int yc = 0; yc < h; yc += rows) {
            int rc = min(rows, h - yc);
            const int nh = (rc + 7) * w;
            if (w >= 4 && use4(nh)) {
                for (int i = int(gl_LocalInvocationID.x); i < (nh >> 2); i += 64) {
                    int xq = (i & ((w >> 2) - 1)) << 2, r = i >> (lw - 2);
                    ivec4 v = hfilt4(xq, yc + r - 3, hb, 6 - ib);
                    for (int c = 0; c < 4; c++) T_(r * w + xq + c) = v[c];
                }
            } else {
                for (int i = int(gl_LocalInvocationID.x); i < nh; i += 64) {
                    int x = i & (w - 1), r = i >> lw;
                    T_(i) = hfilt(x, yc + r - 3, hb, 6 - ib);
                }
            }
            BAR();
            const int nv = rc * w;
            if ((rc & 3) == 0 && use4(nv)) {
                for (int i = int(gl_LocalInvocationID.x); i < (nv >> 2); i += 64) {
                    int x = i & (w - 1), yq = (i >> lw) << 2;
                    int p[11];
                    for (int k = 0; k < 11; k++) p[k] = T_((yq + k) * w + x);
                    for (int oo = 0; oo < 4; oo++) {
                        int s = 0;
                        for (int j = 0; j < 8; j++) s += vf[j] * p[oo + j];
                        const int nv_ = clip_px((s + ((1 << (6 + ib)) >> 1)) >> (6 + ib));
                        TRCW(dst + (yc + yq + oo) * st + x, nv_, 3u); PIX_WR(dst + (yc + yq + oo) * st + x, nv_);
                    }
                }
            } else {
                for (int i = int(gl_LocalInvocationID.x); i < nv; i += 64) {
                    int x = i & (w - 1), y = i >> lw;
                    int s = 0;
                    for (int j = 0; j < 8; j++) s += vf[j] * T_((y + j) * w + x);
                    { const int nv_ = clip_px((s + ((1 << (6 + ib)) >> 1)) >> (6 + ib)); TRCW(dst + (yc + y) * st + x, nv_, 3u); PIX_WR(dst + (yc + y) * st + x, nv_); }
                }
            }
            BAR();
        }
        return;
    }

    if (plain && f2d != 9 && mx != 0 && my == 0 && w >= 4 && use4(w * h)) {
        // filtrage horizontal seul : 4 pixels consécutifs par invocation
        const int hb = filter_base(F2D_H[f2d], mx, w > 4 ? 0 : 1);
        int f[8];
        for (int k = 0; k < 8; k++) f[k] = SUBPEL[hb + k];
        for (int i = int(gl_LocalInvocationID.x); i < ((w * h) >> 2); i += 64) {
            int xq = (i & ((w >> 2) - 1)) << 2, y = i >> (lw - 2);
            int p[11];
            load11(xq, y, p);
            for (int oo = 0; oo < 4; oo++) {
                int s = 0;
                for (int k = 0; k < 8; k++) s += f[k] * p[oo + k];
                const int v = clip_px((s + irnd) >> 6);
                TRCW(dst + y * st + xq + oo, v, 3u); PIX_WR(dst + y * st + xq + oo, v);
            }
        }
        return;
    }
    if (plain && f2d != 9 && mx == 0 && my != 0 && (h & 3) == 0 && use4(w * h)) {
        // filtrage vertical seul : 4 lignes consécutives par invocation
        const int vb = filter_base(F2D_V[f2d], my, h > 4 ? 0 : 1);
        int f[8];
        for (int k = 0; k < 8; k++) f[k] = SUBPEL[vb + k];
        for (int i = int(gl_LocalInvocationID.x); i < ((w * h) >> 2); i += 64) {
            int x = i & (w - 1), yq = (i >> lw) << 2;
            int p[11];
            for (int k = 0; k < 11; k++) p[k] = S(x, yq + k - 3);
            for (int oo = 0; oo < 4; oo++) {
                int s = 0;
                for (int k = 0; k < 8; k++) s += f[k] * p[oo + k];
                const int v = clip_px((s + 32) >> 6);
                TRCW(dst + (yq + oo) * st + x, v, 3u); PIX_WR(dst + (yq + oo) * st + x, v);
            }
        }
        return;
    }

    for (int i = int(gl_LocalInvocationID.x); i < w * h; i += 64) {
        int x = i & (w - 1), y = i >> lw;
        int v;
        if (sc) {
            // put_8tap_scaled_c / put_bilin_scaled_c : phase propre à chaque pixel
            const int px = mx + x * sdx, py = my + y * sdy;
            const int fx = (px & 1023) >> 6, fy = (py & 1023) >> 6, ix = px >> 10, iy = py >> 10;
            if (f2d == 9) {
                const int a0 = S(ix, iy), a1 = S(ix, iy + 1);
                const int m0 = (16 * a0 + fx * (S(ix + 1, iy) - a0) + ((1 << (4 - ib)) >> 1)) >> (4 - ib);
                const int m1 = (16 * a1 + fx * (S(ix + 1, iy + 1) - a1) + ((1 << (4 - ib)) >> 1)) >> (4 - ib);
                v = clip_px((16 * m0 + fy * (m1 - m0) + ((1 << (4 + ib)) >> 1)) >> (4 + ib));
            } else {
                const int hb = fx != 0 ? filter_base(F2D_H[f2d], fx, w > 4 ? 0 : 1) : 0;
                if (fy != 0) {
                    const int vb = filter_base(F2D_V[f2d], fy, h > 4 ? 0 : 1);
                    int s = 0;
                    for (int j = 0; j < 8; j++)
                        s += SUBPEL[vb + j] * (fx != 0 ? hfilt(ix, iy + j - 3, hb, 6 - ib) : S(ix, iy + j - 3) << ib);
                    v = clip_px((s + ((1 << (6 + ib)) >> 1)) >> (6 + ib));
                } else {
                    const int m0 = fx != 0 ? hfilt(ix, iy, hb, 6 - ib) : S(ix, iy) << ib;
                    v = clip_px((m0 + ((1 << ib) >> 1)) >> ib);
                }
            }
        } else if (f2d == 9) {
            // bilinéaire
            if (mx != 0) {
                if (my != 0) {
                    int m0 = (16 * S(x, y) + mx * (S(x + 1, y) - S(x, y)) + ((1 << (4 - ib)) >> 1)) >> (4 - ib);
                    int m1 = (16 * S(x, y + 1) + mx * (S(x + 1, y + 1) - S(x, y + 1)) + ((1 << (4 - ib)) >> 1)) >> (4 - ib);
                    v = clip_px((16 * m0 + my * (m1 - m0) + ((1 << (4 + ib)) >> 1)) >> (4 + ib));
                } else {
                    int px = (16 * S(x, y) + mx * (S(x + 1, y) - S(x, y)) + ((1 << (4 - ib)) >> 1)) >> (4 - ib);
                    v = clip_px((px + ((1 << ib) >> 1)) >> ib);
                }
            } else if (my != 0) {
                v = clip_px((16 * S(x, y) + my * (S(x, y + 1) - S(x, y)) + 8) >> 4);
            } else {
                v = S(x, y);
            }
        } else {
            int th = F2D_H[f2d], tv = F2D_V[f2d];
            bool fh = mx != 0, fv = my != 0;
            int hb = fh ? filter_base(th, mx, w > 4 ? 0 : 1) : 0;
            int vb = fv ? filter_base(tv, my, h > 4 ? 0 : 1) : 0;
            if (fh && fv) {
                int s = 0;
                for (int j = 0; j < 8; j++)
                    s += SUBPEL[vb + j] * hfilt(x, y + j - 3, hb, 6 - ib);
                v = clip_px((s + ((1 << (6 + ib)) >> 1)) >> (6 + ib));
            } else if (fh) {
                int s = 0;
                for (int k = 0; k < 8; k++) s += SUBPEL[hb + k] * S(x + k - 3, y);
                v = clip_px((s + irnd) >> 6);
            } else if (fv) {
                int s = 0;
                for (int j = 0; j < 8; j++) s += SUBPEL[vb + j] * S(x, y + j - 3);
                v = clip_px((s + 32) >> 6);
            } else {
                v = S(x, y);
            }
        }
        if (ob != 0) {
            const int m = OBMC[(ob & 255) + ((ob & 256) != 0 ? x : y)];
            v = (PIX_RD(dst + y * st + x) * (64 - m) + v * m + 32) >> 6;
        }
        { TRCW(dst + y * st + x, int(v), 3u); PIX_WR(dst + y * st + x, v); }
    }
}
