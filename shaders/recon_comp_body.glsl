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
layout(local_size_x = 64) in;

layout(std430, set = 0, binding = 0) readonly buffer Ops    { int opv[]; };
layout(std430, set = 0, binding = 1) readonly buffer RefPix { uint16_t refpix[]; };
layout(std430, set = 0, binding = 2) buffer Pix { uint16_t pix[]; };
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

// source en cours : référence (début, largeur, hauteur du plan) et position
int g_ro, g_cw, g_ch, g_sx, g_sy;
int g_bw, g_bh;     // taille du bloc (choix des filtres courts)

int S(int x, int y)
{
    return int(uint(refpix[g_ro + clamp(g_sy + y, 0, g_ch - 1) * g_cw + clamp(g_sx + x, 0, g_cw - 1)]));
}

const int F2D_H[9] = int[](0, 0, 0, 2, 2, 2, 1, 1, 1);
const int F2D_V[9] = int[](0, 1, 2, 0, 1, 2, 0, 1, 2);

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

    for (int i = int(gl_LocalInvocationID.x); i < w * h; i += 64) {
        int x = i % w, y = i / w;
        int a = prep_px(o, 0, x, y, ib, bias);
        int b = prep_px(o, 1, x, y, ib, bias);
        int v;
        if (mode == 0) {
            v = (a + b + (1 << ib) + bias * 2) >> (ib + 1);
        } else if (mode == 1) {
            v = (a * angle + b * (16 - angle) + (8 << ib) + bias * 16) >> (ib + 4);
        } else if (mode == 2) {
            int m = morg == 0 ? pool[mbase + i] : maskbuf[mbase + i];
            v = (a * m + b * (64 - m) + (32 << ib) + bias * 64) >> (ib + 6);
        } else {
            int mask_sh = bitdepth + ib - 4;
            int mask_rnd = 1 << (mask_sh - 5);
            int diff = a - b;
            int m = min(38 + ((abs(diff) + mask_rnd) >> mask_sh), 64);
            v = (diff * m + b * 64 + (32 << ib) + bias * 64) >> (ib + 6);
        }
        pix[dst + y * st + x] = uint16_t( uint(clamp(v, 0, bdmax)));
    }

    if (mode == 3) {
        // masque calculé, à la résolution demandée (flags : 0 = 4:4:4, 1 = 4:2:2, 2 = 4:2:0)
        int sign = angle;
        int mask_sh = bitdepth + ib - 4;
        int mask_rnd = 1 << (mask_sh - 5);
        int mw = flags == 0 ? w : w >> 1, mh = flags == 2 ? h >> 1 : h;
        for (int i = int(gl_LocalInvocationID.x); i < mw * mh; i += 64) {
            int cx = i % mw, cy = i / mw;
            int sum = 0, cnt = 0;
            int xs = flags == 0 ? 1 : 2, ys = flags == 2 ? 2 : 1;
            for (int dy = 0; dy < ys; dy++)
                for (int dx = 0; dx < xs; dx++) {
                    int x = cx * xs + dx, y = cy * ys + dy;
                    int diff = prep_px(o, 0, x, y, ib, bias) - prep_px(o, 1, x, y, ib, bias);
                    sum += min(38 + ((abs(diff) + mask_rnd) >> mask_sh), 64);
                    cnt++;
                }
            int m;
            if (flags == 0)      m = sum;
            else if (flags == 1) m = (sum + 1 - sign) >> 1;
            else                 m = (sum + 2 - sign) >> 2;
            maskbuf[mout + i] = m;
        }
    }
}
