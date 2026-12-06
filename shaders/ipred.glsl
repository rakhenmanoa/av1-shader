#ifndef TCONST
#define TCONST   /* vide : globales initialisées (défaut) ; -DTCONST=const : tableaux const */
#endif
/*
 * av1gpu — prédiction intra AV1 en GLSL.
 * Portage de dav1d/src/ipred_tmpl.c : DC (4 variantes), V, H, Paeth, lissées
 * (3 variantes), directionnelles Z1/Z2/Z3 avec filtrage et suréchantillonnage
 * des bords, filter-intra, chroma depuis luma (CFL), palette.
 *
 * Copyright © 2018, VideoLAN and dav1d authors
 * Copyright © 2018, Two Orioles, LLC
 * Licence BSD-2 (voir shaders/itx_1d.glsl pour le texte complet).
 *
 * Conventions (une invocation calcule une prédiction entière) :
 *   - E[257] : pixels voisins, le coin haut-gauche est E[TL] (TL = 128),
 *     le haut en E[TL+1...], la gauche en E[TL-1], E[TL-2]... (vers le bas),
 *     comme le tableau « topleft » de dav1d ;
 *   - le fichier qui inclut celui-ci définit :
 *       IPRED_PUT(x, y, v) / IPRED_GET(x, y) : écrire / relire la sortie
 *       PAL_COLOR(i), PAL_IDX_BYTE(i)       : palette et indices (2 par octet)
 *       CFL_Y(x, y)                          : pixels luma pour CFL
 *       AC_SET(i, v) / AC_GET(i)             : tampon AC de CFL (w*h)
 *   - ipred_bdmax : valeur maximale d'un pixel (255, 1023, 4095).
 */

#include "ipred_tables.glsl"
#ifndef BAR
#define BAR() barrier()
#endif

#define TL 128

#ifdef PRED_PAR
// une opération par workgroup : bords construits une fois, à plusieurs, dans la
// mémoire partagée T du workgroup (E en T[0..256], OUTB en T[288..416])
#define E_(i) T_(i)
#define IP_OB 288   // E occupe T[0..256] (257 entrées) : OUTB juste après
#define IP_SYNC() BAR()
#else
int E[257];      // bords d'entrée
int OUTB[129];   // bords filtrés / suréchantillonnés (z1, z2, z3)
#define E_(i) E[i]
#define OUTB_(i) OUTB[i]
#define IP_OB 0
#define IP_SYNC()
#endif
#ifdef PRED_PAR
#define OUTB_(i) T_(i)
#endif
int ipred_bdmax;
// Répartition des lignes entre invocations (mode « une opération par workgroup ») :
// l'invocation traite les lignes IP_R0, IP_R0 + IP_RS... (0 et 1 : bloc entier)
int IP_R0 = 0, IP_RS = 1;

// Numéros des modes tels que dav1d les passe à ses fonctions de prédiction
// (enum IntraPredMode, après prepare_intra_edges) :
#define IP_DC        0
#define IP_V         1
#define IP_H         2
#define IP_LEFT_DC   3
#define IP_TOP_DC    4
#define IP_DC_128    5
#define IP_Z1        6
#define IP_Z2        7
#define IP_Z3        8
#define IP_SMOOTH    9
#define IP_SMOOTH_V  10
#define IP_SMOOTH_H  11
#define IP_PAETH     12
#define IP_FILTER    13

int clip_px(int v) { return clamp(v, 0, ipred_bdmax); }

/* ---- DC ------------------------------------------------------------------ */

void splat_dc(int w, int h, int dc)
{
#ifdef FZ_TRACE
    if (g_trc) dbg[32u + gl_LocalInvocationID.x] = uint(dc);
#endif
    for (int y = IP_R0; y < h; y += IP_RS)
        for (int x = 0; x < w; x++)
            IPRED_PUT(x, y, dc);
}

uint dc_gen_top(int w)
{
    uint dc = uint(w >> 1);
    for (int i = 0; i < w; i++) dc += uint(E_(TL + 1 + i));
    return dc >> findLSB(w);
}

uint dc_gen_left(int h)
{
    uint dc = uint(h >> 1);
    for (int i = 0; i < h; i++) dc += uint(E_(TL - (1 + i)));
    return dc >> findLSB(h);
}

uint dc_gen(int w, int h)
{
    uint dc = uint((w + h) >> 1);
    for (int i = 0; i < w; i++) dc += uint(E_(TL + 1 + i));
    for (int i = 0; i < h; i++) dc += uint(E_(TL - (i + 1)));
    dc >>= findLSB(w + h);
    if (w != h) {
        bool x4 = w > h * 2 || h > w * 2;
        if (ipred_bdmax == 255) {
            dc *= x4 ? 0x3334u : 0x5556u;
            dc >>= 16;
        } else {
            dc *= x4 ? 0x6667u : 0xAAABu;
            dc >>= 17;
        }
    }
    return dc;
}

int dc_128() { return (ipred_bdmax + 1) >> 1; }

/* ---- V, H, Paeth, lissées ----------------------------------------------- */

void ipred_v(int w, int h)
{
    for (int y = IP_R0; y < h; y += IP_RS)
        for (int x = 0; x < w; x++)
            IPRED_PUT(x, y, E_(TL + 1 + x));
}

void ipred_h(int w, int h)
{
    for (int y = IP_R0; y < h; y += IP_RS)
        for (int x = 0; x < w; x++)
            IPRED_PUT(x, y, E_(TL - (1 + y)));
}

void ipred_paeth(int w, int h)
{
    int topleft = E_(TL);
    for (int y = IP_R0; y < h; y += IP_RS) {
        int left = E_(TL - (y + 1));
        for (int x = 0; x < w; x++) {
            int top = E_(TL + 1 + x);
            int base = left + top - topleft;
            int ldiff = abs(left - base);
            int tdiff = abs(top - base);
            int tldiff = abs(topleft - base);
            IPRED_PUT(x, y, ldiff <= tdiff && ldiff <= tldiff ? left :
                            tdiff <= tldiff ? top : topleft);
        }
    }
}

void ipred_smooth(int w, int h)
{
    int right = E_(TL + w), bottom = E_(TL - h);
    for (int y = IP_R0; y < h; y += IP_RS)
        for (int x = 0; x < w; x++) {
            int wv = SM_WEIGHTS[h + y], wh = SM_WEIGHTS[w + x];
            int pred = wv * E_(TL + 1 + x) + (256 - wv) * bottom +
                       wh * E_(TL - (1 + y)) + (256 - wh) * right;
            IPRED_PUT(x, y, (pred + 256) >> 9);
        }
}

void ipred_smooth_v(int w, int h)
{
    int bottom = E_(TL - h);
    for (int y = IP_R0; y < h; y += IP_RS)
        for (int x = 0; x < w; x++) {
            int wv = SM_WEIGHTS[h + y];
            IPRED_PUT(x, y, (wv * E_(TL + 1 + x) + (256 - wv) * bottom + 128) >> 8);
        }
}

void ipred_smooth_h(int w, int h)
{
    int right = E_(TL + w);
    for (int y = IP_R0; y < h; y += IP_RS)
        for (int x = 0; x < w; x++) {
            int wh = SM_WEIGHTS[w + x];
            IPRED_PUT(x, y, (wh * E_(TL - (y + 1)) + (256 - wh) * right + 128) >> 8);
        }
}

/* ---- directionnelles ---------------------------------------------------- */

int get_filter_strength(int wh, int angle, bool is_sm)
{
    if (is_sm) {
        if (wh <= 8) {
            if (angle >= 64) return 2;
            if (angle >= 40) return 1;
        } else if (wh <= 16) {
            if (angle >= 48) return 2;
            if (angle >= 20) return 1;
        } else if (wh <= 24) {
            if (angle >= 4) return 3;
        } else {
            return 3;
        }
    } else {
        if (wh <= 8) {
            if (angle >= 56) return 1;
        } else if (wh <= 16) {
            if (angle >= 40) return 1;
        } else if (wh <= 24) {
            if (angle >= 32) return 3;
            if (angle >= 16) return 2;
            if (angle >= 8) return 1;
        } else if (wh <= 32) {
            if (angle >= 32) return 3;
            if (angle >= 4) return 2;
            return 1;
        } else {
            return 3;
        }
    }
    return 0;
}

TCONST int EDGE_KERNEL[15] = int[](0, 4, 8, 4, 0,  0, 5, 6, 5, 0,  2, 4, 4, 4, 2);

// out = OUTB[IP_OB + out_off + i], in = E[in_base + clamp(i, from, to - 1)]
void filter_edge(int out_off, int sz, int lim_from, int lim_to,
                 int in_base, int from, int to, int strength)
{
    for (int i = IP_R0; i < sz; i += IP_RS) {
        if (i >= lim_from && i < lim_to) {
            int s = 0;
            for (int j = 0; j < 5; j++)
                s += E_(in_base + clamp(i - 2 + j, from, to - 1)) * EDGE_KERNEL[(strength - 1) * 5 + j];
            OUTB_(IP_OB + out_off + i) = (s + 8) >> 4;
        } else {
            OUTB_(IP_OB + out_off + i) = E_(in_base + clamp(i, from, to - 1));
        }
    }
    IP_SYNC();
}

bool get_upsample(int wh, int angle, bool is_sm)
{
    return angle < 40 && wh <= (16 >> (is_sm ? 1 : 0));
}

void upsample_edge(int out_off, int hsz, int in_base, int from, int to)
{
    for (int i = IP_R0; i < hsz; i += IP_RS) {
        OUTB_(IP_OB + out_off + i * 2) = E_(in_base + clamp(i, from, to - 1));
        if (i < hsz - 1) {
            int s = -E_(in_base + clamp(i - 1, from, to - 1))
                  + 9 * E_(in_base + clamp(i, from, to - 1))
                  + 9 * E_(in_base + clamp(i + 1, from, to - 1))
                  -     E_(in_base + clamp(i + 2, from, to - 1));
            OUTB_(IP_OB + out_off + i * 2 + 1) = clip_px((s + 8) >> 4);
        }
    }
    IP_SYNC();
}

void ipred_z1(int w, int h, int angle)
{
    bool is_sm = ((angle >> 9) & 1) != 0;
    bool edge_filter = (angle >> 10) != 0;
    angle &= 511;
    int dx = DR_INTRA_DERIVATIVE[angle >> 1];
    bool use_out;
    int max_base_x;
    bool ups = edge_filter && get_upsample(w + h, 90 - angle, is_sm);
    if (ups) {
        upsample_edge(0, w + h, TL + 1, -1, w + min(w, h));
        use_out = true;
        max_base_x = 2 * (w + h) - 2;
        dx <<= 1;
    } else {
        int fs = edge_filter ? get_filter_strength(w + h, 90 - angle, is_sm) : 0;
        if (fs != 0) {
            filter_edge(0, w + h, 0, w + h, TL + 1, -1, w + min(w, h), fs);
            use_out = true;
            max_base_x = w + h - 1;
        } else {
            use_out = false;
            max_base_x = w + min(w, h) - 1;
        }
    }
    int base_inc = ups ? 2 : 1;
    for (int y = IP_R0; y < h; y += IP_RS) {
        int xpos = dx * (y + 1);
        int frac = xpos & 0x3E;
        int base = xpos >> 6;
        for (int x = 0; x < w; x++, base += base_inc) {
            if (base < max_base_x) {
                int t0 = use_out ? OUTB_(IP_OB + base) : E_(TL + 1 + base);
                int t1 = use_out ? OUTB_(IP_OB + base + 1) : E_(TL + 1 + base + 1);
                IPRED_PUT(x, y, (t0 * (64 - frac) + t1 * frac + 32) >> 6);
            } else {
                int v = use_out ? OUTB_(IP_OB + max_base_x) : E_(TL + 1 + max_base_x);
                for (; x < w; x++) IPRED_PUT(x, y, v);
                break;
            }
        }
    }
}

void ipred_z2(int w, int h, int angle, int max_width, int max_height)
{
    bool is_sm = ((angle >> 9) & 1) != 0;
    bool edge_filter = (angle >> 10) != 0;
    angle &= 511;
    int dy = DR_INTRA_DERIVATIVE[(angle - 90) >> 1];
    int dx = DR_INTRA_DERIVATIVE[(180 - angle) >> 1];
    bool ups_left = edge_filter && get_upsample(w + h, 180 - angle, is_sm);
    bool ups_above = edge_filter && get_upsample(w + h, angle - 90, is_sm);
    const int T2 = 64; // coin dans OUTB (edge[64 + 64 + 1] de dav1d)

    if (ups_above) {
        upsample_edge(T2, w + 1, TL, 0, w + 1);
        dx <<= 1;
    } else {
        int fs = edge_filter ? get_filter_strength(w + h, angle - 90, is_sm) : 0;
        if (fs != 0)
            filter_edge(T2 + 1, w, 0, max_width, TL + 1, -1, w, fs);
        else
            for (int i = IP_R0; i < w; i += IP_RS) OUTB_(IP_OB + T2 + 1 + i) = E_(TL + 1 + i);
    }
    if (ups_left) {
        upsample_edge(T2 - h * 2, h + 1, TL - h, 0, h + 1);
        dy <<= 1;
    } else {
        int fs = edge_filter ? get_filter_strength(w + h, 180 - angle, is_sm) : 0;
        if (fs != 0)
            filter_edge(T2 - h, h, h - max_height, h, TL - h, 0, h + 1, fs);
        else
            for (int i = IP_R0; i < h; i += IP_RS) OUTB_(IP_OB + T2 - h + i) = E_(TL - h + i);
    }
    if (IP_R0 == 0) OUTB_(IP_OB + T2) = E_(TL);
    IP_SYNC();

    int base_inc_x = ups_above ? 2 : 1;
    int L = T2 - (ups_left ? 2 : 1);  // left[k] de dav1d = OUTB[IP_OB + L + k]
    for (int y = IP_R0; y < h; y += IP_RS) {
        int xpos = ((ups_above ? 2 : 1) << 6) - dx * (y + 1);
        int base_x = xpos >> 6;
        int frac_x = xpos & 0x3E;
        int ypos = (y << (6 + (ups_left ? 1 : 0))) - dy;
        for (int x = 0; x < w; x++, base_x += base_inc_x, ypos -= dy) {
            int v;
            if (base_x >= 0) {
                v = OUTB_(IP_OB + T2 + base_x) * (64 - frac_x) + OUTB_(IP_OB + T2 + base_x + 1) * frac_x;
            } else {
                int base_y = ypos >> 6;
                int frac_y = ypos & 0x3E;
                v = OUTB_(IP_OB + L - base_y) * (64 - frac_y) + OUTB_(IP_OB + L - (base_y + 1)) * frac_y;
            }
            IPRED_PUT(x, y, (v + 32) >> 6);
        }
    }
}

void ipred_z3(int w, int h, int angle)
{
    bool is_sm = ((angle >> 9) & 1) != 0;
    bool edge_filter = (angle >> 10) != 0;
    angle &= 511;
    int dy = DR_INTRA_DERIVATIVE[(270 - angle) >> 1];
    bool use_out;
    int lbase;       // left[k] de dav1d = use_out ? OUTB[IP_OB + lbase + k] : E[lbase + k]
    int max_base_y;
    bool ups = edge_filter && get_upsample(w + h, angle - 180, is_sm);
    if (ups) {
        upsample_edge(0, w + h, TL - (w + h), max(w - h, 0), w + h + 1);
        use_out = true;
        lbase = 2 * (w + h) - 2;
        max_base_y = 2 * (w + h) - 2;
        dy <<= 1;
    } else {
        int fs = edge_filter ? get_filter_strength(w + h, angle - 180, is_sm) : 0;
        if (fs != 0) {
            filter_edge(0, w + h, 0, w + h, TL - (w + h), max(w - h, 0), w + h + 1, fs);
            use_out = true;
            lbase = w + h - 1;
            max_base_y = w + h - 1;
        } else {
            use_out = false;
            lbase = TL - 1;
            max_base_y = h + min(w, h) - 1;
        }
    }
    int base_inc = ups ? 2 : 1;
    for (int x = IP_R0; x < w; x += IP_RS) {
        int ypos = dy * (x + 1);
        int frac = ypos & 0x3E;
        int base = ypos >> 6;
        for (int y = 0; y < h; y++, base += base_inc) {
            if (base < max_base_y) {
                int l0 = use_out ? OUTB_(IP_OB + lbase - base) : E_(lbase - base);
                int l1 = use_out ? OUTB_(IP_OB + lbase - (base + 1)) : E_(lbase - (base + 1));
                IPRED_PUT(x, y, (l0 * (64 - frac) + l1 * frac + 32) >> 6);
            } else {
                int v = use_out ? OUTB_(IP_OB + lbase - max_base_y) : E_(lbase - max_base_y);
                for (; y < h; y++) IPRED_PUT(x, y, v);
                break;
            }
        }
    }
}

/* ---- filter-intra (blocs de 4x2 en chaîne, jusqu'à 32x32) --------------- */

void ipred_filter(int w, int h, int filt_idx)
{
    filt_idx &= 511;
    if (IP_R0 != 0) return;   // blocs 4x2 en chaîne : une seule invocation
    for (int y = 0; y < h; y += 2) {
        for (int x = 0; x < w; x += 4) {
            int p0, p1, p2, p3, p4, p5, p6;
            // coin, haut (4), gauche (2) : depuis le bord ou depuis la sortie
            if (y == 0) {
                p0 = x == 0 ? E_(TL) : E_(TL + x);
                p1 = E_(TL + 1 + x); p2 = E_(TL + 2 + x); p3 = E_(TL + 3 + x); p4 = E_(TL + 4 + x);
            } else {
                p0 = x == 0 ? E_(TL - y) : IPRED_GET(x - 1, y - 1);
                p1 = IPRED_GET(x, y - 1); p2 = IPRED_GET(x + 1, y - 1);
                p3 = IPRED_GET(x + 2, y - 1); p4 = IPRED_GET(x + 3, y - 1);
            }
            if (x == 0) {
                p5 = E_(TL - (y + 1)); p6 = E_(TL - (y + 2));
            } else {
                p5 = IPRED_GET(x - 1, y); p6 = IPRED_GET(x - 1, y + 1);
            }
            for (int o = 0; o < 8; o++) {
                int k = (filt_idx * 8 + o) * 7;
                int acc = FILTER_TAPS[k] * p0 + FILTER_TAPS[k + 1] * p1 +
                          FILTER_TAPS[k + 2] * p2 + FILTER_TAPS[k + 3] * p3 +
                          FILTER_TAPS[k + 4] * p4 + FILTER_TAPS[k + 5] * p5 +
                          FILTER_TAPS[k + 6] * p6;
                IPRED_PUT(x + (o & 3), y + (o >> 2), clip_px((acc + 8) >> 4));
            }
        }
    }
}

/* ---- point d'entrée des prédictions « angulaires » de dav1d -------------- */

// mode : voir IP_* ci-dessus
void intra_pred(int mode, int w, int h, int angle, int max_width, int max_height)
{
    if      (mode == IP_DC)       splat_dc(w, h, int(dc_gen(w, h)));
    else if (mode == IP_V)        ipred_v(w, h);
    else if (mode == IP_H)        ipred_h(w, h);
    else if (mode == IP_LEFT_DC)  splat_dc(w, h, int(dc_gen_left(h)));
    else if (mode == IP_TOP_DC)   splat_dc(w, h, int(dc_gen_top(w)));
    else if (mode == IP_DC_128)   splat_dc(w, h, dc_128());
    else if (mode == IP_Z1)       ipred_z1(w, h, angle);
    else if (mode == IP_Z2)       ipred_z2(w, h, angle, max_width, max_height);
    else if (mode == IP_Z3)       ipred_z3(w, h, angle);
    else if (mode == IP_SMOOTH)   ipred_smooth(w, h);
    else if (mode == IP_SMOOTH_V) ipred_smooth_v(w, h);
    else if (mode == IP_SMOOTH_H) ipred_smooth_h(w, h);
    else if (mode == IP_PAETH)    ipred_paeth(w, h);
    else                          ipred_filter(w, h, angle);
}

/* ---- CFL ------------------------------------------------------------------ */

// mode : IP_DC, IP_LEFT_DC, IP_TOP_DC ou IP_DC_128
void cfl_pred(int mode, int w, int h, int alpha)
{
    int dc;
    if      (mode == IP_DC)      dc = int(dc_gen(w, h));
    else if (mode == IP_LEFT_DC) dc = int(dc_gen_left(h));
    else if (mode == IP_TOP_DC)  dc = int(dc_gen_top(w));
    else                         dc = dc_128();
    for (int y = IP_R0; y < h; y += IP_RS)
        for (int x = 0; x < w; x++) {
            int diff = alpha * AC_GET(y * w + x);
            int m = (abs(diff) + 32) >> 6;
            IPRED_PUT(x, y, clip_px(dc + (diff < 0 ? -m : m)));
        }
}

void cfl_ac(int w_pad, int h_pad, int cw, int ch, int ss_hor, int ss_ver)
{
    int y, x;
    for (y = 0; y < ch - 4 * h_pad; y++) {
        for (x = 0; x < cw - 4 * w_pad; x++) {
            int s = CFL_Y(x << ss_hor, y << ss_ver);
            if (ss_hor != 0) s += CFL_Y(x * 2 + 1, y << ss_ver);
            if (ss_ver != 0) {
                s += CFL_Y(x << ss_hor, (y << ss_ver) + 1);
                if (ss_hor != 0) s += CFL_Y(x * 2 + 1, (y << ss_ver) + 1);
            }
            AC_SET(y * cw + x, s << (1 + (ss_ver == 0 ? 1 : 0) + (ss_hor == 0 ? 1 : 0)));
        }
        for (; x < cw; x++) AC_SET(y * cw + x, AC_GET(y * cw + x - 1));
    }
    for (; y < ch; y++)
        for (x = 0; x < cw; x++) AC_SET(y * cw + x, AC_GET((y - 1) * cw + x));

    int log2sz = findLSB(cw) + findLSB(ch);
    int sum = (1 << log2sz) >> 1;
    for (int i = 0; i < cw * ch; i++) sum += AC_GET(i);
    sum >>= log2sz;
    for (int i = 0; i < cw * ch; i++) AC_SET(i, AC_GET(i) - sum);
}

/* ---- palette --------------------------------------------------------------- */

void pal_pred(int w, int h)
{
    for (int y = IP_R0; y < h; y += IP_RS)
        for (int x = 0; x < w; x += 2) {
            int i = PAL_IDX_BYTE(y * (w >> 1) + (x >> 1));
            IPRED_PUT(x, y, PAL_COLOR(i & 7));
            IPRED_PUT(x + 1, y, PAL_COLOR(i >> 4));
        }
}
