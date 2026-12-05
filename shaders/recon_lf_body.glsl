/* av1gpu — corps du déblocage, commun à recon_lf (enregistrements) et recon_lfm (masques) */
int g_bm8;
int CP(int v) { return clamp(v, 0, pc.bitdepth_max); }
int CD(int v) { return clamp(v, -128 * (1 << g_bm8), 128 * (1 << g_bm8) - 1); }

/* Filtrage d'une arête de 4 pixels : position k (0..31) d'un appel de dav1d
 * décrit par (x0, y0, info, masques, décalage des niveaux, pas des niveaux). */
void lf_apply(int x0, int y0, int info, uint vm0, uint vm1, uint vm2, int loff, int b4s, int k)
{
    int dir = info & 1, uv = (info >> 1) & 1, plane = info >> 2;
    uint bit = 1u << uint(k);
    uint vm = vm0 | vm1 | (uv != 0 ? 0u : vm2);
    if ((vm & bit) == 0u) return;
    int bi = loff + 2 * (dir == 0 ? k * b4s : k);
    int L = int((lev[bi >> 2] >> uint((bi & 3) * 8)) & 255u);
    if (L == 0) {
        int bj = bi - 2 * (dir == 0 ? 1 : b4s);
        L = int((lev[bj >> 2] >> uint((bj & 3) * 8)) & 255u);
    }
    if (L == 0) return;
    int idx = uv != 0 ? int((vm1 & bit) != 0u) : ((vm2 & bit) != 0u ? 2 : int((vm1 & bit) != 0u));
    int wd = uv != 0 ? 4 + 2 * idx : 4 << idx;
    int ex = dir == 0 ? x0 : x0 + 4 * k;
    int ey = dir == 0 ? y0 + 4 * k : y0;
    int lt = ev[L];
    int st = plane == 0 ? pc.pst0 : plane == 1 ? pc.pst1 : pc.pst2;
    int po = plane == 0 ? pc.poff0 : plane == 1 ? pc.poff1 : pc.poff2;
    g_bm8 = pc.bitdepth_max == 255 ? 0 : (pc.bitdepth_max == 1023 ? 2 : 4);
    int F = 1 << g_bm8;
    int E = (lt & 255) << g_bm8, I = ((lt >> 8) & 255) << g_bm8, H = (L >> 4) << g_bm8;
    int sa = dir == 0 ? st : 1;     // pas le long de l'arête
    int sb = dir == 0 ? 1 : st;     // pas à travers l'arête
    int d = po + ey * st + ex;
    for (int i = 0; i < 4; i++, d += sa) {
        int p6, p5, p4, p3, p2;
        int p1 = int(uint(pix[d - 2 * sb])), p0 = int(uint(pix[d - sb]));
        int q0 = int(uint(pix[d])), q1 = int(uint(pix[d + sb]));
        int q2, q3, q4, q5, q6;
        bool flat8out = false, flat8in = false;
        p6 = p5 = p4 = p3 = p2 = q2 = q3 = q4 = q5 = q6 = 0;

        bool fm = abs(p1 - p0) <= I && abs(q1 - q0) <= I &&
                  abs(p0 - q0) * 2 + (abs(p1 - q1) >> 1) <= E;
        if (wd > 4) {
            p2 = int(uint(pix[d - 3 * sb]));
            q2 = int(uint(pix[d + 2 * sb]));
            fm = fm && abs(p2 - p1) <= I && abs(q2 - q1) <= I;
            if (wd > 6) {
                p3 = int(uint(pix[d - 4 * sb]));
                q3 = int(uint(pix[d + 3 * sb]));
                fm = fm && abs(p3 - p2) <= I && abs(q3 - q2) <= I;
            }
        }
        if (!fm) continue;

        if (wd >= 16) {
            p6 = int(uint(pix[d - 7 * sb]));
            p5 = int(uint(pix[d - 6 * sb]));
            p4 = int(uint(pix[d - 5 * sb]));
            q4 = int(uint(pix[d + 4 * sb]));
            q5 = int(uint(pix[d + 5 * sb]));
            q6 = int(uint(pix[d + 6 * sb]));
            flat8out = abs(p6 - p0) <= F && abs(p5 - p0) <= F &&
                       abs(p4 - p0) <= F && abs(q4 - q0) <= F &&
                       abs(q5 - q0) <= F && abs(q6 - q0) <= F;
        }
        if (wd >= 6)
            flat8in = abs(p2 - p0) <= F && abs(p1 - p0) <= F &&
                      abs(q1 - q0) <= F && abs(q2 - q0) <= F;
        if (wd >= 8)
            flat8in = flat8in && abs(p3 - p0) <= F && abs(q3 - q0) <= F;

        if (wd >= 16 && flat8out && flat8in) {
            pix[d + (-6) * sb] = uint16_t( uint((p6 + p6 + p6 + p6 + p6 + p6 * 2 + p5 * 2 + p4 * 2 + p3 + p2 + p1 + p0 + q0 + 8) >> 4));
            pix[d + (-5) * sb] = uint16_t( uint((p6 + p6 + p6 + p6 + p6 + p5 * 2 + p4 * 2 + p3 * 2 + p2 + p1 + p0 + q0 + q1 + 8) >> 4));
            pix[d + (-4) * sb] = uint16_t( uint((p6 + p6 + p6 + p6 + p5 + p4 * 2 + p3 * 2 + p2 * 2 + p1 + p0 + q0 + q1 + q2 + 8) >> 4));
            pix[d + (-3) * sb] = uint16_t( uint((p6 + p6 + p6 + p5 + p4 + p3 * 2 + p2 * 2 + p1 * 2 + p0 + q0 + q1 + q2 + q3 + 8) >> 4));
            pix[d + (-2) * sb] = uint16_t( uint((p6 + p6 + p5 + p4 + p3 + p2 * 2 + p1 * 2 + p0 * 2 + q0 + q1 + q2 + q3 + q4 + 8) >> 4));
            pix[d + (-1) * sb] = uint16_t( uint((p6 + p5 + p4 + p3 + p2 + p1 * 2 + p0 * 2 + q0 * 2 + q1 + q2 + q3 + q4 + q5 + 8) >> 4));
            pix[d + (+0) * sb] = uint16_t( uint((p5 + p4 + p3 + p2 + p1 + p0 * 2 + q0 * 2 + q1 * 2 + q2 + q3 + q4 + q5 + q6 + 8) >> 4));
            pix[d + (+1) * sb] = uint16_t( uint((p4 + p3 + p2 + p1 + p0 + q0 * 2 + q1 * 2 + q2 * 2 + q3 + q4 + q5 + q6 + q6 + 8) >> 4));
            pix[d + (+2) * sb] = uint16_t( uint((p3 + p2 + p1 + p0 + q0 + q1 * 2 + q2 * 2 + q3 * 2 + q4 + q5 + q6 + q6 + q6 + 8) >> 4));
            pix[d + (+3) * sb] = uint16_t( uint((p2 + p1 + p0 + q0 + q1 + q2 * 2 + q3 * 2 + q4 * 2 + q5 + q6 + q6 + q6 + q6 + 8) >> 4));
            pix[d + (+4) * sb] = uint16_t( uint((p1 + p0 + q0 + q1 + q2 + q3 * 2 + q4 * 2 + q5 * 2 + q6 + q6 + q6 + q6 + q6 + 8) >> 4));
            pix[d + (+5) * sb] = uint16_t( uint((p0 + q0 + q1 + q2 + q3 + q4 * 2 + q5 * 2 + q6 * 2 + q6 + q6 + q6 + q6 + q6 + 8) >> 4));
        } else if (wd >= 8 && flat8in) {
            pix[d + (-3) * sb] = uint16_t( uint((p3 + p3 + p3 + 2 * p2 + p1 + p0 + q0 + 4) >> 3));
            pix[d + (-2) * sb] = uint16_t( uint((p3 + p3 + p2 + 2 * p1 + p0 + q0 + q1 + 4) >> 3));
            pix[d + (-1) * sb] = uint16_t( uint((p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2 + 4) >> 3));
            pix[d + (+0) * sb] = uint16_t( uint((p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3 + 4) >> 3));
            pix[d + (+1) * sb] = uint16_t( uint((p1 + p0 + q0 + 2 * q1 + q2 + q3 + q3 + 4) >> 3));
            pix[d + (+2) * sb] = uint16_t( uint((p0 + q0 + q1 + 2 * q2 + q3 + q3 + q3 + 4) >> 3));
        } else if (wd == 6 && flat8in) {
            pix[d + (-2) * sb] = uint16_t( uint((p2 + 2 * p2 + 2 * p1 + 2 * p0 + q0 + 4) >> 3));
            pix[d + (-1) * sb] = uint16_t( uint((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3));
            pix[d + (+0) * sb] = uint16_t( uint((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3));
            pix[d + (+1) * sb] = uint16_t( uint((p0 + 2 * q0 + 2 * q1 + 2 * q2 + q2 + 4) >> 3));
        } else {
            bool hev = abs(p1 - p0) > H || abs(q1 - q0) > H;


            if (hev) {
                int f = CD(p1 - q1), f1, f2;
                f = CD(3 * (q0 - p0) + f);

                f1 = min(f + 4, (128 << g_bm8) - 1) >> 3;
                f2 = min(f + 3, (128 << g_bm8) - 1) >> 3;

                pix[d + (-1) * sb] = uint16_t( uint(CP(p0 + f2)));
                pix[d + (+0) * sb] = uint16_t( uint(CP(q0 - f1)));
            } else {
                int f = CD(3 * (q0 - p0));

                int f1 = min(f + 4, (128 << g_bm8) - 1) >> 3;
                int f2 = min(f + 3, (128 << g_bm8) - 1) >> 3;

                pix[d + (-1) * sb] = uint16_t( uint(CP(p0 + f2)));
                pix[d + (+0) * sb] = uint16_t( uint(CP(q0 - f1)));

                f = (f1 + 1) >> 1;
                pix[d + (-2) * sb] = uint16_t( uint(CP(p1 + f)));
                pix[d + (+1) * sb] = uint16_t( uint(CP(q1 - f)));
            }
        }
    }
}
