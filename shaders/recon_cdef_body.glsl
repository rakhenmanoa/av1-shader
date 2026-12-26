#ifndef TCONST
#define TCONST   /* vide : globales initialisées (défaut) ; -DTCONST=const : tableaux const */
#endif
/*
 * av1gpu — corps du CDEF (portage de cdef_find_dir_c et cdef_filter_block_c de
 * dav1d/src/cdef_tmpl.c, BSD-2), partagé par recon_cdef (enregistrements) et
 * recon_cdefm (décisions refaites par le GPU). Demande inp, outp et pc.poff0/pst0.
 */
// décalages (dy, dx) de dav1d_cdef_directions[12][2]
TCONST int DY[24] = int[](1,2, 1,2, -1,-2, 0,-1, 0,0, 0,1, 1,2, 1,2, 1,2, 1,2, -1,-2, 0,-1);
TCONST int DX[24] = int[](0,0, 0,-1, 1,2, 1,2, 1,2, 1,2, 1,2, 0,1, 0,0, 0,-1, 1,2, 1,2);

shared int sh_dir;
shared uint sh_var;

int ulog2(uint v) { return findMSB(v); }

int constrain(int diff, int threshold, int shift)
{
    int adiff = abs(diff);
    int v = min(adiff, max(0, threshold - (adiff >> shift)));
    return diff < 0 ? -v : v;
}

int g_ro, g_st;

int px_at(int x, int y) { return int(uint(inp[g_ro + y * g_st + x])); }

// coûts de cdef_find_dir_c à partir des sommes ; renvoie direction et variance
uvec2 dir_costs(int hv0[8], int hv1[8], int d0[15], int d1[15], int a0[11], int a1[11], int a2[11], int a3[11])
{
    uint cost[8];
    for (int i = 0; i < 8; i++) cost[i] = 0u;
    for (int n = 0; n < 8; n++) {
        cost[2] += uint(hv0[n] * hv0[n]);
        cost[6] += uint(hv1[n] * hv1[n]);
    }
    cost[2] *= 105u;
    cost[6] *= 105u;
TCONST int dv[7] = int[](840, 420, 280, 210, 168, 140, 120);
    for (int n = 0; n < 7; n++) {
        int d = dv[n];
        cost[0] += uint((d0[n] * d0[n] + d0[14 - n] * d0[14 - n]) * d);
        cost[4] += uint((d1[n] * d1[n] + d1[14 - n] * d1[14 - n]) * d);
    }
    cost[0] += uint(d0[7] * d0[7] * 105);
    cost[4] += uint(d1[7] * d1[7] * 105);
    for (int n = 0; n < 4; n++) {
        uint c = 0u;
        for (int m = 0; m < 5; m++) {
            int v = n == 0 ? a0[3 + m] : n == 1 ? a1[3 + m] : n == 2 ? a2[3 + m] : a3[3 + m];
            c += uint(v * v);
        }
        c *= 105u;
        for (int m = 0; m < 3; m++) {
            int d = dv[2 * m + 1];
            int u = n == 0 ? a0[m] : n == 1 ? a1[m] : n == 2 ? a2[m] : a3[m];
            int w = n == 0 ? a0[10 - m] : n == 1 ? a1[10 - m] : n == 2 ? a2[10 - m] : a3[10 - m];
            c += uint((u * u + w * w) * d);
        }
        cost[n * 2 + 1] = c;
    }
    int best = 0;
    uint bc = cost[0];
    for (int n = 1; n < 8; n++)
        if (cost[n] > bc) { bc = cost[n]; best = n; }
    return uvec2(uint(best), (bc - cost[best ^ 4]) >> 10);
}

// cdef_find_dir_c sur le bloc luma 8x8 en (lx, ly), un seul fil
void find_dir(int lo, int lst, int lx, int ly, int bm8)
{
    int hv0[8], hv1[8], d0[15], d1[15], a0[11], a1[11], a2[11], a3[11];
    for (int i = 0; i < 8; i++) { hv0[i] = 0; hv1[i] = 0; }
    for (int i = 0; i < 15; i++) { d0[i] = 0; d1[i] = 0; }
    for (int i = 0; i < 11; i++) { a0[i] = 0; a1[i] = 0; a2[i] = 0; a3[i] = 0; }
    for (int y = 0; y < 8; y++)
        for (int x = 0; x < 8; x++) {
            int px = (int(uint(inp[lo + (ly + y) * lst + lx + x])) >> bm8) - 128;
            d0[y + x] += px;
            a0[y + (x >> 1)] += px;
            hv0[y] += px;
            a1[3 + y - (x >> 1)] += px;
            d1[7 + y - x] += px;
            a2[3 - (y >> 1) + x] += px;
            hv1[x] += px;
            a3[(y >> 1) + x] += px;
        }
    uvec2 r = dir_costs(hv0, hv1, d0, d1, a0, a1, a2, a3);
    sh_dir = int(r.x); sh_var = r.y;
}

// force primaire luma ajustée par la variance (adjust_strength)
int adj_pri(int pri, uint var)
{
    if (var == 0u) return 0;
    int i = (var >> 6) != 0u ? min(ulog2(var >> 6), 12) : 0;
    return (pri * (4 + i) + 8) >> 4;
}

int uv_dir422(int d)
{
TCONST int uvd[8] = int[](7, 0, 2, 4, 5, 6, 6, 6);
    return uvd[d];
}

#ifndef CDEF_WR   // écriture du pixel (X, Y) du plan ; recon_cdefm la redirige vers l'atlas
#define CDEF_WR(X, Y, ro, st, v) outp[(ro) + (Y) * (st) + (X)] = uint16_t(uint(v))
#endif
// filtre un bloc w x h (un pixel par fil lt) ; écrit aussi le pixel inchangé si la force est nulle
void cdef_filt(int tid, int bx, int by, int w, int h, int p, int sec, int dir, int damping,
               int edges, int bm8, int ro, int st)
{
    if (tid >= w * h) return;
    int x = tid % w, y = tid / w;
    int px = int(uint(inp[ro + (by + y) * st + bx + x]));
    if (p == 0 && sec == 0) { CDEF_WR(bx + x, by + y, ro, st, px); return; }
    int sum = 0;
    int mn = px, mx = px;
    int pri_tap = 4 - ((p >> bm8) & 1);
    int pri_shift = p != 0 ? max(0, damping - ulog2(uint(p))) : 0;
    int sec_shift = sec != 0 ? damping - ulog2(uint(sec)) : 0;
    for (int k = 0; k < 2; k++) {
        if (p != 0) {
            int tapk = k == 0 ? pri_tap : ((pri_tap & 3) | 2);
            int dy = DY[(dir + 2) * 2 + k], dx = DX[(dir + 2) * 2 + k];
            for (int sgn = -1; sgn <= 1; sgn += 2) {
                int xx = x + sgn * dx, yy = y + sgn * dy;
                bool ok = (yy >= 0 || (edges & 4) != 0) && (yy < h || (edges & 8) != 0) &&
                          (xx >= 0 || (edges & 1) != 0) && (xx < w || (edges & 2) != 0);
                if (!ok) continue;
                int v = int(uint(inp[ro + (by + yy) * st + bx + xx]));
                sum += tapk * constrain(v - px, p, pri_shift);
                mn = min(v, mn); mx = max(v, mx);
            }
        }
        if (sec != 0) {
            int stap = 2 - k;
            for (int t = 0; t < 2; t++) {
                int dy = DY[(dir + (t == 0 ? 4 : 0)) * 2 + k], dx = DX[(dir + (t == 0 ? 4 : 0)) * 2 + k];
                for (int sgn = -1; sgn <= 1; sgn += 2) {
                    int xx = x + sgn * dx, yy = y + sgn * dy;
                    bool ok = (yy >= 0 || (edges & 4) != 0) && (yy < h || (edges & 8) != 0) &&
                              (xx >= 0 || (edges & 1) != 0) && (xx < w || (edges & 2) != 0);
                    if (!ok) continue;
                    int v = int(uint(inp[ro + (by + yy) * st + bx + xx]));
                    sum += stap * constrain(v - px, sec, sec_shift);
                    mn = min(v, mn); mx = max(v, mx);
                }
            }
        }
    }
    int r = px + ((sum - (sum < 0 ? 1 : 0) + 8) >> 4);
    if (p != 0 && sec != 0) r = clamp(r, mn, mx);
    CDEF_WR(bx + x, by + y, ro, st, r);
}

// bloc complet (recon_cdef) : direction sur le fil 0, puis filtre
void cdef_apply(int bx, int by, int plane, int w, int h, int ssh, int ssv, int i422,
                int pri, int sec, int damping, int edges, int bm8, int ro, int st)
{
    if (gl_LocalInvocationID.x == 0u) {
        sh_dir = 0; sh_var = 0u;
        if (pri != 0) find_dir(pc.poff0, pc.pst0, bx << ssh, by << ssv, bm8);
    }
    barrier();
    int dir = 0, p = pri;
    if (pri != 0) {
        dir = sh_dir;
        if (plane == 0) p = adj_pri(pri, sh_var);
        else if (i422 != 0) dir = uv_dir422(dir);
    }
    if (p == 0 && sec == 0) return;   // dav1d n'appelle pas le filtre
    cdef_filt(int(gl_LocalInvocationID.x), bx, by, w, h, p, sec, dir, damping, edges, bm8, ro, st);
}
