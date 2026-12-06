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
#ifndef FUSED
#ifndef PIX_Q
#ifdef PIX_COHERENT
#define PIX_Q coherent
#else
#define PIX_Q
#endif
#endif
layout(local_size_x = 64) in;
#endif
#ifndef WG_X
#define WG_X gl_WorkGroupID.x
#endif
#ifndef GID_X
#define GID_X gl_GlobalInvocationID.x
#endif

#ifdef RECON
// Variante « reconstruction » : le bloc vient d'une opération Av1Op (16 int) et
// le résultat est ajouté directement aux pixels de l'image, avec écrêtage.
#ifndef FUSED
layout(std430, set = 0, binding = 0) readonly buffer Ops   { int opv[]; };
layout(std430, set = 0, binding = 1) readonly buffer Coefs { int coef[]; };
layout(std430, set = 0, binding = 2) PIX_Q buffer Pix { uint16_t pix[]; };

layout(push_constant) uniform PC {
    int bitdepth_max;
    uint block_base;
    int poff0, poff1, poff2;
    int pst0, pst1, pst2;
    int pad0, pad1, pad2, pad3;
} pc;
#endif

struct TxBlock {
    uint coef_off; uint tx; uint txtp; int eob;
    int ncoef;     // coefficients compacts : nombre envoyé (au-delà : zéro)
    int dst;       // indice du pixel (0,0) dans pix[]
    int stride;
};
TxBlock load_block()
{
    int o = int(pc.block_base + WG_X) * OPSTRIDE;
    int plane = opv[o + 1];
    int st = plane == 0 ? pc.pst0 : plane == 1 ? pc.pst1 : pc.pst2;
    int po = plane == 0 ? pc.poff0 : plane == 1 ? pc.poff1 : pc.poff2;
    TxBlock b;
    b.tx = uint(opv[o + 6]);
    b.txtp = uint(opv[o + 7]);
    b.eob = opv[o + 8];
    b.coef_off = uint(opv[o + 13]);
    b.ncoef = pc.pad1 != 0 ? opv[o + 14] : 1 << 30;
    b.dst = po + opv[o + 3] * st + opv[o + 2];
    b.stride = st;
    return b;
}
// coefficient i du bloc : 16 bits tassés (pad0) et/ou tronqués après ncoef (pad1)
int rdcoef(TxBlock b, int i)
{
    if (i >= b.ncoef) return 0;
    const int g = int(b.coef_off) + i;
    if (pc.pad0 != 0) return bitfieldExtract(coef[g >> 1], (g & 1) * 16, 16);
    return coef[g];
}
#define NCOEF(b) ((b).ncoef)
#ifdef PRED_PAR
bool g_itx_pr;   // résidu joint : la prédiction est dans T[PR_BASE + y * w + x]
#define CUR_PX(idx, row, col, w) (g_itx_pr ? T_(PR_BASE + (row) * (w) + (col)) : int(uint(pix[idx])))
#else
#define CUR_PX(idx, row, col, w) int(uint(pix[idx]))
#endif
#define PUT_RES4(row, col, v) { \
    const int ix_ = b.dst + (row) * b.stride + (col); \
    const int nv_ = clamp(CUR_PX(ix_, row, col, 4) + (v), 0, pc.bitdepth_max); \
    TRCW(ix_, nv_, 2u); PIX_WR(ix_, nv_); }
#else
struct TxBlock {
    uint coef_off;   // position dans coef[] (disposition dav1d : coef[y + x*sh])
    uint res_off;    // position du pixel (0,0) dans res[]
    uint res_stride; // en éléments
    uint tx;         // enum RectTxfmSize (ordre de la spec AV1)
    uint txtp;       // enum TxfmType (ordre de la spec), 16 = WHT_WHT
    int  eob;        // 0 => chemin "DC seul" si DCT_DCT
    uint pad0, pad1;
};

layout(std430, set = 0, binding = 0) readonly  buffer Blocks { TxBlock blk[]; };
layout(std430, set = 0, binding = 1) readonly  buffer Coefs  { int coef[]; };
layout(std430, set = 0, binding = 2) writeonly buffer Resid  { int res[]; };

layout(push_constant) uniform PC {
    int bitdepth_max;  // 255, 1023 ou 4095
    uint block_base;   // premier bloc de ce dispatch
} pc;

TxBlock load_block() { return blk[pc.block_base + WG_X]; }
#define rdcoef(b, i) coef[int((b).coef_off) + (i)]
#define NCOEF(b) (1 << 30)
#define PUT_RES(row, col, v) res[int(b.res_off) + (row) * int(b.res_stride) + (col)] = (v)
#define PUT_RES4(row, col, v) PUT_RES(row, col, v)
#endif

#ifndef HAVE_T
#define HAVE_T
#ifndef TSIZE
#define TSIZE 4160   /* 64 lignes de 65 (itx) */
#endif
#include "tmem.glsl"
#endif

#include "itx_1d.glsl"
#include "itx_split.glsl"

//                            4x4 8x8 16  32  64 4x8 8x4 8x16 16x8 16x32 32x16 32x64 64x32 4x16 16x4 8x32 32x8 16x64 64x16
TCONST int TX_LW[19]    = int[](0,  1,  2,  3,  4,  0,  1,  1,   2,   2,    3,    3,    4,    0,   2,   1,   3,   2,    4);
TCONST int TX_LH[19]    = int[](0,  1,  2,  3,  4,  1,  0,  2,   1,   3,    2,    4,    3,    2,   0,   3,   1,   4,    2);
TCONST int TX_SHIFT[19] = int[](0,  1,  2,  2,  2,  0,  0,  1,   1,   1,    1,    1,    1,    1,   1,   2,   2,   2,    2);

// Type 1D horizontal (lignes) / vertical (colonnes) par TxfmType.
// 0 = DCT, 1 = ADST, 2 = IDENTITY, 3 = FLIPADST
TCONST int H_TYPE[16] = int[](0, 0, 1, 1, 0, 3, 3, 3, 1, 2, 2, 0, 2, 1, 2, 3);
TCONST int V_TYPE[16] = int[](0, 1, 0, 1, 3, 0, 3, 1, 3, 2, 0, 2, 1, 2, 3, 2);

void run1d(int lsz, int type, int c, int stride, int mn, int mx)
{
    if (lsz == 0) {
        if      (type == 0) inv_dct4_1d_c(c, stride, mn, mx);
        else if (type == 1) inv_adst4_1d_c(c, stride, mn, mx);
        else if (type == 2) inv_identity4_1d_c(c, stride, mn, mx);
        else                inv_flipadst4_1d_c(c, stride, mn, mx);
    } else if (lsz == 1) {
        if      (type == 0) inv_dct8_1d_c(c, stride, mn, mx);
        else if (type == 1) inv_adst8_1d_c(c, stride, mn, mx);
        else if (type == 2) inv_identity8_1d_c(c, stride, mn, mx);
        else                inv_flipadst8_1d_c(c, stride, mn, mx);
    } else if (lsz == 2) {
        if      (type == 0) inv_dct16_1d_c(c, stride, mn, mx);
        else if (type == 1) inv_adst16_1d_c(c, stride, mn, mx);
        else if (type == 2) inv_identity16_1d_c(c, stride, mn, mx);
        else                inv_flipadst16_1d_c(c, stride, mn, mx);
    } else if (lsz == 3) {
        if (type == 0) inv_dct32_1d_c(c, stride, mn, mx);
        else           inv_identity32_1d_c(c, stride, mn, mx);
    } else {
        inv_dct64_1d_c(c, stride, mn, mx);
    }
}

// Écriture du résultat : 8 pixels lus d'abord, puis écrits, pour que les
// lectures en mémoire globale partent ensemble au lieu d'attendre une à une.
// dcv : valeur DC (use_dc) ou T[i] arrondi.
void put_all(TxBlock b, int lw, int n, int dcv, bool use_dc)
{
    int w = 4 << lw, P = w < 64 ? w + 1 : w;   // 64 : pas de 64 pour tenir dans 4096 entiers (16 Ko)
    int tid = int(gl_LocalInvocationID.x);
    for (int i0 = tid; i0 < n; i0 += 512) {
#ifdef RECON
        int idx[8]; int cur[8];
        for (int u = 0; u < 8; u++) {
            int i = i0 + u * 64;
            idx[u] = b.dst + (i >> (lw + 2)) * b.stride + (i & (w - 1));
            cur[u] = i < n ? CUR_PX(idx[u], i >> (lw + 2), i & (w - 1), w) : 0;
        }
        for (int u = 0; u < 8; u++) {
            int i = i0 + u * 64;
            if (i < n) {
                int v = use_dc ? dcv : (T_((i >> (lw + 2)) * P + (i & (w - 1))) + 8) >> 4;
                { const int nv_ = clamp(cur[u] + v, 0, pc.bitdepth_max); TRCW(int(idx[u]), nv_, 2u); PIX_WR(idx[u], nv_); }
            }
        }
#else
        for (int u = 0; u < 8; u++) {
            int i = i0 + u * 64;
            if (i < n) PUT_RES(i >> (lw + 2), i & (w - 1), use_dc ? dcv : (T_((i >> (lw + 2)) * P + (i & (w - 1))) + 8) >> 4);
        }
#endif
    }
}

#ifdef FZ_CLOCK
// phases de l'itx pour les blocs 32x32 (cases 40..44) et 64x64 (48..52), en unités de 16 cycles
uint itx_ck;
void itx_mark(int bk, int ph)
{
    BAR();
    uint t = clk_now();
    if (bk >= 0 && ph > 0 && gl_LocalInvocationID.x == 0u) atomicAdd(dbg[40 + bk * 8 + ph - 1], (t - itx_ck) >> 4);
    itx_ck = t;
}
#define ITX_MARK(ph) itx_mark(ckb, ph)
#else
#define ITX_MARK(ph)
#endif

void main()
{
#ifdef FZ_CLOCK
    int ckb = -1;
#endif
    ITX_MARK(0);
    TxBlock b = load_block();
    int tid  = int(gl_LocalInvocationID.x);
    int tx   = int(b.tx);
    int txtp = int(b.txtp);
    int lw = TX_LW[tx], lh = TX_LH[tx];
    int w = 4 << lw, h = 4 << lh;
    int co = int(b.coef_off);

    // Lossless : Walsh-Hadamard 4x4
    if (txtp == 16) {
        if (tid < 4) {
            for (int x = 0; x < 4; x++)
                T_(tid * 4 + x) = rdcoef(b, tid + x * 4) >> 2;
            dav1d_inv_wht4_1d_c(tid * 4, 1);
        }
        BAR();
        if (tid < 4)
            dav1d_inv_wht4_1d_c(tid, 4);
        BAR();
        if (tid < 16)
            PUT_RES4(tid >> 2, tid & 3, T_(tid));
        return;
    }

    bool rect2 = (w * 2 == h) || (h * 2 == w);
    int shift = TX_SHIFT[tx];
    int rnd = (1 << shift) >> 1;

    // Chemin rapide DC seul (identique au calcul complet pour DCT_DCT)
    if (txtp == 0 && b.eob == 0) {
        int dc = rdcoef(b, 0);
        if (rect2) dc = (dc * 181 + 128) >> 8;
        dc = (dc * 181 + 128) >> 8;
        dc = (dc + rnd) >> shift;
        dc = (dc * 181 + 128 + 2048) >> 12;
        put_all(b, lw, w * h, dc, true);
        return;
    }

    int sh = min(h, 32), sw = min(w, 32);
    int row_min, col_min;
    if (pc.bitdepth_max == 255) {
        row_min = -32768;
        col_min = -32768;
    } else {
        row_min = int(~uint(pc.bitdepth_max) << 7);
        col_min = int(~uint(pc.bitdepth_max) << 5);
    }
    int row_max = ~row_min, col_max = ~col_min;

    // DCT de 32 ou 64 points : deux invocations par ligne (moitiés paire et
    // impaire) quand il y a assez d'invocations ; sinon une par ligne
#ifdef FZ_CLOCK
    ckb = w * h == 1024 ? 0 : w * h == 4096 ? 1 : -1;
#endif
    ITX_MARK(1);   // lecture de l'opération, préparation
    bool split_r = H_TYPE[txtp] == 0 && lw >= 3 && sh * 2 <= 64;
    bool split_c = V_TYPE[txtp] == 0 && lh >= 3 && w * 2 <= 64;

    // T : lignes de pas P = w + 1 (une case de plus) pour que des lignes
    // différentes ne tombent pas dans le même banc de mémoire partagée.
    int P = w < 64 ? w + 1 : w;
    // Coefficients dans T (disposition coef[y + x * sh] -> T[y * P + x]) : zéros
    // partout, puis seulement les coefficients possiblement non nuls (ncoef),
    // répartis sur les 64 invocations, 4 lectures lancées ensemble
    for (int i = tid; i < h * P; i += 64) T_(i) = 0;
    BAR();
    {
        int nc = min(NCOEF(b), sh * sw);
        for (int i0 = tid; i0 < nc; i0 += 256) {
            int v[4];
            for (int u = 0; u < 4; u++) v[u] = i0 + u * 64 < nc ? rdcoef(b, i0 + u * 64) : 0;
            for (int u = 0; u < 4; u++) {
                int i = i0 + u * 64;
                if (i < nc) {
                    int x = i / sh, y = i - x * sh;
                    T_(y * P + x) = rect2 ? (v[u] * 181 + 128) >> 8 : v[u];
                }
            }
        }
    }
    BAR();
    ITX_MARK(2);   // mise à zéro et lecture des coefficients

    // Passe 1 : lignes (transformée horizontale). Répartie : ligne tid & 31,
    // moitié tid >> 5 (une moitié par warp : pas de conflit de banc entre moitiés)
    if (split_r) {
        int r = tid & 31, hf = tid >> 5;
        bool act = r < sh;
        int base = r * P;
        if (act) dct_half(lw, hf, base, 1, row_min, row_max);
        BAR();
        if (act) dct_combine_read(base, 1, w, hf);
        BAR();
        if (act) dct_combine_write(base, 1, w, hf, row_min, row_max);
        BAR();
        if (act)
            for (int x = hf; x < w; x += 2)
                T_(base + x) = clamp((T_(base + x) + rnd) >> shift, col_min, col_max);
    } else {
        if (tid < sh) {
            int base = tid * P;
            run1d(lw, H_TYPE[txtp], base, 1, row_min, row_max);
            for (int x = 0; x < w; x++)
                T_(base + x) = clamp((T_(base + x) + rnd) >> shift, col_min, col_max);
        }
    }
    BAR();
    ITX_MARK(3);   // lignes

    // Passe 2 : colonnes (transformée verticale)
    if (split_c) {
        int col = tid & 31, hf = tid >> 5;
        bool act = col < w;
        if (act) dct_half(lh, hf, col, P, col_min, col_max);
        BAR();
        if (act) dct_combine_read(col, P, h, hf);
        BAR();
        if (act) dct_combine_write(col, P, h, hf, col_min, col_max);
    } else {
        if (tid < w)
            run1d(lh, V_TYPE[txtp], tid, P, col_min, col_max);
    }
    BAR();

    ITX_MARK(4);   // colonnes
    put_all(b, lw, w * h, 0, false);
    ITX_MARK(5);   // écriture des pixels
}
