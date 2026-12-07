#ifndef BAR
#define BAR() barrier()
#endif
/*
 * av1gpu — un niveau de reconstruction en un seul dispatch.
 *
 * Regroupe les quatre classes d'opérations d'un niveau (prédictions,
 * compensation de mouvement, résidus, prédictions composées) : moins de
 * commandes Vulkan à enregistrer et à analyser par le pilote. Les workgroups
 * sont rangés par classe :
 *   [prédictions : 64 opérations par workgroup][MC][résidus][composées]
 * chacun exécute le main() de sa classe, inchangé (fichiers *_body.glsl).
 * Le choix de la classe est uniforme dans un workgroup (barrières de l'itx).
 * Prédictions : une opération par workgroup (lignes réparties) ; si le CPU a
 * associé un résidu à la prédiction (opv[o + 15] >= 0, même bloc), le même
 * workgroup l'ajoute aussitôt : la paire ne coûte qu'un niveau.
 */
#define FUSED 1
#define PRED_PAR 1
#define RECON 1
#define OPSTRIDE 16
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
#if defined(EDGE_FENCE) && (EDGE_FENCE == 4 || EDGE_FENCE == 6 || EDGE_FENCE == 7)
layout(std430, set = 0, binding = 2) buffer Pix32 { uint pix32[]; };
int pix_rd(int i) { return int((atomicOr(pix32[i >> 1], 0u) >> uint((i & 1) * 16)) & 0xffffu); }
#if EDGE_FENCE == 4 || EDGE_FENCE == 7
#define PIX_RD(i) pix_rd(i)
#endif
#if EDGE_FENCE == 6 || EDGE_FENCE == 7
void pix_wr(int i, int v) {
    const uint sh = uint((i & 1) * 16);
    atomicAnd(pix32[i >> 1], ~(0xffffu << sh));
    atomicOr(pix32[i >> 1], (uint(v) & 0xffffu) << sh);
}
#define PIX_WR(i, v) pix_wr(i, int(v))
#endif
#endif
layout(std430, set = 0, binding = 3) readonly buffer Pool { int pool[]; };
layout(std430, set = 0, binding = 4) buffer MaskBuf { int maskbuf[]; };
layout(std430, set = 0, binding = 5) readonly buffer Ext { int extv[]; };
layout(std430, set = 0, binding = 6) buffer Ac  { int ac[]; };
layout(std430, set = 0, binding = 7) readonly buffer Coefs { int coef[]; };

#ifdef FZ_TRACE
// trace (AV1GPU_TRACE) : ce que lit le bloc (TRACE_X, TRACE_Y) du plan 0
#ifndef TRACE_X
#define TRACE_X 384
#define TRACE_Y 128
#endif
layout(std430, set = 0, binding = 8) buffer Dbg { uint dbg[]; };
bool g_trc = false;
#endif
#ifdef FZ_CLOCK
// mesure (AV1GPU_CLOCK) : cycles par phase et par taille de bloc, en unités de 16 cycles
layout(std430, set = 0, binding = 8) buffer Dbg { uint dbg[]; };
uint clk_now() { return clock2x32ARB().x; }
uint clk_bucket(int w, int h) { return uint(clamp((findMSB(w * h) - 4) / 2, 0, 4)); }
#endif

layout(push_constant) uniform FPC {
    int bitdepth_max;
    int poff0, poff1, poff2;
    int pst0, pst1, pst2;
    int coef16, compact;
    uint pred_base, pred_count, pred_wg;
    uint mc_base, mc_n;
    uint res_base, res_n;
    uint comp_base, comp_n;
} fpc;

#ifdef FZ_TRACE
// journal des écritures sur le pixel (TRACE_X, TRACE_Y-1) : ev 1 pred, 2 résidu, 3 mc, 4 comp, 5 lecture bord E, 6 lecture directe
void trc_w(int idx, int v, uint ev)
{
    if (idx == fpc.poff0 + (TRACE_Y - 1) * fpc.pst0 + TRACE_X) {
        uint k = atomicAdd(dbg[200], 1u);
        if (k < 24u) {
            dbg[204u + 2u * k] = (ev << 24) | (uint(v) & 0xffffu);
            dbg[205u + 2u * k] = (fpc.pred_base << 12) | (uint(gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x) & 0xfffu);
        }
    }
}
#endif

#ifdef FZ_TRACE
#define TRCW(i, v, e) trc_w(i, v, e)
#endif
/* constantes vues par chaque classe sous le nom « pc », comme dans son shader */
struct PredPC { int bitdepth_max; uint base; uint count; int pad; int poff0, poff1, poff2; int pst0, pst1, pst2; };
struct GenPC  { int bitdepth_max; uint base; int poff0, poff1, poff2; int pst0, pst1, pst2; int pad0, pad1; };
struct ItxPC  { int bitdepth_max; uint block_base; int poff0, poff1, poff2; int pst0, pst1, pst2; int pad0, pad1; };
PredPC pc_pred;
GenPC pc_mc, pc_comp;
ItxPC pc_itx;
uint fz_wg, fz_gid;
#ifndef HAVE_T
#define HAVE_T
#ifndef TSIZE
#define TSIZE 4096   /* 16 Ko exactement : au-delà, workgroupes superposés sur l'Adreno 730 */
#endif
#include "tmem.glsl"
#endif
#define WG_X fz_wg
#define GID_X fz_gid

/* ---- prédictions ---- */
#define pc pc_pred
#define main pred_main
#include "recon_pred_body.glsl"
#undef main
#undef pc

/* ---- compensation de mouvement ---- */
#define pc pc_mc
#define main mc_main
#define clip_px mc_clip_px
#define g_ro mc_g_ro
#define g_rs mc_g_rs
#define g_cw mc_g_cw
#define g_ch mc_g_ch
#define g_sx mc_g_sx
#define g_sy mc_g_sy
#define S mc_S
#define F2D_H mc_F2D_H
#define F2D_V mc_F2D_V
#define filter_base mc_filter_base
#define hfilt mc_hfilt
#include "recon_mc_body.glsl"
#undef main
#undef pc
#undef clip_px
#undef g_ro
#undef g_rs
#undef g_cw
#undef g_ch
#undef g_sx
#undef g_sy
#undef S
#undef F2D_H
#undef F2D_V
#undef filter_base
#undef hfilt

/* ---- prédictions composées ---- */
#define pc pc_comp
#define main comp_main
#define g_ro cp_g_ro
#define g_cw cp_g_cw
#define g_ch cp_g_ch
#define g_sx cp_g_sx
#define g_sy cp_g_sy
#define S cp_S
#define F2D_H cp_F2D_H
#define F2D_V cp_F2D_V
#define filter_base cp_filter_base
#define hfilt cp_hfilt
#include "recon_comp_body.glsl"
#undef main
#undef pc
#undef g_ro
#undef g_cw
#undef g_ch
#undef g_sx
#undef g_sy
#undef S
#undef F2D_H
#undef F2D_V
#undef filter_base
#undef hfilt

/* ---- résidus (transformées inverses) ---- */
#define pc pc_itx
#define main itx_main
#include "itx_body.glsl"
#undef main
#undef pc

void main_body()
{
#ifdef TFILL
    for (int tf = int(gl_LocalInvocationID.x); tf < TSIZE; tf += 64) T_(tf) = TFILL;
    BAR();
#endif
    uint wg = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
#ifdef GLOBAL_T
    g_tb = (wg & 1023u) * 4160u;
#endif
    if (wg < fpc.pred_wg) {
        pc_pred = PredPC(fpc.bitdepth_max, fpc.pred_base, fpc.pred_count, 0,
                         fpc.poff0, fpc.poff1, fpc.poff2, fpc.pst0, fpc.pst1, fpc.pst2);
        fz_wg = wg;
#ifdef FZ_CLOCK
        const int po = int(fpc.pred_base + wg) * 16;
        const uint bk = clk_bucket(opv[po + 4], opv[po + 5]);
        BAR();
        const uint c0 = clk_now();
#endif
        pred_main();
        const int rpos = opv[int(fpc.pred_base + wg) * 16 + 15];
#ifdef FZ_CLOCK
        BAR();
        const uint c1 = clk_now();
        if (gl_LocalInvocationID.x == 0u) { atomicAdd(dbg[bk * 4u], (c1 - c0) >> 4); atomicAdd(dbg[bk * 4u + 2u], 1u); }
#endif
        if (rpos >= 0) {
            memoryBarrierBuffer();
            BAR();
            pc_itx = ItxPC(fpc.bitdepth_max, uint(rpos), fpc.poff0, fpc.poff1, fpc.poff2,
                           fpc.pst0, fpc.pst1, fpc.pst2, fpc.coef16, fpc.compact);
            fz_wg = 0u;
            g_itx_pr = true;
#ifdef FZ_CLOCK
            const uint c2 = clk_now();
#endif
            itx_main();
#ifdef FZ_CLOCK
            BAR();
            const uint c3 = clk_now();
            if (gl_LocalInvocationID.x == 0u) { atomicAdd(dbg[bk * 4u + 1u], (c3 - c2) >> 4); atomicAdd(dbg[bk * 4u + 3u], 1u); }
#endif
        }
        return;
    }
    wg -= fpc.pred_wg;
    if (wg < fpc.mc_n) {
        pc_mc = GenPC(fpc.bitdepth_max, fpc.mc_base, fpc.poff0, fpc.poff1, fpc.poff2,
                      fpc.pst0, fpc.pst1, fpc.pst2, 0, 0);
        fz_wg = wg;
        mc_main();
        return;
    }
    wg -= fpc.mc_n;
    if (wg < fpc.res_n) {
        pc_itx = ItxPC(fpc.bitdepth_max, fpc.res_base, fpc.poff0, fpc.poff1, fpc.poff2,
                       fpc.pst0, fpc.pst1, fpc.pst2, fpc.coef16, fpc.compact);
        fz_wg = wg;
        g_itx_pr = false;
#ifdef FZ_CLOCK
        const int ro = int(fpc.res_base + wg) * 16;
        const uint rb = clk_bucket(opv[ro + 4], opv[ro + 5]);
        BAR();
        const uint r0 = clk_now();
#endif
        itx_main();
#ifdef FZ_CLOCK
        BAR();
        const uint r1 = clk_now();
        if (gl_LocalInvocationID.x == 0u) { atomicAdd(dbg[20u + rb * 2u], (r1 - r0) >> 4); atomicAdd(dbg[21u + rb * 2u], 1u); }
#endif
        return;
    }
    wg -= fpc.res_n;
    if (wg < fpc.comp_n) {
        pc_comp = GenPC(fpc.bitdepth_max, fpc.comp_base, fpc.poff0, fpc.poff1, fpc.poff2,
                        fpc.pst0, fpc.pst1, fpc.pst2, 0, 0);
        fz_wg = wg;
        comp_main();
    }
}

void main()
{
    main_body();
#if defined(EDGE_FENCE) && EDGE_FENCE == 5
    memoryBarrierBuffer();
#endif
}
