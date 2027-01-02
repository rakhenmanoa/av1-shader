/*
 * Test de la reconstruction complète d'une trame sur le GPU.
 *
 * Pour chaque trame entièrement intra (clé ou intra seule), le GPU
 * reconstruit l'image à partir des opérations enregistrées (prédictions
 * avec leurs bords construits sur le GPU, CFL, palette, résidus). dav1d
 * refait la même trame sur le CPU sans aucun filtre (AV1P1_NO_FILTERS) ;
 * on compare les deux images pixel par pixel.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <dav1d/dav1d.h>

#include "av1_pass1.h"
#include "av1_recon.h"
#include "ivf.h"
#include "vk.h"

static long n_lrf, n_cdf, n_dbf, n_rgpu, n_rup;
#ifdef AV1GPU_SDL
#include <SDL.h>
static SDL_Window *win;
static SDL_Renderer *ren;
static SDL_Texture *tex;
static int want_win, win_quit;
static long win_t0;
#endif
static int nogpu, fast;
static int want_win_any(void);
static double frame_ms;   /* durée d'une image d'après l'IVF (0 = inconnue) */
static int nocmp, play, nthreads = 0, fdelay = 0, pont_fils = 0;
static double T_idle, T_last_end;
#include <time.h>
static double T_wall0, T_cb, T_rec, T_disp, T_cmp;
static double tnow(void) { struct timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec * 1e3 + s.tv_nsec / 1e6; }
static FILE *y4m_out;      /* -o : écrit les trames du GPU en .y4m */
static long y4m_max = -1, y4m_n;
static int nodb;   /* -nodb : reconstruction seule, sans déblocage */

typedef struct Ctx {
    VkCtx vk;
    Av1Recon *rec;
    long frames, compared, skipped, bad_frames, bad_pix, pair_err;
    long ops, levels;
    long unsup[8];
    double gpu_us, plan_us;
    int max_width;
    int verbose;
} Ctx;

static int grain = 1;      /* grain de film en lecture (-nograin : sans) */
static int disp_order;     /* fenêtre : ordre d'affichage de dav1d, images prises dans l'atlas */
static int g_from_atlas;
static void present_ex(Ctx *c, int lay_, int hb_, int fw, int fh, int do_win, int do_y4m)
{
    const double t_d0 = tnow();
#ifdef AV1GPU_SDL
    if (do_win && want_win && !win_quit) {
        const int lay = lay_, hb = hb_;
        const int sh = lay != DAV1D_PIXEL_LAYOUT_I444, sv = lay == DAV1D_PIXEL_LAYOUT_I420;
        const int W = fw & ~1, H = fh & ~1, cw = W / 2, ch = H / 2;
        if (!win) {
            if (SDL_Init(SDL_INIT_VIDEO) || !(win = SDL_CreateWindow("av1gpu", SDL_WINDOWPOS_CENTERED,
                    SDL_WINDOWPOS_CENTERED, W > 1280 ? W / 2 : W, W > 1280 ? H / 2 : H, SDL_WINDOW_RESIZABLE)) ||
                !(ren = SDL_CreateRenderer(win, -1, fast || getenv("AV1GPU_NOVSYNC") ? 0 : SDL_RENDERER_PRESENTVSYNC)) ||
                !(tex = SDL_CreateTexture(ren, SDL_PIXELFORMAT_IYUV, SDL_TEXTUREACCESS_STREAMING, W, H))) {
                fprintf(stderr, "SDL : %s\n", SDL_GetError());
                want_win = 0;
                goto nowin;
            }
            SDL_RenderSetLogicalSize(ren, W, H);
            win_t0 = SDL_GetTicks();
        }
        static int tW, tH;
        if (tW != W || tH != H) {       /* la taille d'image a changé en cours de flux */
            if (tW) {
                SDL_DestroyTexture(tex);
                tex = SDL_CreateTexture(ren, SDL_PIXELFORMAT_IYUV, SDL_TEXTUREACCESS_STREAMING, W, H);
                if (!tex) { fprintf(stderr, "SDL : %s\n", SDL_GetError()); want_win = 0; goto nowin; }
                SDL_RenderSetLogicalSize(ren, W, H);
            }
            tW = W; tH = H;
        }
        int w8, h8;
        const uint8_t *o8 = g_from_atlas ? av1_recon_present_buf(c->rec, &w8, &h8) : av1_recon_out8(c->rec, &w8, &h8);
        static int chk = -1;
        if (chk < 0) chk = getenv("AV1GPU_CHECK_OUT8") != NULL;
        if (o8 && w8 == W && h8 == H && !chk) {     /* déjà converti par le GPU */
            SDL_UpdateYUVTexture(tex, NULL, o8, W, o8 + (size_t)W * H, cw, o8 + (size_t)W * H + (size_t)cw * ch, cw);
        } else {
            uint8_t *yuv = malloc((size_t)W * H + 2 * (size_t)cw * ch);
            const int sft = hb ? 2 : 0;
            for (int y = 0; y < H; y++) {
                const uint16_t *src = av1_recon_row(c->rec, 0, y);
                uint8_t *dst = yuv + (size_t)y * W;
                for (int x = 0; x < W; x++) dst[x] = (uint8_t)(src[x] >> sft);
            }
            for (int p = 1; p < 3; p++)
                for (int y = 0; y < ch; y++)
                    for (int x = 0; x < cw; x++) {
                        const int sx = sh ? x : 2 * x, sy = sv ? y : 2 * y;
                        yuv[(size_t)W * H + (size_t)(p - 1) * cw * ch + y * cw + x] =
                            lay == DAV1D_PIXEL_LAYOUT_I400 ? 128 : (uint8_t)(av1_recon_pixel(c->rec, p, sx, sy) >> sft);
                    }
            SDL_UpdateYUVTexture(tex, NULL, yuv, W, yuv + (size_t)W * H, cw, yuv + (size_t)W * H + (size_t)cw * ch, cw);
            if (chk && o8) {
                static long bad8, tot8;
                const size_t nb = (size_t)W * H + 2 * (size_t)cw * ch;
                for (size_t i = 0; i < nb; i++) bad8 += yuv[i] != o8[i];
                tot8 += nb;
                fprintf(stderr, "sortie 8 bits GPU : %ld octets différents sur %ld\n", bad8, tot8);
            }
            free(yuv);
        }
        SDL_RenderClear(ren);
        SDL_RenderCopy(ren, tex, NULL, NULL);
        if (!fast && frame_ms > 0) {          /* cadence de la vidéo */
            static double t_next;
            const double now = tnow();
            if (t_next == 0 || now - t_next > 250) t_next = now;   /* départ ou gros retard : on repart */
            if (t_next > now) SDL_Delay((Uint32)(t_next - now));
            t_next += frame_ms;
        }
        SDL_RenderPresent(ren);
        {
            static int nf; static Uint32 tl;
            const Uint32 now = SDL_GetTicks();
            if (!tl) tl = now;
            if (++nf == 30) {
                char ti[64];
                snprintf(ti, sizeof ti, "av1gpu - %.1f images/s", 30000.0 / (now - tl + 1));
                SDL_SetWindowTitle(win, ti);
                nf = 0; tl = now;
            }
        }
        SDL_Event ev;
        while (SDL_PollEvent(&ev))
            if (ev.type == SDL_QUIT || (ev.type == SDL_KEYDOWN && ev.key.keysym.sym == SDLK_ESCAPE)) win_quit = 1;
        if (win_quit) exit(0);
    }
nowin:;
#endif
    T_disp += tnow() - t_d0;
    if (do_y4m && y4m_out && (y4m_max < 0 || y4m_n < y4m_max)) {
        const int lay = lay_, hb = hb_;
        const int sh = lay != DAV1D_PIXEL_LAYOUT_I444, sv = lay == DAV1D_PIXEL_LAYOUT_I420;
        const int npl = lay == DAV1D_PIXEL_LAYOUT_I400 ? 1 : 3;
        if (!y4m_n)
            fprintf(y4m_out, "YUV4MPEG2 W%d H%d F30:1 Ip A1:1 C%s%s\n", fw, fh,
                    lay == DAV1D_PIXEL_LAYOUT_I400 ? "mono" : lay == DAV1D_PIXEL_LAYOUT_I420 ? "420" :
                    lay == DAV1D_PIXEL_LAYOUT_I422 ? "422" : "444", hb ? "p10" : "");
        fprintf(y4m_out, "FRAME\n");
        for (int p = 0; p < npl; p++) {
            const int w = p ? (fw + sh) >> sh : fw, h = p ? (fh + sv) >> sv : fh;
            uint8_t *buf = malloc((size_t)w * 2);
            for (int y = 0; y < h; y++) {
                for (int x = 0; x < w; x++) {
                    const uint32_t v = av1_recon_pixel(c->rec, p, x, y);
                    if (hb) { buf[2 * x] = v & 255; buf[2 * x + 1] = v >> 8; } else buf[x] = (uint8_t)v;
                }
                fwrite(buf, hb ? 2 : 1, w, y4m_out);
            }
            free(buf);
        }
        y4m_n++;
    }
}

static void present(Ctx *c, int lay, int hb, int fw, int fh) { present_ex(c, lay, hb, fw, fh, !disp_order, 1); }

typedef struct Pend { int lay, hb, w, h, valid; } Pend;
/* trames soumises au GPU, pas encore attendues (ordre de soumission) */
#define NPEND (VK_SLOTS - 1)
static Pend pend[NPEND];
static int npend, max_pend = NPEND - 1;   /* attendre la plus ancienne au-delà */
static int async_play;
static void flush_oldest(Ctx *c)
{
    if (!npend) return;
    const Pend p = pend[0];
    for (int i = 1; i < npend; i++) pend[i - 1] = pend[i];
    npend--;
    const double t0 = tnow();
    c->gpu_us += av1_recon_sync(c->rec);
    T_rec += tnow() - t0;
    present(c, p.lay, p.hb, p.w, p.h);
}
static void flush_pending(Ctx *c)
{
    while (npend) flush_oldest(c);
}

/* ---- mode lecture à deux fils : dav1d (+ pont) d'un côté, reconstruction GPU et
 * affichage de l'autre. Le rappel copie les données de la trame dans une file. */
#include <pthread.h>
#include <sys/resource.h>
#include <dirent.h>
#include <unistd.h>
static double CPU0;
typedef struct ThrCpu { int tid; double ms; char name[32]; } ThrCpu;
static ThrCpu thr0[64];
static int n_thr0;
static int thr_snapshot(ThrCpu *o, int max)
{
    DIR *dd = opendir("/proc/self/task");
    struct dirent *de;
    const double tck = (double)sysconf(_SC_CLK_TCK);
    int k = 0;
    while (dd && k < max && (de = readdir(dd))) {
        if (de->d_name[0] == '.') continue;
        char pth[300], buf[512];
        o[k].tid = atoi(de->d_name);
        snprintf(o[k].name, sizeof o[k].name, "?");
        snprintf(pth, sizeof pth, "/proc/self/task/%s/comm", de->d_name);
        FILE *fc = fopen(pth, "r");
        if (fc) { if (fgets(o[k].name, sizeof o[k].name, fc)) o[k].name[strcspn(o[k].name, "\n")] = 0; fclose(fc); }
        snprintf(pth, sizeof pth, "/proc/self/task/%s/stat", de->d_name);
        FILE *fs = fopen(pth, "r");
        if (!fs) continue;
        unsigned long ut = 0, stt = 0;
        if (fgets(buf, sizeof buf, fs)) {
            const char *pp = strrchr(buf, ')');
            if (pp && sscanf(pp + 2, "%*c %*d %*d %*d %*d %*d %*u %*u %*u %*u %*u %lu %lu", &ut, &stt) == 2) {
                o[k].ms = (ut + stt) * 1000.0 / tck;
                k++;
            }
        }
        fclose(fs);
    }
    if (dd) closedir(dd);
    return k;
}
static double cpu_ms(void)
{
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_utime.tv_sec * 1e3 + ru.ru_utime.tv_usec / 1e3 + ru.ru_stime.tv_sec * 1e3 + ru.ru_stime.tv_usec / 1e3;
}
typedef struct QItem {
    int end;
    int pres;                 /* afficher l'image de clé pkey (ordre de dav1d) */
    const void *pkey;
    int pw, ph, plyt, phb, pid;
    Dav1dFilmGrainData pfg;
    Av1P1Frame fr;
    Dav1dSequenceHeader seq;
    Dav1dFrameHeader hdr;
    Av1P1Bufs bufs;
} QItem;
/* Éléments en file (une trame en donne deux avec la fenêtre : données, affichage). La file
 * absorbe les grosses images, dont le décodage entropique (10 à 30 ms sur un seul fil)
 * arrêterait le GPU. AV1GPU_QUEUE=n change la profondeur. */
#define NQ_MAX 64
static QItem qitems[NQ_MAX];
static int nq = 16;   /* RTX 2060 : 16 gagne 8 % en 1080p sur 8 ; 32 et 64 coûtent plus de mémoire sans mieux faire */
static int q_head, q_count, q_on;
static pthread_mutex_t q_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t q_cv = PTHREAD_COND_INITIALIZER;
static pthread_t q_thr;
static double T_copy;
static pthread_t pont_thr; static int pont_thr_ok;
static double thr_cpu_ms(pthread_t th)
{
    clockid_t cid;
    struct timespec s;
    if (pthread_getcpuclockid(th, &cid) || clock_gettime(cid, &s)) return 0;
    return s.tv_sec * 1e3 + s.tv_nsec / 1e6;
}
static double cpu_cons, cpu_pont, cpu_pont0, cpu_main0;
static pthread_t main_thr;

static pthread_mutex_t prod_mtx = PTHREAD_MUTEX_INITIALIZER;   /* plusieurs producteurs */
static QItem *q_reserve(void)
{
    pthread_mutex_lock(&q_mtx);
    while (q_count == nq) pthread_cond_wait(&q_cv, &q_mtx);
    QItem *it = &qitems[(q_head + q_count) % nq];
    pthread_mutex_unlock(&q_mtx);
    return it;
}

static void q_push(void)
{
    pthread_mutex_lock(&q_mtx);
    q_count++;
    pthread_cond_broadcast(&q_cv);
    pthread_mutex_unlock(&q_mtx);
}

static void on_frame_q(void *opaque, const Av1P1Frame *fr)
{
    const double t0 = tnow();
    pthread_mutex_lock(&prod_mtx);
    {   /* CPU des fils du pont (plusieurs avec le pont parallèle) */
        static pthread_t pth[4];
        static int npth;
        const pthread_t me = pthread_self();
        int k = 0;
        while (k < npth && !pthread_equal(pth[k], me)) k++;
        if (k == npth && npth < 4) {
            pth[npth++] = me;
            if (!pont_thr_ok) { pont_thr = me; pont_thr_ok = 1; cpu_pont0 = pthread_equal(me, main_thr) ? cpu_main0 : 0; }
        }
        double sum = 0;
        for (int i = 0; i < npth; i++) sum += thr_cpu_ms(pth[i]);
        cpu_pont = sum;
    }
    QItem *it = q_reserve();
    it->end = 0;
    it->pres = 0;
    it->fr = *fr;
    it->seq = *fr->seq;
    it->hdr = *fr->hdr;
    it->fr.seq = &it->seq;
    it->fr.hdr = &it->hdr;
    av1p1_swap_buffers(&it->bufs);   /* les données de la trame passent à l'élément, sans copie */
    it->fr.jobs = NULL; it->fr.internal = NULL;
    T_copy += tnow() - t0;
    q_push();
    pthread_mutex_unlock(&prod_mtx);
}

static void on_frame(void *opaque, const Av1P1Frame *fr);
static QItem *cons_item;
static long n_indep, n_nonref, n_seen;   /* élément en cours côté consommateur (coefficients sans copie) */
static void flush_pending(Ctx *c);

/* met en file l'affichage d'une image rendue par dav1d */
static void push_picture(const Dav1dPicture *pic)
{
    pthread_mutex_lock(&prod_mtx);
    QItem *it = q_reserve();
    it->end = 0;
    it->pres = 1;
    it->pkey = pic->data[0];
    it->pw = pic->p.w; it->ph = pic->p.h;
    it->plyt = pic->p.layout; it->phb = pic->p.bpc > 8;
    it->pfg = pic->frame_hdr->film_grain.data;
    it->pid = pic->seq_hdr->mtrx == DAV1D_MC_IDENTITY;
    q_push();
    pthread_mutex_unlock(&prod_mtx);
}

/* images rendues par dav1d, dans l'ordre d'affichage */
static void got_pictures(Dav1dContext *d)
{
    Dav1dPicture pic = { 0 };
    while (dav1d_get_picture(d, &pic) == 0) {
        if (disp_order) push_picture(&pic);
        dav1d_picture_unref(&pic);
    }
}

static void *q_consumer(void *arg)
{
    Ctx *c = arg;
    for (;;) {
        pthread_mutex_lock(&q_mtx);
        while (!q_count) pthread_cond_wait(&q_cv, &q_mtx);
        QItem *it = &qitems[q_head];
        pthread_mutex_unlock(&q_mtx);
        if (it->end) {
            flush_pending(c);
        } else if (it->pres) {
            flush_pending(c);
            if (!av1_recon_present(c->rec, it->pkey, it->pw, it->ph, it->plyt, it->phb, grain ? &it->pfg : NULL, it->pid)) {
                static FILE *dump; static int dump_init;
                if (!dump_init) { dump_init = 1; const char *dp = getenv("AV1GPU_DUMP_PRES"); if (dp) dump = fopen(dp, "wb"); }
                if (dump) {
                    int w8, h8;
                    const uint8_t *o8 = av1_recon_present_buf(c->rec, &w8, &h8);
                    static int hdr;
                    if (!hdr) { fprintf(dump, "YUV4MPEG2 W%d H%d F60:1 Ip A1:1 C420jpeg\n", w8, h8); hdr = 1; }
                    fprintf(dump, "FRAME\n");
                    fwrite(o8, 1, (size_t)w8 * h8 * 3 / 2, dump);
                    fflush(dump);
                }
                g_from_atlas = 1;
                present_ex(c, it->plyt, it->phb, it->pw, it->ph, 1, 0);
                g_from_atlas = 0;
            }
        } else {
            cons_item = it;
            on_frame(c, &it->fr);
            cons_item = NULL;
        }
        const int end = it->end;
        pthread_mutex_lock(&q_mtx);
        q_head = (q_head + 1) % nq;
        q_count--;
        pthread_cond_broadcast(&q_cv);
        pthread_mutex_unlock(&q_mtx);
        if (end) { cpu_cons = thr_cpu_ms(pthread_self()); return NULL; }
    }
}

static void on_frame(void *opaque, const Av1P1Frame *fr)
{
    Ctx *c = opaque;
    const double t_cb0 = tnow();
    if (T_last_end > 0) T_idle += t_cb0 - T_last_end;
    /* AV1GPU_GAPS : trames qui ont attendu dav1d, ou dont la précédente a occupé ce fil, plus de 2 ms */
    static int gaps = -1;
    static double t_prev;
    if (gaps < 0) gaps = getenv("AV1GPU_GAPS") != NULL;
    if (gaps) {
        const double at = T_last_end > 0 ? t_cb0 - T_last_end : t_cb0 - T_wall0;
        if (at > 2) fprintf(stderr, "attente de dav1d : trame %ld, %.1f ms (à %.0f ms)\n", c->frames, at, t_cb0 - T_wall0);
        if (t_prev > 0 && T_last_end - t_prev > 2 * 2) fprintf(stderr, "fil GPU occupé : trame %ld, %.1f ms (planification %.1f)\n",
                                                       c->frames - 1, T_last_end - t_prev, av1_recon_stats(c->rec)->plan_us / 1000);
        t_prev = t_cb0;
    }
    c->frames++;
    c->pair_err = fr->n_pair_err;
    if (getenv("AV1GPU_DEBUG_REFS")) fprintf(stderr, "on_frame #%ld cur=%p has_cap=%d n_ops=%d unsup=%d intrabc=%d refs=%d\n", (long)(c->frames - 1), fr->cur_key, fr->has_capture, fr->n_ops, (int)fr->n_unsup, fr->intrabc, (int)fr->n_refs);
    if (getenv("AV1GPU_OPSUM")) {   /* somme de contrôle de la liste d'opérations (comparer deux machines) */
        uint64_t h = 1469598103934665603ull;
        for (int i = 0; i < fr->n_ops; i++) {
            const int32_t *f = (const int32_t *)&fr->ops[i];
            for (int k = 0; k < 16; k++) { h ^= (uint32_t)f[k]; h *= 1099511628211ull; }
        }
        fprintf(stderr, "OPSUM trame %ld : %d opérations, somme %016llx\n", (long)(c->frames - 1), fr->n_ops, (unsigned long long)h);
    }
    av1_recon_invalidate(c->rec, fr->cur_key);   /* si la trame est ignorée, sa référence n'est plus valable */
    if (!fr->has_capture && !play) return;
    if (nogpu) { if (getenv("AV1GPU_INFO")) fprintf(stderr, "tuiles %dx%d, mise à jour CDF %s, primary_ref %d\n", fr->hdr->tiling.cols, fr->hdr->tiling.rows, fr->hdr->disable_cdf_update ? "désactivée" : "active", fr->hdr->primary_ref_frame); c->compared++; return; }
    if (fr->n_unsup || !fr->n_ops) {
        c->skipped++;
        for (int k = 0; k < 8; k++) c->unsup[k] += fr->unsup_kind[k] > 0;
        return;
    }
    if (c->verbose) {
        int k[8] = { 0 };
        for (int i = 0; i < fr->n_ops; i++) k[fr->ops[i].kind]++;
        fprintf(stderr, "  trame %ld : ops intra %d cflp %d cfla %d pal %d resid %d ; capture : %d prédictions, %d jobs\n",
                c->frames - 1, k[0], k[1], k[2], k[3], k[4], fr->n_ipred, fr->n_jobs);
    }
    {   /* statistique : la trame pourrait-elle être reconstruite avec la précédente ? */
        static const void *prev_key;
        int dep = 0;
        for (int i = 0; i < fr->n_refs; i++) if (prev_key && fr->refs[i].data[0] == prev_key) dep = 1;
        n_indep += prev_key && !dep;
        n_nonref += fr->hdr->refresh_frame_flags == 0;
        n_seen++;
        prev_key = fr->cur_key;
    }
    const double t_r0 = tnow();
    if (cons_item) av1_recon_adopt(c->rec, &cons_item->bufs);
    if (av1_recon_frame(c->rec, fr)) { fprintf(stderr, "échec de la reconstruction\n"); exit(1); }
    T_rec += tnow() - t_r0;
    const Av1ReconStats *st = av1_recon_stats(c->rec);
    if (async_play) {
        /* la trame courante part sur le GPU ; on affiche la précédente pendant ce temps */
        pend[npend++] = (Pend){ fr->seq->layout, fr->seq->hbd, fr->out_width, fr->height, 1 };
        while (npend > max_pend) flush_oldest(c);
    } else {
        c->gpu_us += st->gpu_us;
        present(c, fr->seq->layout, fr->seq->hbd, fr->out_width, fr->height);
    }
    c->compared++;
    n_rgpu += st->refs_gpu; n_rup += st->refs_up;
    n_lrf += fr->n_lr > 0; n_cdf += fr->n_cdef > 0; n_dbf += fr->n_lf > 0;
    c->ops += fr->n_ops;
    c->levels += st->n_levels;
    c->plan_us += st->plan_us;
    if (st->max_width > c->max_width) c->max_width = st->max_width;

    if (nocmp || play) { T_last_end = tnow(); T_cb += T_last_end - t_cb0; return; }
    const double t_c0 = tnow();
    const int layout = fr->seq->layout;
    const int ssh = layout != DAV1D_PIXEL_LAYOUT_I444, ssv = layout == DAV1D_PIXEL_LAYOUT_I420;
    const int np = layout == DAV1D_PIXEL_LAYOUT_I400 ? 1 : 3;
    long bad = 0;
    int nbk = 0, bk_x[16], bk_y[16], bk_p[16]; long bk_n[16], bk_tot = 0;   /* blocs 8x8 différents (-v) */
    for (int p = 0; p < np; p++) {
        /* image visible seulement : le remplissage jusqu'au multiple de 8 ne sert ni à l'affichage ni aux références */
        const int w = p ? (fr->out_width + ssh) >> ssh : fr->out_width, h = p ? (fr->height + ssv) >> ssv : fr->height;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                const uint8_t *row = fr->ref_data[p] + (ptrdiff_t)y * fr->ref_stride[p];
                const uint32_t ref = fr->seq->hbd ? ((const uint16_t *)row)[x] : row[x];
                if (av1_recon_pixel(c->rec, p, x, y) != ref) {
                    if (c->verbose && bad == 0) {
                        fprintf(stderr, "  taille %dx%d, ops : %d\n", fr->width, fr->height, fr->n_ops);
                        for (int i = 0; i < fr->n_ops; i++) {
                            const Av1Op *o = &fr->ops[i];
                            if (o->plane == 0 && o->x >= 64 && o->x < 192 && o->y >= 0 && o->y < 128)
                                fprintf(stderr, "      [%d] k%d (%d,%d) %dx%d\n", i, o->kind, o->x, o->y, o->w, o->h);
                            if (o->plane == p && x >= o->x && x < o->x + o->w && y >= o->y && y < o->y + o->h) {
                                fprintf(stderr, "    op %d kind %d mode %d (%d,%d) %dx%d angle %d flags %d tile %d,%d\n",
                                        i, o->kind, o->mode, o->x, o->y, o->w, o->h, o->angle, o->flags, o->tile_w4, o->tile_h4);
                                /* contenu : lignes y0, milieu et dernière, 12 premiers pixels (gpu / dav1d), + bords */
                                const int rows[3] = { o->y, o->y + o->h / 2, o->y + o->h - 1 };
                                for (int r = 0; r < 3; r++) {
                                    const uint8_t *rr = fr->ref_data[p] + (ptrdiff_t)rows[r] * fr->ref_stride[p];
                                    fprintf(stderr, "      ligne %d gpu :", rows[r]);
                                    for (int k = 0; k < 12 && o->x + k < o->x + o->w; k++) fprintf(stderr, " %u", av1_recon_pixel(c->rec, p, o->x + k, rows[r]));
                                    fprintf(stderr, "\n      ligne %d dav :", rows[r]);
                                    for (int k = 0; k < 12 && o->x + k < o->x + o->w; k++) fprintf(stderr, " %u", fr->seq->hbd ? ((const uint16_t *)rr)[o->x + k] : rr[o->x + k]);
                                    fprintf(stderr, "\n");
                                }
                                if (o->y > 0) {
                                    const uint8_t *rr = fr->ref_data[p] + (ptrdiff_t)(o->y - 1) * fr->ref_stride[p];
                                    fprintf(stderr, "      haut (y-1) gpu/dav :");
                                    for (int k = 0; k < 6; k++) fprintf(stderr, " %u/%u", av1_recon_pixel(c->rec, p, o->x + k, o->y - 1), fr->seq->hbd ? ((const uint16_t *)rr)[o->x + k] : rr[o->x + k]);
                                    fprintf(stderr, "\n");
                                }
                                if (o->x > 0) {
                                    fprintf(stderr, "      gauche (x-1) gpu/dav :");
                                    for (int k = 0; k < 6; k++) {
                                        const uint8_t *rr = fr->ref_data[p] + (ptrdiff_t)(o->y + k) * fr->ref_stride[p];
                                        fprintf(stderr, " %u/%u", av1_recon_pixel(c->rec, p, o->x - 1, o->y + k), fr->seq->hbd ? ((const uint16_t *)rr)[o->x - 1] : rr[o->x - 1]);
                                    }
                                    fprintf(stderr, "\n");
                                }
                            }
                        }
                    }
                    if (c->verbose && bad == 0)
                        fprintf(stderr, "  trame %ld [cdef %d lf %d lr %d] : 1re différence plan %d (%d,%d) gpu=%u dav1d=%u\n",
                                c->frames - 1, fr->n_cdef, fr->n_lf, fr->n_lr, p, x, y, av1_recon_pixel(c->rec, p, x, y), ref);
                    if (c->verbose) {
                        int k = 0;
                        while (k < nbk && !(bk_x[k] == (x >> 3) && bk_y[k] == (y >> 3) && bk_p[k] == p)) k++;
                        if (k == nbk && nbk < 16) { bk_x[k] = x >> 3; bk_y[k] = y >> 3; bk_p[k] = p; bk_n[k] = 0; nbk++; }
                        if (k < nbk) bk_n[k]++; else bk_tot++;
                    }
                    bad++;
                }
            }
    }
    if (c->verbose && bad) {
        fprintf(stderr, "  trame %ld : %ld pixels différents ; blocs 8x8 (plan x y : nb) :", c->frames - 1, bad);
        for (int k = 0; k < nbk; k++) fprintf(stderr, " %d %d,%d:%ld", bk_p[k], bk_x[k] * 8, bk_y[k] * 8, bk_n[k]);
        if (bk_tot) fprintf(stderr, " ... (+%ld pixels dans d'autres blocs)", bk_tot);
        fprintf(stderr, "\n");
    }
    if (bad) c->bad_frames++;
    c->bad_pix += bad;
    T_cmp += tnow() - t_c0;
    T_last_end = tnow();
    T_cb += T_last_end - t_cb0;
}

static int run(Ctx *c, const char *path)
{
    IvfReader ivf;
    if (ivf_open(&ivf, path)) { fprintf(stderr, "%s : impossible d'ouvrir\n", path); return 1; }
    Dav1dSettings s;
    dav1d_default_settings(&s);
    s.n_threads = nthreads;
    if (play) s.apply_grain = 0;   /* le GPU ajoute le grain lui-même ; l'image de dav1d n'est pas lue */
    s.max_frame_delay = nthreads > 1 ? fdelay : 1;
    s.logger.callback = NULL;
    if (nthreads > 1) fprintf(stderr, "dav1d : %d fils, %d images en parallèle\n", nthreads, dav1d_get_frame_delay(&s));
    Dav1dContext *d;
    if (dav1d_open(&d, &s) || av1p1_attach(d, q_on ? on_frame_q : on_frame, c, (play ? AV1P1_LIGHT : AV1P1_CAPTURE | AV1P1_NO_FILTERS) | (getenv("AV1GPU_FULL_COEFS") ? 0 : AV1P1_COMPACT) | (nodb ? 0 : AV1P1_DEBLOCK | AV1P1_CDEF | AV1P1_LR))) {
        fprintf(stderr, "dav1d sans le patch av1gpu ?\n");
        return 1;
    }
    {   /* pont parallèle : par défaut 2 fils dès 3 fils dav1d en mode lecture */
        int pw = play && nthreads >= 3 ? 2 : 1;
        if (pont_fils > 0) pw = pont_fils;
        if (getenv("AV1GPU_PONT_FILS")) pw = atoi(getenv("AV1GPU_PONT_FILS"));
        if (pw > 1 && nthreads > 1 && play) {
            if (av1p1_set_workers(d, pw)) fprintf(stderr, "pont parallèle refusé\n");
            else fprintf(stderr, "pont : %d fils\n", pw);
        }
    }
    long f0 = c->frames, c0 = c->compared, s0 = c->skipped, b0 = c->bad_pix;
    uint8_t *buf = NULL;
    if (q_on) pthread_create(&q_thr, NULL, q_consumer, c);
    size_t cap = 0, sz;
    uint64_t pts, pts0 = 0; long npk = 0;
    frame_ms = 0;
    while ((sz = ivf_read_frame(&ivf, &buf, &cap, &pts)) > 0) {
        if (npk == 0) pts0 = pts;
        else if (npk == 1 && pts > pts0 && ivf.rate) {
            frame_ms = (double)(pts - pts0) * ivf.scale * 1000.0 / ivf.rate;
            if (frame_ms < 2 || frame_ms > 1000) frame_ms = 0;
            else if (want_win_any()) fprintf(stderr, "cadence : %.2f images/s\n", 1000.0 / frame_ms);
        }
        npk++;
        Dav1dData data;
        memcpy(dav1d_data_create(&data, sz), buf, sz);
        do {
            int r = dav1d_send_data(d, &data);
            got_pictures(d);
            if (r < 0 && r != DAV1D_ERR(EAGAIN)) { data.sz = 0; break; }
        } while (data.sz);
    }
    if (q_on) {   /* vider : dav1d rend les dernières images */
        Dav1dPicture pic = { 0 };
        int rr;
        while ((rr = dav1d_get_picture(d, &pic)) == 0 || rr == DAV1D_ERR(EAGAIN)) {
            if (rr == 0) {
                if (disp_order) push_picture(&pic);
                dav1d_picture_unref(&pic);
            } else break;
        }
    } else {
        Dav1dPicture pic = { 0 };
        while (dav1d_get_picture(d, &pic) == 0) dav1d_picture_unref(&pic);
    }
    dav1d_close(&d);
    if (q_on) { pthread_mutex_lock(&prod_mtx); QItem *it = q_reserve(); it->end = 1; it->pres = 0; q_push(); pthread_mutex_unlock(&prod_mtx); pthread_join(q_thr, NULL); }
    flush_pending(c);
    free(buf);
    ivf_close(&ivf);
    const long bad = c->bad_pix - b0;
    if (nocmp)
        printf("%-22s %4ld trames décodées par le GPU, aucune comparaison avec dav1d%s\n",
               strrchr(path, '/') ? strrchr(path, '/') + 1 : path, c->compared - c0, play ? " (mode lecture)" : "");
    else
    printf("%-22s %4ld trames, %3ld comparées (%ld ignorées : image non gérée)  %s\n",
           strrchr(path, '/') ? strrchr(path, '/') + 1 : path, c->frames - f0, c->compared - c0,
           c->skipped - s0, c->compared == c0 ? "rien à comparer" :
           bad ? "ÉCHEC" : "identiques à dav1d");
    return bad != 0;
}

static int want_win_any(void)
{
#ifdef AV1GPU_SDL
    return want_win;
#else
    return 0;
#endif
}

int main(int argc, char **argv)
{
    Ctx c = { 0 };
    int first = 1;
    while (first < argc && argv[first][0] == '-') {
        if (!strcmp(argv[first], "-v")) c.verbose = 1;
        else if (!strcmp(argv[first], "-nodb")) nodb = 1;
        else if (!strcmp(argv[first], "-pw") && first + 1 < argc) pont_fils = atoi(argv[++first]);
        else if (!strcmp(argv[first], "-t") && first + 1 < argc) { nthreads = atoi(argv[++first]); if (!fdelay) fdelay = nthreads == 2 ? 2 : nthreads > 2 ? 4 : 0; }
        else if (!strcmp(argv[first], "-fd") && first + 1 < argc) fdelay = atoi(argv[++first]);
        else if (!strcmp(argv[first], "-nocmp")) nocmp = 1;
        else if (!strcmp(argv[first], "-fast")) fast = 1;
        else if (!strcmp(argv[first], "-nogpu")) nogpu = play = nocmp = 1;
        else if (!strcmp(argv[first], "-play")) play = nocmp = 1;
        else if (!strcmp(argv[first], "-w")) {
#ifdef AV1GPU_SDL
            want_win = 1;
#else
            fprintf(stderr, "compilé sans SDL2 : installez libsdl2-dev et relancez cmake\n");
            return 1;
#endif
        }
        else if (!strcmp(argv[first], "-nograin")) grain = 0;
        else if (!strcmp(argv[first], "-o") && first + 1 < argc) {
            y4m_out = fopen(argv[++first], "wb");
            if (!y4m_out) { perror("sortie"); return 1; }
        }
        else if (!strcmp(argv[first], "-n") && first + 1 < argc) y4m_max = atol(argv[++first]);
        else break;
        first++;
    }
    if (argc <= first) { fprintf(stderr, "usage : %s [-v] [-w [-fast]] [-t threads [-fd images_en_vol] (avec -play)] [-o sortie.y4m] [-n nb_trames] [-nograin] video.ivf [...]\n", argv[0]); return 1; }
    if (vk_init(&c.vk, 1)) return 1;
    c.rec = av1_recon_create(&c.vk);
    if (!c.rec) return 1;
    int bad = 0;
    if (nthreads <= 0) nthreads = 1;   /* 1 fil : moins de CPU ; -t 2 pour plus de marge */
    async_play = play && !nogpu && !getenv("AV1GPU_SYNC");
    av1_recon_set_async(c.rec, async_play);
    q_on = async_play;
    if (getenv("AV1GPU_QUEUE")) { nq = atoi(getenv("AV1GPU_QUEUE")); nq = nq < 2 ? 2 : nq > NQ_MAX ? NQ_MAX : nq; }
    if (getenv("AV1GPU_INFLIGHT")) { max_pend = atoi(getenv("AV1GPU_INFLIGHT")); if (max_pend < 1) max_pend = 1; if (max_pend > NPEND - 1) max_pend = NPEND - 1; }
    if (q_on && !getenv("AV1GPU_COEF_COPY")) av1p1_set_coef_alloc(av1_recon_coef_alloc, c.rec);
    disp_order = q_on && want_win_any() && !getenv("AV1GPU_DECODE_ORDER");
    av1_recon_set_out8(c.rec, play && want_win_any() && !getenv("AV1GPU_CPU_OUT"), y4m_out != NULL || !play || getenv("AV1GPU_CHECK_OUT8") != NULL);
    /* lecture sans fenêtre ni fichier : rien ne lit les pixels, ne pas les relire depuis la VRAM */
    av1_recon_set_discard(c.rec, play && !want_win_any() && !y4m_out && !getenv("AV1GPU_READBACK"));
    av1_recon_set_grain(c.rec, play && grain && !disp_order);   /* fenêtre : ajouté au moment d'afficher */
    CPU0 = cpu_ms();
    main_thr = pthread_self();
    cpu_main0 = thr_cpu_ms(main_thr);
    n_thr0 = thr_snapshot(thr0, 64);
    T_wall0 = tnow();
    for (int i = first; i < argc; i++) bad += run(&c, argv[i]);
    {
        const double wall = tnow() - T_wall0, n = c.compared ? c.compared : 1;
        {
            const double cpu = cpu_ms() - CPU0;
            printf("CPU : %.1f ms/trame au total, soit %.2f cœurs occupés en moyenne\n", cpu / n, cpu / wall);
            if (getenv("AV1GPU_THREADS")) {   /* CPU de chaque fil pendant le décodage (Linux) */
                ThrCpu now[64];
                const int nn = thr_snapshot(now, 64);
                for (int i = 0; i < nn; i++) {
                    double ms = now[i].ms;
                    for (int j = 0; j < n_thr0; j++) if (thr0[j].tid == now[i].tid) ms -= thr0[j].ms;
                    if (ms / n >= 0.1) printf("  fil %-16s %6.2f ms/trame\n", now[i].name, ms / n);
                }
            }
            if (q_on && pont_thr_ok)
                printf(nthreads > 1 ? "CPU par fil (ms/trame) : GPU+affichage %.1f, pont %.1f, reste (lecture dav1d, principal, pilote) %.1f\n" : "CPU par fil (ms/trame) : GPU+affichage %.1f, lecture dav1d + pont %.1f, reste (pilote, autres) %.1f\n",
                       cpu_cons / n, (cpu_pont - cpu_pont0) / n, (cpu - cpu_cons - (cpu_pont - cpu_pont0)) / n);
        }
        { const double *q = av1p1_timers();
    { const VkProf *pf = vk_prof();
      if (pf->frames) {
          static const char *nm[VK_PROF_TAGS] = { "début", "niveaux", "déblocage", "CDEF", "restauration", "copie vers l'atlas", "sortie 8 bits", "envoi des références", "niveaux : inter", "niveaux : prédiction (non fusionné)", "niveaux : MC (non fusionné)", "niveaux : résidu (non fusionné)", "niveaux : composées (non fusionné)" };
          printf("GPU par étape (µs/trame, %ld trames) :", pf->frames);
          for (int t = 0; t < VK_PROF_TAGS; t++) if (pf->n[t]) printf(" %s %.0f (%.1f étapes)", nm[t], pf->us[t] / pf->frames, (double)pf->n[t] / pf->frames);
          printf("\nGPU hors étapes (µs/trame) : envois %.0f, relectures %.0f, inactif entre deux trames %.0f", pf->up_us / pf->frames, pf->down_us / pf->frames, pf->gap_us / pf->frames);
          printf("\nNiveaux par largeur (opérations) : ");
          static const char *bk[VK_PROF_BUCKETS] = { "<16", "<64", "<256", "<1k", "<4k", "<16k", "<64k", ">=64k" };
          for (int b = 0; b < VK_PROF_BUCKETS; b++) if (pf->bn[b]) printf(" [%s : %.1f niveaux/trame, %.0f µs/trame, %.1f µs/niveau]", bk[b], (double)pf->bn[b] / pf->frames, pf->bus[b] / pf->frames, pf->bus[b] / pf->bn[b]);
          printf("\n");
          for (int t = 1; t < VK_PROF_TAGS; t++) {
              if (t >= 2 && t < 8) continue;
              int any = 0;
              for (int b = 0; b < VK_PROF_BUCKETS; b++) any |= pf->kn[t][b] != 0;
              if (!any) continue;
              printf("  %s par largeur :", nm[t]);
              for (int b = 0; b < VK_PROF_BUCKETS; b++) if (pf->kn[t][b]) printf(" [%s : %.1f/trame, %.0f us/trame]", bk[b], (double)pf->kn[t][b] / pf->frames, pf->kus[t][b] / pf->frames);
              printf("\n");
          }
      }
      if (n_seen) printf("Trames sans référence à la précédente : %.1f %%, jamais référencées : %.1f %%\n", 100.0 * n_indep / n_seen, 100.0 * n_nonref / n_seen);
    }
    {   /* mesure AV1GPU_CLOCK : cycles GPU par opération, par phase et taille de bloc */
        double ck[64];
        const long nf = c.rec ? av1_recon_clock(c.rec, ck) : 0;
        if (nf) {
            static const char *tn[5] = { "4x4", "8x8", "16x16", "32x32", "64x64" };
            printf("Cycles GPU par opération (horloge des shaders, %ld trames) :\n", nf);
            for (int b = 0; b < 5; b++) {
                if (!ck[b * 4 + 2] && !ck[21 + b * 2]) continue;
                printf("  %-6s prédiction %.0f (%.1f/trame)", tn[b], ck[b * 4 + 2] ? 16 * ck[b * 4] / ck[b * 4 + 2] : 0, ck[b * 4 + 2] / nf);
                printf(", résidu joint %.0f (%.1f/trame)", ck[b * 4 + 3] ? 16 * ck[b * 4 + 1] / ck[b * 4 + 3] : 0, ck[b * 4 + 3] / nf);
                printf(", résidu seul %.0f (%.1f/trame)\n", ck[21 + b * 2] ? 16 * ck[20 + b * 2] / ck[21 + b * 2] : 0, ck[21 + b * 2] / nf);
            }
            for (int k = 0; k < 2; k++) {   /* phases de l'itx, tous résidus 32x32 / 64x64 confondus */
                const double n = ck[(3 + k) * 4 + 3] + ck[21 + (3 + k) * 2];
                if (!n) continue;
                printf("  phases résidu %s (cycles) : préparation %.0f, coefficients %.0f, lignes %.0f, colonnes %.0f, pixels %.0f\n",
                       k ? "64x64" : "32x32", 16 * ck[40 + k * 8] / n, 16 * ck[41 + k * 8] / n, 16 * ck[42 + k * 8] / n,
                       16 * ck[43 + k * 8] / n, 16 * ck[44 + k * 8] / n);
            }
        }
    }
          printf("Dans le pont (ms/trame) : statistiques %.1f, parcours %.1f, filtres %.1f, build_jobs %.1f, mise à zéro coefs %.1f\n", q[0] / n, q[1] / n, q[2] / n, q[3] / n, q[4] / n); }
        printf("Consommateur : occupé %.1f ms/trame, en attente de dav1d %.1f ms/trame%s\n", T_cb / n, T_idle / n, q_on ? " (fil séparé)" : "");
        if (q_on) printf("Passage des données de trame (fil dav1d) : %.1f ms/trame\n", T_copy / n);
        printf("Temps par trame (ms) : total %.1f | dav1d (passes 1+2 CPU, hors rappel) %.1f | rappel %.1f dont reconstruction GPU %.1f (planif %.1f, GPU %.1f), affichage %.1f, comparaison %.1f\n",
               wall / n, (wall - T_cb) / n, T_cb / n, T_rec / n, c.plan_us / 1e3 / n, c.gpu_us / 1e3 / n, T_disp / n, T_cmp / n);
    }
    printf("Total : %ld trames reconstruites par le GPU, %ld opérations, %.1f vagues en moyenne "
           "(plus large : %d opérations)\n", c.compared, c.ops,
           c.compared ? (double)c.levels / c.compared : 0.0, c.max_width);
    printf("Temps GPU %.1f ms, planification CPU %.1f ms\n", c.gpu_us / 1e3, c.plan_us / 1e3);
    printf("Références : %ld gardées par le GPU, %ld envoyées depuis dav1d\n", n_rgpu, n_rup);
    printf("Filtres actifs : déblocage %ld trames, CDEF %ld, restauration %ld\n", n_dbf, n_cdf, n_lrf);
    if (c.skipped)
        printf("Trames ignorées par cause : inter-intra %ld, OBMC %ld, warp %ld, échelle %ld, "
               "intra en tampon %ld, autre %ld\n",
               c.unsup[1], c.unsup[2], c.unsup[3], c.unsup[4], c.unsup[5], c.unsup[0]);
    if (c.pair_err) printf("ATTENTION : %ld bords mal appariés\n", c.pair_err);
    if (nocmp) printf("RÉSULTAT : non vérifié (comparaison désactivée)\n");
    else
    if (!bad && !c.pair_err && c.skipped)   /* des images jamais comparées ne prouvent rien */
        printf("RÉSULTAT : INCOMPLET, %ld trames non gérées (les autres sont bit-exact)\n", (long)c.skipped);
    else
    printf(bad || c.pair_err ? "RÉSULTAT : %ld pixels différents dans %ld trames\n"
                : "RÉSULTAT : bit-exact (%ld pixel différent dans %ld trames)\n", c.bad_pix, c.bad_frames);
    if (y4m_out) { fclose(y4m_out); printf("%ld trames écrites en y4m\n", y4m_n); }
    av1_recon_destroy(c.rec);
    vk_destroy(&c.vk);
    return bad != 0 || c.pair_err != 0 || (!nocmp && c.skipped);
}
