/*
 * av1gpu : décodeur AV1 en ligne de commande (entropie sur le CPU par dav1d,
 * reconstruction sur le GPU en Vulkan compute).
 *
 *   av1gpu video.ivf -o sortie.y4m        décode toute la vidéo
 *   av1gpu video.ivf -o - | mpv -         lecture (y4m sur la sortie standard)
 *   av1gpu video.ivf --verify             compare chaque image à dav1d seul
 *
 * Entrées : IVF, ou flux OBU bruts (« section 5 », .obu). Pour un .mkv/.webm/.mp4 :
 *   ffmpeg -i video.mkv -c:v copy -an video.ivf
 */
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "av1gpu.h"

/* interne à dav1d (src/cpu.h), exporté par la bibliothèque statique */
void dav1d_set_cpu_flags_mask(unsigned mask);

/* ---- lecture de l'entrée : IVF ou OBU bruts ------------------------------- */

typedef struct Input {
    FILE *f;
    int ivf;
    unsigned rate, scale;     /* cadence (IVF), 0 si inconnue */
    uint8_t *buf;             /* OBU : tampon de lecture */
    size_t n, cap;
    int eof;
} Input;

static unsigned rd32(const uint8_t *p) { return p[0] | p[1] << 8 | p[2] << 16 | (unsigned)p[3] << 24; }

static int in_open(Input *in, const char *path)
{
    memset(in, 0, sizeof(*in));
    in->f = strcmp(path, "-") ? fopen(path, "rb") : stdin;
    if (!in->f) { fprintf(stderr, "%s : %s\n", path, strerror(errno)); return -1; }
    uint8_t h[32];
    const size_t n = fread(h, 1, 4, in->f);
    if (n == 4 && !memcmp(h, "DKIF", 4)) {
        if (fread(h + 4, 1, 28, in->f) != 28) return -1;
        in->ivf = 1;
        in->rate = rd32(h + 16);
        in->scale = rd32(h + 20);
        if (memcmp(h + 8, "AV01", 4)) fprintf(stderr, "attention : IVF de codec %.4s, pas AV01\n", (char *)h + 8);
        const unsigned hl = h[6] | h[7] << 8;
        for (unsigned i = 32; i < hl; i++) fgetc(in->f);
    } else {
        in->cap = 1 << 16;
        in->buf = malloc(in->cap);
        memcpy(in->buf, h, n);
        in->n = n;
    }
    return 0;
}

static int leb128(const uint8_t *p, size_t n, uint64_t *v)
{
    *v = 0;
    for (int i = 0; i < 8; i++) {
        if ((size_t)i >= n) return -1;
        *v |= (uint64_t)(p[i] & 0x7f) << (7 * i);
        if (!(p[i] & 0x80)) return i + 1;
    }
    return -1;
}

static int obu_fill(Input *in, size_t need)
{
    while (in->n < need && !in->eof) {
        if (need > in->cap) { while (in->cap < need) in->cap *= 2; in->buf = realloc(in->buf, in->cap); }
        const size_t r = fread(in->buf + in->n, 1, in->cap - in->n, in->f);
        if (!r) in->eof = 1;
        in->n += r;
    }
    return in->n >= need;
}

/* une unité temporelle (IVF : une trame du conteneur ; OBU : jusqu'au délimiteur suivant) */
static int in_read(Input *in, Dav1dData *d)
{
    if (in->ivf) {
        uint8_t h[12];
        if (fread(h, 1, 12, in->f) != 12) return 0;
        const size_t sz = rd32(h);
        uint8_t *p = dav1d_data_create(d, sz);
        if (!p) return -1;
        if (fread(p, 1, sz, in->f) != sz) { dav1d_data_unref(d); return 0; }
        return 1;
    }
    size_t pos = 0;
    for (;;) {
        if (!obu_fill(in, pos + 10) && in->n <= pos) break;
        const uint8_t *p = in->buf + pos;
        const int type = (p[0] >> 3) & 15, ext = (p[0] >> 2) & 1, has_size = (p[0] >> 1) & 1;
        if (!has_size) { fprintf(stderr, "flux OBU sans champ de taille : non géré\n"); return -1; }
        if (type == 2 && pos) break;   /* délimiteur temporel : début de l'unité suivante */
        uint64_t len;
        const int l = leb128(p + 1 + ext, in->n - pos - 1 - ext, &len);
        if (l < 0) return -1;
        const size_t tot = 1 + ext + l + len;
        if (!obu_fill(in, pos + tot)) { if (pos) break; return 0; }
        pos += tot;
    }
    if (!pos) return 0;
    uint8_t *p = dav1d_data_create(d, pos);
    if (!p) return -1;
    memcpy(p, in->buf, pos);
    memmove(in->buf, in->buf + pos, in->n - pos);
    in->n -= pos;
    return 1;
}

static void in_close(Input *in)
{
    if (in->f && in->f != stdin) fclose(in->f);
    free(in->buf);
}

/* ---- sortie y4m / yuv ------------------------------------------------------ */

static FILE *out;
static int out_y4m, out_hdr;
static unsigned fps_n = 25, fps_d = 1;

static void write_pic(const Dav1dPicture *p)
{
    const int hb = p->p.bpc > 8;
    if (out_y4m && !out_hdr) {
        static const char *ss[4] = { "mono", "420", "422", "444" };
        char cs[16];
        snprintf(cs, sizeof cs, "%s%s", ss[p->p.layout],
                 hb ? (p->p.bpc == 10 ? "p10" : "p12") : p->p.layout == DAV1D_PIXEL_LAYOUT_I420 ? "jpeg" : "");
        fprintf(out, "YUV4MPEG2 W%d H%d F%u:%u Ip A1:1 C%s%s\n", p->p.w, p->p.h, fps_n, fps_d, cs,
                p->seq_hdr && p->seq_hdr->color_range ? " XCOLORRANGE=FULL" : "");
        out_hdr = 1;
    }
    if (out_y4m) fputs("FRAME\n", out);
    const int ssh = p->p.layout != DAV1D_PIXEL_LAYOUT_I444, ssv = p->p.layout == DAV1D_PIXEL_LAYOUT_I420;
    const int np = p->p.layout == DAV1D_PIXEL_LAYOUT_I400 ? 1 : 3;
    for (int pl = 0; pl < np; pl++) {
        const int w = pl ? (p->p.w + ssh) >> ssh : p->p.w, h = pl ? (p->p.h + ssv) >> ssv : p->p.h;
        const uint8_t *row = p->data[pl];
        for (int y = 0; y < h; y++, row += p->stride[pl ? 1 : 0]) fwrite(row, hb ? 2 : 1, w, out);
    }
}

/* ---- vérification contre dav1d seul ------------------------------------------ */

static Dav1dContext *ref;
#define NREF 64
static Dav1dPicture refq[NREF];
static int refq_n;
static long n_cmp, n_bad;

static void ref_collect(void)
{
    while (refq_n < NREF && dav1d_get_picture(ref, &refq[refq_n]) == 0) refq_n++;
}

static void verify_pic(const Dav1dPicture *p, long idx)
{
    ref_collect();
    if (!refq_n) { fprintf(stderr, "image %ld : dav1d n'a pas d'image correspondante\n", idx); n_bad++; return; }
    Dav1dPicture *q = &refq[0];
    long diff = 0;
    int fx = -1, fy = -1, fp = -1;
    if (q->p.w != p->p.w || q->p.h != p->p.h || q->p.bpc != p->p.bpc || q->p.layout != p->p.layout) diff = -1;
    else {
        const int hb = p->p.bpc > 8;
        const int ssh = p->p.layout != DAV1D_PIXEL_LAYOUT_I444, ssv = p->p.layout == DAV1D_PIXEL_LAYOUT_I420;
        const int np = p->p.layout == DAV1D_PIXEL_LAYOUT_I400 ? 1 : 3;
        for (int pl = 0; pl < np; pl++) {
            const int w = pl ? (p->p.w + ssh) >> ssh : p->p.w, h = pl ? (p->p.h + ssv) >> ssv : p->p.h;
            for (int y = 0; y < h; y++) {
                const uint8_t *a = (const uint8_t *)p->data[pl] + y * p->stride[pl ? 1 : 0];
                const uint8_t *b = (const uint8_t *)q->data[pl] + y * q->stride[pl ? 1 : 0];
                if (!memcmp(a, b, (size_t)w << hb)) continue;
                for (int x = 0; x < w; x++) {
                    const int va = hb ? ((const uint16_t *)a)[x] : a[x], vb = hb ? ((const uint16_t *)b)[x] : b[x];
                    if (va != vb) { if (fp < 0) { fp = pl; fx = x; fy = y; } diff++; }
                }
            }
        }
    }
    n_cmp++;
    if (diff) {
        n_bad++;
        if (diff < 0) fprintf(stderr, "image %ld : format différent de dav1d\n", idx);
        else fprintf(stderr, "image %ld : %ld pixels différents (1er : plan %d, %d,%d)\n", idx, diff, fp, fx, fy);
    }
    dav1d_picture_unref(q);
    memmove(refq, refq + 1, sizeof(*refq) * --refq_n);
}

/* ---- programme ----------------------------------------------------------------- */

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static void usage(const char *a)
{
    fprintf(stderr,
        "usage : %s [options] entrée.ivf|entrée.obu|-\n"
        "  -o FICHIER      sortie : .y4m (ou - pour la sortie standard), sinon YUV brut\n"
        "  -n N            s'arrêter après N images\n"
        "  --verify        décoder aussi avec dav1d seul et comparer chaque image\n"
        "  --no-asm        dav1d sans assembleur (référence exacte aussi pour les flux invalides)\n"
        "  --no-grain      ne pas appliquer le film grain\n"
        "  --oppoint N     point de fonctionnement (0..31)\n"
        "  --alllayers     rendre toutes les couches spatiales\n"
        "  --cpu-every N   test : une trame sur N reconstruite par le CPU (1 = toutes)\n"
        "  -q              silencieux ;  -v  détaillé\n"
        "Variables : AV1GPU_DEVICE=n (choix du GPU), AV1GPU_STAGING, AV1GPU_ROBUST (voir README).\n", a);
}

int main(int argc, char **argv)
{
    Av1gpuSettings s;
    av1gpu_default_settings(&s);
    const char *inp = NULL, *outp = NULL;
    long limit = -1;
    int verify = 0, quiet = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "-o") && i + 1 < argc) outp = argv[++i];
        else if (!strcmp(a, "-n") && i + 1 < argc) limit = atol(argv[++i]);
        else if (!strcmp(a, "--verify")) verify = 1;
        else if (!strcmp(a, "--no-asm")) dav1d_set_cpu_flags_mask(0);
        else if (!strcmp(a, "--no-grain")) s.apply_grain = 0;
        else if (!strcmp(a, "--oppoint") && i + 1 < argc) s.operating_point = atoi(argv[++i]);
        else if (!strcmp(a, "--alllayers")) s.all_layers = 1;
        else if (!strcmp(a, "--cpu-every") && i + 1 < argc) s.force_cpu_every = atoi(argv[++i]);
        else if (!strcmp(a, "-q")) quiet = 1;
        else if (!strcmp(a, "-v")) s.verbose++;
        else if (!strcmp(a, "-h") || !strcmp(a, "--help")) { usage(argv[0]); return 0; }
        else if (a[0] == '-' && a[1]) { fprintf(stderr, "option inconnue : %s\n", a); usage(argv[0]); return 2; }
        else inp = a;
    }
    if (!inp) { usage(argv[0]); return 2; }

    Input in;
    if (in_open(&in, inp)) return 1;
    if (in.rate && in.scale) { fps_n = in.rate; fps_d = in.scale; }
    if (outp) {
        out = strcmp(outp, "-") ? fopen(outp, "wb") : stdout;
        if (!out) { fprintf(stderr, "%s : %s\n", outp, strerror(errno)); return 1; }
        const size_t l = strlen(outp);
        out_y4m = !strcmp(outp, "-") || (l > 4 && !strcmp(outp + l - 4, ".y4m"));
    }

    Av1gpuContext *c;
    if (av1gpu_open(&c, &s)) { fprintf(stderr, "impossible d'ouvrir le décodeur av1gpu\n"); return 1; }
    if (!quiet) fprintf(stderr, "av1gpu : GPU %s\n", av1gpu_device_name(c));
    if (verify) {
        Dav1dSettings ds;
        dav1d_default_settings(&ds);
        ds.apply_grain = s.apply_grain;
        ds.operating_point = s.operating_point;
        ds.all_layers = s.all_layers;
        ds.logger.callback = NULL;
        ds.n_threads = 1;          /* même comportement qu'av1gpu face aux erreurs du flux */
        ds.max_frame_delay = 1;
        if (dav1d_open(&ref, &ds)) { fprintf(stderr, "dav1d de référence : échec\n"); return 1; }
    }

    const double t0 = now_s();
    long npic = 0;
    int res = 0, done = 0;
    long n_err = 0, n_unit = 0;
    Dav1dData data = { 0 };
    Dav1dPicture pic = { 0 };
    while (!done) {
        int r = data.sz ? 1 : in_read(&in, &data);
        if (r < 0) { fprintf(stderr, "entrée illisible\n"); res = 1; break; }
        if (r == 0) break;
        n_unit++;
        if (verify) {   /* même unité pour dav1d seul */
            Dav1dData d2;
            memcpy(dav1d_data_create(&d2, data.sz), data.data, data.sz);
            while (d2.sz) {
                const int e = dav1d_send_data(ref, &d2);
                if (e == DAV1D_ERR(EAGAIN)) { ref_collect(); if (refq_n == NREF) break; continue; }
                if (e < 0) dav1d_data_unref(&d2);
            }
            ref_collect();
        }
        while (data.sz) {
            const int e = av1gpu_send_data(c, &data);
            if (e < 0 && e != DAV1D_ERR(EAGAIN)) {
                if (!n_err++) fprintf(stderr, "erreur de décodage (%s), unité %ld\n", strerror(-e), n_unit);
                dav1d_data_unref(&data);
                if (e == DAV1D_ERR(EIO)) { res = 1; done = 1; }
                break;
            }
            while (av1gpu_get_picture(c, &pic) == 0) {
                if (out) write_pic(&pic);
                if (verify) verify_pic(&pic, npic);
                dav1d_picture_unref(&pic);
                if (++npic == limit) { done = 1; break; }
            }
            if (done || e == 0) break;
        }
        if (done) dav1d_data_unref(&data);
    }
    /* vidage */
    while (!done) {
        const int e = av1gpu_get_picture(c, &pic);
        if (e == DAV1D_ERR(EAGAIN)) break;
        if (e < 0) { if (e == DAV1D_ERR(EIO)) res = 1; break; }
        if (out) write_pic(&pic);
        if (verify) verify_pic(&pic, npic);
        dav1d_picture_unref(&pic);
        if (++npic == limit) break;
    }
    const double dt = now_s() - t0;
    if (n_err) { fprintf(stderr, "%ld unités sur %ld refusées par le décodeur (flux invalide ?)\n", n_err, n_unit); res = 1; }
    const Av1gpuStats *st = av1gpu_stats(c);
    if (!quiet) {
        fprintf(stderr, "%ld images rendues en %.2f s (%.1f images/s) ; %ld trames décodées : "
                "%ld par le GPU, %ld par le CPU\n", npic, dt, npic / (dt > 0 ? dt : 1),
                st->frames, st->gpu_frames, st->cpu_frames);
        if (st->cpu_frames) {
            static const char *why[8] = { "autre", "inter-intra", "OBMC", "warp", "mise à l'échelle",
                                          "intra en tampon", "superres", "IntraBC" };
            fprintf(stderr, "  repli CPU :");
            for (int k = 0; k < 8; k++) if (st->cpu_why[k]) fprintf(stderr, " %s %ld", why[k], st->cpu_why[k]);
            fprintf(stderr, "\n");
        }
        if (s.verbose) fprintf(stderr, "  GPU %.1f ms, recopie vers dav1d %.1f ms\n", st->gpu_ms, st->readback_ms);
    }
    if (verify) {
        ref_collect();
        long extra = refq_n;
        while (dav1d_get_picture(ref, &pic) == 0) { extra++; dav1d_picture_unref(&pic); }
        if (extra && limit < 0) { fprintf(stderr, "dav1d a %ld images de plus\n", extra); n_bad += extra; }
        for (int i = 0; i < refq_n; i++) dav1d_picture_unref(&refq[i]);
        if (n_bad) fprintf(stderr, "VÉRIFICATION : ÉCHEC, %ld écarts avec dav1d (%ld images comparées)\n", n_bad, n_cmp);
        else fprintf(stderr, "VÉRIFICATION : %ld/%ld images identiques à dav1d\n", n_cmp, n_cmp);
        dav1d_close(&ref);
        if (n_bad) res = 1;
    }
    av1gpu_close(&c);
    if (out && out != stdout) fclose(out);
    in_close(&in);
    return res;
}
