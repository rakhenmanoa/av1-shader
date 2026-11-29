/*
 * Banc de test : l'analyseur d'en-têtes d'av1gpu contre la bibliothèque dav1d.
 * Pour chaque image que dav1d sort (cachées comprises), on compare l'en-tête
 * de trame et l'en-tête de séquence, octet par octet.
 *
 * av1_headers.h est une copie conforme de dav1d/headers.h (même garde
 * d'inclusion), donc les deux structures ont exactement la même disposition.
 */
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <dav1d/dav1d.h>

#include "av1_parse.h"
#include "ivf.h"

typedef struct Queue {
    Dav1dFrameHeader *h;
    int n, cap;
} Queue;

static void on_event(void *opaque, Av1Parser *p, const Av1Event *ev)
{
    Queue *q = opaque;
    if (q->n == q->cap) {
        q->cap = q->cap ? q->cap * 2 : 64;
        q->h = realloc(q->h, q->cap * sizeof(*q->h));
    }
    q->h[q->n++] = *ev->hdr;
}

/* Trouve le premier champ différent, pour un message lisible */
#define FIELD(f) { #f, offsetof(Dav1dFrameHeader, f), sizeof(((Dav1dFrameHeader *)0)->f) }
static const struct { const char *name; size_t off, size; } FIELDS[] = {
    FIELD(film_grain), FIELD(frame_type), FIELD(width), FIELD(height), FIELD(frame_offset),
    FIELD(temporal_id), FIELD(spatial_id), FIELD(show_existing_frame), FIELD(existing_frame_idx),
    FIELD(frame_id), FIELD(frame_presentation_delay), FIELD(show_frame), FIELD(showable_frame),
    FIELD(error_resilient_mode), FIELD(disable_cdf_update), FIELD(allow_screen_content_tools),
    FIELD(force_integer_mv), FIELD(frame_size_override), FIELD(primary_ref_frame),
    FIELD(buffer_removal_time_present), FIELD(operating_points), FIELD(refresh_frame_flags),
    FIELD(render_width), FIELD(render_height), FIELD(super_res), FIELD(have_render_size),
    FIELD(allow_intrabc), FIELD(frame_ref_short_signaling), FIELD(refidx), FIELD(hp),
    FIELD(subpel_filter_mode), FIELD(switchable_motion_mode), FIELD(use_ref_frame_mvs),
    FIELD(refresh_context), FIELD(tiling), FIELD(quant), FIELD(segmentation), FIELD(delta),
    FIELD(all_lossless), FIELD(loopfilter), FIELD(cdef), FIELD(restoration), FIELD(txfm_mode),
    FIELD(switchable_comp_refs), FIELD(skip_mode_allowed), FIELD(skip_mode_enabled),
    FIELD(skip_mode_refs), FIELD(warp_motion), FIELD(reduced_txtp_set), FIELD(gmv),
};

static const char *first_diff(const Dav1dFrameHeader *a, const Dav1dFrameHeader *b)
{
    for (size_t i = 0; i < sizeof(FIELDS) / sizeof(FIELDS[0]); i++)
        if (memcmp((const char *)a + FIELDS[i].off, (const char *)b + FIELDS[i].off, FIELDS[i].size))
            return FIELDS[i].name;
    return "(octets de remplissage)";
}

static int test_file(const char *path)
{
    IvfReader ivf;
    if (ivf_open(&ivf, path)) { fprintf(stderr, "%s : impossible d'ouvrir\n", path); return 1; }

    Dav1dSettings s;
    dav1d_default_settings(&s);
    s.n_threads = 1;
    s.max_frame_delay = 1;
    s.output_invisible_frames = 1;
    s.logger.callback = NULL;
    Dav1dContext *dec;
    if (dav1d_open(&dec, &s)) return 1;

    Av1Parser *p = calloc(1, sizeof(*p));
    av1_parser_init(p);
    Queue q = { 0 };
    int next = 0, fails = 0, total = 0, parse_err = 0, seq_checked = 0;

    uint8_t *buf = NULL;
    size_t cap = 0, sz;
    while ((sz = ivf_read_frame(&ivf, &buf, &cap, NULL)) > 0) {
        if (av1_parse_packet(p, buf, sz, on_event, &q) < 0) parse_err++;

        Dav1dData data;
        uint8_t *d = dav1d_data_create(&data, sz);
        memcpy(d, buf, sz);
        for (;;) {
            int r = dav1d_send_data(dec, &data);
            Dav1dPicture pic = { 0 };
            while (dav1d_get_picture(dec, &pic) == 0) {
                total++;
                if (!seq_checked && p->seq_hdr) {
                    seq_checked = 1;
                    if (memcmp(p->seq_hdr, pic.seq_hdr, sizeof(Dav1dSequenceHeader))) {
                        fprintf(stderr, "  %s : en-tête de séquence différent\n", path);
                        fails++;
                    }
                }
                if (next >= q.n) {
                    fprintf(stderr, "  %s : image %d sortie par dav1d mais pas par av1gpu\n", path, total);
                    fails++;
                } else if (memcmp(&q.h[next], pic.frame_hdr, sizeof(Dav1dFrameHeader))) {
                    if (fails < 5)
                        fprintf(stderr, "  %s : image %d, champ « %s » différent\n",
                                path, total, first_diff(&q.h[next], pic.frame_hdr));
                    fails++;
                }
                next++;
                dav1d_picture_unref(&pic);
            }
            if (r != DAV1D_ERR(EAGAIN)) break;
        }
        if (data.sz) dav1d_data_unref(&data);
    }
    /* vider le décodeur */
    Dav1dPicture pic = { 0 };
    while (dav1d_get_picture(dec, &pic) == 0) {
        total++;
        if (next < q.n && memcmp(&q.h[next], pic.frame_hdr, sizeof(Dav1dFrameHeader))) fails++;
        next++;
        dav1d_picture_unref(&pic);
    }
    if (next != q.n) {
        fprintf(stderr, "  %s : av1gpu %d images, dav1d %d\n", path, q.n, next);
        fails++;
    }

    printf("%-28s %4d images, %s\n", strrchr(path, '/') ? strrchr(path, '/') + 1 : path, total,
           fails || parse_err ? "ÉCHEC" : "identique à dav1d");
    dav1d_close(&dec);
    free(q.h);
    free(p);
    free(buf);
    ivf_close(&ivf);
    return fails || parse_err;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage : %s fichier.ivf [...]\n", argv[0]);
        return 1;
    }
    int bad = 0;
    for (int i = 1; i < argc; i++) bad += test_file(argv[i]);
    printf(bad ? "RÉSULTAT : %d fichier(s) en échec\n" : "RÉSULTAT : tous les en-têtes identiques\n", bad);
    return bad != 0;
}
