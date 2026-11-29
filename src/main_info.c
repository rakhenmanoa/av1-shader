/* av1gpu-info : analyse un fichier AV1 .ivf et affiche ce que le décodeur devra traiter */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "av1_parse.h"
#include "ivf.h"
#include "vk.h"

static const char *FT[4] = { "KEY", "INTER", "INTRA_ONLY", "SWITCH" };

typedef struct Stats {
    long counts[4], shown, existing, tiles, tile_bytes, max_tiles;
    int verbose, printed_seq;
    long n;
} Stats;

static void print_seq(Av1Parser *p, Stats *st)
{
    if (!p->seq_hdr || st->printed_seq) return;
    {
        const Dav1dSequenceHeader *s = p->seq_hdr;
        st->printed_seq = 1;
        printf("Séquence : profil %d, %d bits, %s, max %dx%d, SB %s\n",
               s->profile, 8 + 2 * s->hbd,
               s->layout == DAV1D_PIXEL_LAYOUT_I400 ? "monochrome" :
               s->layout == DAV1D_PIXEL_LAYOUT_I420 ? "4:2:0" :
               s->layout == DAV1D_PIXEL_LAYOUT_I422 ? "4:2:2" : "4:4:4",
               s->max_width, s->max_height, s->sb128 ? "128x128" : "64x64");
        printf("Outils : filter_intra=%d intra_edge=%d interintra=%d masked=%d warped=%d "
               "dual_filter=%d order_hint=%d jnt_comp=%d ref_mvs=%d\n",
               s->filter_intra, s->intra_edge_filter, s->inter_intra, s->masked_compound,
               s->warped_motion, s->dual_filter, s->order_hint, s->jnt_comp, s->ref_frame_mvs);
        printf("Filtres : superres=%d cdef=%d loop_restoration=%d film_grain=%d\n",
               s->super_res, s->cdef, s->restoration, s->film_grain_present);
        if (st->verbose) printf("Trames :\n");
        }
}

static void on_event(void *opaque, Av1Parser *p, const Av1Event *ev)
{
    Stats *s = opaque;
    print_seq(p, s);
    if (ev->type == AV1_EV_SHOW_EXISTING) {
        s->existing++;
        if (s->verbose)
            printf("  #%-4ld show_existing réf %d\n", s->n++, ev->existing_idx);
        return;
    }
    const Dav1dFrameHeader *h = ev->hdr;
    s->counts[h->frame_type & 3]++;
    s->shown += h->show_frame;
    int nt = h->tiling.cols * h->tiling.rows;
    s->tiles += nt;
    if (nt > s->max_tiles) s->max_tiles = nt;
    for (int i = 0; i < p->n_tiles; i++) s->tile_bytes += (long)p->tiles[i].size;
    if (s->verbose)
        printf("  #%-4ld %-10s %dx%d %s q=%d tuiles=%dx%d lf=%d/%d cdef=%d lr=%d/%d/%d tx=%s\n",
               s->n++, FT[h->frame_type & 3], h->width[1], h->height,
               h->show_frame ? "affichée " : "cachée   ", h->quant.yac,
               h->tiling.cols, h->tiling.rows, h->loopfilter.level_y[0], h->loopfilter.level_y[1],
               1 << h->cdef.n_bits, h->restoration.type[0], h->restoration.type[1],
               h->restoration.type[2], h->txfm_mode == DAV1D_TX_SWITCHABLE ? "var" : "max");
}

int main(int argc, char **argv)
{
    const char *path = NULL;
    int gpu = 0, verbose = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--gpu")) gpu = 1;
        else if (!strcmp(argv[i], "-v")) verbose = 1;
        else path = argv[i];
    }
    if (!path) {
        fprintf(stderr, "usage : %s video.ivf [--gpu] [-v]\n", argv[0]);
        return 1;
    }
    if (gpu) {
        VkCtx ctx;
        if (vk_init(&ctx, 2) == 0) vk_destroy(&ctx);
    }

    IvfReader ivf;
    if (ivf_open(&ivf, path)) { fprintf(stderr, "Impossible d'ouvrir %s (IVF attendu)\n", path); return 1; }
    if (ivf.fourcc != 0x31305641) fprintf(stderr, "Attention : fourcc différent de AV01\n");
    printf("IVF %dx%d, %u/%u, %u trames annoncées\n", ivf.width, ivf.height, ivf.rate, ivf.scale, ivf.nframes);

    Av1Parser *p = calloc(1, sizeof(*p));
    av1_parser_init(p);
    p->verbose = 1;
    Stats st = { .verbose = verbose };
    uint8_t *buf = NULL;
    size_t cap = 0, sz;
    long npkt = 0;
    int err = 0;

    while ((sz = ivf_read_frame(&ivf, &buf, &cap, NULL)) > 0) {
        npkt++;
        if (av1_parse_packet(p, buf, sz, on_event, &st) < 0) {
            fprintf(stderr, "Erreur dans le paquet %ld\n", npkt);
            err = 1;
        }
        print_seq(p, &st);
    }
    printf("Trames : %ld paquets | ", npkt);
    for (int i = 0; i < 4; i++) printf("%s=%ld ", FT[i], st.counts[i]);
    printf("| affichées=%ld show_existing=%ld\n", st.shown, st.existing);
    printf("Tuiles : %ld au total, jusqu'à %ld par trame, %ld octets à décoder\n",
           st.tiles, st.max_tiles, st.tile_bytes);

    free(buf);
    free(p);
    ivf_close(&ivf);
    return st.printed_seq && !err ? 0 : 1;
}
