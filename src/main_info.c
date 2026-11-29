/* av1gpu-info : analyse un fichier AV1 .ivf et affiche ce que le décodeur devra traiter */
#include <stdio.h>
#include <stdlib.h>

#include "obu.h"
#include "vk.h"

static const char *FT[4] = { "KEY", "INTER", "INTRA_ONLY", "SWITCH" };

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage : %s video.ivf [--gpu]\n", argv[0]);
        return 1;
    }
    if (argc > 2) {
        VkCtx ctx;
        if (vk_init(&ctx, 1) == 0) vk_destroy(&ctx);
    }

    IvfReader ivf;
    if (ivf_open(&ivf, argv[1])) { fprintf(stderr, "Impossible d'ouvrir %s (IVF attendu)\n", argv[1]); return 1; }
    if (ivf.fourcc != 0x31305641) fprintf(stderr, "Attention : fourcc différent de AV01\n");
    printf("IVF %dx%d, %u/%u, %u trames annoncées\n", ivf.width, ivf.height, ivf.rate, ivf.scale, ivf.nframes);

    SequenceHeader seq;
    int have_seq = 0;
    uint8_t *buf = NULL;
    size_t cap = 0, sz;
    long counts[4] = { 0 }, shown = 0, existing = 0, nframes = 0, tile_bytes = 0;

    while ((sz = ivf_read_frame(&ivf, &buf, &cap, NULL)) > 0) {
        nframes++;
        size_t off = 0;
        while (off < sz) {
            ObuHeader h;
            size_t n = obu_parse_header(buf + off, sz - off, &h);
            if (!n) { fprintf(stderr, "OBU invalide (trame %ld)\n", nframes); break; }
            const uint8_t *p = buf + off + h.header_len;
            if (h.type == OBU_SEQUENCE_HEADER && !have_seq) {
                if (obu_parse_sequence_header(p, h.payload_len, &seq) == 0) {
                    have_seq = 1;
                    printf("Séquence : profil %d, %d bits, %s, max %dx%d, SB %s\n",
                           seq.profile, seq.bitdepth,
                           seq.mono ? "monochrome" : seq.ss_x && seq.ss_y ? "4:2:0" :
                           seq.ss_x ? "4:2:2" : "4:4:4",
                           seq.max_width, seq.max_height, seq.sb128 ? "128x128" : "64x64");
                    printf("Outils : filter_intra=%d intra_edge=%d interintra=%d masked=%d warped=%d "
                           "dual_filter=%d order_hint=%d jnt_comp=%d ref_mvs=%d\n",
                           seq.enable_filter_intra, seq.enable_intra_edge_filter,
                           seq.enable_interintra_compound, seq.enable_masked_compound,
                           seq.enable_warped_motion, seq.enable_dual_filter, seq.enable_order_hint,
                           seq.enable_jnt_comp, seq.enable_ref_frame_mvs);
                    printf("Filtres : superres=%d cdef=%d loop_restoration=%d film_grain=%d\n",
                           seq.enable_superres, seq.enable_cdef, seq.enable_restoration,
                           seq.film_grain_params_present);
                }
            } else if ((h.type == OBU_FRAME || h.type == OBU_FRAME_HEADER) && have_seq) {
                FrameHeaderStart fh;
                if (obu_parse_frame_header_start(p, h.payload_len, &seq, &fh) == 0) {
                    if (fh.show_existing_frame) existing++;
                    else { counts[fh.frame_type & 3]++; shown += fh.show_frame; }
                }
                if (h.type == OBU_FRAME) tile_bytes += h.payload_len;
            } else if (h.type == OBU_TILE_GROUP) {
                tile_bytes += h.payload_len;
            }
            off += n;
        }
    }
    printf("Trames : %ld paquets | ", nframes);
    for (int i = 0; i < 4; i++) printf("%s=%ld ", FT[i], counts[i]);
    printf("| affichées=%ld show_existing=%ld\n", shown, existing);
    printf("Données de tuiles : %ld octets (à décoder par l'étage entropique)\n", tile_bytes);

    free(buf);
    ivf_close(&ivf);
    return have_seq ? 0 : 1;
}
