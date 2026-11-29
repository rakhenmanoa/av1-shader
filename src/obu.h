/* av1gpu — démultiplexage IVF et analyse des OBU AV1 (côté CPU) */
#ifndef AV1GPU_OBU_H
#define AV1GPU_OBU_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

enum ObuType {
    OBU_SEQUENCE_HEADER = 1, OBU_TEMPORAL_DELIMITER = 2, OBU_FRAME_HEADER = 3,
    OBU_TILE_GROUP = 4, OBU_METADATA = 5, OBU_FRAME = 6,
    OBU_REDUNDANT_FRAME_HEADER = 7, OBU_TILE_LIST = 8, OBU_PADDING = 15,
};

typedef struct GetBits {
    const uint8_t *buf;
    size_t size, pos; /* pos en bits */
    int error;
} GetBits;

void     gb_init(GetBits *gb, const uint8_t *buf, size_t size);
uint32_t gb_f(GetBits *gb, int n);
uint64_t gb_leb128(GetBits *gb);
uint32_t gb_uvlc(GetBits *gb);

typedef struct ObuHeader {
    int type, has_ext, has_size, temporal_id, spatial_id;
    size_t header_len, payload_len;
} ObuHeader;

/* Lit un en-tête OBU. Retourne la taille totale de l'OBU, ou 0 si erreur. */
size_t obu_parse_header(const uint8_t *buf, size_t size, ObuHeader *h);

typedef struct SequenceHeader {
    int profile, still_picture, reduced_still_picture_header;
    int timing_info_present, decoder_model_info_present;
    int num_operating_points;
    int operating_point_idc[32], seq_level_idx[32], seq_tier[32];
    int frame_width_bits, frame_height_bits, max_width, max_height;
    int frame_id_numbers_present, delta_frame_id_length, additional_frame_id_length;
    int sb128, enable_filter_intra, enable_intra_edge_filter;
    int enable_interintra_compound, enable_masked_compound, enable_warped_motion;
    int enable_dual_filter, enable_order_hint, enable_jnt_comp, enable_ref_frame_mvs;
    int force_screen_content_tools, force_integer_mv, order_hint_bits;
    int enable_superres, enable_cdef, enable_restoration;
    /* color_config */
    int bitdepth, mono, color_primaries, transfer, matrix, color_range;
    int ss_x, ss_y, chroma_sample_position, separate_uv_delta_q;
    int film_grain_params_present;
    /* timing / decoder model */
    uint32_t num_units_in_display_tick, time_scale;
    int buffer_delay_length, frame_presentation_time_length;
} SequenceHeader;

int obu_parse_sequence_header(const uint8_t *buf, size_t size, SequenceHeader *seq);

/* Début de l'en-tête de trame (assez pour classer les trames) */
typedef struct FrameHeaderStart {
    int show_existing_frame, frame_to_show, frame_type, show_frame;
} FrameHeaderStart;
enum { KEY_FRAME = 0, INTER_FRAME = 1, INTRA_ONLY_FRAME = 2, SWITCH_FRAME = 3 };

int obu_parse_frame_header_start(const uint8_t *buf, size_t size,
                                 const SequenceHeader *seq, FrameHeaderStart *fh);

/* --- IVF --- */
typedef struct IvfReader {
    FILE *f;
    uint32_t fourcc;
    int width, height;
    uint32_t rate, scale, nframes;
} IvfReader;

int  ivf_open(IvfReader *r, const char *path);
/* Retourne la taille de la trame (buffer réalloué si besoin), 0 en fin de fichier */
size_t ivf_read_frame(IvfReader *r, uint8_t **buf, size_t *cap, uint64_t *pts);
void ivf_close(IvfReader *r);

#endif
