/* av1gpu — démultiplexage IVF et analyse des OBU AV1 (section 5 de la spec) */
#include "obu.h"

#include <stdlib.h>
#include <string.h>

void gb_init(GetBits *gb, const uint8_t *buf, size_t size)
{
    gb->buf = buf; gb->size = size; gb->pos = 0; gb->error = 0;
}

uint32_t gb_f(GetBits *gb, int n)
{
    uint32_t v = 0;
    for (int i = 0; i < n; i++) {
        size_t byte = gb->pos >> 3;
        if (byte >= gb->size) { gb->error = 1; return 0; }
        v = (v << 1) | ((gb->buf[byte] >> (7 - (gb->pos & 7))) & 1);
        gb->pos++;
    }
    return v;
}

uint64_t gb_leb128(GetBits *gb)
{
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) {
        uint32_t b = gb_f(gb, 8);
        v |= (uint64_t)(b & 0x7f) << (i * 7);
        if (!(b & 0x80)) break;
    }
    return v;
}

uint32_t gb_uvlc(GetBits *gb)
{
    int lz = 0;
    while (!gb->error && !gb_f(gb, 1)) lz++;
    if (lz >= 32) return UINT32_MAX;
    return gb_f(gb, lz) + (uint32_t)((1ull << lz) - 1);
}

size_t obu_parse_header(const uint8_t *buf, size_t size, ObuHeader *h)
{
    GetBits gb;
    gb_init(&gb, buf, size);
    memset(h, 0, sizeof(*h));
    if (gb_f(&gb, 1)) return 0; /* forbidden bit */
    h->type = gb_f(&gb, 4);
    h->has_ext = gb_f(&gb, 1);
    h->has_size = gb_f(&gb, 1);
    gb_f(&gb, 1);
    if (h->has_ext) {
        h->temporal_id = gb_f(&gb, 3);
        h->spatial_id = gb_f(&gb, 2);
        gb_f(&gb, 3);
    }
    if (h->has_size) h->payload_len = gb_leb128(&gb);
    if (gb.error) return 0;
    h->header_len = gb.pos >> 3;
    if (!h->has_size) h->payload_len = size - h->header_len;
    if (h->header_len + h->payload_len > size) return 0;
    return h->header_len + h->payload_len;
}

static void color_config(GetBits *gb, SequenceHeader *s)
{
    int high_bitdepth = gb_f(gb, 1);
    if (s->profile == 2 && high_bitdepth)
        s->bitdepth = gb_f(gb, 1) ? 12 : 10;
    else
        s->bitdepth = high_bitdepth ? 10 : 8;
    s->mono = s->profile == 1 ? 0 : gb_f(gb, 1);
    if (gb_f(gb, 1)) {
        s->color_primaries = gb_f(gb, 8);
        s->transfer = gb_f(gb, 8);
        s->matrix = gb_f(gb, 8);
    } else {
        s->color_primaries = s->transfer = s->matrix = 2;
    }
    if (s->mono) {
        s->color_range = gb_f(gb, 1);
        s->ss_x = s->ss_y = 1;
        return;
    }
    if (s->color_primaries == 1 && s->transfer == 13 && s->matrix == 0) {
        s->color_range = 1;
    } else {
        s->color_range = gb_f(gb, 1);
        if (s->profile == 0) {
            s->ss_x = s->ss_y = 1;
        } else if (s->profile >= 2) {
            if (s->bitdepth == 12) {
                s->ss_x = gb_f(gb, 1);
                s->ss_y = s->ss_x ? gb_f(gb, 1) : 0;
            } else {
                s->ss_x = 1;
            }
        }
        if (s->ss_x && s->ss_y) s->chroma_sample_position = gb_f(gb, 2);
    }
    s->separate_uv_delta_q = gb_f(gb, 1);
}

int obu_parse_sequence_header(const uint8_t *buf, size_t size, SequenceHeader *s)
{
    GetBits gbs, *gb = &gbs;
    gb_init(gb, buf, size);
    memset(s, 0, sizeof(*s));

    s->profile = gb_f(gb, 3);
    s->still_picture = gb_f(gb, 1);
    s->reduced_still_picture_header = gb_f(gb, 1);
    if (s->reduced_still_picture_header) {
        s->num_operating_points = 1;
        s->seq_level_idx[0] = gb_f(gb, 5);
    } else {
        s->timing_info_present = gb_f(gb, 1);
        if (s->timing_info_present) {
            s->num_units_in_display_tick = gb_f(gb, 32);
            s->time_scale = gb_f(gb, 32);
            if (gb_f(gb, 1)) gb_uvlc(gb); /* equal_picture_interval */
            s->decoder_model_info_present = gb_f(gb, 1);
            if (s->decoder_model_info_present) {
                s->buffer_delay_length = gb_f(gb, 5) + 1;
                gb_f(gb, 32);
                gb_f(gb, 5);
                s->frame_presentation_time_length = gb_f(gb, 5) + 1;
            }
        }
        int initial_display_delay_present = gb_f(gb, 1);
        s->num_operating_points = gb_f(gb, 5) + 1;
        for (int i = 0; i < s->num_operating_points; i++) {
            s->operating_point_idc[i] = gb_f(gb, 12);
            s->seq_level_idx[i] = gb_f(gb, 5);
            s->seq_tier[i] = s->seq_level_idx[i] > 7 ? gb_f(gb, 1) : 0;
            if (s->decoder_model_info_present && gb_f(gb, 1)) {
                gb_f(gb, s->buffer_delay_length);
                gb_f(gb, s->buffer_delay_length);
                gb_f(gb, 1);
            }
            if (initial_display_delay_present && gb_f(gb, 1))
                gb_f(gb, 4);
        }
    }
    s->frame_width_bits = gb_f(gb, 4) + 1;
    s->frame_height_bits = gb_f(gb, 4) + 1;
    s->max_width = gb_f(gb, s->frame_width_bits) + 1;
    s->max_height = gb_f(gb, s->frame_height_bits) + 1;
    if (!s->reduced_still_picture_header)
        s->frame_id_numbers_present = gb_f(gb, 1);
    if (s->frame_id_numbers_present) {
        s->delta_frame_id_length = gb_f(gb, 4) + 2;
        s->additional_frame_id_length = gb_f(gb, 3) + 1;
    }
    s->sb128 = gb_f(gb, 1);
    s->enable_filter_intra = gb_f(gb, 1);
    s->enable_intra_edge_filter = gb_f(gb, 1);
    if (s->reduced_still_picture_header) {
        s->force_screen_content_tools = 2;
        s->force_integer_mv = 2;
    } else {
        s->enable_interintra_compound = gb_f(gb, 1);
        s->enable_masked_compound = gb_f(gb, 1);
        s->enable_warped_motion = gb_f(gb, 1);
        s->enable_dual_filter = gb_f(gb, 1);
        s->enable_order_hint = gb_f(gb, 1);
        if (s->enable_order_hint) {
            s->enable_jnt_comp = gb_f(gb, 1);
            s->enable_ref_frame_mvs = gb_f(gb, 1);
        }
        s->force_screen_content_tools = gb_f(gb, 1) ? 2 : (int)gb_f(gb, 1);
        if (s->force_screen_content_tools > 0)
            s->force_integer_mv = gb_f(gb, 1) ? 2 : (int)gb_f(gb, 1);
        else
            s->force_integer_mv = 2;
        if (s->enable_order_hint) s->order_hint_bits = gb_f(gb, 3) + 1;
    }
    s->enable_superres = gb_f(gb, 1);
    s->enable_cdef = gb_f(gb, 1);
    s->enable_restoration = gb_f(gb, 1);
    color_config(gb, s);
    s->film_grain_params_present = gb_f(gb, 1);
    return gb->error ? -1 : 0;
}

int obu_parse_frame_header_start(const uint8_t *buf, size_t size,
                                 const SequenceHeader *seq, FrameHeaderStart *fh)
{
    GetBits gb;
    gb_init(&gb, buf, size);
    memset(fh, 0, sizeof(*fh));
    if (seq->reduced_still_picture_header) {
        fh->frame_type = KEY_FRAME;
        fh->show_frame = 1;
        return 0;
    }
    fh->show_existing_frame = gb_f(&gb, 1);
    if (fh->show_existing_frame) {
        fh->frame_to_show = gb_f(&gb, 3);
        return gb.error ? -1 : 0;
    }
    fh->frame_type = gb_f(&gb, 2);
    fh->show_frame = gb_f(&gb, 1);
    return gb.error ? -1 : 0;
}

/* --- IVF --- */
static uint32_t rd32(const uint8_t *p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }

int ivf_open(IvfReader *r, const char *path)
{
    memset(r, 0, sizeof(*r));
    r->f = fopen(path, "rb");
    if (!r->f) return -1;
    uint8_t h[32];
    if (fread(h, 1, 32, r->f) != 32 || memcmp(h, "DKIF", 4)) { fclose(r->f); return -1; }
    int hlen = h[6] | h[7] << 8;
    r->fourcc = rd32(h + 8);
    r->width = h[12] | h[13] << 8;
    r->height = h[14] | h[15] << 8;
    r->rate = rd32(h + 16);
    r->scale = rd32(h + 20);
    r->nframes = rd32(h + 24);
    fseek(r->f, hlen, SEEK_SET);
    return 0;
}

size_t ivf_read_frame(IvfReader *r, uint8_t **buf, size_t *cap, uint64_t *pts)
{
    uint8_t h[12];
    if (fread(h, 1, 12, r->f) != 12) return 0;
    size_t sz = rd32(h);
    if (pts) *pts = rd32(h + 4) | (uint64_t)rd32(h + 8) << 32;
    if (sz > *cap) {
        uint8_t *nb = realloc(*buf, sz);
        if (!nb) return 0;
        *buf = nb;
        *cap = sz;
    }
    if (fread(*buf, 1, sz, r->f) != sz) return 0;
    return sz;
}

void ivf_close(IvfReader *r)
{
    if (r->f) fclose(r->f);
    r->f = NULL;
}
