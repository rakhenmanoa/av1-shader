/* av1gpu — lecture des fichiers IVF */
#include "ivf.h"

#include <stdlib.h>
#include <string.h>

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
