/* av1gpu — lecture des fichiers IVF */
#ifndef AV1GPU_IVF_H
#define AV1GPU_IVF_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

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
