/* av1gpu — analyse des OBU AV1 côté CPU : en-têtes de séquence et de trame,
 * découpage des données de tuiles. Les structures d'en-tête sont celles de
 * l'API publique de dav1d (av1_headers.h), ce qui permet de comparer champ
 * par champ avec dav1d dans les tests. */
#ifndef AV1GPU_AV1_PARSE_H
#define AV1GPU_AV1_PARSE_H

#include <stddef.h>
#include <stdint.h>

#include "av1_headers.h"

#define AV1_MAX_TILES (DAV1D_MAX_TILE_COLS * DAV1D_MAX_TILE_ROWS)

typedef struct Av1Tile {
    const uint8_t *data; /* pointe dans le tampon fourni par l'appelant */
    size_t size;
    int row, col;
} Av1Tile;

typedef struct Av1Parser {
    int verbose;
    int strict_std_compliance;

    Dav1dSequenceHeader seq;
    Dav1dSequenceHeader *seq_hdr;     /* NULL tant qu'aucun en-tête de séquence */
    Dav1dFrameHeader frame;
    Dav1dFrameHeader *frame_hdr;      /* trame en cours d'assemblage */

    /* 8 emplacements de référence : on n'y garde que les en-têtes,
     * ce qui suffit à l'analyse (tailles, order hints, segmentation,
     * deltas du loop filter, mouvement global, film grain). */
    struct {
        struct { struct { Dav1dFrameHeader *frame_hdr; } p; } p;
        Dav1dFrameHeader hdr;
    } refs[8];

    /* utilisé par parse_tile_hdr() porté de dav1d */
    struct { int start, end; } tile[1];
    int n_tile_data;

    /* tuiles de la trame courante */
    int n_tiles;
    Av1Tile tiles[AV1_MAX_TILES];
} Av1Parser;

typedef enum Av1EventType {
    AV1_EV_NONE = 0,
    AV1_EV_FRAME,          /* trame complète : p->frame + p->tiles[] prêts */
    AV1_EV_SHOW_EXISTING,  /* afficher la référence ev.existing_idx */
} Av1EventType;

typedef struct Av1Event {
    Av1EventType type;
    int existing_idx;
    Dav1dFrameHeader *hdr;   /* en-tête de la trame à décoder/afficher */
} Av1Event;

void av1_parser_init(Av1Parser *p);

/* Analyse un OBU. Retourne le nombre d'octets consommés (< 0 si erreur).
 * Quand une trame est complète, ev->type vaut AV1_EV_FRAME : les tuiles
 * pointent dans buf, qui doit rester valide jusqu'à ce moment-là.
 * Les références sont mises à jour automatiquement après l'événement. */
int av1_parse_obu(Av1Parser *p, const uint8_t *buf, size_t size, Av1Event *ev);

/* Raccourci : analyse un paquet (unité temporelle) complet et appelle cb
 * pour chaque événement. Retourne 0 ou une erreur. */
typedef void (*Av1EventCb)(void *opaque, Av1Parser *p, const Av1Event *ev);
int av1_parse_packet(Av1Parser *p, const uint8_t *buf, size_t size, Av1EventCb cb, void *opaque);

#endif
