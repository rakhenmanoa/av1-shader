/*
 * Génère shaders/ipred_tables.glsl à partir des tables de dav1d.
 * Les filtres filter-intra sont écrits sous une forme indépendante de
 * l'architecture : TAPS[filtre][sortie 0..7][prise 0..6], où sortie = yy*4+xx
 * et les prises s'appliquent à (p0..p6) comme dans ipred_filter_c.
 *
 * Compilation : cc -I<dav1d> -I<dav1d>/include -I<dav1d>/build gen_ipred_tables.c \
 *               <dav1d>/build/src/libdav1d.a -o gen
 */
#include <stdio.h>
#include "config.h"
#include "src/tables.h"

int main(void)
{
    printf("/* Fichier GÉNÉRÉ par tools/gen_ipred_tables.c depuis les tables de dav1d. */\n\n");
    printf("const int SM_WEIGHTS[128] = int[](");
    for (int i = 0; i < 128; i++) printf("%s%d", i ? ", " : "", dav1d_sm_weights[i]);
    printf(");\n\n");
    printf("const int DR_INTRA_DERIVATIVE[44] = int[](");
    for (int i = 0; i < 44; i++) printf("%s%d", i ? ", " : "", dav1d_dr_intra_derivative[i]);
    printf(");\n\n");
    /* reproduit la macro FILTER de ipred_tmpl.c pour cette architecture */
#if ARCH_X86
    static const int off[7] = { 0, 1, 16, 17, 32, 33, 48 };
    const int incr = 2;
#else
    static const int off[7] = { 0, 8, 16, 24, 32, 40, 48 };
    const int incr = 1;
#endif
    printf("// FILTER_TAPS[(filtre * 8 + sortie) * 7 + prise]\n");
    printf("const int FILTER_TAPS[5 * 8 * 7] = int[](\n");
    for (int f = 0; f < 5; f++) {
        for (int o = 0; o < 8; o++) {
            printf("    ");
            for (int t = 0; t < 7; t++)
                printf("%d%s", dav1d_filter_intra_taps[f][o * incr + off[t]],
                       (f == 4 && o == 7 && t == 6) ? "" : ", ");
            printf("\n");
        }
    }
    printf(");\n");
    return 0;
}
