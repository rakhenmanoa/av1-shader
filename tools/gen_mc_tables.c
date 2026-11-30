/*
 * Génère shaders/mc_tables.glsl : filtres de sous-pixel de la compensation de
 * mouvement (dav1d_mc_subpel_filters[6][15][8]).
 *
 * Compilation : cc -I<dav1d> -I<dav1d>/include -I<dav1d>/build gen_mc_tables.c \
 *               <dav1d>/build/src/libdav1d.a -o gen_mc
 */
#include <stdio.h>
#include "config.h"
#include "src/tables.h"

int main(void)
{
    printf("/* Fichier GÉNÉRÉ par tools/gen_mc_tables.c depuis les tables de dav1d. */\n\n");
    printf("// SUBPEL[(type * 15 + (m - 1)) * 8 + tap], type 0..5 comme dav1d\n");
    printf("const int SUBPEL[720] = int[](\n");
    for (int t = 0; t < 6; t++)
        for (int m = 0; m < 15; m++) {
            printf("    ");
            for (int k = 0; k < 8; k++)
                printf("%d%s", dav1d_mc_subpel_filters[t][m][k], t == 5 && m == 14 && k == 7 ? "" : ", ");
            printf("\n");
        }
    printf(");\n\n");
    printf("// WARP[idx * 8 + tap], idx 0..192 (dav1d_mc_warp_filter)\n");
    printf("const int WARP[1544] = int[](\n");
    for (int i = 0; i < 193; i++) {
        printf("    ");
        for (int k = 0; k < 8; k++)
            printf("%d%s", dav1d_mc_warp_filter[i][k], i == 192 && k == 7 ? "" : ", ");
        printf("\n");
    }
    printf(");\n");
    return 0;
}
