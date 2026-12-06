// Brouillon T d'un workgroupe : mémoire partagée (défaut) ou, avec -DGLOBAL_T, tranche de
// mémoire globale propre au workgroupe. Sur l'Adreno 730 (Turnip), les workgroupes dont la
// mémoire partagée dépasse ~4 Ko se superposent par intermittence (voir tests/test_shared) :
// la variante globale évite ce défaut.
#ifdef GLOBAL_T
layout(std430, set = 0, binding = 9) coherent buffer Scr { int scr[]; };
uint g_tb;   // début de la tranche du workgroupe (posé au début de main)
#define T_(i) scr[g_tb + uint(i)]
#undef BAR
#define BAR() { memoryBarrierBuffer(); barrier(); }
#else
shared int T[TSIZE];   // mémoire partagée du workgroup (partagée avec l'itx dans le shader fusionné)
#define T_(i) T[i]
#endif
