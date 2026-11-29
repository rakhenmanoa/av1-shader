# av1gpu — architecture d'un décodeur AV1 en shaders Vulkan

## Principe

AV1 sépare proprement **l'analyse syntaxique** (lire le flux : partitions, modes,
vecteurs de mouvement, coefficients) et **la reconstruction** (calculer les
pixels). L'analyse ne dépend jamais des pixels reconstruits. On peut donc
décoder toute la syntaxe d'une trame d'abord, puis reconstruire ensuite,
étage par étage, chaque étage étant un shader compute.

```
 CPU (léger)                 GPU (Vulkan compute)
 ───────────                 ─────────────────────────────────────────────────────────
 IVF/OBU démux   ──────►  [1] entropie      1 invocation par tuile
 en-têtes seq/trame         (msac + CDF)    -> BlockInfo[] + coefficients
                                │
                                ▼
                          [2] itx           1 workgroup par bloc de transformée   ✅ FAIT
                                │           -> résidus
                                ▼
                          [3] prédiction    inter : parallèle sur tous les blocs
                              + recon       intra : front d'onde (dépend des voisins)
                                ▼
                          [4] deblocking    arêtes verticales puis horizontales
                          [5] CDEF          par bloc 8x8
                          [6] superres + loop restoration (Wiener / sgrproj)
                          [7] film grain    à l'affichage seulement
                                ▼
                          image -> mpv / affichage (sans recopie vers le CPU)
```

Le CPU ne fait que ce qui coûte quelques octets par trame : lire le conteneur et
les en-têtes. Tout le travail lourd, entropie comprise, est sur le GPU.

## Les vrais points durs (à connaître avant de se lancer)

1. **L'entropie est séquentielle.** Le décodeur arithmétique (msac) lit un
   symbole après l'autre et adapte ses probabilités (CDF) à chaque symbole.
   La seule parallélisation possible est **par tuile** : chaque tuile est
   indépendante. Une vidéo 1080p a souvent 2 à 8 tuiles. Seules 2 à 8
   invocations GPU travailleront donc, sur des cœurs bien plus lents qu'un
   cœur CPU. C'est l'étage le plus risqué pour le temps réel.
   Atténuations prévues : décoder la trame N+1 pendant la reconstruction de N
   (pipeline), et lancer plusieurs trames indépendantes en même temps.

2. **L'intra a des dépendances.** Un bloc intra a besoin des pixels
   reconstruits au-dessus et à gauche. On traite les blocs par front d'onde
   en diagonale, avec un dispatch (ou une barrière) par diagonale.

3. **Le volume de code.** La syntaxe AV1 complète (tables CDF, contextes,
   palettes, intrabc, compound, warped, OBMC...) représente des milliers de
   lignes. La stratégie retenue : porter le C de dav1d vers GLSL quand c'est
   possible (comme pour itx) et **valider chaque étage bit à bit contre dav1d**.

## Disposition des données

| Tampon         | Contenu                                                         |
|----------------|-----------------------------------------------------------------|
| `TxBlock[]`    | un descripteur par bloc de transformée (taille, type, offsets) |
| `coef[]`       | coefficients déquantifiés, disposition dav1d `coef[y + x*sh]`   |
| `res[]`        | résidus (int32 pour l'instant, int16 prévu)                     |
| `BlockInfo[]`  | (à venir) mode, ref, MV, tx par bloc 4x4                        |
| images         | (à venir) Y/U/V en `r8`/`r16` storage images, 8 refs + courante |

## Feuille de route

| Étape | Contenu                                                     | État        |
|-------|-------------------------------------------------------------|-------------|
| 0     | Runtime Vulkan, démux IVF/OBU, en-tête de séquence          | ✅ fait     |
| 1     | Transformées inverses, 19 tailles × 16 types + WHT, 8/10 b  | ✅ bit-exact|
| 2     | En-tête de trame complet (quant, segmentation, filtres, tuiles) | ✅ identique à dav1d |
| 3a    | Décodeur arithmétique (msac) en GLSL                        | ✅ bit-exact|
| 3b    | Tables de CDF par défaut + syntaxe **intra seulement** en shader | à faire |
| 4     | Prédiction intra (directionnelle, smooth, paeth, CFL, palette, filter-intra) en front d'onde | à faire |
| 5     | Deblocking + CDEF + loop restoration → **1re image clé décodée** | à faire |
| 6     | Inter : syntaxe + MC 8-tap, compound, OBMC, warped, refmvs  | à faire     |
| 7     | Film grain, superres, sortie vers mpv (dmabuf / Vulkan)     | à faire     |
| 8     | Optimisation Adreno : regrouper les petits blocs, int16, sous-groupes | à faire |

Chaque étape finit par un test qui compare au résultat de dav1d.

## Décodeur arithmétique (msac) en shader

`shaders/msac.glsl` est le portage de `dav1d/src/msac.c` avec une fenêtre de
**32 bits** au lieu de 64 : tous les GPU ont des entiers 32 bits natifs,
alors que les entiers 64 bits sont émulés sur Adreno. C'est la variante que
dav1d utilise sur les processeurs 32 bits.

Les deux fenêtres donnent les mêmes symboles tant que le décodeur lit à
l'intérieur des données. Elles ne diffèrent qu'au-delà, ce qui n'arrive
qu'avec un flux invalide (l'encodeur garantit assez de bits par tuile).
Le test compare donc les symboles jusqu'à la fin des données.

Les boucles sont écrites en `for` bornées plutôt qu'en `do/while` :
llvmpipe plantait sur la forme d'origine en flot divergent, et la forme
bornée est plus simple pour tous les compilateurs de shaders.

## Choix techniques

- **GLSL 450 + glslangValidator**, SPIR-V embarqué dans le binaire.
- **Mémoire host-visible** partout pour commencer : sur Adreno (mémoire
  unifiée), c'est aussi la mémoire du GPU, donc pas de copie.
- **Un workgroup de 64** pour itx : couvre les 64 colonnes d'une transformée
  64xN. Pour les blocs 4x4, 60 invocations sur 64 restent inactives :
  à optimiser à l'étape 8 en traitant plusieurs petits blocs par workgroup.
- **Shared memory : 16 Ko** par workgroup (64×64 int32), le minimum garanti
  par Vulkan, donc compatible Turnip/Adreno.
