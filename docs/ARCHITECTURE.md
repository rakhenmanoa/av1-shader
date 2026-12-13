# av1gpu — architecture d'un décodeur AV1 en shaders Vulkan

## Principe : décodeur hybride

AV1 sépare proprement **l'analyse syntaxique** (lire le flux : partitions, modes,
vecteurs de mouvement, coefficients) et **la reconstruction** (calculer les
pixels). L'analyse ne dépend jamais des pixels reconstruits.

- **CPU** : l'analyse syntaxique, c'est-à-dire le décodage entropique. C'est un
  travail strictement séquentiel, où un cœur CPU est 12 à 60 fois plus rapide
  qu'un cœur GPU (mesures `bench_msac` ci-dessous). On utilise la 1re passe
  de dav1d, conforme et optimisée (assembleur NEON sur ARM).
- **GPU** : toute la reconstruction, massivement parallèle.

```
 CPU (dav1d, 1re passe)              GPU (Vulkan compute)
 ──────────────────────              ─────────────────────────────────────────────
 IVF/OBU démux, en-têtes
 entropie (1 cœur par tuile/trame)
   -> Av1Block[] (modes, MV, tx)     [2] itx           1 workgroup par bloc   ✅ FAIT
   -> coefficients, types tx  ────►        │           -> résidus
   -> palettes, CDEF, LR                    ▼
      (mémoire partagée sur mobile)  [3] prédiction    inter : parallèle
                                         + recon       intra : front d'onde
                                            ▼
                                     [4] deblocking  [5] CDEF  [6] superres + LR
                                     [7] film grain    à l'affichage seulement
                                            ▼
                                     image -> affichage (sans recopie vers le CPU)
```

### Pourquoi pas l'entropie sur GPU

C'était le plan initial (`shaders/msac.glsl` existe et est bit-exact). Le
banc `bench_msac` sur le PC de développement, temps par symbole pour un flux :

| Matériel                        | ns / symbole | vs CPU |
|---------------------------------|-------------:|-------:|
| CPU, dav1d en C (sans asm)      | 28           | —      |
| RTX 2060, CDF en mémoire partagée | 330        | ×12    |
| Intel UHD 630                   | 1 700        | ×60    |

Un cœur de GPU seul est lent (fréquence plus basse, exécution dans l'ordre,
pas de prédiction de branchement) ; le GPU n'est rapide qu'avec des milliers
de fils en parallèle, impossible quand chaque symbole dépend du précédent.
Avec 64 flux en parallèle la RTX atteint 190 Msymboles/s, mais une vraie
vidéo n'a que 1 à 8 tuiles par trame.

### Le patch dav1d (`patches/dav1d-av1gpu-pass1.patch`)

Quand dav1d décode plusieurs trames en parallèle, il découpe déjà chaque
trame en deux passes : (1) entropie, qui range blocs et coefficients dans
`f->frame_thread`, (2) reconstruction. Le patch (≈ 80 lignes) :

- ajoute un rappel `dav1d_av1gpu_set_pass1_cb()` : en mode mono-thread,
  dav1d ne fait plus que la passe 1 puis appelle av1gpu ;
- alloue les tampons de passe 1 dans ce mode (`DAV1D_USES_2PASS`) ;
- option de test : refaire la passe 2 de dav1d sur le CPU à partir des seules
  données exportées, avec un second rappel ensuite ;
- `dav1d_av1gpu_walk()` : parcours de passe 2 sans filtres, pour construire
  les listes de travail du GPU (voir ci-dessous).

### Parcours des blocs : les enregistreurs

Pour savoir quoi calculer sur le GPU (quels blocs de transformée, où, avec
quels coefficients, dans quel ordre), av1gpu ne réécrit pas la logique des
partitions d'AV1. Il fait parcourir les blocs à dav1d lui-même
(`dav1d_av1gpu_walk`), avec un `f->dsp` dont les fonctions de pixels sont
remplacées :

- `itxfm_add[tx][type]` → enregistreur : note la destination (donc plan et
  position), le pointeur de coefficients, la taille, le type et l'eob ;
- prédiction intra, CFL, palette, compensation de mouvement → ne font rien.

dav1d fait ainsi le parcours exact (découpage des transformées inter,
blocs 64x64 découpés par 16, chroma…) sans calculer un pixel. Les notes
deviennent une liste de jobs (`Av1TxJob`) et un tampon de coefficients
compacté, prêts pour le GPU.

`test_recon_itx` vérifie la chaîne complète sur de vraies vidéos : pendant
la passe 2 CPU de dav1d, chaque transformée est capturée (prédiction juste
avant, résultat juste après), et on vérifie que
`clip(prédiction + résidu GPU) == résultat dav1d` pour chaque bloc, et que
les coefficients envoyés au GPU sont ceux que dav1d lit.

`src/av1_pass1.c` est le seul fichier d'av1gpu qui lit les structures
internes de dav1d. Il remet aussi à zéro les coefficients après usage : la
passe 1 n'écrit que les coefficients non nuls et suppose le tampon à zéro.

`av1gpu-pass1 video.ivf --verify` vérifie que (1) les images reconstruites
depuis les seules données de passe 1 sont identiques à dav1d normal, et
(2) les données exportées sont les mêmes avec ou sans passe 2 CPU.

Version de dav1d épinglée : `114adddfa8b6f783c3deff10fe61b112329f1810`
(2026-11-26).

## Les vrais points durs (à connaître avant de se lancer)

1. **L'entropie est séquentielle** (d'où le choix hybride ci-dessus). Le décodeur arithmétique (msac) lit un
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
| 3a    | Décodeur arithmétique (msac) en GLSL — conservé en option   | ✅ bit-exact|
| 3     | **Hybride** : 1re passe dav1d sur CPU, export vers av1gpu   | ✅ vérifié  |
| 3c    | Parcours des blocs (enregistreurs) -> jobs GPU, transformées sur vraies vidéos | ✅ bit-exact |
| 4a    | Fonctions de prédiction intra en GLSL (tous les modes, CFL, palette), vérifiées sur les entrées capturées | ✅ bit-exact |
| 4b    | Bords construits par le GPU + reconstruction par vagues -> images clés complètes (hors IntraBC) | ✅ bit-exact |
| 5a    | Déblocage (arêtes enregistrées par le pont, 2 passes GPU) | ✅ bit-exact |
| 5b    | CDEF (direction et filtre sur GPU, blocs enregistrés par le pont) | ✅ bit-exact |
| 5c    | Loop restoration (Wiener, SGR 5x5 / 3x3 / mixte) → **images finales des vidéos sans superres** | ✅ bit-exact |
| 6a    | Inter : compensation de mouvement simple (8-tap, bilinéaire), bords écrêtés | ✅ bit-exact |
| 6b    | Inter : prédiction composée (moyenne, pondérée, masques wedge/segmentation) | ✅ |
| 6c    | Inter : warp 8x8 (put) ✅ ; reste warp prep (composé), inter-intra, OBMC, mise à l'échelle, IntraBC | en cours |
| 7a    | **Décodeur utilisable** (`av1gpu`, `src/av1gpu.h`) : toute trame décodée, repli CPU par trame (superres, échelle, IntraBC), film grain par dav1d, sortie y4m | ✅ identique à dav1d |
| 7b    | Superres, mise à l'échelle et IntraBC sur le GPU ; film grain GPU ; sortie vers mpv sans relecture (dmabuf / Vulkan) | à faire |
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

## Prédiction intra (`shaders/ipred.glsl`)

Portage de `dav1d/src/ipred_tmpl.c` : DC (4 variantes), V, H, Paeth,
lissées (3), directionnelles Z1/Z2/Z3 avec filtrage et suréchantillonnage
des bords, filter-intra, CFL (calcul de l'AC et prédiction), palette.
Les tables (poids de lissage, dérivées d'angles, filtres filter-intra) sont
générées depuis dav1d par `tools/gen_ipred_tables.c`, sous une forme
indépendante de l'architecture (dav1d range les filtres différemment sur x86).

Vérification en deux temps :

1. **fait** — `test_ipred` : pendant la reconstruction CPU de dav1d, chaque
   prédiction est capturée avec ses entrées exactes (257 pixels de bord,
   mode, angle et drapeaux, AC de CFL, palette) et sa sortie ; le GPU refait
   la prédiction depuis les mêmes entrées. 87 492 prédictions sur les 10
   vidéos de test, tous modes confondus : identiques.
2. **fait** — `test_recon` : le GPU construit lui-même les bords à partir de
   sa propre reconstruction (voir ci-dessous) et on compare des images
   entières à celles de dav1d.

## Reconstruction d'une trame par vagues (étape 4b)

**Enregistrement.** Pendant le parcours, le pont note chaque opération de
pixels dans l'ordre de dav1d (`Av1Op`) : prédiction intra, CFL (AC puis
prédiction), palette, résidu. Une prédiction a besoin de ce que
`dav1d_prepare_intra_edges()` calcule (voisins disponibles, fin de tuile,
haut-droite et bas-gauche autorisés) : le patch de dav1d ajoute un point
d'accroche (`dav1d_av1gpu_edge_hook`) appelé à la fin de cette fonction ;
le pont l'apparie avec la prédiction qui suit.

**Bords sur le GPU.** `shaders/recon_pred.comp` porte `prepare_intra_edges` :
il lit les voisins dans l'image que le GPU est en train de construire.
Comme les filtres passent après la reconstruction complète de la trame,
l'image lue est toujours non filtrée, ce qui équivaut aux « bords avant
filtre » que dav1d garde en réserve pour la ligne du haut de chaque
superbloc.

**Vagues.** `src/av1_recon.c` donne à chaque opération un niveau :
1 + le plus haut niveau des pixels qu'elle lit (carte par cellule de 4×4
pixels : bord haut sur 2× la largeur, bord gauche sur 2× la hauteur, luma
du CFL, bloc propre pour le résidu). Les opérations d'un même niveau sont
indépendantes. Le GPU exécute les niveaux dans l'ordre, dans un seul tampon
de commandes (`vk_run_steps`, une barrière entre chaque dispatch) : d'abord
les prédictions (une invocation par opération), puis les résidus (un
workgroup par bloc, `itx.comp -DRECON` qui ajoute directement aux pixels).

**Vérification.** `test_recon` : la 2e passe de dav1d est refaite sur le CPU
avec tous les filtres remplacés par des fonctions vides (`AV1P1_NO_FILTERS`),
donc l'image obtenue est la reconstruction pure ; on la compare pixel par
pixel à celle du GPU. Trois erreurs volontaires (haut-droite jamais
disponible, dépendance de gauche ignorée, CFL qui n'attend pas son AC) sont
détectées. Les trames inter et celles qui utilisent IntraBC (qui passe par
la compensation de mouvement) sont ignorées pour l'instant.

## Inter (étape 6)

Même principe que l'intra : le pont enregistre les appels de dav1d aux
fonctions de pixels, le GPU les refait. Pour la compensation de mouvement
simple (`mc.mc[]`, destination = l'image), l'opération porte la référence,
la position de la source, les sous-pixels et le filtre. L'extension des
bords de dav1d (`emu_edge` + tampon intermédiaire) est supprimée : le GPU
écrête les coordonnées dans la référence, ce qui donne les mêmes pixels. Le
pont suit l'appel `emu_edge` qui précède pour retrouver la position réelle
dans la référence. Un bloc inter n'a pas de dépendance de pixels dans
l'image en cours : il est au niveau 1 de la planification, et seuls les
blocs intra voisins attendent son résultat.

`recon_mc.comp` (un workgroup par bloc) porte `put_8tap_c` et `put_bilin_c` ;
le filtre vertical d'un 2D recalcule les 8 lignes horizontales par pixel au
lieu de les mémoriser (plus de calcul, pas de mémoire partagée, même
résultat). Tout autre appel inter (composée, masques, OBMC, warp, échelle,
inter-intra) est compté comme « non géré » (`n_unsup`) : `test_recon`
ignore les trames concernées.

Pour le test, les références du GPU sont les images de dav1d lui-même
(sans filtres) : chaque trame est vérifiée isolément, sans dépendre de
l'exactitude des trames précédentes.

## Choix techniques

- **GLSL 450 + glslangValidator**, SPIR-V embarqué dans le binaire.
- **Mémoire host-visible** partout pour commencer : sur Adreno (mémoire
  unifiée), c'est aussi la mémoire du GPU, donc pas de copie.
- **Un workgroup de 64** pour itx : couvre les 64 colonnes d'une transformée
  64xN. Pour les blocs 4x4, 60 invocations sur 64 restent inactives :
  à optimiser à l'étape 8 en traitant plusieurs petits blocs par workgroup.
- **Shared memory : 16 Ko** par workgroup (64×64 int32), le minimum garanti
  par Vulkan, donc compatible Turnip/Adreno.


## Décodeur complet et repli CPU (`src/av1gpu_dec.c`)

Le pont est attaché avec `AV1P1_FALLBACK`. Après le parcours d'une trame, il
décide si le GPU sait la reconstruire : aucune fonction non gérée enregistrée,
pas de superres, pas d'IntraBC. Sinon il met `av1gpu_cpu_pass2` à 1 dans le
contexte de dav1d : le patch relit ce drapeau juste après le rappel et lance
la 2e passe CPU (reconstruction + filtres + superres) sur cette trame seule.
Les coefficients ne sont alors pas remis à zéro par le pont (la 2e passe de
dav1d le fait).

Pour que la 2e passe CPU trouve ses références, chaque image reconstruite
par le GPU est recopiée dans l'image de dav1d (`cur_data`). Dans l'autre sens,
une trame faite par le CPU n'est pas dans l'atlas du GPU : la trame GPU qui la
référence l'envoie depuis l'image de dav1d (mécanisme déjà utilisé en début de
flux). Les images sortent ensuite par l'API normale de dav1d
(`dav1d_get_picture`) : ordre d'affichage, `show_existing_frame`, film grain.

Une trame en erreur pendant la 1re passe n'arrive jamais au rappel : le patch
efface alors tout le tampon de coefficients (`dav1d_av1gpu_clear_coefs`), qui
sinon garderait des coefficients parasites pour la trame suivante.

Vérifié (`av1gpu --verify`, `--cpu-every 1/2/3`) sur des flux aomenc, SVT-AV1 et
ffmpeg : 4:0:0 à 4:4:4, 8/10/12 bits, sans perte, tuiles, dimensions impaires,
film grain 8 et 10 bits, superres, redimensionnement, IntraBC, S-frames,
résilience aux erreurs, OBU bruts ; et sur 60 flux corrompus (`--no-asm`).

Pistes pour la vitesse : ne relire que les images affichées ou référencées par
une trame CPU ; GPU asynchrone (2 à 3 trames en vol, comme `test_recon -play`) ;
dav1d multi-fils (le repli CPU demande alors une 2e passe dans le fil
consommateur) ; affichage direct depuis l'atlas.

## Références gardées par le GPU

Les trames finales (après déblocage, CDEF et restauration) sont copiées dans un
atlas persistant de 10 emplacements (plans serrés, un pixel par entier), qui reste
en VRAM. Une référence est retrouvée par l'identité de l'image dav1d
(`Av1P1Frame.cur_key`, `Av1RefPic.data[0]`) ; si elle est absente (trame ignorée,
début de flux) elle est envoyée depuis la copie de dav1d. `test_recon` affiche
combien de références viennent du GPU : la chaîne de trames est ainsi vérifiée de
bout en bout contre dav1d, et plus trame par trame.

### Pixels en 16 bits

Tous les tampons de pixels du GPU (image de travail, sorties CDEF et LR, atlas de
références, envois de références) stockent un pixel sur 16 bits
(`GL_EXT_shader_16bit_storage`, fonctionnalité Vulkan `storageBuffer16BitAccess`,
exigée). Les shaders lisent `uint(a[i])` et écrivent `a[i] = uint16_t(v)` : les calculs
restent en 32 bits, seule la mémoire est divisée par deux.

## Optimisations

Mesures de référence, travail déjà fait et pistes restantes avec leurs gains
estimés : voir [OPTIMISATIONS.md](OPTIMISATIONS.md).
