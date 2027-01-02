# Optimisations : état et pistes restantes

## Mesures du 3 décembre 2026 (après les optimisations GPU)

Même PC (RTX 2060), décodage brut sans affichage, `-play -fast -t 4`.
dav1d mesuré avec son outil (`dav1d --muxer null`).

| Vidéo | dav1d 4 fils | dav1d tous cœurs | av1gpu (`-t 4`) |
|---|---|---|---|
| YouTube 4K60 (débit bas) | 184 images/s, 21,6 ms CPU | 203 images/s, 48,6 ms CPU | **192 images/s, 14 ms CPU** |
| YouTube 1080p60 (2,7 Mbit/s) | 747 images/s, 5,2 ms CPU | 769 images/s, 8,6 ms CPU | **625 images/s, 3,2 ms CPU** |
| `video1080.ivf` (débit élevé) | 148 images/s, 17,3 ms CPU | — | 141 images/s, 16,6 ms CPU |

Évolution sur la journée (YouTube 4K) : 94 -> 116 -> 149 -> 164 -> 189 -> 192
images/s ; temps GPU par image 7,7 -> 3,9 ms ; pilote NVIDIA 5 -> 1,5 ms.

Ce qui limite maintenant :
- 4K : le côté CPU (pont 3,7 ms/image sur un seul fil, planification 1,9 ms
  sur le fil GPU) ; le GPU a de la marge.
- 1080p léger : encore le GPU (1,1 ms/image, peu de travail par niveau).
- `video1080.ivf` : la lecture entropique (une tuile, probabilités héritées).

Outils de mesure ajoutés : `AV1GPU_GPROF=1` (temps GPU par étape, par largeur
de niveau, envois et relectures), `AV1GPU_CLOCK=1` (horloge des shaders :
cycles par opération et par taille de bloc, phases de la transformée inverse),
`AV1GPU_DUMMY=1` (coût fixe d'un niveau), `AV1GPU_LVLSTAT=1` (composition des
niveaux étroits) ; script `tests/verif_all.sh` (toutes les vidéos de test).

## Mesures de référence (2 décembre 2026, avant les optimisations GPU)

PC : Intel Core i7 (6 cœurs), RTX 2060, `video1080.ivf` (1080p, 60 images/s,
1200 images, une seule tuile). dav1d 1.5.5 avec assembleur. Décodage brut, sans
affichage (`test_recon -play -fast`).

| Fils | dav1d (CPU seul) | av1gpu (CPU + RTX 2060) |
|---|---|---|
| 1 | 62 images/s, 15,3 ms CPU/image | 86 images/s, 14,2 ms CPU/image |
| 2 | 111 images/s, 16,2 ms CPU/image | 97 images/s, 18,3 ms CPU/image |
| tous / 4 | 138 images/s, 20,0 ms CPU/image | 110 images/s, 18,8 ms CPU/image |

Répartition du CPU en mode 1 fil (environ 14 ms/image) : lecture entropique de
dav1d environ 7 à 8 ms, pont environ 2 ms (parcours 1,2, filtres 0,3,
coefficients 0,5), fil GPU environ 1,2 ms (dont planification 1,1), pilote
NVIDIA (fil `[vkrt] Analysis`) environ 1,2 ms.

La lecture entropique est une chaîne séquentielle (avec une seule tuile, chaque
image dépend des probabilités d'une image précédente) et déjà en assembleur
dans dav1d : elle fixe le plafond de vitesse, le même pour dav1d et pour av1gpu.

Outils de mesure : `AV1GPU_THREADS=1` (CPU de chaque fil), `AV1GPU_PT=1`
(détail de la planification), `AV1GPU_FT=1` (enregistrement des filtres).
Mesurer chargeur branché : l'état du portable (chaleur, alimentation) fait
varier les résultats de 1 à 2 ms/image.

## Déjà fait

Mode lecture sans passe 2 CPU de dav1d, dav1d avec assembleur, tampons GPU
réutilisés, transferts limités, GPU asynchrone (2 trames en vol), fil séparé
pour la reconstruction et l'affichage, conversion d'affichage sur le GPU,
coefficients compacts (16 bits), barrières seulement entre niveaux, pixels
16 bits sur le GPU, déblocage enregistré par appel (masques et niveaux),
boucle CDEF maison, tables d'adresses du pont, opérations GPU sur 64 octets,
descripteurs réécrits seulement quand un tampon change, un fil dav1d par défaut,
affichage dans l'ordre de dav1d avec synchronisation verticale.

## Pistes restantes

Gains estimés à partir des profils ; à confirmer par mesure.

| # | Idée | Gain CPU estimé (ms/image) | Effet sur la vitesse | Effort |
|---|---|---|---|---|
| 1 | Supprimer les tâches de reconstruction CPU fantômes de dav1d en mode multi-fils — **fait** (passe 1 seule) | 1 à 3 (2 fils ou plus) | un peu plus rapide en multi-fils | moyen (patch dav1d) |
| 2 | Pont parallèle : plusieurs images traitées en même temps (état du pont par image) — **reportée** : mesuré sur la RTX 2060 en `-t 2`, le pont prend 1,8 ms par image sur son propre fil pour 9,8 ms par image ; il n'est pas le goulot, la chaîne de lecture entropique l'est | environ 0 | multi-fils : de ~110 vers ~130-140 images/s | élevé |
| 3 | Fusionner les classes d'opérations d'un même niveau en un seul shader (moins de commandes Vulkan) — **fait** : `recon_fused.comp` inclut les corps inchangés des quatre shaders (`*_body.glsl`), un dispatch par niveau au lieu de quatre au plus (`AV1GPU_NOFUSE=1` rétablit l'ancien chemin) | 0,3 à 0,6 (fil GPU + pilote) | léger | élevé |
| 4 | Parcours maison au lieu de rejouer le code de reconstruction de dav1d | 0,5 à 0,8 | léger | élevé, risqué |
| 5 | Masques de déblocage calculés par le GPU au lieu de la passe 1 de dav1d — **écartée pour l'instant** : ils dépendent d'états qui évoluent pendant la lecture (contextes de bord des transformées, niveaux modifiés par superbloc), à sauvegarder bloc par bloc | 0,2 à 0,3 | léger | élevé |
| 6 | Coefficients écrits directement par le pont dans la mémoire d'envoi au GPU — **fait** : tampons Vulkan prêtés au pont, échangés à chaque trame contre celui d'une trame terminée (`AV1GPU_COEF_COPY=1` rétablit la copie) ; sur hd60 (6 Mo de coefficients par trame) la copie coûtait 1,2 ms par trame | environ 0,2 | nul | moyen |
| 7 | Planification (niveaux) sur le GPU, opérations envoyées sans tri | 0,3 à 0,5, incertain | nul | très élevé |
| 8 | Sauter les copies de pixels de bord intra pendant le parcours (patch dav1d) | environ 0,1 | nul | faible |
| 9 | Déquantification des coefficients sur le GPU (envoyer les jetons bruts et la table de quantification) | moins de 0,2 | nul | moyen |
| 11 | Coefficients : fin utile déduite de eob (table de parcours) au lieu de relire les zéros, remise à zéro limitée à la zone copiée — **fait** | 0,5 à 0,8 | 1 fil : un peu plus rapide | moyen |
| 10 | Pont sur un autre cœur que la lecture entropique (la chaîne critique ne garde que la lecture) — **couvert par la piste 1** : en `-t 2`, lecture, pont et GPU sont sur trois fils distincts | environ 0 (plus si combiné à la piste 1) | 1 fil : de ~86 vers ~120-130 images/s | moyen à élevé |

Total si tout aboutit : environ 2 à 2,5 ms/image en mode 1 fil
(14,2 → 11,7-12 ms) et jusqu'à 4 à 5 ms en multi-fils (18,3 → 13-14 ms,
vitesse proche de dav1d).

## Analyse de la lecture entropique (passe 1 de dav1d)

Profil sur une vidéo 1080p (part de la passe 1) et lecture du code
(`src/recon_tmpl.c`, `decode_coefs`) :

| Partie | Part | Peut sortir de la chaîne séquentielle ? |
|---|---|---|
| Décodage arithmétique (`msac`, assembleur) | ~30 % | non : c'est la lecture elle-même |
| Coefficients (`decode_coefs`) : contextes et jetons | ~55 % | non : chaque contexte dépend des coefficients déjà lus |
| … dont déquantification (multiplication + décalage par coefficient non nul) | ~1 à 2 % | oui (piste 9), gain minime |
| Prédiction des vecteurs de mouvement (`refmvs`) | ~7 % | non : la liste des candidats sert à interpréter les symboles suivants |
| Masques de déblocage (`lf_mask`) | ~3 % | oui (piste 5) : ne servent qu'au filtrage |
| Reste de `decode_b` (modes, partitions, contextes) | le reste | non |

Seuls 4 à 5 % de la passe 1 ne servent pas à la lecture (environ 0,3 à
0,4 ms/image). Le vrai gain « de concert » est ailleurs : sortir le pont de la
chaîne critique (pistes 1, 2 et 10), pour que le cœur de lecture ne fasse plus
que lire pendant que le pont et le GPU traitent les images précédentes.

Ordre conseillé mis à jour : 1, puis 5 et 10, puis 3 et 6, ensuite 4, 2, 7, 9, 8.

Hors décodeur : une vidéo encodée avec plusieurs tuiles (par exemple
`--tile-columns 2` dans SVT-AV1) rend la lecture entropique parallèle ; c'est le
seul levier qui dépasse le plafond actuel.


## Côté GPU (vidéos légères : YouTube 1080p et 4K)

Mesures RTX 2060 (`AV1GPU_GPROF=1`) : le temps GPU vient surtout des niveaux,
et une bonne part de la traîne de petits niveaux. YouTube 1080p : 20 niveaux
de moins de 16 opérations par image à environ 23 µs chacun, 9 niveaux de 16 à
63 opérations à environ 56 µs ; le gros niveau de compensation de mouvement
coûte environ 600 µs.

| Piste | État |
|---|---|
| 3 images en vol sur le GPU | **fait** ; sans effet mesurable (3,0 ms par image dans les deux cas), le GPU est le goulot |
| Profilage GPU par étape et par largeur de niveau (`AV1GPU_GPROF=1`) | **fait** |
| Prédiction intra : un workgroup par opération (lignes réparties sur 64 invocations) au lieu d'une invocation par bloc | **fait** : la latence d'un petit niveau ne dépend plus d'un seul fil |
| Résidu joint à sa prédiction dans le même workgroup (un niveau au lieu de deux) | **fait** : -20 % de niveaux en intra, -30 % sur rav1e (`AV1GPU_NOJOIN=1` pour comparer) |
| Regrouper les images indépendantes dans les mêmes niveaux | **reportée** : seulement 4 à 5 % des images YouTube ne référencent pas la précédente ; 50 % sur `video1080.ivf`, mais là c'est la lecture entropique qui limite |
| Joindre aussi la compensation de mouvement et ses résidus | à faire : un niveau de moins par image inter (une barrière, environ 25 µs) |
| Lecture sans fenêtre : plus de relecture de l'image finale (`AV1GPU_READBACK=1` pour la forcer) | **fait** : 2,1 ms de PCIe par image en 4K ; 4K 116 -> 149 images/s, 1080p 400 -> 500 |
| Filtres 2D de compensation de mouvement en deux passes : la passe horizontale est gardée en mémoire partagée au lieu d'être recalculée 8 fois (MC simple, warp, prédictions composées et leur masque) | **fait** ; gain faible seul (-6 % sur le gros niveau) : le calcul n'était pas le facteur limitant |
| MC et prédictions composées dans un pipeline léger (`recon_inter`, 8 Ko de mémoire partagée) lancé sans barrière à côté de `recon_fused` | **fait** : le shader fusionné réservait 16 Ko par workgroup, peu de workgroups résidents ; gros niveau inter 2,0 -> 1,4 ms en 4K (`AV1GPU_NOSPLIT=1` pour comparer) |
| Bords de prédiction intra construits une fois, à plusieurs, en mémoire partagée | **fait** : petits niveaux 37 -> 30 µs |
| Copies vectorisées (16 octets), copie vers l'atlas en grille 2D, plans sans barrière | **fait** |
| Tri des arêtes de déblocage fait par le pont | **fait** |
| Transformée inverse : DCT 32 et 64 sur deux invocations par ligne, lectures groupées | **fait** ; peu d'effet seul |
| Transformée inverse : lignes de pas w + 1 (plus de conflits de bancs en mémoire partagée) | **fait** : passe des lignes d'un 32x32 12 500 -> 3 900 cycles |
| Plus de `coherent` sur l'image : la prédiction d'un bloc joint reste en mémoire partagée | **fait** : écriture des pixels 32x32 7 300 -> 2 700 cycles ; GPU 4K 4,5 -> 3,9 ms/image |

Leçons de mesure : trois hypothèses fausses avant la bonne (calcul de la MC,
parallélisme de la transformée, lectures mémoire) ; c'est l'horloge des
shaders, phase par phase, qui a montré les conflits de bancs puis le coût de
`coherent`. Un bug de chevauchement en mémoire partagée (E/OUTB) a été trouvé
grâce à `hd_filt.ivf` : toujours vérifier toutes les vidéos.

## Pistes restantes côté CPU (4K)

| Piste | Gain estimé |
|---|---|
| Pont parallèle (plusieurs images à la fois) : le pont est maintenant presque saturé en 4K (3,7 ms/image) | **fait** : `-pw N` (1 à 4 fils, 2 par défaut dès `-t 3` en lecture) ; parcours en parallèle, validation dans l'ordre de décodage (emplacements de référence, file GPU) ; à mesurer |
| Alléger l'enregistrement des filtres dans le pont (1,7 ms/image en 4K) | 0,5 à 1 ms |
| Planification : calcul des niveaux et tri dans le pont plutôt que sur le fil GPU (1,9 ms/image en 4K) | jusqu'à 1 ms sur le fil GPU |
| Joindre la compensation de mouvement et ses résidus | ~0,1 ms GPU |
| Pas de copie des bords intra pendant le parcours (le crochet de dav1d rend la main avant les copies de pixels) | **fait** |
| `locate` / `find_src` : division par multiplication (réciproque précalculée) | **fait** |
| Déblocage, niveaux et CDEF écrits par le pont directement en mémoire GPU (comme les coefficients) : plus de copie sur le fil GPU | **fait** : environ 5 Mo de copies en moins par image 4K |
| Décisions de déblocage sur le GPU : le pont copie les masques de dav1d (`filter_y`, `filter_uv`, 1,25 Ko par zone de 128x128, après les corrections de bords de tuiles) ; `recon_lfm` refait les boucles de `filter_plane_cols/rows_y/uv` | **fait** : plus d'enregistrements ni de tri d'arêtes dans le pont (`AV1GPU_LF_REC=1` pour l'ancien chemin) |
| Décisions de CDEF sur le GPU : le pont copie `cdef_idx` et `noskip_mask` (68 octets par zone) ; `recon_cdefm` refait la boucle de `dav1d_cdef_brow` (blocs sautés, forces, bords) | **fait** (`AV1GPU_CDEF_REC=1` pour l'ancien chemin) |
| CDEF GPU réécrit : un workgroup de 256 fils par superbloc 64x64, 4 blocs filtrés en parallèle, direction calculée par tous les fils (atomiques entières), blocs non filtrés recopiés dans le shader (plus de copie d'image entière) | **fait**, bit-exact ; première version (un groupe par bloc 8x8 et par plan) : CDEF 0,59 -> 1,37 ms en 4K, à remesurer |


## 26 décembre 2026 : planification et soumission

Vérifié bit-exact dans le bac à sable (llvmpipe) ; **vitesse à mesurer sur PC et téléphone**.

| Changement | Effet constaté | Option pour comparer |
|---|---|---|
| Dépendances intra exactes : seuls les bords lus par le mode (et présents) comptent, au lieu de toujours attendre haut-droite et bas-gauche | niveaux par image : `i_svt1080` 100,5 -> 23,1 ; `hd_filt` 145,9 -> 66 ; `a` 13,4 -> 7,9 | `AV1GPU_EDGES=0` |
| Remplissage : inter et résidus sans urgence répartis dans les niveaux étroits (dernier niveau possible = total - hauteur), au lieu d'occuper seuls le niveau 1 ; GPU dédié seulement par défaut | +0,2 à 0,26 ms de planification CPU ; gain GPU à mesurer | `AV1GPU_FILL=0` (n = charge minimale par niveau, 65536 par défaut) |
| Les envois vers la VRAM n'attendent plus la fin de l'image précédente | à mesurer | - |
| Images et AC de CFL ni remis à zéro ni envoyés (jamais lus avant écriture) | un `memset` par image en moins sur GPU intégré | - |
| CDEF écrit directement dans l'atlas (plus de recopie) quand il est la dernière étape | une étape de moins par image | - |
| IntraBC géré : MC dont la référence est l'image courante | plus d'image ignorée dans `a.ivf` | - |

Vérification : llvmpipe exécute les workgroups presque dans l'ordre, ce qui cache une dépendance
oubliée. `AV1GPU_REVERSE=1` inverse l'ordre dans chaque niveau, `AV1GPU_POISON=00c800c8` remplit les
images d'un motif ; la couche Khronos avec `validate_sync` ne signale rien (et signale bien une
barrière retirée exprès). Essai sans effet, non gardé : portée des diagonales selon l'angle.

Reste non géré : super-résolution et références d'une autre taille.

## 2 janvier 2027 : outils AV1 manquants

Des encodages ordinaires (SVT-AV1 preset 6, libaom en réglage lent) avaient presque toutes leurs
images ignorées, sans que le test le dise (« bit-exact » sur les seules images comparées). Ajoutés :

| Outil | Réalisation |
|---|---|
| OBMC | opération MC qui se mélange à l'image (`aux2`), niveau après la MC du bloc ; poids calculés par le CPU dans `e[4..11]` |
| Inter-intra | prédiction intra qui se mélange à l'image (`aux1` = poids dans `op_pool`) |
| Warp composé | source `f2d = 10`, paramètres de chaque bloc 8x8 dans `op_pool` |
| Référence d'une autre taille | `mode >= 16` (MC), `f2d >= 32` (composée) ; emplacements de l'atlas à la taille maximale de la séquence, chacun avec sa géométrie |
| Super-résolution | `recon_resize.comp` après le CDEF (et sur l'image déblocée si restauration) |

Les chemins rapides de la MC ne changent pas : ces cas passent par la boucle générique. Ils sont
donc exacts mais pas optimisés (jusqu'à 72 lectures par pixel).
Corrigé aussi : relecture avec la mauvaise géométrie quand la taille change entre deux trames en vol.

## 2 janvier 2027 : mesures sur RTX 2060 (portable, P0, 75 à 80 W)

Commande : `test_recon -play -fast -t 4`, temps mur de tout le programme, comparé à `dav1d` (12 fils).

- **Remplissage des niveaux (`AV1GPU_FILL`) : perdant**, désactivé par défaut. L'inter étalé dans les
  niveaux étroits passe de 329 à 629 µs/image en 1080p et de 1220 à 2061 en 4K ; les niveaux, eux, ne
  raccourcissent pas.
- **Dépendances intra exactes : gagnant** (17,5 -> 7,8 étapes en 1080p, 45,8 -> 17,5 en 4K).
- **File de lecture de 8 à 16 éléments** : le décodage entropique d'une grosse image (10 à 30 ms sur un
  seul fil, environ 70 fois par vidéo) arrêtait le GPU, soit 0,3 ms/image en moyenne. 16 : +8 % en 1080p.
- Plus de fils (`-t`, `-pw`) ne change rien.
- Attention au bridage : après une sortie de veille, la carte est restée en P5 (27 W, mémoire à 810 MHz)
  et tout était 3 fois plus lent. Vérifier `nvidia-smi --query-gpu=pstate,clocks.mem --format=csv` en charge.

`AV1GPU_GAPS=µs` (avec `AV1GPU_GPROF=1`) liste les temps morts du GPU et les attentes de dav1d.
