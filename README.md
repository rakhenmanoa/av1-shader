# av1gpu

Décodeur AV1 **hybride** : le CPU décode le flux (1re passe de dav1d,
légèrement patchée), et toute la reconstruction tourne en **shaders Vulkan
compute** (transformées, prédiction, filtres).

**État : décodeur utilisable.** `av1gpu` décode n'importe quel flux AV1
(profils 0, 1, 2 ; 8, 10, 12 bits ; 4:0:0, 4:2:0, 4:2:2, 4:4:4 ; tuiles ; film
grain) et rend des images **identiques à dav1d**, vérifiables image par image
(`--verify`).

- reconstruction GPU : intra (tous modes, CFL, palette), inter (MC, composées,
  masques, warp, OBMC, inter-intra), déblocage, CDEF, loop restoration ;
- **repli CPU automatique**, trame par trame, pour ce que le GPU ne fait pas
  encore (superres, références mises à l'échelle, IntraBC) : la 2e passe de
  dav1d reconstruit la trame à partir des références produites par le GPU ;
- film grain appliqué par dav1d à la sortie.

Première version : correcte avant d'être rapide (dav1d mono-fil, GPU
synchrone, chaque image relue vers le CPU). Le mode lecture rapide de
`test_recon -play` reste disponible pour les mesures.

## Utilisation

```sh
./build/av1gpu video.ivf -o sortie.y4m          # décode toute la vidéo
./build/av1gpu video.ivf -o - | mpv -           # lecture
./build/av1gpu video.ivf --verify               # compare chaque image à dav1d
ffmpeg -i video.mkv -c:v copy -an video.ivf     # .mkv/.webm/.mp4 -> .ivf
```

Entrées : IVF ou OBU bruts (`.obu`, « section 5 »), `-` pour l'entrée
standard. Sortie : `.y4m` (ou `-`), sinon YUV brut. Options : `-n N` (N
images), `--no-grain`, `--oppoint N`, `--alllayers`, `--no-asm` (dav1d sans
assembleur : référence exacte même pour un flux invalide, voir plus bas),
`--cpu-every N` (test : une trame sur N forcée sur le CPU), `-v`, `-q`.

Bibliothèque : `src/av1gpu.h` (`av1gpu_open`, `av1gpu_send_data`,
`av1gpu_get_picture`, `av1gpu_close`), même modèle que l'API de dav1d, les
images rendues sont des `Dav1dPicture`.

Vérification de bout en bout : `tests/verif_dec.sh dossier_de_videos` décode
chaque vidéo deux fois (GPU, puis une trame sur deux sur le CPU) et compare
à dav1d. Sur un flux **invalide**, l'assembleur de dav1d (arithmétique 16 bits
saturée) peut s'écarter de son propre code C, que le GPU reproduit : comparer
alors avec `--no-asm`.

Voir [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) pour le plan complet.

## Dépendances

- un pilote Vulkan 1.1 (Turnip pour Adreno, RADV, ANV, ou llvmpipe pour tester)
- `glslangValidator`, `cmake`, un compilateur C
- pour les tests seulement : les sources de dav1d (1 Mo environ)

Sur Arch Linux ARM : `vulkan-headers vulkan-icd-loader glslang cmake ninja`.

## Compilation

```sh
cmake -S . -B build -G Ninja
ninja -C build
./build/av1gpu-info video.ivf --gpu
```

Le décodeur `av1gpu` a besoin de dav1d patché (section suivante).

## GPU pris en charge

Tout pilote Vulkan 1.1 : Turnip (Adreno), NVIDIA (pilote propriétaire ou NVK),
RADV (AMD), ANV (Intel), llvmpipe (CPU, pour tester).

- **GPU intégré** (Adreno, Intel) : le CPU et le GPU partagent la même
  mémoire, aucune copie.
- **GPU dédié** (NVIDIA, AMD) : les données sont placées en VRAM, et les
  copies se font automatiquement avant et après le calcul.
- **Portable avec deux GPU** (Intel + NVIDIA) : le GPU dédié est choisi
  automatiquement.

Variables d'environnement :

| Variable           | Effet                                                    |
|--------------------|----------------------------------------------------------|
| `AV1GPU_DEVICE=n`  | force le GPU n (liste affichée par `av1gpu-info x.ivf --gpu`) |
| `AV1GPU_STAGING=1` | force le mode VRAM + copies (`0` : mémoire partagée)     |
| `AV1GPU_ROBUST=1`  | neutralise les accès hors limites (débogage des shaders) |

Sur NVIDIA, vérifier que Vulkan voit la carte : `vulkaninfo --summary`
(paquet `vulkan-tools`, et `nvidia-utils` pour le pilote propriétaire).

## dav1d patché (1re passe) et tests

```sh
git clone https://code.videolan.org/videolan/dav1d.git
cd dav1d
git checkout 114adddfa8b6f783c3deff10fe61b112329f1810
git apply ../av1-shader/patches/dav1d-av1gpu-pass1.patch
meson setup build -Denable_asm=true -Ddefault_library=static -Denable_tools=false -Denable_tests=false -Dbitdepths=8,16
ninja -C build
cd ..
cmake -S . -B build -G Ninja -DDAV1D_LIB=$PWD/dav1d/build/src/libdav1d.a
ninja -C build
./build/test_itx
./build/test_msac
./build/test_parse video1.ivf video2.ivf ...
```

| Test         | Vérifie                                                         |
|--------------|-----------------------------------------------------------------|
| `av1gpu x.ivf --verify` | **décodeur complet** : chaque image rendue (film grain compris) == dav1d |
| `tests/verif_dec.sh dossier` | idem sur toutes les vidéos, avec et sans repli CPU forcé |
| `test_itx`   | transformées inverses : 549 366 blocs, 8 et 10 bits             |
| `test_msac`  | décodeur arithmétique : ~4,7 millions de symboles + état des CDF |
| `test_parse` | en-têtes de séquence et de trame, image par image, contre libdav1d |
| `bench_msac` | vitesse du décodeur arithmétique : GPU (mémoire globale / partagée) contre CPU |
| `test_ipred x.ivf ...` | prédiction intra GPU (tous les modes, CFL, palette) refaite depuis les entrées capturées de dav1d |
| `test_recon x.ivf ...` | **trames entières** (intra, et inter à compensation simple) reconstruites par le GPU (bords, prédictions, CFL, palette, résidus), comparées pixel par pixel à dav1d sans filtres |
| `test_recon_itx x.ivf ...` | transformées GPU sur les vrais coefficients de vidéos, comparées bloc par bloc à dav1d |
| `av1gpu-pass1 x.ivf --verify` | la 1re passe exporte tout : images reconstruites depuis elle seule == dav1d |
| `av1gpu-pass1 x.ivf -v` | blocs et coefficients par trame, part du temps CPU qui reviendra au GPU |

Chaque test affiche `RÉSULTAT : bit-exact` (ou `tous les en-têtes identiques`)
quand tout correspond.

## Arborescence

```
shaders/itx.comp        transformées 2D (pilote), un workgroup par bloc
shaders/itx_1d.glsl     transformées 1D, GÉNÉRÉ depuis dav1d par tools/gen_itx_glsl.py
shaders/msac.glsl       décodeur arithmétique AV1
src/vk.c                runtime Vulkan compute minimal
src/ivf.c               lecture des fichiers IVF
src/av1_parse.c         en-têtes de séquence et de trame, tuiles (porté de dav1d)
src/main_info.c         outil av1gpu-info (-v : une ligne par trame)
src/av1gpu.h            API du décodeur (av1gpu_open / send_data / get_picture)
src/av1gpu_dec.c        décodeur : dav1d passe 1 + GPU, repli CPU par trame
src/main_dec.c          outil av1gpu (y4m, --verify)
src/av1_pass1.c         pont vers les structures internes de dav1d
src/av1_recon.c         planification et exécution GPU d'une trame
tests/                  comparaisons avec dav1d
```

## Licence

Code dérivé de dav1d (`shaders/itx_1d.glsl`, `shaders/msac.glsl`,
`src/av1_parse.c`, `src/getbits.*`, `src/av1_headers.h`) : licence BSD-2 de
VideoLAN, reproduite en tête des fichiers.
