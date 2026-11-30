# av1gpu

Décodeur AV1 **hybride** : le CPU décode le flux (1re passe de dav1d,
légèrement patchée), et toute la reconstruction tourne en **shaders Vulkan
compute** (transformées, prédiction, filtres).

**État : ça ne décode pas encore de vidéo.** Fait, et vérifié contre dav1d :

- runtime Vulkan (GPU intégrés et dédiés : Adreno, Intel, NVIDIA, AMD) ;
- analyse complète des en-têtes de séquence et de trame, découpage des tuiles ;
- décodeur arithmétique AV1 (msac) en shader (conservé en option : trop lent
  pour une seule tuile, voir `bench_msac`) ;
- export de la 1re passe de dav1d (blocs, coefficients) vers av1gpu ;
- transformées inverses AV1 complètes en shader ;
- fonctions de prédiction intra AV1 complètes en shader (tous les modes).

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
meson setup build -Denable_asm=false -Ddefault_library=static -Denable_tools=false -Denable_tests=false -Dbitdepths=8,16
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
tests/                  comparaisons avec dav1d
```

## Licence

Code dérivé de dav1d (`shaders/itx_1d.glsl`, `shaders/msac.glsl`,
`src/av1_parse.c`, `src/getbits.*`, `src/av1_headers.h`) : licence BSD-2 de
VideoLAN, reproduite en tête des fichiers.
