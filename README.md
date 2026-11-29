# av1gpu

Décodeur AV1 dont tout le travail lourd tourne en **shaders Vulkan compute**.
Le CPU ne lit que le conteneur et les en-têtes.

**État : étapes 0 et 1 sur 8.** Ça ne décode pas encore de vidéo.
Fait : le runtime Vulkan, l'analyse IVF/OBU et les transformées inverses
AV1 complètes, vérifiées bit à bit contre dav1d. Voir
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) pour le plan complet.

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

## Test bit-exact contre dav1d

```sh
git clone --depth 1 https://code.videolan.org/videolan/dav1d.git
cd dav1d
meson setup build -Denable_asm=false -Ddefault_library=static -Denable_tools=false -Denable_tests=false -Dbitdepths=8,16
ninja -C build
cd ..
cmake -S . -B build -G Ninja -DDAV1D_LIB=$PWD/dav1d/build/src/libdav1d.a
ninja -C build
./build/test_itx
```

Résultat attendu :

```
 8 bits : 274683 blocs testés, 0 échecs
10 bits : 274683 blocs testés, 0 échecs
RÉSULTAT : bit-exact (0 échecs / 549366)
```

## Arborescence

```
shaders/itx.comp        transformées 2D (pilote), un workgroup par bloc
shaders/itx_1d.glsl     transformées 1D, GÉNÉRÉ depuis dav1d par tools/gen_itx_glsl.py
src/vk.c                runtime Vulkan compute minimal
src/obu.c               IVF, OBU, en-tête de séquence, début d'en-tête de trame
src/main_info.c         outil av1gpu-info
tests/test_itx.c        comparaison avec dav1d
```

## Licence

Code dérivé de dav1d (`shaders/itx_1d.glsl`) : licence BSD-2 de VideoLAN,
reproduite en tête du fichier.
