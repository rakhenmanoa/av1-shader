cmake_minimum_required(VERSION 3.16)
project(av1gpu C)

set(CMAKE_C_STANDARD 11)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers)

find_package(Vulkan REQUIRED)
find_program(GLSLANG glslangValidator REQUIRED)

# --- Shaders GLSL -> SPIR-V embarqué dans un en-tête C -----------------------
set(SHADERS itx test_msac test_ipred recon_pred recon_mc recon_comp recon_lf recon_cdef recon_copy recon_lr recon_refcopy recon_out8 recon_fused recon_inter recon_fused_clk recon_fused_trc recon_lfm recon_cdefm)
set(SPV_HEADERS)
# Diagnostic : -DAV1GPU_TSIZE=8192 gonfle la mémoire partagée du shader fusionné (un workgroup par unité)
set(AV1GPU_TSIZE "" CACHE STRING "taille de T (entiers) imposée au shader fusionné")
set(AV1GPU_EDGEFENCE "" CACHE STRING "diagnostic : barrière mémoire en début de build_edges (1 buffer, 2 totale, 3 buffer+barrier)")
option(AV1GPU_CONST_TABLES "tables des shaders déclarées const (au lieu de globales initialisées)" OFF)
option(AV1GPU_COHERENT "diagnostic : tampon de pixels déclaré coherent" OFF)
set(AV1GPU_MC_ABL "" CACHE STRING "diagnostic : ablation de la MC (1 écritures constantes, 2 sans lectures de référence, 3 les deux)")
set(AV1GPU_TFILL "" CACHE STRING "diagnostic : valeur dont T est rempli au début de chaque workgroup (fused, inter)")
foreach(s ${SHADERS})
  set(out ${CMAKE_BINARY_DIR}/${s}_spv.h)
  set(tdef)
  if(AV1GPU_TSIZE AND (s STREQUAL "recon_fused" OR s STREQUAL "recon_inter" OR s STREQUAL "itx" OR s STREQUAL "recon_mc" OR s STREQUAL "recon_comp"))
    set(tdef -DTSIZE=${AV1GPU_TSIZE})
  endif()
  if(AV1GPU_COHERENT)
    list(APPEND tdef -DPIX_COHERENT=1)
  endif()
  if(AV1GPU_CONST_TABLES)
    list(APPEND tdef -DTCONST=const)
  endif()
  if(NOT AV1GPU_MC_ABL STREQUAL "")
    list(APPEND tdef -DMC_ABL=${AV1GPU_MC_ABL})
  endif()
  if(NOT AV1GPU_EDGEFENCE STREQUAL "")
    list(APPEND tdef -DEDGE_FENCE=${AV1GPU_EDGEFENCE})
  endif()
  if(AV1GPU_TFILL STREQUAL "")
  elseif(s STREQUAL "recon_fused" OR s STREQUAL "recon_inter")
    list(APPEND tdef -DTFILL=${AV1GPU_TFILL})
  endif()
  add_custom_command(
    OUTPUT ${out}
    COMMAND ${GLSLANG} -V --target-env vulkan1.1 ${tdef} --vn ${s}_spv
            -o ${out} ${CMAKE_SOURCE_DIR}/shaders/${s}.comp
    DEPENDS ${CMAKE_SOURCE_DIR}/shaders/${s}.comp ${CMAKE_SOURCE_DIR}/shaders/itx_1d.glsl
            ${CMAKE_SOURCE_DIR}/shaders/msac.glsl ${CMAKE_SOURCE_DIR}/shaders/ipred.glsl
            ${CMAKE_SOURCE_DIR}/shaders/ipred_tables.glsl ${CMAKE_SOURCE_DIR}/shaders/mc_tables.glsl
            ${CMAKE_SOURCE_DIR}/shaders/recon_pred_body.glsl ${CMAKE_SOURCE_DIR}/shaders/recon_mc_body.glsl
            ${CMAKE_SOURCE_DIR}/shaders/recon_comp_body.glsl ${CMAKE_SOURCE_DIR}/shaders/itx_body.glsl
            ${CMAKE_SOURCE_DIR}/shaders/recon_fused_body.glsl ${CMAKE_SOURCE_DIR}/shaders/itx_split.glsl ${CMAKE_SOURCE_DIR}/shaders/recon_lf_body.glsl ${CMAKE_SOURCE_DIR}/shaders/recon_cdef_body.glsl
    COMMENT "Compilation du shader ${s}.comp")
  list(APPEND SPV_HEADERS ${out})
endforeach()
# itx.comp compilé en variante « reconstruction » (-DRECON) : le résidu est
# ajouté directement aux pixels de l'image
set(out ${CMAKE_BINARY_DIR}/recon_resid_spv.h)
add_custom_command(
  OUTPUT ${out}
  COMMAND ${GLSLANG} -V --target-env vulkan1.1 -DRECON=1 $<$<BOOL:${AV1GPU_COHERENT}>:-DPIX_COHERENT=1> $<$<BOOL:${AV1GPU_TSIZE}>:-DTSIZE=${AV1GPU_TSIZE}> --vn recon_resid_spv
          -o ${out} ${CMAKE_SOURCE_DIR}/shaders/itx.comp
  DEPENDS ${CMAKE_SOURCE_DIR}/shaders/itx.comp ${CMAKE_SOURCE_DIR}/shaders/itx_1d.glsl ${CMAKE_SOURCE_DIR}/shaders/itx_body.glsl ${CMAKE_SOURCE_DIR}/shaders/itx_split.glsl
  COMMENT "Compilation du shader itx.comp (reconstruction)")
list(APPEND SPV_HEADERS ${out})
# Variantes du banc de vitesse msac : CDF en mémoire globale (g) / partagée (s)
foreach(v g s)
  if(v STREQUAL "s")
    set(def -DCDF_SHARED=1)
  else()
    set(def -DCDF_SHARED=0)
  endif()
  set(out ${CMAKE_BINARY_DIR}/bench_msac_${v}_spv.h)
  add_custom_command(
    OUTPUT ${out}
    COMMAND ${GLSLANG} -V --target-env vulkan1.1 ${def} --vn bench_msac_${v}_spv
            -o ${out} ${CMAKE_SOURCE_DIR}/shaders/bench_msac.comp
    DEPENDS ${CMAKE_SOURCE_DIR}/shaders/bench_msac.comp ${CMAKE_SOURCE_DIR}/shaders/msac.glsl
    COMMENT "Compilation du shader bench_msac (${v})")
  list(APPEND SPV_HEADERS ${out})
endforeach()
# Variantes « brouillon T en mémoire globale » (Adreno : mémoire partagée > 4 Ko défaillante)
foreach(s recon_fused recon_inter)
  set(out ${CMAKE_BINARY_DIR}/${s}_g_spv.h)
  set(tdef -DGLOBAL_T=1)
  if(AV1GPU_CONST_TABLES)
    list(APPEND tdef -DTCONST=const)
  endif()
  if(NOT AV1GPU_MC_ABL STREQUAL "")
    list(APPEND tdef -DMC_ABL=${AV1GPU_MC_ABL})
  endif()
  if(AV1GPU_TSIZE)
    list(APPEND tdef -DTSIZE=${AV1GPU_TSIZE})
  endif()
  add_custom_command(
    OUTPUT ${out}
    COMMAND ${GLSLANG} -V --target-env vulkan1.1 ${tdef} --vn ${s}_g_spv
            -o ${out} ${CMAKE_SOURCE_DIR}/shaders/${s}.comp
    DEPENDS ${CMAKE_SOURCE_DIR}/shaders/${s}.comp ${CMAKE_SOURCE_DIR}/shaders/tmem.glsl
            ${CMAKE_SOURCE_DIR}/shaders/itx_1d.glsl ${CMAKE_SOURCE_DIR}/shaders/ipred.glsl
            ${CMAKE_SOURCE_DIR}/shaders/recon_pred_body.glsl ${CMAKE_SOURCE_DIR}/shaders/recon_mc_body.glsl
            ${CMAKE_SOURCE_DIR}/shaders/recon_comp_body.glsl ${CMAKE_SOURCE_DIR}/shaders/itx_body.glsl
            ${CMAKE_SOURCE_DIR}/shaders/recon_fused_body.glsl ${CMAKE_SOURCE_DIR}/shaders/itx_split.glsl
    COMMENT "Compilation du shader ${s}.comp (T global)")
  list(APPEND SPV_HEADERS ${out})
endforeach()
# variante : T en mémoire globale (un morceau par workgroupe)
foreach(n 4160 8128)
  set(out ${CMAKE_BINARY_DIR}/test_shared_g${n}_64_spv.h)
  add_custom_command(
    OUTPUT ${out}
    COMMAND ${GLSLANG} -V --target-env vulkan1.1 -DTSIZE=${n} -DLSZ=64 -DGLOBAL_T=1 --vn test_shared_g${n}_64_spv
            -o ${out} ${CMAKE_SOURCE_DIR}/shaders/test_shared.comp
    DEPENDS ${CMAKE_SOURCE_DIR}/shaders/test_shared.comp
    COMMENT "Compilation du shader test_shared (global ${n})")
  list(APPEND SPV_HEADERS ${out})
endforeach()
# Test autonome de la mémoire partagée (variantes : taille de T x taille de workgroupe)
foreach(n 1024 1536 2048 2560 3072 3584 4160 8128)
  foreach(l 64)
    set(out ${CMAKE_BINARY_DIR}/test_shared_${n}_${l}_spv.h)
    add_custom_command(
      OUTPUT ${out}
      COMMAND ${GLSLANG} -V --target-env vulkan1.1 -DTSIZE=${n} -DLSZ=${l} --vn test_shared_${n}_${l}_spv
              -o ${out} ${CMAKE_SOURCE_DIR}/shaders/test_shared.comp
      DEPENDS ${CMAKE_SOURCE_DIR}/shaders/test_shared.comp
      COMMENT "Compilation du shader test_shared (${n}, ${l})")
    list(APPEND SPV_HEADERS ${out})
  endforeach()
endforeach()
add_custom_target(shaders DEPENDS ${SPV_HEADERS})

# --- Bibliothèque ------------------------------------------------------------
add_library(av1gpu STATIC src/vk.c src/ivf.c src/getbits.c src/av1_parse.c)
target_include_directories(av1gpu PUBLIC src ${CMAKE_BINARY_DIR})
target_link_libraries(av1gpu PUBLIC Vulkan::Vulkan)
add_dependencies(av1gpu shaders)

add_executable(test_shared tests/test_shared.c)
target_link_libraries(test_shared av1gpu)
add_executable(test_shared_g tests/test_shared_g.c)
target_link_libraries(test_shared_g av1gpu)

# --- Outil : analyse d'un fichier .ivf -------------------------------------------
add_executable(av1gpu-info src/main_info.c)
target_link_libraries(av1gpu-info av1gpu)

# --- Test bit-exact contre dav1d (optionnel) ----------------------------------
# cmake -DDAV1D_LIB=/chemin/dav1d/build/src/libdav1d.a ..
set(DAV1D_LIB "" CACHE FILEPATH "libdav1d.a (de préférence compilé avec -Denable_asm=true, plus rapide)")
if(DAV1D_LIB)
  find_package(Threads REQUIRED)
  # en-têtes de dav1d : <source>/include et <build>/include (version.h générée)
  get_filename_component(DAV1D_BUILD_DIR "${DAV1D_LIB}" DIRECTORY)   # build/src
  get_filename_component(DAV1D_BUILD_DIR "${DAV1D_BUILD_DIR}" DIRECTORY)
  get_filename_component(DAV1D_SRC_DIR "${DAV1D_BUILD_DIR}" DIRECTORY)
  set(DAV1D_INCLUDES ${DAV1D_SRC_DIR}/include ${DAV1D_BUILD_DIR}/include)

  # outil hybride : 1re passe de dav1d (patchée) sur le CPU
  add_executable(av1gpu-pass1 src/main_pass1.c src/av1_pass1.c)
  target_include_directories(av1gpu-pass1 PRIVATE ${DAV1D_INCLUDES} ${DAV1D_SRC_DIR} ${DAV1D_BUILD_DIR})
  target_link_libraries(av1gpu-pass1 av1gpu ${DAV1D_LIB} Threads::Threads m)

  add_executable(test_recon_itx tests/test_recon_itx.c src/av1_pass1.c)
  target_include_directories(test_recon_itx PRIVATE ${DAV1D_INCLUDES} ${DAV1D_SRC_DIR} ${DAV1D_BUILD_DIR})
  target_link_libraries(test_recon_itx av1gpu ${DAV1D_LIB} Threads::Threads m)

  add_executable(test_ipred tests/test_ipred.c src/av1_pass1.c)
  target_include_directories(test_ipred PRIVATE ${DAV1D_INCLUDES} ${DAV1D_SRC_DIR} ${DAV1D_BUILD_DIR})
  target_link_libraries(test_ipred av1gpu ${DAV1D_LIB} Threads::Threads m)

  # reconstruction d'une trame sur le GPU
  add_library(av1gpu_recon STATIC src/av1_recon.c src/av1_pass1.c)
  target_include_directories(av1gpu_recon PUBLIC ${DAV1D_INCLUDES} ${DAV1D_SRC_DIR} ${DAV1D_BUILD_DIR})
  target_link_libraries(av1gpu_recon PUBLIC av1gpu)
  # décodeur utilisable : bibliothèque (API av1gpu.h) et outil en ligne de commande
  add_library(av1gpu_dec STATIC src/av1gpu_dec.c)
  target_link_libraries(av1gpu_dec PUBLIC av1gpu_recon ${DAV1D_LIB} Threads::Threads m)
  add_executable(av1gpu-dec src/main_dec.c)
  target_link_libraries(av1gpu-dec av1gpu_dec)
  set_target_properties(av1gpu-dec PROPERTIES OUTPUT_NAME av1gpu)
  install(TARGETS av1gpu-dec RUNTIME DESTINATION bin)

  add_executable(test_recon tests/test_recon.c)
  target_link_libraries(test_recon av1gpu_recon ${DAV1D_LIB} Threads::Threads m)
  # fenêtre d'affichage (option -w) si SDL2 est installé
  find_package(PkgConfig QUIET)
  if(PkgConfig_FOUND)
    pkg_check_modules(SDL2 QUIET sdl2)
  endif()
  if(SDL2_FOUND)
    target_compile_definitions(test_recon PRIVATE AV1GPU_SDL)
    target_include_directories(test_recon PRIVATE ${SDL2_INCLUDE_DIRS})
    target_link_libraries(test_recon ${SDL2_LIBRARIES})
    message(STATUS "SDL2 trouvé : test_recon -w ouvre une fenêtre")
  else()
    message(STATUS "SDL2 absent : pas de fenêtre (-w)")
  endif()

  add_executable(test_itx tests/test_itx.c)
  target_link_libraries(test_itx av1gpu ${DAV1D_LIB} Threads::Threads m)

  add_executable(test_parse tests/test_parse.c)
  target_include_directories(test_parse PRIVATE ${DAV1D_INCLUDES})
  target_link_libraries(test_parse av1gpu ${DAV1D_LIB} Threads::Threads m)

  add_executable(test_msac tests/test_msac.c)
  target_link_libraries(test_msac av1gpu ${DAV1D_LIB} Threads::Threads m)

  add_executable(bench_msac tests/bench_msac.c)
  target_link_libraries(bench_msac av1gpu ${DAV1D_LIB} Threads::Threads m)

  enable_testing()
  add_test(NAME itx COMMAND test_itx)
  add_test(NAME msac COMMAND test_msac)
endif()
