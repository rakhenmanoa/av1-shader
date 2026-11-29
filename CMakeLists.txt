cmake_minimum_required(VERSION 3.16)
project(av1gpu C)

set(CMAKE_C_STANDARD 11)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra -Wno-unused-parameter)

find_package(Vulkan REQUIRED)
find_program(GLSLANG glslangValidator REQUIRED)

# --- Shaders GLSL -> SPIR-V embarqué dans un en-tête C -----------------------
set(SHADERS itx)
set(SPV_HEADERS)
foreach(s ${SHADERS})
  set(out ${CMAKE_BINARY_DIR}/${s}_spv.h)
  add_custom_command(
    OUTPUT ${out}
    COMMAND ${GLSLANG} -V --target-env vulkan1.1 --vn ${s}_spv
            -o ${out} ${CMAKE_SOURCE_DIR}/shaders/${s}.comp
    DEPENDS ${CMAKE_SOURCE_DIR}/shaders/${s}.comp ${CMAKE_SOURCE_DIR}/shaders/itx_1d.glsl
    COMMENT "Compilation du shader ${s}.comp")
  list(APPEND SPV_HEADERS ${out})
endforeach()
add_custom_target(shaders DEPENDS ${SPV_HEADERS})

# --- Bibliothèque ------------------------------------------------------------
add_library(av1gpu STATIC src/vk.c src/obu.c)
target_include_directories(av1gpu PUBLIC src ${CMAKE_BINARY_DIR})
target_link_libraries(av1gpu PUBLIC Vulkan::Vulkan)
add_dependencies(av1gpu shaders)

# --- Outil : analyse d'un fichier .ivf -------------------------------------------
add_executable(av1gpu-info src/main_info.c)
target_link_libraries(av1gpu-info av1gpu)

# --- Test bit-exact contre dav1d (optionnel) ----------------------------------
# cmake -DDAV1D_LIB=/chemin/dav1d/build/src/libdav1d.a ..
set(DAV1D_LIB "" CACHE FILEPATH "libdav1d.a compilé avec -Denable_asm=false")
if(DAV1D_LIB)
  find_package(Threads REQUIRED)
  add_executable(test_itx tests/test_itx.c)
  target_link_libraries(test_itx av1gpu ${DAV1D_LIB} Threads::Threads m)
  enable_testing()
  add_test(NAME itx COMMAND test_itx)
endif()
