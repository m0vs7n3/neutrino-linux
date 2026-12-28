cmake_minimum_required(VERSION 3.20)
project(neutrino_linux LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Threads REQUIRED)
find_package(Vulkan REQUIRED)

# Native optimization flags differ between AArch64 (Apple M5 / Linux ARM) and x86_64.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
  set(NEUTRINO_ARCH_FLAGS -mcpu=native)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
  set(NEUTRINO_ARCH_FLAGS -march=native)
else()
  set(NEUTRINO_ARCH_FLAGS "")
endif()

set(SPV_DIR ${CMAKE_BINARY_DIR}/spv)
file(MAKE_DIRECTORY ${SPV_DIR})
set(SHADER_SRCS
  ${CMAKE_SOURCE_DIR}/src/shaders/matvec_nf4.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/matvec_nf5.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/matvec_nf3.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/matvec_hyb.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/g_attn_chunk.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/g_attn_prep.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/g_block_mg_rot.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/g_oproj_fused.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/g_attn_merge.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/g_block_attn_res.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/g_copy.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/g_eora_add.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/g_head_t0.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/g_head_t3.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/g_hyb_multi.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/g_kv_sconv_store.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/g_lora_b.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/g_matvec_nf3.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/g_matvec_nf4.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/g_matvec_nf5.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/g_message_gate_down.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/g_message_gate_up.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/g_o_h8q3.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/g_oproj_sconv.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/g_qkv_prep_heads.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/g_r51.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/g_reduce_sconv_resid.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/g_rel_bias.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/g_rmsnorm.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/g_router_scores.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/g_router_top8.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/g_swiglu_r51_dn.comp
)
set(SHADER_COMMON
  ${CMAKE_SOURCE_DIR}/src/shaders/common.glsl
  ${CMAKE_SOURCE_DIR}/src/shaders/load16.glsl)
set(SHADER_INCS)
foreach(sh ${SHADER_SRCS})
  get_filename_component(nm ${sh} NAME_WE)
  set(inc ${SPV_DIR}/${nm}.inc)
  add_custom_command(
    OUTPUT ${inc}
    COMMAND glslc --target-env=vulkan1.3 -O -mfmt=c ${sh} -o ${inc}
    DEPENDS ${sh} ${SHADER_COMMON}
    COMMENT "glslc ${nm}.comp -> ${nm}.inc")
  list(APPEND SHADER_INCS ${inc})
endforeach()
foreach(R 4 5 6 7 8)
  set(inc ${SPV_DIR}/matvec_hyb32_r${R}.inc)
  add_custom_command(
    OUTPUT ${inc}
    COMMAND glslc --target-env=vulkan1.3 -O -DHYB_R=${R} -mfmt=c ${CMAKE_SOURCE_DIR}/src/shaders/matvec_hyb32.comp -o ${inc}
    DEPENDS ${CMAKE_SOURCE_DIR}/src/shaders/matvec_hyb32.comp ${SHADER_COMMON}
    COMMENT "glslc matvec_hyb32.comp R=${R} -> matvec_hyb32_r${R}.inc")
  list(APPEND SHADER_INCS ${inc})
endforeach()
add_custom_target(neutrino_shaders DEPENDS ${SHADER_INCS})

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(neutrino_core STATIC
  src/fv51_weights.cpp
  src/kernels_cpu.cpp
  src/engine_cpu.cpp
  src/vulkan_backend.cpp
  ${SHADER_INCS}
)
add_dependencies(neutrino_core neutrino_shaders)
target_include_directories(neutrino_core PUBLIC src PRIVATE ${SPV_DIR})
target_compile_options(neutrino_core PRIVATE
  -O3 ${NEUTRINO_ARCH_FLAGS} -fno-math-errno -Wall -Wextra -Wno-unused-parameter
)
target_link_libraries(neutrino_core PUBLIC Threads::Threads m Vulkan::Vulkan)

add_library(neutrino_ffi SHARED
  src/ffi.cpp
)
target_compile_options(neutrino_ffi PRIVATE -O3 ${NEUTRINO_ARCH_FLAGS} -Wall -Wextra)
target_link_libraries(neutrino_ffi PRIVATE neutrino_core)

add_executable(test_kernels
  tests/test_kernels.cpp
)
target_compile_options(test_kernels PRIVATE -O3 ${NEUTRINO_ARCH_FLAGS} -Wall -Wextra)
target_link_libraries(test_kernels PRIVATE neutrino_core)

add_executable(neutrino_cpu
  src/main_cpu.cpp
)
target_compile_options(neutrino_cpu PRIVATE -O3 ${NEUTRINO_ARCH_FLAGS} -Wall -Wextra)
target_link_libraries(neutrino_cpu PRIVATE neutrino_core)

add_executable(test_vulkan
  tests/test_vulkan.cpp
)
target_compile_options(test_vulkan PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(test_vulkan PRIVATE neutrino_core)

add_executable(test_graph
  tests/test_graph.cpp
)
target_compile_options(test_graph PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(test_graph PRIVATE neutrino_core)

add_executable(bench_graph
  tests/bench_graph.cpp
)
target_compile_options(bench_graph PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(bench_graph PRIVATE neutrino_core)
