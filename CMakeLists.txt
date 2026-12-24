cmake_minimum_required(VERSION 3.20)
project(neutrino_linux LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Threads REQUIRED)
find_package(Vulkan REQUIRED)

set(SPV_DIR ${CMAKE_BINARY_DIR}/spv)
file(MAKE_DIRECTORY ${SPV_DIR})
set(SHADER_SRCS
  ${CMAKE_SOURCE_DIR}/src/shaders/matvec_nf4.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/matvec_nf5.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/matvec_nf3.comp
  ${CMAKE_SOURCE_DIR}/src/shaders/matvec_hyb.comp
)
set(SHADER_INCS)
foreach(sh ${SHADER_SRCS})
  get_filename_component(nm ${sh} NAME_WE)
  set(inc ${SPV_DIR}/${nm}.inc)
  add_custom_command(
    OUTPUT ${inc}
    COMMAND glslc --target-env=vulkan1.3 -O -mfmt=c ${sh} -o ${inc}
    DEPENDS ${sh}
    COMMENT "glslc ${nm}.comp -> ${nm}.inc")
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
  -O3 -mcpu=native -fno-math-errno -Wall -Wextra -Wno-unused-parameter
)
target_link_libraries(neutrino_core PUBLIC Threads::Threads m Vulkan::Vulkan)

add_library(neutrino_ffi SHARED
  src/ffi.cpp
)
target_compile_options(neutrino_ffi PRIVATE -O3 -mcpu=native -Wall -Wextra)
target_link_libraries(neutrino_ffi PRIVATE neutrino_core)

add_executable(test_kernels
  tests/test_kernels.cpp
)
target_compile_options(test_kernels PRIVATE -O3 -mcpu=native -Wall -Wextra)
target_link_libraries(test_kernels PRIVATE neutrino_core)

add_executable(neutrino_cpu
  src/main_cpu.cpp
)
target_compile_options(neutrino_cpu PRIVATE -O3 -mcpu=native -Wall -Wextra)
target_link_libraries(neutrino_cpu PRIVATE neutrino_core)

add_executable(test_vulkan
  tests/test_vulkan.cpp
)
target_compile_options(test_vulkan PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(test_vulkan PRIVATE neutrino_core)
