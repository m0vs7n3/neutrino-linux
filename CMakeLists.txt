cmake_minimum_required(VERSION 3.20)
project(neutrino_linux LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Threads REQUIRED)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(neutrino_core STATIC
  src/fv51_weights.cpp
  src/kernels_cpu.cpp
  src/engine_cpu.cpp
)
target_include_directories(neutrino_core PUBLIC src)
target_compile_options(neutrino_core PRIVATE
  -O3 -mcpu=native -fno-math-errno -Wall -Wextra -Wno-unused-parameter
)
target_link_libraries(neutrino_core PUBLIC Threads::Threads m)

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
