# src/ik2/metal - saguaro-ik2-metal: Inkling-2-Mini on Apple Silicon with its own Metal kernels (kernels/ik2.metal,
# compiled at run time).  macOS only, its own project; it reuses engines/qfn/metal's mtl_rt (the Metal face).
#
#   cmake -S src/ik2/metal -B build/ik2-metal -G Ninja -DCMAKE_BUILD_TYPE=Release && ninja -C build/ik2-metal
cmake_minimum_required(VERSION 3.24)
project(saguaro_ik2_metal LANGUAGES C CXX OBJCXX)

if(NOT APPLE)
  message(FATAL_ERROR "src/ik2/metal builds on macOS only")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O2")
set(CMAKE_OBJCXX_FLAGS_RELEASE "-O2")

get_filename_component(SAGUARO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
set(QFN_METAL "${SAGUARO_ROOT}/engines/qfn/metal")

add_library(ik2_mtl_rt STATIC ${QFN_METAL}/src/mtl_rt.mm)
target_include_directories(ik2_mtl_rt PUBLIC ${QFN_METAL}/src)
target_compile_options(ik2_mtl_rt PRIVATE -fobjc-arc)
target_compile_definitions(ik2_mtl_rt PRIVATE SAGUARO_GGML_COMMON_DEFAULT="" SAGUARO_METAL_KERNELS_DEFAULT="")
target_link_libraries(ik2_mtl_rt PUBLIC "-framework Metal" "-framework Foundation")

add_library(ik2_metal_ops INTERFACE)
target_include_directories(ik2_metal_ops INTERFACE ${CMAKE_CURRENT_SOURCE_DIR} ${SAGUARO_ROOT}/tests)
target_compile_definitions(ik2_metal_ops INTERFACE IK2_METAL_KERNELS_DEFAULT="${CMAKE_CURRENT_SOURCE_DIR}/kernels")
target_link_libraries(ik2_metal_ops INTERFACE ik2_mtl_rt)

add_executable(saguaro-ik2-metal ik2_metal_main.cpp ${SAGUARO_ROOT}/src/spec/suffix_drafter.cpp)
target_include_directories(saguaro-ik2-metal PRIVATE ${SAGUARO_ROOT}/include)
target_link_libraries(saguaro-ik2-metal PRIVATE ik2_metal_ops)

enable_testing()
# each kernel against ik2_metal_ref.hpp on random inputs, and the whole engine (CPU ops vs Metal ops) on a synthetic
# inkling2_loop GGUF; both need a Metal GPU
add_executable(ik2_metal_kernels_test tests/ik2_metal_kernels_test.cpp)
target_link_libraries(ik2_metal_kernels_test PRIVATE ik2_metal_ops)
add_test(NAME ik2_metal_kernels_test COMMAND ik2_metal_kernels_test)
# the drafter's ops against ik2_metal_ref.hpp (IK2_DRAFT_TEST_MODEL / IK2_DRAFT_TEST_GGUF: the whole drafter too)
add_executable(ik2_metal_draft_test tests/ik2_metal_draft_test.cpp)
target_link_libraries(ik2_metal_draft_test PRIVATE ik2_metal_ops)
add_test(NAME ik2_metal_draft_test COMMAND ik2_metal_draft_test)
