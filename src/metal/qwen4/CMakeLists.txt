# saguaro-qwen4-metal: Qwen4 (qwen4exp) on Metal through libllama from its own llama.cpp build (newer than the shared
# ggml pin).  LLAMA_DIR: a llama.cpp checkout that has qwen4exp (59b716523 or later), built with -DGGML_METAL=ON in
# LLAMA_BUILD (default ${LLAMA_DIR}/build-metal).
cmake_minimum_required(VERSION 3.20)
project(saguaro_qwen4_metal CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(LLAMA_DIR "" CACHE PATH "llama.cpp checkout with qwen4exp")
set(LLAMA_BUILD "${LLAMA_DIR}/build-metal" CACHE PATH "its Metal build")
if(NOT EXISTS "${LLAMA_DIR}/include/llama.h")
  message(FATAL_ERROR "LLAMA_DIR=${LLAMA_DIR}: no include/llama.h")
endif()
add_executable(saguaro-qwen4-metal q4_metal.cpp)
target_include_directories(saguaro-qwen4-metal PRIVATE "${LLAMA_DIR}/include" "${LLAMA_DIR}/ggml/include")
target_link_directories(saguaro-qwen4-metal PRIVATE "${LLAMA_BUILD}/bin")
target_link_libraries(saguaro-qwen4-metal PRIVATE llama ggml ggml-base ggml-cpu)
target_compile_options(saguaro-qwen4-metal PRIVATE -Wall -Wno-deprecated-declarations)
set_target_properties(saguaro-qwen4-metal PROPERTIES BUILD_RPATH "${LLAMA_BUILD}/bin" INSTALL_RPATH "${LLAMA_BUILD}/bin")
# the saved conversations' host code on a CPU (no model): ./q4_saves_test
add_executable(q4_saves_test q4_saves_test.cpp)
target_compile_options(q4_saves_test PRIVATE -Wall)
