# NemoChonk (Mistral 5 Nano) family. N0.1: the reference fixtures every N0 kernel test reads.
add_library(nemochonk_ref INTERFACE)
target_include_directories(nemochonk_ref INTERFACE ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(nemochonk_ref INTERFACE maya_artifact)
target_compile_definitions(nemochonk_ref INTERFACE NEMOCHONK_FIXTURE_DIR="${PROJECT_BINARY_DIR}/nemochonk-fixtures")

# N0.5: the DSA library.  kernels/dsa.hpp holds the arithmetic (inline, host and device alike), kernels/dsa.cpp
# the host side; kernels/dsa.cu (the kernels over that same core) and kernels/dsa_launch.cu (the one file that
# spells the launch syntax) join the one target only with a backend on, so a tree with no toolkit builds the
# family, its CPU test and the device test unchanged.  N0.6 adds the MQA library the same way (kernels/mqa.hpp's
# core, kernels/mqa.cpp the host side, kernels/mqa.cu + kernels/mqa_launch.cu the device half).
set(NEMOCHONK_DSA_SOURCES kernels/dsa.cpp kernels/mqa.cpp)
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  list(APPEND NEMOCHONK_DSA_SOURCES kernels/dsa.cu kernels/dsa_launch.cu kernels/mqa.cu kernels/mqa_launch.cu)
endif()
if(MAYA_ENABLE_HIP)   # (cmake/hip_backend.cmake's .cu -> HIP glob covers src/ bench/ tests/ only)
  set_source_files_properties(kernels/dsa.cu kernels/dsa_launch.cu kernels/mqa.cu kernels/mqa_launch.cu
                              PROPERTIES LANGUAGE HIP)
endif()
add_library(nemochonk_kernels STATIC ${NEMOCHONK_DSA_SOURCES})
target_include_directories(nemochonk_kernels PUBLIC ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(nemochonk_kernels PUBLIC maya_warnings)
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)   # cudart, or HIP's runtime + hip_compat's cuda_runtime.h
  target_link_libraries(nemochonk_kernels PRIVATE ${_maya_gpu_runtime_target})
endif()

if(MAYA_BUILD_TESTS)
  find_program(MAYA_PYTHON3 python3)
  if(MAYA_PYTHON3)
    # the tiny GGUFs (sha256-checked) + the goldens = committed llama.cpp seams + ref.py, in the build dir
    add_test(NAME nemochonk_fixtures
             COMMAND ${MAYA_PYTHON3} ${PROJECT_SOURCE_DIR}/tools/nemochonk/goldens.py check
                     --out ${PROJECT_BINARY_DIR}/nemochonk-fixtures)
    set_tests_properties(nemochonk_fixtures PROPERTIES FIXTURES_SETUP nemochonk_fixtures LABELS nemochonk)
    add_executable(nemochonk_ref_test tests/ref_fixture_test.cpp)
    target_link_libraries(nemochonk_ref_test PRIVATE nemochonk_ref)
    add_test(NAME nemochonk_ref_test COMMAND nemochonk_ref_test)
    set_tests_properties(nemochonk_ref_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk)
    # N0.5: the DSA test reads the same fixtures (llama.cpp's indexer seams) and the synthetic half needs none
    add_executable(nemochonk_dsa_test tests/dsa_index_test.cpp)
    target_link_libraries(nemochonk_dsa_test PRIVATE nemochonk_kernels nemochonk_ref)
    add_test(NAME nemochonk_dsa_test COMMAND nemochonk_dsa_test)
    set_tests_properties(nemochonk_dsa_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk)
    # N0.6: the MQA test reads the same fixtures (the DSA blocks' q / K / V / picks / kqv seams) and the
    # synthetic half - the nano geometry, the split-K merges, the ubatch > 64 rows - needs none
    add_executable(nemochonk_mqa_test tests/mqa_test.cpp)
    target_link_libraries(nemochonk_mqa_test PRIVATE nemochonk_kernels nemochonk_ref)
    add_test(NAME nemochonk_mqa_test COMMAND nemochonk_mqa_test)
    set_tests_properties(nemochonk_mqa_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk)
  else()
    message(WARNING "nemochonk: python3 not found - nemochonk_fixtures, nemochonk_ref_test and nemochonk_dsa_test are NOT registered")
  endif()
  # N0.5: the device kernels' bodies on the CPU (their own subdirectory: it compiles kernels/dsa.cu as C++)
  add_subdirectory(tests/device)
endif()
