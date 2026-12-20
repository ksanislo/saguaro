# NemoChonk (Mistral 5 Nano) family. N0.1: the reference fixtures every N0 kernel test reads.
add_library(nemochonk_ref INTERFACE)
target_include_directories(nemochonk_ref INTERFACE ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(nemochonk_ref INTERFACE maya_artifact)
target_compile_definitions(nemochonk_ref INTERFACE NEMOCHONK_FIXTURE_DIR="${PROJECT_BINARY_DIR}/nemochonk-fixtures")

# N0.2: the loader + describe() + --describe CLI. The library is the header under loader/ (reachable
# through nemochonk_ref's include path, like ref/fixture.hpp); this is the family's one executable.
add_executable(nemochonk_describe loader/describe_main.cpp)
target_link_libraries(nemochonk_describe PRIVATE nemochonk_ref)
# N0.3 + N0.4 + N0.5 + N0.9: the family's kernel library - one API per component (kernels/gdp.hpp's GDP step,
# kernels/gdp_chunk.hpp's chunked WY prefill; kernels/dsa.hpp's DSA indexer; kernels/mm.hpp's matmuls,
# squared-ReLU dense FFN and FP32 head logits; kernels/hc.hpp's wide residual read / write), one
# implementation per build: the CPU backends (kernels/*_cpu.cpp, what the parity tests run) or the CUDA/HIP
# single sources (kernels/*.cu). The backend macro tells the header's gdp_chunk_tile_max() (and the tests
# that read it) which tiers this build has - PUBLIC so a test reads the library's own answer.
# DSA keeps its arithmetic inline in kernels/dsa.hpp (host and device alike) and its host side in
# kernels/dsa.cpp on every build; kernels/dsa.cu (the kernels over that core) and kernels/dsa_launch.cu (the
# one file that spells the launch syntax) join only with a backend on.  N0.6 adds the MQA library the same
# way (kernels/mqa.hpp's core, kernels/mqa.cpp the host side, kernels/mqa.cu + kernels/mqa_launch.cu the
# device half).
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  set(NEMOCHONK_KERNELS_GPU_SRC kernels/gdp.cu kernels/gdp_chunk.cu kernels/mm.cu kernels/hc.cu
                                kernels/dsa.cu kernels/dsa_launch.cu kernels/mqa.cu kernels/mqa_launch.cu)
  set(NEMOCHONK_KERNELS_SRC ${NEMOCHONK_KERNELS_GPU_SRC} kernels/dsa.cpp kernels/mqa.cpp)
else()
  set(NEMOCHONK_KERNELS_SRC kernels/gdp_cpu.cpp kernels/gdp_chunk_cpu.cpp kernels/mm_cpu.cpp kernels/hc_cpu.cpp
                            kernels/dsa.cpp kernels/mqa.cpp)
endif()
add_library(nemochonk_kernels STATIC ${NEMOCHONK_KERNELS_SRC})
target_include_directories(nemochonk_kernels PUBLIC ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(nemochonk_kernels PRIVATE maya_warnings)
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)   # cudart, or HIP's runtime + hip_compat's cuda_runtime.h
  target_link_libraries(nemochonk_kernels PRIVATE ${_maya_gpu_runtime_target})
endif()
if(MAYA_ENABLE_CUDA)
  target_compile_definitions(nemochonk_kernels PUBLIC NEMOCHONK_BACKEND_CUDA=1)
elseif(MAYA_ENABLE_HIP)
  target_compile_definitions(nemochonk_kernels PUBLIC NEMOCHONK_BACKEND_HIP=1)
  # the root's HIP GLOB covers src/ bench/ tests/ only; the family's sources name their own language, and
  # maya_hip_runtime brings the compat cuda_runtime.h (-include) and the HIP runtime
  set_source_files_properties(${NEMOCHONK_KERNELS_GPU_SRC} PROPERTIES LANGUAGE HIP)
  target_link_libraries(nemochonk_kernels PRIVATE maya_hip_runtime)
else()
  target_compile_definitions(nemochonk_kernels PUBLIC NEMOCHONK_BACKEND_CPU=1)
endif()

if(MAYA_BUILD_TESTS)
  # N0.3's kernel tests: the synthetic ones (rollback by update count, the rows dimension, the element
  # ops) need no fixtures; the golden-parity ones read the tiny goldens like nemochonk_ref_test does.
  add_executable(nemochonk_gdp_test tests/gdp_test.cpp)
  target_link_libraries(nemochonk_gdp_test PRIVATE nemochonk_kernels)
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
    target_link_libraries(nemochonk_gdp_test PRIVATE ${_maya_gpu_runtime_target})
  endif()
  add_test(NAME nemochonk_gdp_test COMMAND nemochonk_gdp_test)
  set_tests_properties(nemochonk_gdp_test PROPERTIES LABELS nemochonk)
  # N0.9's kernel tests: the synthetic ones (the rounding's tie / idempotence rules, the rows
  # dimension, the no-op contracts) need no fixtures; the golden-parity one walks the tiny model's
  # trunk with the library's own kernels and reads the tiny goldens like nemochonk_ref_test does.
  add_executable(nemochonk_dense_test tests/dense_test.cpp)
  target_link_libraries(nemochonk_dense_test PRIVATE nemochonk_kernels)
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
    target_link_libraries(nemochonk_dense_test PRIVATE ${_maya_gpu_runtime_target})
  endif()
  add_test(NAME nemochonk_dense_test COMMAND nemochonk_dense_test)
  set_tests_properties(nemochonk_dense_test PROPERTIES LABELS nemochonk)

  # N0.4's chunked WY prefill tests: the parity one (vs the step kernel, the f64 recurrence, the rows
  # dimension and the chunk boundaries) needs no fixtures; the gate one pins the dispatch rules alone
  # (no device); the fixture one walks the tiny goldens' GDP blocks through the chunk prefill.
  add_executable(nemochonk_gdp_chunk_test tests/gdp_chunk_test.cpp)
  target_link_libraries(nemochonk_gdp_chunk_test PRIVATE nemochonk_kernels)
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
    target_link_libraries(nemochonk_gdp_chunk_test PRIVATE ${_maya_gpu_runtime_target})
  endif()
  add_test(NAME nemochonk_gdp_chunk_test COMMAND nemochonk_gdp_chunk_test)
  set_tests_properties(nemochonk_gdp_chunk_test PROPERTIES LABELS nemochonk)

  add_executable(nemochonk_gdp_chunk_gate_test tests/gdp_chunk_gate_test.cpp)
  target_link_libraries(nemochonk_gdp_chunk_gate_test PRIVATE nemochonk_kernels)
  add_test(NAME nemochonk_gdp_chunk_gate_test COMMAND nemochonk_gdp_chunk_gate_test)
  set_tests_properties(nemochonk_gdp_chunk_gate_test PROPERTIES LABELS nemochonk)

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
    # N0.2: the loader's C++ test and the CLI's Python test (the CLI path is passed in; the test writes its
    # own tiny + nano-metadata GGUFs, so it needs no fixtures)
    add_executable(nemochonk_loader_test tests/loader_test.cpp)
    target_link_libraries(nemochonk_loader_test PRIVATE nemochonk_ref)
    add_test(NAME nemochonk_loader_test COMMAND nemochonk_loader_test)
    set_tests_properties(nemochonk_loader_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk)
    add_test(NAME nemochonk_loader_py
             COMMAND ${MAYA_PYTHON3} ${PROJECT_SOURCE_DIR}/tools/nemochonk/test_loader.py
                     --describe-bin $<TARGET_FILE:nemochonk_describe>)
    set_tests_properties(nemochonk_loader_py PROPERTIES LABELS nemochonk)

    add_executable(nemochonk_gdp_fixture_test tests/gdp_fixture_test.cpp)
    target_link_libraries(nemochonk_gdp_fixture_test PRIVATE nemochonk_ref nemochonk_kernels)
    if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
      target_link_libraries(nemochonk_gdp_fixture_test PRIVATE ${_maya_gpu_runtime_target})
    endif()
    add_test(NAME nemochonk_gdp_fixture_test COMMAND nemochonk_gdp_fixture_test)
    set_tests_properties(nemochonk_gdp_fixture_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures
                     LABELS nemochonk)
    add_executable(nemochonk_dense_fixture_test tests/dense_fixture_test.cpp)
    target_link_libraries(nemochonk_dense_fixture_test PRIVATE nemochonk_ref nemochonk_kernels)
    if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
      target_link_libraries(nemochonk_dense_fixture_test PRIVATE ${_maya_gpu_runtime_target})
    endif()
    add_test(NAME nemochonk_dense_fixture_test COMMAND nemochonk_dense_fixture_test)
    set_tests_properties(nemochonk_dense_fixture_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures
                     LABELS nemochonk)

    add_executable(nemochonk_gdp_chunk_fixture_test tests/gdp_chunk_fixture_test.cpp)
    target_link_libraries(nemochonk_gdp_chunk_fixture_test PRIVATE nemochonk_ref nemochonk_kernels)
    if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
      target_link_libraries(nemochonk_gdp_chunk_fixture_test PRIVATE ${_maya_gpu_runtime_target})
    endif()
    add_test(NAME nemochonk_gdp_chunk_fixture_test COMMAND nemochonk_gdp_chunk_fixture_test)
    set_tests_properties(nemochonk_gdp_chunk_fixture_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures
                     LABELS nemochonk)

    # N0.5: the DSA test reads the same fixtures (llama.cpp's indexer seams) and the synthetic half needs none
    add_executable(nemochonk_dsa_test tests/dsa_index_test.cpp)
    target_link_libraries(nemochonk_dsa_test PRIVATE nemochonk_kernels nemochonk_ref maya_warnings)
    add_test(NAME nemochonk_dsa_test COMMAND nemochonk_dsa_test)
    set_tests_properties(nemochonk_dsa_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk)
    # N0.6: the MQA test reads the same fixtures (the DSA blocks' q / K / V / picks / kqv seams) and the
    # synthetic half - the nano geometry, the split-K merges, the ubatch > 64 rows - needs none
    add_executable(nemochonk_mqa_test tests/mqa_test.cpp)
    target_link_libraries(nemochonk_mqa_test PRIVATE nemochonk_kernels nemochonk_ref)
    add_test(NAME nemochonk_mqa_test COMMAND nemochonk_mqa_test)
    set_tests_properties(nemochonk_mqa_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk)
  else()
    message(WARNING "nemochonk: python3 not found - nemochonk_fixtures, nemochonk_ref_test, "
                    "nemochonk_loader_test, nemochonk_loader_py, nemochonk_gdp_fixture_test, "
                    "nemochonk_dense_fixture_test, nemochonk_gdp_chunk_fixture_test, nemochonk_dsa_test "
                    "and nemochonk_mqa_test are NOT registered")
  endif()
  # N0.5: the device kernels' bodies on the CPU (their own subdirectory: it compiles kernels/dsa.cu as C++)
  add_subdirectory(tests/device)
endif()
