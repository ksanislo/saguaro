# NemoChonk (Mistral 5 Nano) family. N0.1: the reference fixtures every N0 kernel test reads.
add_library(nemochonk_ref INTERFACE)
target_include_directories(nemochonk_ref INTERFACE ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(nemochonk_ref INTERFACE maya_artifact)
target_compile_definitions(nemochonk_ref INTERFACE NEMOCHONK_FIXTURE_DIR="${PROJECT_BINARY_DIR}/nemochonk-fixtures")

# N0.7: the family's MoE library - the CPU core is the header nemochonk/moe/moe.hpp; moe_buffers.cpp is the
# device buffer plan (empty without a backend), moe_gpu.cu the kernels.  One target, as the plan binds.
# third_party/ggml: the block layouts and codebook grids (llama.cpp MIT) the core and the kernels read.
add_library(nemochonk_moe STATIC moe/moe_buffers.cpp)
target_include_directories(nemochonk_moe PUBLIC ${PROJECT_SOURCE_DIR}/models ${PROJECT_SOURCE_DIR}/third_party/ggml)
target_link_libraries(nemochonk_moe PUBLIC maya_warnings)
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  target_compile_definitions(nemochonk_moe PUBLIC NEMOCHONK_MOE_GPU=1)
  target_sources(nemochonk_moe PRIVATE moe/moe_gpu.cu)
  target_include_directories(nemochonk_moe PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(nemochonk_moe PRIVATE ${_maya_gpu_runtime_target})
endif()

# N0.3: the GDP kernel library - one API (kernels/gdp.hpp), one implementation per build: the CPU backend
# (kernels/gdp_cpu.cpp, what the parity tests run) or the CUDA/HIP single source (kernels/gdp.cu).
# N0.4 adds the chunked WY prefill (kernels/gdp_chunk.hpp) to the same target: gdp_chunk_cpu.cpp /
# gdp_chunk.cu on the same switch.  The backend macro tells the header's gdp_chunk_tile_max() (and the
# tests that read it) which tiers this build has - PUBLIC so a test reads the library's own answer.
# N0.5: the DSA library.  kernels/dsa.hpp holds the arithmetic (inline, host and device alike), kernels/dsa.cpp
# the host side; kernels/dsa.cu (the kernels over that same core) and kernels/dsa_launch.cu (the one file that
# spells the launch syntax) join the one target only with a backend on, so a tree with no toolkit builds the
# family, its CPU test and the device test unchanged.  N0.6 adds the MQA library the same way (kernels/mqa.hpp's
# core, kernels/mqa.cpp the host side, kernels/mqa.cu + kernels/mqa_launch.cu the device half).
set(NEMOCHONK_KERNELS_HOST kernels/dsa.cpp kernels/mqa.cpp)
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  set(NEMOCHONK_KERNELS_SRC kernels/gdp.cu kernels/gdp_chunk.cu
                            kernels/dsa.cu kernels/dsa_launch.cu
                            kernels/mqa.cu kernels/mqa_launch.cu)
  list(APPEND NEMOCHONK_KERNELS_SRC ${NEMOCHONK_KERNELS_HOST})
else()
  set(NEMOCHONK_KERNELS_SRC kernels/gdp_cpu.cpp kernels/gdp_chunk_cpu.cpp ${NEMOCHONK_KERNELS_HOST})
endif()
if(MAYA_ENABLE_HIP)   # (cmake/hip_backend.cmake's .cu -> HIP glob covers src/ bench/ tests/ only; the family's
  set_source_files_properties(kernels/gdp.cu kernels/gdp_chunk.cu    # sources name their own language, and
                              kernels/dsa.cu kernels/dsa_launch.cu   # maya_hip_runtime - what the GPU runtime
                              kernels/mqa.cu kernels/mqa_launch.cu   # target resolves to on HIP - brings the
                              PROPERTIES LANGUAGE HIP)               # compat cuda_runtime.h and the HIP runtime)
endif()
add_library(nemochonk_kernels STATIC ${NEMOCHONK_KERNELS_SRC})
target_include_directories(nemochonk_kernels PUBLIC ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(nemochonk_kernels PUBLIC maya_warnings)
if(MAYA_ENABLE_CUDA)
  target_compile_definitions(nemochonk_kernels PUBLIC NEMOCHONK_BACKEND_CUDA=1)
elseif(MAYA_ENABLE_HIP)
  target_compile_definitions(nemochonk_kernels PUBLIC NEMOCHONK_BACKEND_HIP=1)
else()
  target_compile_definitions(nemochonk_kernels PUBLIC NEMOCHONK_BACKEND_CPU=1)
endif()
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)   # cudart, or HIP's runtime + hip_compat's cuda_runtime.h
  target_link_libraries(nemochonk_kernels PRIVATE ${_maya_gpu_runtime_target})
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
    add_executable(nemochonk_gdp_fixture_test tests/gdp_fixture_test.cpp)
    target_link_libraries(nemochonk_gdp_fixture_test PRIVATE nemochonk_ref nemochonk_kernels)
    if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
      target_link_libraries(nemochonk_gdp_fixture_test PRIVATE ${_maya_gpu_runtime_target})
    endif()
    add_test(NAME nemochonk_gdp_fixture_test COMMAND nemochonk_gdp_fixture_test)
    set_tests_properties(nemochonk_gdp_fixture_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures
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
    target_link_libraries(nemochonk_dsa_test PRIVATE nemochonk_kernels nemochonk_ref)
    add_test(NAME nemochonk_dsa_test COMMAND nemochonk_dsa_test)
    set_tests_properties(nemochonk_dsa_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk)
    # N0.6: the MQA test reads the same fixtures (the DSA blocks' q / K / V / picks / kqv seams) and the
    # synthetic half - the nano geometry, the split-K merges, the ubatch > 64 rows - needs none
    add_executable(nemochonk_mqa_test tests/mqa_test.cpp)
    target_link_libraries(nemochonk_mqa_test PRIVATE nemochonk_kernels nemochonk_ref)
    add_test(NAME nemochonk_mqa_test COMMAND nemochonk_mqa_test)
    set_tests_properties(nemochonk_mqa_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk)
    # N0.7: the MoE library's CPU parity test against the tiny goldens
    add_executable(nemochonk_moe_parity_test tests/moe_parity_test.cpp)
    target_link_libraries(nemochonk_moe_parity_test PRIVATE nemochonk_moe nemochonk_ref maya_warnings)
    add_test(NAME nemochonk_moe_parity_test COMMAND nemochonk_moe_parity_test)
    set_tests_properties(nemochonk_moe_parity_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk)
    # N0.7: the buffer plan on gpu::fake - the compat shim first, the plan's source compiled in (the ds4
    # lane-test pattern): no kernel runs off card, the copies and the plan are what this proves
    add_executable(nemochonk_moe_fake_test tests/moe_fake_test.cpp moe/moe_buffers.cpp)
    target_compile_definitions(nemochonk_moe_fake_test PRIVATE NEMOCHONK_MOE_GPU=1)
    target_include_directories(nemochonk_moe_fake_test PRIVATE ${PROJECT_SOURCE_DIR}/src/gpu/fake/compat
                                                               ${PROJECT_SOURCE_DIR}/src/gpu/fake)
    target_link_libraries(nemochonk_moe_fake_test PRIVATE maya_gpu_fake nemochonk_ref maya_warnings)
    add_test(NAME nemochonk_moe_fake_test COMMAND nemochonk_moe_fake_test)
    set_tests_properties(nemochonk_moe_fake_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk)
    # N0.7: the quantised rows (Q2_K / IQ3_S / MXFP4 / Q8_0) against the pinned ggml's own (no fixtures)
    if(TARGET ggml-cpu)
      add_executable(nemochonk_moe_ggml_test tests/moe_ggml_test.cpp)
      target_link_libraries(nemochonk_moe_ggml_test PRIVATE nemochonk_moe nemochonk_ref ggml-cpu ggml-base maya_warnings)
      add_test(NAME nemochonk_moe_ggml_test COMMAND nemochonk_moe_ggml_test)
      set_tests_properties(nemochonk_moe_ggml_test PROPERTIES LABELS nemochonk)
    endif()
  else()
    message(WARNING "nemochonk: python3 not found - nemochonk_fixtures, nemochonk_ref_test, nemochonk_gdp_fixture_test, nemochonk_gdp_chunk_fixture_test, nemochonk_dsa_test, nemochonk_mqa_test, nemochonk_moe_parity_test and nemochonk_moe_fake_test are NOT registered")
  endif()
  # N0.5: the device kernels' bodies on the CPU (their own subdirectory: it compiles kernels/dsa.cu as C++)
  add_subdirectory(tests/device)
endif()