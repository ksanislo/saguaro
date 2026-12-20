# Muse Glimmer family. GL0.1: the reference fixtures every GL0 kernel test reads.
add_library(glimmer_ref INTERFACE)
target_include_directories(glimmer_ref INTERFACE ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(glimmer_ref INTERFACE maya_artifact)
target_compile_definitions(glimmer_ref INTERFACE GLIMMER_FIXTURE_DIR="${PROJECT_BINARY_DIR}/glimmer-fixtures")

# GL0.4: the dense linear layers and norms - one API (kernels/linear.hpp), one implementation per build: the
# CPU backend (kernels/linear_cpu.cpp, the backend every test in this job runs) or the CUDA / HIP single
# source (kernels/linear.cu).  Both run the same per-element body (kernels/linear_body.inc).
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  set(GLIMMER_KERNELS_SRC kernels/linear.cu)
else()
  set(GLIMMER_KERNELS_SRC kernels/linear_cpu.cpp)
endif()
add_library(glimmer_linear ${GLIMMER_KERNELS_SRC})
target_include_directories(glimmer_linear PUBLIC ${PROJECT_SOURCE_DIR}/models)
# maya_artifact is the INTERFACE target that carries include/, which linear_body.inc reaches for the fp16
# conversions; maya_warnings is the family library's only other link, as nemochonk's is.
target_link_libraries(glimmer_linear PUBLIC maya_artifact)
target_link_libraries(glimmer_linear PRIVATE maya_warnings)
if(MAYA_ENABLE_HIP)
  # the root's HIP GLOB covers src/ bench/ tests/ only; the family's source names its own language
  set_source_files_properties(kernels/linear.cu PROPERTIES LANGUAGE HIP)
  target_link_libraries(glimmer_linear PRIVATE maya_hip_runtime)
endif()

# GL0.5: the output head - one API (kernels/head.hpp: the GEMV over the vocab with the logit scale +
# tanh softcap epilogue fused, into the runtime's LogitsWindow layout, vocab rows split for TP), one
# implementation per build: the CPU backend (kernels/head_cpu.cpp) or the CUDA / HIP single source
# (kernels/head.cu).  Both run the same body (kernels/linear_body.inc - the GEMV dot and the
# epilogue live there).
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  set(GLIMMER_HEAD_SRC kernels/head.cu)
else()
  set(GLIMMER_HEAD_SRC kernels/head_cpu.cpp)
endif()
add_library(glimmer_head ${GLIMMER_HEAD_SRC})
target_include_directories(glimmer_head PUBLIC ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(glimmer_head PUBLIC maya_artifact)
target_link_libraries(glimmer_head PRIVATE maya_warnings)
if(MAYA_ENABLE_HIP)
  set_source_files_properties(kernels/head.cu PROPERTIES LANGUAGE HIP)
  target_link_libraries(glimmer_head PRIVATE maya_hip_runtime)
endif()

# GL0.7: the DFlash-2 drafter - one API (kernels/dflash2.hpp), one implementation per build: the CPU
# backend (kernels/dflash2_cpu.cpp, the backend every test in this job runs) or the CUDA / HIP single
# source (kernels/dflash2.cu - nvcc sm_75+ and hipcc wave32).  Both run the same body
# (kernels/dflash2_body.inc), down to the shared scratch plan, and the selection is the same as
# glimmer_linear's and glimmer_head's.
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  set(GLIMMER_DFLASH2_SRC kernels/dflash2.cu)
else()
  set(GLIMMER_DFLASH2_SRC kernels/dflash2_cpu.cpp)
endif()
add_library(glimmer_dflash2 ${GLIMMER_DFLASH2_SRC})
target_include_directories(glimmer_dflash2 PUBLIC ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(glimmer_dflash2 PUBLIC glimmer_linear glimmer_head maya_artifact)
target_link_libraries(glimmer_dflash2 PRIVATE maya_warnings)
if(MAYA_ENABLE_HIP)
  # the root's HIP GLOB covers src/ bench/ tests/ only; the family's source names its own language
  set_source_files_properties(kernels/dflash2.cu PROPERTIES LANGUAGE HIP)
  target_link_libraries(glimmer_dflash2 PRIVATE maya_hip_runtime)
endif()

if(MAYA_BUILD_TESTS)
  # GL0.4's kernel tests: the synthetic ones need no fixtures, the golden-parity one reads the tiny goldens
  add_executable(glimmer_linear_test tests/linear_test.cpp)
  target_link_libraries(glimmer_linear_test PRIVATE glimmer_linear)
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
    target_link_libraries(glimmer_linear_test PRIVATE ${_maya_gpu_runtime_target})
  endif()
  add_test(NAME glimmer_linear_test COMMAND glimmer_linear_test)
  set_tests_properties(glimmer_linear_test PROPERTIES LABELS glimmer)

  # GL0.5's kernel tests: the synthetic ones (incl. the runtime's sampler over the head's window) need
  # no fixtures; the golden-parity one reads the tiny goldens
  add_executable(glimmer_head_test tests/head_test.cpp)
  target_link_libraries(glimmer_head_test PRIVATE glimmer_head glimmer_linear maya_sample)
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
    target_link_libraries(glimmer_head_test PRIVATE ${_maya_gpu_runtime_target})
  endif()
  add_test(NAME glimmer_head_test COMMAND glimmer_head_test)
  set_tests_properties(glimmer_head_test PROPERTIES LABELS glimmer)

  # GL0.7's synthetic test: the gate, the load-time widening, the entries against plainly-written
  # references, and a full draft round over small random weights (no fixtures - the golden parity
  # comes with the job's steps 2-4)
  add_executable(glimmer_dflash2_test tests/dflash2_test.cpp)
  target_link_libraries(glimmer_dflash2_test PRIVATE glimmer_dflash2)
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
    target_link_libraries(glimmer_dflash2_test PRIVATE ${_maya_gpu_runtime_target})
  endif()
  add_test(NAME glimmer_dflash2_test COMMAND glimmer_dflash2_test)
  set_tests_properties(glimmer_dflash2_test PROPERTIES LABELS glimmer)

  find_program(MAYA_PYTHON3 python3)
  if(MAYA_PYTHON3)
    # the tiny GGUFs (sha256-checked) + the 2-block slice + the goldens = committed llama.cpp seams +
    # ref.py, in the build dir
    add_test(NAME glimmer_fixtures
             COMMAND ${MAYA_PYTHON3} ${PROJECT_SOURCE_DIR}/tools/glimmer/goldens.py check
                     --out ${PROJECT_BINARY_DIR}/glimmer-fixtures)
    set_tests_properties(glimmer_fixtures PROPERTIES FIXTURES_SETUP glimmer_fixtures LABELS glimmer)
    add_executable(glimmer_ref_test tests/ref_fixture_test.cpp)
    target_link_libraries(glimmer_ref_test PRIVATE glimmer_ref)
    add_test(NAME glimmer_ref_test COMMAND glimmer_ref_test)
    set_tests_properties(glimmer_ref_test PROPERTIES FIXTURES_REQUIRED glimmer_fixtures LABELS glimmer)
    # GL0.4's golden parity: the linear layers' seams on the tiny model and the 2-block slice
    add_executable(glimmer_linear_fixture_test tests/linear_fixture_test.cpp)
    target_link_libraries(glimmer_linear_fixture_test PRIVATE glimmer_ref glimmer_linear)
    if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
      target_link_libraries(glimmer_linear_fixture_test PRIVATE ${_maya_gpu_runtime_target})
    endif()
    add_test(NAME glimmer_linear_fixture_test COMMAND glimmer_linear_fixture_test)
    set_tests_properties(glimmer_linear_fixture_test PROPERTIES FIXTURES_REQUIRED glimmer_fixtures
                     LABELS glimmer)
    # GL0.5's golden parity: the head's seams (logits_head / logits_scaled / logits) on the tiny model
    # and the 2-block slice, the split bitwise and the sampler's picks
    add_executable(glimmer_head_fixture_test tests/head_fixture_test.cpp)
    target_link_libraries(glimmer_head_fixture_test PRIVATE glimmer_ref glimmer_head glimmer_linear
                     maya_sample)
    if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
      target_link_libraries(glimmer_head_fixture_test PRIVATE ${_maya_gpu_runtime_target})
    endif()
    add_test(NAME glimmer_head_fixture_test COMMAND glimmer_head_fixture_test)
    set_tests_properties(glimmer_head_fixture_test PROPERTIES FIXTURES_REQUIRED glimmer_fixtures
                         LABELS glimmer)
    # GL0.7's golden parity: the drafter against the committed tiny-dflash goldens - the final norm,
    # the head's window, the proposed block, the probabilities from the lattice's walk, and the
    # shared head's TP2 / TP4 split
    add_executable(glimmer_dflash2_fixture_test tests/dflash2_fixture_test.cpp)
    target_link_libraries(glimmer_dflash2_fixture_test PRIVATE glimmer_ref glimmer_dflash2)
    if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
      target_link_libraries(glimmer_dflash2_fixture_test PRIVATE ${_maya_gpu_runtime_target})
    endif()
    add_test(NAME glimmer_dflash2_fixture_test COMMAND glimmer_dflash2_fixture_test)
    set_tests_properties(glimmer_dflash2_fixture_test PROPERTIES FIXTURES_REQUIRED glimmer_fixtures
                         LABELS glimmer)
  else()
    message(WARNING "glimmer: python3 not found - glimmer_fixtures, glimmer_ref_test, "
                    "glimmer_linear_fixture_test, glimmer_head_fixture_test and "
                    "glimmer_dflash2_fixture_test are NOT registered")
  endif()
endif()