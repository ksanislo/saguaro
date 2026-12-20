# Muse Glimmer family. GL0.1: the reference fixtures every GL0 kernel test reads.
add_library(glimmer_ref INTERFACE)
target_include_directories(glimmer_ref INTERFACE ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(glimmer_ref INTERFACE maya_artifact)
target_compile_definitions(glimmer_ref INTERFACE GLIMMER_FIXTURE_DIR="${PROJECT_BINARY_DIR}/glimmer-fixtures")

# GL0.2: the loader + describe() + --describe CLI. The library is the header under loader/ (reachable through
# glimmer_ref's include path, like ref/fixture.hpp); this is the family's one executable.
add_executable(glimmer_describe loader/describe_main.cpp)
target_link_libraries(glimmer_describe PRIVATE glimmer_ref)

# GL0.3a: the family's attention kernel library - one API (kernels/glm_attn.hpp), one implementation per
# build: the CUDA / HIP single source (kernels/glm_attn.cu) or the CPU twin (kernels/glm_attn_cpu.cpp),
# the nemochonk_kernels pattern.  The shared pieces the family routes to (the QK-norm, the output gate,
# the non-INT4 decode - src/kernels) come from maya_kernels / maya_kernels_cpu; the trained INT4-g32
# format, the stores, the RoPE and the append are this family's (DESIGN-glimmer-shared.md).
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  set(GLIMMER_KERNELS_SRC kernels/glm_attn.cu)
else()
  set(GLIMMER_KERNELS_SRC kernels/glm_attn_cpu.cpp)
endif()
add_library(glimmer_kernels ${GLIMMER_KERNELS_SRC})
target_include_directories(glimmer_kernels PUBLIC ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(glimmer_kernels PRIVATE maya_warnings)
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  target_link_libraries(glimmer_kernels PUBLIC maya_kernels)
else()
  target_link_libraries(glimmer_kernels PUBLIC maya_kernels_cpu)
endif()
if(MAYA_ENABLE_HIP)
  # the root's HIP GLOB covers src/ bench/ tests/ only; the family's source names its own language, and
  # maya_hip_runtime brings the compat cuda_runtime.h (-include) and the HIP runtime
  set_source_files_properties(kernels/glm_attn.cu PROPERTIES LANGUAGE HIP)
  target_link_libraries(glimmer_kernels PRIVATE maya_hip_runtime)
endif()

# GL0.4: the dense linear layers and norms - one API (kernels/linear.hpp), one implementation per build: the
# CPU backend (kernels/linear_cpu.cpp, the backend every test in this job runs) or the CUDA / HIP single
# source (kernels/linear.cu).  Both run the same per-element body (kernels/linear_body.inc).
# The source variable is GLIMMER_LINEAR_SRC, not GLIMMER_KERNELS_SRC - the gl0-6-tp 49059a080 resolution's
# pattern, so it no longer collides with gl0-3a's glimmer_kernels.
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  set(GLIMMER_LINEAR_SRC kernels/linear.cu)
else()
  set(GLIMMER_LINEAR_SRC kernels/linear_cpu.cpp)
endif()
add_library(glimmer_linear ${GLIMMER_LINEAR_SRC})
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

if(MAYA_BUILD_TESTS)
  # GL0.3a's kernel tests.  The CPU backend is compiled into each test's TU unmodified (the
  # artifact_qfn_source_test pattern), so they run in every build - including a GPU build, where
  # glimmer_kernels is the device source: the tests hold the CPU reference the goldens pin, and the
  # device kernels' own parity is the card batch's (G2's KL, the manager's).
  # the format round-trip: Meta's INT4-g32 formula (the job's listed input) transcribed in the test, the
  # INT8 setting's symmetric formula, the record layouts and the plan's byte figures
  add_executable(glm_kv_fmt_test tests/glm_kv_fmt_test.cpp)
  target_link_libraries(glm_kv_fmt_test PRIVATE glimmer_ref maya_warnings)
  add_test(NAME glm_kv_fmt_test COMMAND glm_kv_fmt_test)
  set_tests_properties(glm_kv_fmt_test PROPERTIES LABELS glimmer)

  # the ring: the plan's capacity (window + 16 = 2,064), the slot wrap, the view's unwrap into two spans,
  # the append path through the CPU backend, and the refusals
  add_executable(glm_ring_test tests/glm_ring_test.cpp kernels/glm_attn_cpu.cpp)
  target_link_libraries(glm_ring_test PRIVATE glimmer_ref maya_kernels_cpu maya_warnings)
  add_test(NAME glm_ring_test COMMAND glm_ring_test)
  set_tests_properties(glm_ring_test PROPERTIES LABELS glimmer TIMEOUT 300)

  # the rows dimension: rows 1 / 4 / 16 with per-row K/V views give the batched rows bit-for-bit the
  # alone runs', over all four formats, both layer kinds and both split counts
  add_executable(glm_rows_test tests/glm_rows_test.cpp kernels/glm_attn_cpu.cpp)
  target_link_libraries(glm_rows_test PRIVATE glimmer_ref maya_kernels_cpu maya_warnings)
  add_test(NAME glm_rows_test COMMAND glm_rows_test)
  set_tests_properties(glm_rows_test PROPERTIES LABELS glimmer TIMEOUT 300)

  # the fake backend's host run: the store resolution and the append's placement over cudaMalloc'd fake
  # device memory (the gpu_fake_expert_cache pattern), plus the one-span / two-span decode equivalence
  add_executable(glm_fake_host_test tests/glm_fake_host_test.cpp kernels/glm_attn_cpu.cpp)
  target_include_directories(glm_fake_host_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/gpu/fake/compat ${PROJECT_SOURCE_DIR}/src/gpu/fake)
  target_link_libraries(glm_fake_host_test PRIVATE glimmer_ref maya_gpu_fake maya_kernels_cpu maya_warnings)
  add_test(NAME glm_fake_host_test COMMAND glm_fake_host_test)
  set_tests_properties(glm_fake_host_test PROPERTIES LABELS glimmer TIMEOUT 300)

  # GL0.4's kernel tests: the synthetic ones need no fixtures, the golden-parity one reads the tiny goldens
  add_executable(glimmer_linear_test tests/linear_test.cpp)
  target_link_libraries(glimmer_linear_test PRIVATE glimmer_linear)
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
    target_link_libraries(glimmer_linear_test PRIVATE ${_maya_gpu_runtime_target})
  endif()
  add_test(NAME glimmer_linear_test COMMAND glimmer_linear_test)
  set_tests_properties(glimmer_linear_test PROPERTIES LABELS glimmer)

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

    # GL0.2: the loader's C++ test (the tiny + slice fixtures, the real geometry at the plan's section 3
    # numbers, the mmproj, the unsupported-type lines, the refusals) and the CLI's Python test (synthetic
    # real-geometry headers: every published type maps or is refused with one line naming tensor and type)
    add_executable(glimmer_loader_test tests/loader_test.cpp)
    target_link_libraries(glimmer_loader_test PRIVATE glimmer_ref)
    add_test(NAME glimmer_loader_test COMMAND glimmer_loader_test)
    set_tests_properties(glimmer_loader_test PROPERTIES FIXTURES_REQUIRED glimmer_fixtures LABELS glimmer)
    add_test(NAME glimmer_loader_py
             COMMAND ${MAYA_PYTHON3} ${PROJECT_SOURCE_DIR}/tools/glimmer/test_loader.py
                     --describe-bin $<TARGET_FILE:glimmer_describe>)
    set_tests_properties(glimmer_loader_py PROPERTIES LABELS glimmer)

    # GL0.3a's golden parity: the CPU reference against gl0-1's goldens on the tiny model - the QK-norm,
    # RoPE, decode (ring + the host-tier / VRAM-window global store), gate and the fused step, per layer,
    # at the manifest's 1e-5 bar.  (The plan's "and the slice": the real 5-layer slice's goldens are the
    # manager's check - the slice lives outside this worktree and the Q4_K dequantizer has not landed.)
    add_executable(glm_attn_ref_test tests/glm_attn_ref_test.cpp kernels/glm_attn_cpu.cpp)
    target_link_libraries(glm_attn_ref_test PRIVATE glimmer_ref maya_kernels_cpu maya_warnings)
    add_test(NAME glm_attn_ref_test COMMAND glm_attn_ref_test)
    set_tests_properties(glm_attn_ref_test PROPERTIES FIXTURES_REQUIRED glimmer_fixtures LABELS glimmer
                             TIMEOUT 600)

    # GL0.4's golden parity: the linear layers' seams on the tiny model and the 2-block slice
    add_executable(glimmer_linear_fixture_test tests/linear_fixture_test.cpp)
    target_link_libraries(glimmer_linear_fixture_test PRIVATE glimmer_ref glimmer_linear)
    if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
      target_link_libraries(glimmer_linear_fixture_test PRIVATE ${_maya_gpu_runtime_target})
    endif()
    add_test(NAME glimmer_linear_fixture_test COMMAND glimmer_linear_fixture_test)
    set_tests_properties(glimmer_linear_fixture_test PROPERTIES FIXTURES_REQUIRED glimmer_fixtures
                     LABELS glimmer)
  else()
    message(WARNING "glimmer: python3 not found - glimmer_fixtures, glimmer_ref_test, glimmer_loader_test, "
                    "glimmer_loader_py, glm_attn_ref_test and glimmer_linear_fixture_test are NOT registered")
  endif()
endif()