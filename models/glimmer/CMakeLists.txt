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

# GL0.8: the dense CPU slice - the host's share of a dense FFN, computed beside the card's.  One body
# (kernels/cpu_slice_body.inc) compiled once an x86 tier (scalar / AVX1 / AVX2 / AVX-512) in
# kernels/cpu_slice.cpp; the weight dequant, the q8_1 form and silu are linear_body.inc's (the CPU
# reference's), so a block's decode is the same bits here as in glimmer_linear.  CPU-only: there is no
# GPU counterpart (the card computes its own share with its own kernels).
add_library(glimmer_cpu_slice kernels/cpu_slice.cpp)
target_include_directories(glimmer_cpu_slice PUBLIC ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(glimmer_cpu_slice PUBLIC maya_artifact)
target_link_libraries(glimmer_cpu_slice PRIVATE maya_warnings Threads::Threads)
# The tiers' dot is a multiply then an add; the scalar tier's `acc += w * x` must stay those two
# roundings too, or a tier would differ from the others by an FMA.  -ffp-contract=off keeps every tier
# (and the CPU reference's order) on the same bits.  MSVC / clang-cl are already precise (no contraction).
if(NOT MSVC AND NOT _maya_clang_cl)
  target_compile_options(glimmer_cpu_slice PRIVATE -ffp-contract=off)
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
    # GL0.8's CPU slice: the tiers' bit-identity and the card+cpu split on synthetic weights (no fixtures
    # needed for those), and the FFN share against the tiny goldens.  Registered with the fixture so the
    # golden half has its files; the synthetic half runs regardless.
    add_executable(glimmer_cpu_slice_test tests/cpu_slice_test.cpp)
    target_link_libraries(glimmer_cpu_slice_test PRIVATE glimmer_cpu_slice glimmer_ref)
    if(NOT MSVC AND NOT _maya_clang_cl)
      target_compile_options(glimmer_cpu_slice_test PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME glimmer_cpu_slice_test COMMAND glimmer_cpu_slice_test)
    set_tests_properties(glimmer_cpu_slice_test PROPERTIES FIXTURES_REQUIRED glimmer_fixtures
                     LABELS glimmer)
  else()
    message(WARNING "glimmer: python3 not found - glimmer_fixtures, glimmer_ref_test, "
                    "glimmer_linear_fixture_test and glimmer_cpu_slice_test are NOT registered")
  endif()
  # The synthetic half of the CPU slice's tests (tiers bit-identical, the split) needs no fixtures, so it
  # is also registered on its own for a build without python3.
  if(NOT MAYA_PYTHON3)
    add_executable(glimmer_cpu_slice_synth_test tests/cpu_slice_test.cpp)
    target_link_libraries(glimmer_cpu_slice_synth_test PRIVATE glimmer_cpu_slice)
    if(NOT MSVC AND NOT _maya_clang_cl)
      target_compile_options(glimmer_cpu_slice_synth_test PRIVATE -ffp-contract=off)
    endif()
    target_compile_definitions(glimmer_cpu_slice_synth_test PRIVATE GLIMMER_CPU_SLICE_NO_FIXTURES=1)
    add_test(NAME glimmer_cpu_slice_synth_test COMMAND glimmer_cpu_slice_synth_test)
    set_tests_properties(glimmer_cpu_slice_synth_test PROPERTIES LABELS glimmer)
  endif()
endif()