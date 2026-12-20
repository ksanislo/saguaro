# Muse Glimmer family. GL0.1: the reference fixtures every GL0 kernel test reads.
add_library(glimmer_ref INTERFACE)
target_include_directories(glimmer_ref INTERFACE ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(glimmer_ref INTERFACE maya_artifact)
target_compile_definitions(glimmer_ref INTERFACE GLIMMER_FIXTURE_DIR="${PROJECT_BINARY_DIR}/glimmer-fixtures")

# GL0.4-shared: the dense linear layers and norms live in the shared lane - include/maya/kernels/
# glimmer_linear.hpp + glimmer_linear_body.inc, src/kernels/cpu/glimmer_linear.cpp,
# src/kernels/cuda/glimmer_linear.cu (Q15: "what both need goes in the shared registry, not the family";
# DESIGN-glimmer-shared's registry mechanics: "models/glimmer links it through its own target, never the
# reverse").  The CUDA / HIP build gets them from maya_kernels, the CPU build from maya_kernels_cpu; the
# family's copies left the tree with the move, and src/kernels/glimmer_linear_parity.cpp pins the shared
# CPU backend bitwise against the frozen family-local version (src/kernels/glimmer_linear_local_ref.hpp).
add_library(glimmer_linear INTERFACE)
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  target_link_libraries(glimmer_linear INTERFACE maya_kernels)
else()
  target_link_libraries(glimmer_linear INTERFACE maya_kernels_cpu)
endif()
# maya_artifact carries include/ for the tests' maya::dequantize_* references (linear_test.cpp); the GPU
# build already reaches it through maya_kernels, the CPU one not - linked here so both builds are uniform.
target_link_libraries(glimmer_linear INTERFACE maya_artifact)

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
  else()
    message(WARNING "glimmer: python3 not found - glimmer_fixtures, glimmer_ref_test and "
                    "glimmer_linear_fixture_test are NOT registered")
  endif()
endif()