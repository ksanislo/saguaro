# NemoChonk (Mistral 5 Nano) family. N0.1: the reference fixtures every N0 kernel test reads.
add_library(nemochonk_ref INTERFACE)
target_include_directories(nemochonk_ref INTERFACE ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(nemochonk_ref INTERFACE maya_artifact)
target_compile_definitions(nemochonk_ref INTERFACE NEMOCHONK_FIXTURE_DIR="${PROJECT_BINARY_DIR}/nemochonk-fixtures")

# N0.3: the GDP kernel library - one API (kernels/gdp.hpp), one implementation per build: the CPU backend
# (kernels/gdp_cpu.cpp, what the parity tests run) or the CUDA/HIP single source (kernels/gdp.cu).
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  set(NEMOCHONK_KERNELS_SRC kernels/gdp.cu)
else()
  set(NEMOCHONK_KERNELS_SRC kernels/gdp_cpu.cpp)
endif()
add_library(nemochonk_kernels ${NEMOCHONK_KERNELS_SRC})
target_include_directories(nemochonk_kernels PUBLIC ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(nemochonk_kernels PRIVATE maya_warnings)
if(MAYA_ENABLE_HIP)
  # the root's HIP GLOB covers src/ bench/ tests/ only; the family's source names its own language, and
  # maya_hip_runtime brings the compat cuda_runtime.h (-include) and the HIP runtime
  set_source_files_properties(kernels/gdp.cu PROPERTIES LANGUAGE HIP)
  target_link_libraries(nemochonk_kernels PRIVATE maya_hip_runtime)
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
  else()
    message(WARNING "nemochonk: python3 not found - nemochonk_fixtures, nemochonk_ref_test and nemochonk_gdp_fixture_test are NOT registered")
  endif()
endif()
