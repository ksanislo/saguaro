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

if(MAYA_BUILD_TESTS)
  # GL0.4's kernel tests: the synthetic ones need no fixtures, the golden-parity one reads the tiny goldens
  add_executable(glimmer_linear_test tests/linear_test.cpp)
  target_link_libraries(glimmer_linear_test PRIVATE glimmer_linear)
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
    target_link_libraries(glimmer_linear_test PRIVATE ${_maya_gpu_runtime_target})
  endif()
  add_test(NAME glimmer_linear_test COMMAND glimmer_linear_test)
  set_tests_properties(glimmer_linear_test PROPERTIES LABELS glimmer)

  # GL0.10's synthetic kernel test: the per-token INT8 activation entries (act_i8 format, the integer
  # and dequant gemv / mmq paths, the fused entries), no fixtures needed
  add_executable(glimmer_act_int8_test tests/act_int8_test.cpp)
  target_link_libraries(glimmer_act_int8_test PRIVATE glimmer_linear)
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
    target_link_libraries(glimmer_act_int8_test PRIVATE ${_maya_gpu_runtime_target})
  endif()
  add_test(NAME glimmer_act_int8_test COMMAND glimmer_act_int8_test)
  set_tests_properties(glimmer_act_int8_test PROPERTIES LABELS glimmer)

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

    # GL0.10's fixture test: the per-token INT8 activation path's GEMV / MMQ variants on the tiny model and
    # the 2-block slice, against the goldens (format bar) and an independent float model (tight bar)
    add_executable(glimmer_act_int8_fixture_test tests/act_int8_fixture_test.cpp)
    target_link_libraries(glimmer_act_int8_fixture_test PRIVATE glimmer_ref glimmer_linear)
    if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
      target_link_libraries(glimmer_act_int8_fixture_test PRIVATE ${_maya_gpu_runtime_target})
    endif()
    add_test(NAME glimmer_act_int8_fixture_test COMMAND glimmer_act_int8_fixture_test)
    set_tests_properties(glimmer_act_int8_fixture_test PROPERTIES FIXTURES_REQUIRED glimmer_fixtures
                     LABELS glimmer)
  else()
    message(WARNING "glimmer: python3 not found - glimmer_fixtures, glimmer_ref_test and "
                    "glimmer_linear_fixture_test are NOT registered")
  endif()
endif()