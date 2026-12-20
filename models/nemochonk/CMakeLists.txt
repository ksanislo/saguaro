# NemoChonk (Mistral 5 Nano) family. N0.1: the reference fixtures every N0 kernel test reads.
add_library(nemochonk_ref INTERFACE)
target_include_directories(nemochonk_ref INTERFACE ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(nemochonk_ref INTERFACE maya_artifact)
target_compile_definitions(nemochonk_ref INTERFACE NEMOCHONK_FIXTURE_DIR="${PROJECT_BINARY_DIR}/nemochonk-fixtures")

# N0.7: the family's MoE library - the CPU core is the header nemochonk/moe/moe.hpp; moe_buffers.cpp is the
# device buffer plan (empty without a backend), moe_gpu.cu the kernels.  One target, as the plan binds.
# N0.8: moe_cpu_lane.cpp the CPU lane - the RAM experts' rows on the x86 tiers (moe_lane_kern.inc one
# body per tier), bit-identical across tiers and to the core.
# third_party/ggml: the block layouts and codebook grids (llama.cpp MIT) the core and the kernels read.
add_library(nemochonk_moe STATIC moe/moe_buffers.cpp moe/moe_cpu_lane.cpp)
target_include_directories(nemochonk_moe PUBLIC ${PROJECT_SOURCE_DIR}/models ${PROJECT_SOURCE_DIR}/third_party/ggml)
target_link_libraries(nemochonk_moe PUBLIC maya_warnings)
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  target_compile_definitions(nemochonk_moe PUBLIC NEMOCHONK_MOE_GPU=1)
  target_sources(nemochonk_moe PRIVATE moe/moe_gpu.cu)
  target_include_directories(nemochonk_moe PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(nemochonk_moe PRIVATE ${_maya_gpu_runtime_target})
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
    # N0.8: the CPU lane - the RAM experts' rows on the x86 tiers, bit for bit against the CPU core
    add_executable(nemochonk_moe_cpu_lane_test tests/moe_cpu_lane_test.cpp)
    target_link_libraries(nemochonk_moe_cpu_lane_test PRIVATE nemochonk_moe nemochonk_ref maya_warnings)
    add_test(NAME nemochonk_moe_cpu_lane_test COMMAND nemochonk_moe_cpu_lane_test)
    set_tests_properties(nemochonk_moe_cpu_lane_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk)
  else()
    message(WARNING "nemochonk: python3 not found - nemochonk_fixtures and nemochonk_ref_test are NOT registered")
  endif()
endif()
