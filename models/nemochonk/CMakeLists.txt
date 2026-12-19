# NemoChonk (Mistral 5 Nano) family. N0.1: the reference fixtures every N0 kernel test reads.
add_library(nemochonk_ref INTERFACE)
target_include_directories(nemochonk_ref INTERFACE ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(nemochonk_ref INTERFACE maya_artifact)
target_compile_definitions(nemochonk_ref INTERFACE NEMOCHONK_FIXTURE_DIR="${PROJECT_BINARY_DIR}/nemochonk-fixtures")

# N0.3 + N0.5 share the one kernel target. N0.3: the GDP kernel library - one API (kernels/gdp.hpp), one
# implementation per build: the CPU backend (kernels/gdp_cpu.cpp, what the parity tests run) or the CUDA/HIP
# single source (kernels/gdp.cu). N0.5: the DSA library - kernels/dsa.hpp holds the arithmetic (inline, host
# and device alike), kernels/dsa.cpp the host side; kernels/dsa.cu (the kernels over that same core) and
# kernels/dsa_launch.cu (the one file that spells the launch syntax) join the target only with a backend on,
# so a tree with no toolkit builds the family, its CPU tests and the device test unchanged.
set(NEMOCHONK_KERNELS_SRC kernels/dsa.cpp)
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  list(APPEND NEMOCHONK_KERNELS_SRC kernels/gdp.cu kernels/dsa.cu kernels/dsa_launch.cu)
else()
  list(APPEND NEMOCHONK_KERNELS_SRC kernels/gdp_cpu.cpp)
endif()
add_library(nemochonk_kernels STATIC ${NEMOCHONK_KERNELS_SRC})
target_include_directories(nemochonk_kernels PUBLIC ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(nemochonk_kernels PUBLIC maya_warnings)
if(MAYA_ENABLE_HIP)
  # the root's HIP GLOB covers src/ bench/ tests/ only; the family's sources name their own language, and
  # the runtime target (maya_hip_runtime) brings the compat cuda_runtime.h (-include) and the HIP runtime
  set_source_files_properties(kernels/gdp.cu kernels/dsa.cu kernels/dsa_launch.cu PROPERTIES LANGUAGE HIP)
endif()
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)   # cudart, or HIP's runtime + hip_compat's cuda_runtime.h
  target_link_libraries(nemochonk_kernels PRIVATE ${_maya_gpu_runtime_target})
endif()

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

# N0.10: the family's MTP head library - mtp/mtp.hpp the API and the inline core (the attention over the picked
# rows, the rms norm), mtp/mtp.cpp the host backend the parity tests run, mtp/mtp.cu the CUDA / HIP single
# source carrying the layer's own device kernels.  It builds on the DSA (kernels/dsa.hpp) and MoE (moe/moe.hpp)
# libraries, so it links them; third_party/ggml for the block layouts the MoE core reads.
add_library(nemochonk_mtp STATIC mtp/mtp.cpp)
target_include_directories(nemochonk_mtp PUBLIC ${PROJECT_SOURCE_DIR}/models ${PROJECT_SOURCE_DIR}/third_party/ggml)
target_link_libraries(nemochonk_mtp PUBLIC nemochonk_kernels nemochonk_moe maya_warnings)
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  target_sources(nemochonk_mtp PRIVATE mtp/mtp.cu)
  target_include_directories(nemochonk_mtp PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(nemochonk_mtp PRIVATE ${_maya_gpu_runtime_target})
  if(MAYA_ENABLE_HIP)   # (the root's HIP GLOB covers src/ bench/ tests/ only)
    set_source_files_properties(mtp/mtp.cu PROPERTIES LANGUAGE HIP)
  endif()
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

    # N0.5: the DSA test reads the same fixtures (llama.cpp's indexer seams) and the synthetic half needs none
    add_executable(nemochonk_dsa_test tests/dsa_index_test.cpp)
    target_link_libraries(nemochonk_dsa_test PRIVATE nemochonk_kernels nemochonk_ref)
    add_test(NAME nemochonk_dsa_test COMMAND nemochonk_dsa_test)
    set_tests_properties(nemochonk_dsa_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk)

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
    # N0.10: the MTP head's whole step against the tiny goldens' MTP seams (the picks by the near-tie rule)
    add_executable(nemochonk_mtp_parity_test tests/mtp_parity_test.cpp)
    target_link_libraries(nemochonk_mtp_parity_test PRIVATE nemochonk_mtp nemochonk_ref maya_warnings)
    add_test(NAME nemochonk_mtp_parity_test COMMAND nemochonk_mtp_parity_test)
    set_tests_properties(nemochonk_mtp_parity_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk)
    # N0.10: the draft chain, the state's grow / rollback and the draft head over a vocabulary subset
    add_executable(nemochonk_mtp_chain_test tests/mtp_chain_test.cpp)
    target_link_libraries(nemochonk_mtp_chain_test PRIVATE nemochonk_mtp nemochonk_ref maya_warnings)
    add_test(NAME nemochonk_mtp_chain_test COMMAND nemochonk_mtp_chain_test)
    set_tests_properties(nemochonk_mtp_chain_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk)
  else()
    message(WARNING "nemochonk: python3 not found - nemochonk_fixtures, nemochonk_ref_test, nemochonk_gdp_fixture_test, nemochonk_dsa_test, nemochonk_moe_parity_test, nemochonk_moe_fake_test, nemochonk_mtp_parity_test and nemochonk_mtp_chain_test are NOT registered")
  endif()
  # N0.5: the device kernels' bodies on the CPU (their own subdirectory: it compiles kernels/dsa.cu as C++)
  add_subdirectory(tests/device)
endif()