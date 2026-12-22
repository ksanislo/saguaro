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
  if(MAYA_ENABLE_HIP)   # (the root's HIP GLOB covers src/ bench/ tests/ only)
    set_source_files_properties(moe/moe_gpu.cu PROPERTIES LANGUAGE HIP)
  endif()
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

# N1.1: the family's Model (ARCH 3's plug-in): model/nc_model.cpp the bind / prefill / decode / MTP draft over the
# N0 libraries, model/nc_state.cpp the state parts' layout and views, model/nc_dev.cpp the memory seat,
# model/register.cpp the registry entry; the composite ops one implementation per build - model/nc_ops_cpu.cpp
# (the parity tests' backend) or model/nc_ops_gpu.cu (CUDA / HIP single source).
set(NEMOCHONK_MODEL_SRC model/nc_dev.cpp model/nc_state.cpp model/nc_model.cpp model/nc_experts.cpp model/register.cpp)
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  list(APPEND NEMOCHONK_MODEL_SRC model/nc_ops_gpu.cu)
else()
  list(APPEND NEMOCHONK_MODEL_SRC model/nc_ops_cpu.cpp)
endif()
add_library(nemochonk_model STATIC ${NEMOCHONK_MODEL_SRC})
target_include_directories(nemochonk_model PUBLIC ${PROJECT_SOURCE_DIR}/models ${PROJECT_SOURCE_DIR}/include
                                                  ${PROJECT_SOURCE_DIR}/third_party/ggml)
target_link_libraries(nemochonk_model PUBLIC nemochonk_mtp nemochonk_kernels nemochonk_moe maya_artifact maya_sample
                                             maya_mem_planner maya_exec_comm maya_warnings)
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  target_compile_definitions(nemochonk_model PUBLIC NEMOCHONK_MODEL_GPU=1)
  target_include_directories(nemochonk_model PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(nemochonk_model PUBLIC ${_maya_gpu_runtime_target})
  if(MAYA_ENABLE_HIP)   # (the root's HIP GLOB covers src/ bench/ tests/ only)
    set_source_files_properties(model/nc_ops_gpu.cu PROPERTIES LANGUAGE HIP)
    target_link_libraries(nemochonk_model PRIVATE maya_hip_runtime)
  endif()
  if(TARGET maya_mmq AND MAYA_ENABLE_CUDA)   # QFN's prompt MMQ (llama.cpp mmq.cuh, int8 tensor cores) for the Q8_0 rows
    target_link_libraries(nemochonk_model PRIVATE maya_mmq)
    target_compile_definitions(nemochonk_model PRIVATE NEMOCHONK_MMQ=1)
  endif()
endif()

# the Model alone on one conversation - the owed card checks' entry (G1 / G2's logits / the 32K smoke)
add_executable(nemochonk_model_run model/run_main.cpp)
target_link_libraries(nemochonk_model_run PRIVATE nemochonk_model)

# N1.6: the family's vision tower - the Pixtral encoder and its preprocessing, read from the published mmproj GGUF.
# vision/vit_shared.hpp is the file the two parallel vision jobs (this one and gl1-5-vision) share: the ViT ops that
# are literally the same operation in both towers, kept in one file so the integration can join them (REPORT names
# each item).  vision/pixtral.hpp is the tower's API and geometry, vision/mmproj.hpp reads the file (maya_artifact's
# GGUF reader), vision/img1.hpp reads the picture blob (serve/img1.py's ABI), vision/model_handoff.hpp is the stub
# seam N1.1's Model meets the tower at.  pixtral.cpp is the host backend - the reference, and what the CPU tests run;
# pixtral.cu is the CUDA / HIP single source carrying the same graph over the device (the family's rule: one source,
# one op order, the pointer space following the backend).
add_library(nemochonk_vision STATIC vision/pixtral.cpp)
target_include_directories(nemochonk_vision PUBLIC ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(nemochonk_vision PUBLIC maya_artifact maya_warnings)
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  target_sources(nemochonk_vision PRIVATE vision/pixtral.cu)
  target_include_directories(nemochonk_vision PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(nemochonk_vision PRIVATE ${_maya_gpu_runtime_target})
  if(MAYA_ENABLE_HIP)   # (the root's HIP GLOB covers src/ bench/ tests/ only)
    set_source_files_properties(vision/pixtral.cu PROPERTIES LANGUAGE HIP)
    target_link_libraries(nemochonk_vision PRIVATE maya_hip_runtime)
  endif()
endif()

if(MAYA_BUILD_TESTS)
  # N1.6: the vision tower's CPU test - a synthetic tower, no fixtures, no device: the whole graph against an
  # independent transcription of it, the preprocessing against its own definition, IMG1 against the blob
  # serve/img1.py writes, and the refusals (geometry, weights shapes, sides).
  add_executable(nemochonk_vision_test tests/vision_test.cpp)
  target_link_libraries(nemochonk_vision_test PRIVATE nemochonk_vision)
  add_test(NAME nemochonk_vision_test COMMAND nemochonk_vision_test)
  set_tests_properties(nemochonk_vision_test PROPERTIES LABELS nemochonk)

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
    # N0.8: the CPU lane - the RAM experts' rows on the x86 tiers, bit for bit against the CPU core
    add_executable(nemochonk_moe_cpu_lane_test tests/moe_cpu_lane_test.cpp)
    target_link_libraries(nemochonk_moe_cpu_lane_test PRIVATE nemochonk_moe nemochonk_ref maya_warnings)
    add_test(NAME nemochonk_moe_cpu_lane_test COMMAND nemochonk_moe_cpu_lane_test)
    set_tests_properties(nemochonk_moe_cpu_lane_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk)

    # N1.1: the Model end to end on the tiny goldens (prefill / decode / a 1-draft verify step / the MTP head,
    # the f32 reference store at the f32 bar and the int8 store, both name schemes, the parts' save / restore)
    add_executable(nemochonk_model_test tests/model_test.cpp)
    target_link_libraries(nemochonk_model_test PRIVATE nemochonk_model nemochonk_ref maya_warnings)
    add_test(NAME nemochonk_model_test COMMAND nemochonk_model_test)
    set_tests_properties(nemochonk_model_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk)
    # N1.2: the placement, pure - the pack's prices, exec::choose's rows mapped to the family's stages, the cut
    add_executable(nemochonk_place_test tests/place_test.cpp)
    target_link_libraries(nemochonk_place_test PRIVATE nemochonk_ref maya_artifact maya_exec_comm maya_mem_planner maya_sample
                                                    maya_warnings)
    target_include_directories(nemochonk_place_test PRIVATE ${PROJECT_SOURCE_DIR}/models ${PROJECT_SOURCE_DIR}/include
                                                            ${PROJECT_SOURCE_DIR}/third_party/ggml)
    # G1's bisection: a read's seams against the golden's (a debugging entry, run by hand on a card)
    add_executable(nemochonk_model_seams tests/model_seams.cpp)
    target_link_libraries(nemochonk_model_seams PRIVATE nemochonk_model nemochonk_ref)
    add_test(NAME nemochonk_place_test COMMAND nemochonk_place_test)
    set_tests_properties(nemochonk_place_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk)
    # N1.2-N1.4: the Model on gpu::fake's cards - the host kernels over the fake's device memory (host memory
    # underneath), the Model's memory seat on the fake's per-card allocator: the CPU build only (a card build's
    # kernel libraries read real device memory)
    if(NOT (MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP))
      set(NEMOCHONK_MODEL_FAKE_SRC model/nc_dev.cpp model/nc_state.cpp model/nc_model.cpp model/nc_experts.cpp model/nc_ops_cpu.cpp)
      add_executable(nemochonk_model_place_fake_test tests/model_place_fake_test.cpp ${NEMOCHONK_MODEL_FAKE_SRC})
      target_compile_definitions(nemochonk_model_place_fake_test PRIVATE NEMOCHONK_MODEL_GPU=1 NEMOCHONK_MODEL_FAKE=1)
      target_include_directories(nemochonk_model_place_fake_test PRIVATE ${PROJECT_SOURCE_DIR}/src/gpu/fake/compat
                                 ${PROJECT_SOURCE_DIR}/src/gpu/fake ${PROJECT_SOURCE_DIR}/models
                                 ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/third_party/ggml)
      target_link_libraries(nemochonk_model_place_fake_test PRIVATE maya_gpu_fake nemochonk_mtp nemochonk_kernels
                            nemochonk_moe nemochonk_ref maya_artifact maya_sample maya_mem_planner maya_exec_comm
                            maya_warnings)
      add_test(NAME nemochonk_model_place_fake_test COMMAND nemochonk_model_place_fake_test)
      set_tests_properties(nemochonk_model_place_fake_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures
                           LABELS nemochonk)
    endif()
    # nc-mtp-second-file: the two-file layout on the tiny goldens - the main pack without the MTP block + the
    # MTP block's own GGUF (either name map) give the one-file pack's logits, entries, greedy stream and drafts
    # bit for bit; the drafter-off arm, the pack-carries-the-MTP arm, the declaration and the refusals
    add_executable(nemochonk_model_mtp_split_test tests/model_mtp_split_test.cpp)
    target_link_libraries(nemochonk_model_mtp_split_test PRIVATE nemochonk_model nemochonk_ref maya_warnings)
    add_test(NAME nemochonk_model_mtp_split_test COMMAND nemochonk_model_mtp_split_test)
    set_tests_properties(nemochonk_model_mtp_split_test PROPERTIES FIXTURES_REQUIRED nemochonk_fixtures
                     LABELS nemochonk)
  else()
    message(WARNING "nemochonk: python3 not found - nemochonk_fixtures, nemochonk_ref_test, "
                    "nemochonk_loader_test, nemochonk_loader_py, nemochonk_gdp_fixture_test, "
                    "nemochonk_dense_fixture_test, nemochonk_gdp_chunk_fixture_test, nemochonk_dsa_test, "
                    "nemochonk_mqa_test, nemochonk_moe_parity_test, nemochonk_moe_fake_test, "
                    "nemochonk_mtp_parity_test, nemochonk_mtp_chain_test, nemochonk_moe_cpu_lane_test, "
                    "nemochonk_model_test and nemochonk_model_mtp_split_test are NOT registered")
  endif()
  # N1.1: the state parts on gpu::fake - the compat shim first, the parts' layout / views / arena compiled in
  # with the device memory seat (no kernel runs off card): the round trip of every part's bytes through device
  # memory, the views' binding rules, the layout's sizes against section 3's arithmetic
  add_executable(nemochonk_model_state_fake_test tests/model_state_fake_test.cpp model/nc_state.cpp model/nc_dev.cpp)
  target_compile_definitions(nemochonk_model_state_fake_test PRIVATE NEMOCHONK_MODEL_GPU=1 NEMOCHONK_MODEL_FAKE=1)
  target_include_directories(nemochonk_model_state_fake_test PRIVATE ${PROJECT_SOURCE_DIR}/src/gpu/fake/compat
                                                                     ${PROJECT_SOURCE_DIR}/src/gpu/fake
                                                                     ${PROJECT_SOURCE_DIR}/models
                                                                     ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(nemochonk_model_state_fake_test PRIVATE maya_gpu_fake maya_artifact maya_sample
                                                                maya_mem_planner maya_exec_choose maya_warnings)
  add_test(NAME nemochonk_model_state_fake_test COMMAND nemochonk_model_state_fake_test)
  set_tests_properties(nemochonk_model_state_fake_test PROPERTIES LABELS nemochonk)
  # PLAN-nc-n0-fixes B1: the pick kernel at its REAL launch shape - topk_device's <<<T, kTopkBlock>>> (1024 threads
  # a row) over the radix path - against the CPU core's select_picks.  tests/device's dsa test drives the same kernel
  # one thread at a time, where a block's __shared__ and a local one are the same thing; this is the check that runs
  # the block's real thread count, so it is the one that sees the radix state every thread reads each pass.  It needs
  # a card: label nemochonk-device, the manager runs it (a CPU-only build never registers it).
  if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
    add_executable(nemochonk_dsa_topk_launch_test tests/dsa_topk_launch_test.cu)
    target_link_libraries(nemochonk_dsa_topk_launch_test PRIVATE nemochonk_kernels ${_maya_gpu_runtime_target}
                                                                  maya_warnings)
    if(MAYA_ENABLE_HIP)   # (the root's HIP GLOB covers src/ bench/ tests/ only, not models/)
      set_source_files_properties(tests/dsa_topk_launch_test.cu PROPERTIES LANGUAGE HIP)
    endif()
    add_test(NAME nemochonk_dsa_topk_launch_test COMMAND nemochonk_dsa_topk_launch_test)
    set_tests_properties(nemochonk_dsa_topk_launch_test PROPERTIES LABELS nemochonk-device)
    # EP's merge on a card (the int-nc-14 review's H1): a pick neither card of the pair holds keeps the lane's slot
    add_executable(nemochonk_ep_merge_device_test tests/ep_merge_device_test.cpp)
    target_link_libraries(nemochonk_ep_merge_device_test PRIVATE nemochonk_model maya_warnings)
    add_test(NAME nemochonk_ep_merge_device_test COMMAND nemochonk_ep_merge_device_test)
    set_tests_properties(nemochonk_ep_merge_device_test PROPERTIES LABELS nemochonk-device)
  endif()
  # N0.5: the device kernels' bodies on the CPU (their own subdirectory: it compiles kernels/dsa.cu as C++)
  add_subdirectory(tests/device)
endif()

# the kernel tests hand the GPU entries host vectors (read through the driver's HMM): a null-stream call no
# longer waits for its kernels (the model orders them on the stream), so these run with the debug host sync
foreach(_t nemochonk_gdp_test nemochonk_dense_test nemochonk_gdp_chunk_test nemochonk_gdp_fixture_test nemochonk_dense_fixture_test nemochonk_gdp_chunk_fixture_test)
  if(TEST ${_t})
    set_property(TEST ${_t} APPEND PROPERTY ENVIRONMENT NEMOCHONK_SYNC=1)
  endif()
endforeach()
