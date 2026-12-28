# models/glm/CMakeLists.txt - the GLM family (GLM-5.3-Flash) for the model host: its declaration and plan (glm_spec.hpp,
# glm_pack.hpp - host code, every build) and its Model over the engine (glm_model.cpp - with CUDA or HIP; without them
# bind() refuses).
add_library(glm_model STATIC glm_model.cpp register.cpp)
target_include_directories(glm_model PUBLIC ${PROJECT_SOURCE_DIR}/models ${PROJECT_SOURCE_DIR}/include
                           ${PROJECT_SOURCE_DIR}/runtime/mem/include ${PROJECT_SOURCE_DIR}/runtime/exec/include
                           ${PROJECT_SOURCE_DIR}/runtime/sample/include)
target_link_libraries(glm_model PRIVATE maya_warnings)
if(TARGET maya_engine)
  target_compile_definitions(glm_model PRIVATE SAGUARO_GLM_ENGINE=1)
  target_include_directories(glm_model PRIVATE ${_maya_gpu_include_directories})
  target_link_libraries(glm_model PRIVATE maya_engine maya_prefill maya_spec ${_maya_gpu_runtime_target})
endif()

if(MAYA_BUILD_TESTS)
  # the declaration: the state parts, the caps, the compiled answer_reserve, the KV arithmetic (the engine's
  # kv_row_bytes / lat8_rec_bytes / the pool's rows re-derived), the GGUF geometry (fill_geometry + a fixture
  # GGUF) - synthetic geometry + a fixture header (no GPU, no engine, no pack)
  add_executable(glm_spec_test tests/glm_spec_test.cpp)
  # the declaration's headers reach the runtime's seats through saguaro/model/model.hpp (the planner's
  # verdict, the exec plan, the sampler's window type) - the include seats the runtime targets carry
  target_include_directories(glm_spec_test PRIVATE ${PROJECT_SOURCE_DIR}/models
                           ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/runtime/mem/include
                           ${PROJECT_SOURCE_DIR}/runtime/exec/include ${PROJECT_SOURCE_DIR}/runtime/sample/include)
  target_link_libraries(glm_spec_test PRIVATE maya_warnings)
  add_test(NAME glm_spec_test COMMAND glm_spec_test)

  # a made-up pack folder read, placed and declared (glm_pack.hpp)
  add_executable(glm_host_pack_test tests/glm_host_pack_test.cpp)
  target_link_libraries(glm_host_pack_test PRIVATE glm_model maya_warnings)
  add_test(NAME glm_host_pack_test COMMAND glm_host_pack_test)

  # the drafts' plan (unit 4): with the config asking for drafts, the fixed part books the window's record, the
  # fourth ("drafter") part and the block's pooled keys' run are declared on the card holding the NextN block, the
  # window's working buffers are booked, and the plan refuses a last card without a DSA layer - the made-up pack's
  # shape, CPU only (no GPU, no engine)
  add_executable(glm_draft_test tests/glm_draft_test.cpp)
  target_link_libraries(glm_draft_test PRIVATE glm_model maya_warnings)
  add_test(NAME glm_draft_test COMMAND glm_draft_test)

  # the K/V window's declaration and plan (unit 5): the placed spec's kv part is the windowed one (Tier::both,
  # caps.kv_host_tier) while the indexer's pooled keys, the drafter's rows and the rings stay in VRAM, and the
  # host's plan (app/model_host's card_demand) books a windowed part as its window of cells on the card with the
  # rest of its K/V in the host tier - the made-up pack's shape, CPU only (no GPU, no engine)
  add_executable(glm_kvwindow_test tests/glm_kvwindow_test.cpp)
  target_include_directories(glm_kvwindow_test PRIVATE ${PROJECT_SOURCE_DIR}/models
                           ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/runtime/mem/include
                           ${PROJECT_SOURCE_DIR}/runtime/exec/include ${PROJECT_SOURCE_DIR}/runtime/sample/include
                           ${PROJECT_SOURCE_DIR}/runtime/conv/include ${PROJECT_SOURCE_DIR}/runtime/sched/include)
  target_link_libraries(glm_kvwindow_test PRIVATE glm_model maya_warnings)
  add_test(NAME glm_kvwindow_test COMMAND glm_kvwindow_test)

  # the Ledger route (src/core/glm_mem_route.hpp): the record/un-record pairing against the Ledger
  # (the owner rows, the per-slot backed bytes, the ambient scope's tag) - no GPU, no engine (the fake
  # is the route's own refusing backend; the pointers are integers, never touched)
  add_executable(glm_mem_route_test tests/glm_mem_route_test.cpp)
  target_include_directories(glm_mem_route_test PRIVATE ${PROJECT_SOURCE_DIR}/src/core
                           ${PROJECT_SOURCE_DIR}/runtime/mem/include ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(glm_mem_route_test PRIVATE maya_warnings)
  add_test(NAME glm_mem_route_test COMMAND glm_mem_route_test)
endif()