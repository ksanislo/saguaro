# models/glm/CMakeLists.txt - the GLM family (GLM-5.3-Flash) for the model host: its declaration and plan (glm_spec.hpp,
# glm_pack.hpp - host code, every build), its picture tower over the external vision-glm program (glm_tower.cpp -
# host code, every build; the program's process driver is glimmer_vision's, as QFN's reader's is), and its Model over
# the engine (glm_model.cpp - with CUDA or HIP; without them bind() refuses).
add_library(glm_model STATIC glm_model.cpp glm_tower.cpp register.cpp)
target_include_directories(glm_model PUBLIC ${PROJECT_SOURCE_DIR}/models ${PROJECT_SOURCE_DIR}/include
                           ${PROJECT_SOURCE_DIR}/runtime/mem/include ${PROJECT_SOURCE_DIR}/runtime/exec/include
                           ${PROJECT_SOURCE_DIR}/runtime/sample/include)
target_include_directories(glm_model PRIVATE ${PROJECT_SOURCE_DIR}/runtime/sched/include)   # img1.hpp (the tower's blob)
target_link_libraries(glm_model PRIVATE glimmer_vision maya_warnings)   # (the external reader's process: glm_proc.hpp)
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

  # the batched drafts' rule (src/core/glm_draft_batch.hpp, PLAN-glm-draft-batch-144 items 1 and 3): which of a step's
  # conversations the host drafts together, the group and slot of the NextN block's draft buffers each takes, why each
  # one left out sits out, and that the window-cache fill reads no picture rows - the rule the engine's
  # host_draft_batch_run runs, pure host C++ (no GPU, no engine, no pack)
  add_executable(glm_draft_batch_test tests/glm_draft_batch_test.cpp)
  target_include_directories(glm_draft_batch_test PRIVATE ${PROJECT_SOURCE_DIR}/src/core)
  target_link_libraries(glm_draft_batch_test PRIVATE maya_warnings)
  add_test(NAME glm_draft_batch_test COMMAND glm_draft_batch_test)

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

  # the picture tower (glm-pictures-144 unit 6, step 1): the lifecycle of the tower over the external
  # vision-glm program on a FAKE program (tests/fake_vision_glm.cpp - deterministic records, no mtmd, no
  # mmproj, no device): the refusals, the cold encode, the answer's join, the seat's facts, R1's place,
  # the backend's flip, the card-fallback, the abandon, the elastic facts. The fake program's file is
  # handed to the test as FAKE_VISION_GLM (the glimmer fake_vision_reader pattern).  (Named glm_pic_tower_test:
  # glimmer's glm_tower_test is a different family's tower test and CMake target names are global.)
  add_executable(fake_vision_glm tests/fake_vision_glm.cpp)
  set_target_properties(fake_vision_glm PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED YES)
  add_executable(glm_pic_tower_test tests/glm_pic_tower_test.cpp)
  target_compile_definitions(glm_pic_tower_test PRIVATE FAKE_VISION_GLM="$<TARGET_FILE:fake_vision_glm>")
  target_include_directories(glm_pic_tower_test PRIVATE ${PROJECT_SOURCE_DIR}/runtime/sched/include)   # img1.hpp
  add_dependencies(glm_pic_tower_test fake_vision_glm)
  target_link_libraries(glm_pic_tower_test PRIVATE glm_model maya_warnings)
  add_test(NAME glm_pic_tower_test COMMAND glm_pic_tower_test)
  set_tests_properties(glm_pic_tower_test PROPERTIES TIMEOUT 300)

  # the family's picture helpers (glm-pictures-144 unit 6, step 2): seat_image_rows - the read's pictures as the
  # engine's image rows (one absolute position a row, the rows contiguous in prompt order, the two refusals by
  # name) - and the loan / cap figures and the tuning's roads, pinned.  Pure (glm_pictures.hpp - no device, no
  # engine, no pack); the prefill splice that hands it to the engine needs the engine and is the manager's card
  # check (the REPORT names it).
  add_executable(glm_pictures_test tests/glm_pictures_test.cpp)
  target_include_directories(glm_pictures_test PRIVATE ${PROJECT_SOURCE_DIR}/models ${PROJECT_SOURCE_DIR}/include
                           ${PROJECT_SOURCE_DIR}/runtime/mem/include ${PROJECT_SOURCE_DIR}/runtime/exec/include
                           ${PROJECT_SOURCE_DIR}/runtime/sample/include)
  target_link_libraries(glm_pictures_test PRIVATE maya_warnings)
  add_test(NAME glm_pictures_test COMMAND glm_pictures_test)
endif()