# models/mm3 - MiniMax-M3.1-Flash on the model host (docs/design/MM3-ON-HOST.md): plain C++ over the engine's headers
# without a GPU include; the engine itself is the root's mm3_engine, linked where that is built.
add_library(mm3_model STATIC mm3_runtime.cpp mm3_tower.cpp register.cpp)
target_include_directories(mm3_model PUBLIC ${PROJECT_SOURCE_DIR}/models ${PROJECT_SOURCE_DIR}/include
                                             ${PROJECT_SOURCE_DIR}/runtime/mem/include
                                             ${PROJECT_SOURCE_DIR}/runtime/exec/include
                                             ${PROJECT_SOURCE_DIR}/runtime/sample/include
                                      PRIVATE ${PROJECT_SOURCE_DIR}/src/mm3 ${PROJECT_SOURCE_DIR}/src/ds4)
target_link_libraries(mm3_model PRIVATE maya_warnings)
if(TARGET mm3_engine)
  target_compile_definitions(mm3_model PRIVATE SAGUARO_MM3_ENGINE=1)
  target_link_libraries(mm3_model PUBLIC mm3_engine)
endif()

if(MAYA_BUILD_TESTS)
  # a made-up small pack: the declaration, the placement, the state parts as the engine's per-layer caches, and a chat
  # through the runtime's store with a K/V window
  add_executable(mm3_spec_test tests/mm3_spec_test.cpp ${PROJECT_SOURCE_DIR}/runtime/conv/src/store.cpp
                 ${PROJECT_SOURCE_DIR}/runtime/conv/src/session_io.cpp ${PROJECT_SOURCE_DIR}/runtime/conv/src/session_log.cpp
                 ${PROJECT_SOURCE_DIR}/runtime/mem/src/part_memory_host.cpp)
  target_include_directories(mm3_spec_test PRIVATE ${PROJECT_SOURCE_DIR}/src/mm3 ${PROJECT_SOURCE_DIR}/runtime/conv/include
                                             ${PROJECT_SOURCE_DIR}/runtime/sched/include)
  # (mm3-experts-145 step 1: the give-way's test rides on the shared residency - the policy's give_up over a fake
  #  Mover on the engine's slot tables; a CPU build has no mm3_engine, so the test links the policy directly)
  target_link_libraries(mm3_spec_test PRIVATE mm3_model Threads::Threads maya_warnings saguaro_experts_residency)
  add_test(NAME mm3_spec_test COMMAND mm3_spec_test)
  # (mm3-promote-145 step 2: the lane's split and the load's headroom - the shared rules (runtime/experts'
  # cpu_lane.hpp's lane_stage over LaneCosts, ram_budget.hpp's headroom_bytes) against the engine's old ones, the
  # same timings give the same split at 1, 2 and 4 cards and on 2 NUMA nodes; pure host, no engine, no card - the
  # root's mm3 lane tests sit behind the GPU guard, this one rides the CPU build like mm3_spec_test does)
  add_executable(mm3_lane_split_test ${PROJECT_SOURCE_DIR}/tests/mm3_lane_split_test.cpp)
  target_include_directories(mm3_lane_split_test PRIVATE ${PROJECT_SOURCE_DIR}/runtime/experts/include)
  add_test(NAME mm3_lane_split_test COMMAND mm3_lane_split_test)
  # (mm3-stages-144 unit 6) StagesDrive over a fake pipe, on CPU: the host's lanes over the engine's pipe_tick and a
  # read beside the steps - no engine, no card (the header is plain data and std::function, so the test links neither)
  add_executable(mm3_stages_test tests/mm3_stages_test.cpp)
  target_include_directories(mm3_stages_test PRIVATE ${PROJECT_SOURCE_DIR}/models)
  target_link_libraries(mm3_stages_test PRIVATE Threads::Threads maya_warnings)
  add_test(NAME mm3_stages_test COMMAND mm3_stages_test)
endif()
