# models/ik2/CMakeLists.txt - Inkling 2 on the model host (docs/design/IK2-ON-HOST.md): the declaration and the Model
# over today's engine. ik2_engine (the root CMakeLists, CUDA and HIP builds) is src/ik2's engine built as a library;
# without it the family declares and plans, and bind() refuses.
add_library(ik2_model STATIC ik2_model.cpp ik2_state.cpp ik2_experts.cpp ik2_tower.cpp)
if(APPLE)   # (for "src/ik2/..." alone: on a file system that ignores case, <version> would be the VERSION file)
  target_compile_options(ik2_model PUBLIC "SHELL:-iquote ${PROJECT_SOURCE_DIR}")
else()
  target_include_directories(ik2_model PUBLIC ${PROJECT_SOURCE_DIR})
endif()
target_include_directories(ik2_model PUBLIC ${PROJECT_SOURCE_DIR}/models ${PROJECT_SOURCE_DIR}/include
                                            ${PROJECT_SOURCE_DIR}/runtime/mem/include ${PROJECT_SOURCE_DIR}/runtime/exec/include
                                            ${PROJECT_SOURCE_DIR}/runtime/sample/include)
target_include_directories(ik2_model PRIVATE ${PROJECT_SOURCE_DIR}/runtime/sched/include)   # img1.hpp (ik2_tower.cpp)
target_link_libraries(ik2_model PUBLIC saguaro_artifact saguaro_experts_tier PRIVATE maya_warnings maya_spec)
target_link_libraries(ik2_model PRIVATE glimmer_vision)   # (the external reader's process: glm_proc.hpp, ik2_tower.cpp)
if(TARGET ik2_engine)
  target_compile_definitions(ik2_model PUBLIC IK2_MODEL_ENGINE=1)
  target_link_libraries(ik2_model PUBLIC ik2_engine)
endif()

if(MAYA_BUILD_TESTS AND NOT WIN32)
  # the geometry, the parts, the visits' addresses, the placement and the refusals over a synthetic GGUF: no GPU
  add_executable(ik2_host_test tests/ik2_host_test.cpp)
  target_link_libraries(ik2_host_test PRIVATE ik2_model maya_warnings)
  # (ik2-kvstream-144: the plan check - host_plan.hpp's card_demand over the declared parts, with the window's
  # cells and the host tier's per-cell bytes booked once; it includes the store's and the picture cache's headers)
  target_include_directories(ik2_host_test PRIVATE ${PROJECT_SOURCE_DIR}/runtime/conv/include
                                                   ${PROJECT_SOURCE_DIR}/runtime/sched/include)
  add_test(NAME ik2_host_test COMMAND ik2_host_test)
  # (ik2-room-144: the plan's bookings under the give-way - the chunk auto_chunk takes, the expert cache's slots and
  # the card's bytes left, for both cards, one and two chats, give on and off; it includes the store's headers too)
  add_executable(ik2_spec_test tests/ik2_spec_test.cpp)
  target_link_libraries(ik2_spec_test PRIVATE ik2_model maya_warnings)
  target_include_directories(ik2_spec_test PRIVATE ${PROJECT_SOURCE_DIR}/runtime/conv/include
                                                   ${PROJECT_SOURCE_DIR}/runtime/sched/include)
  add_test(NAME ik2_spec_test COMMAND ik2_spec_test)
  # a conversation's save and restore through the host's store, in host memory
  add_executable(ik2_store_test tests/ik2_store_test.cpp ${PROJECT_SOURCE_DIR}/runtime/conv/src/store.cpp
                 ${PROJECT_SOURCE_DIR}/runtime/conv/src/session_io.cpp ${PROJECT_SOURCE_DIR}/runtime/conv/src/session_log.cpp ${PROJECT_SOURCE_DIR}/runtime/mem/src/part_memory_host.cpp)
  target_include_directories(ik2_store_test PRIVATE ${PROJECT_SOURCE_DIR}/runtime/conv/include)
  target_link_libraries(ik2_store_test PRIVATE ik2_model Threads::Threads maya_warnings)
  add_test(NAME ik2_store_test COMMAND ik2_store_test)
  # the hosted engine's calls: one that throws ends in an error, a read's stop flag
  add_executable(ik2_hosted_call_test tests/ik2_hosted_call_test.cpp)
  target_link_libraries(ik2_hosted_call_test PRIVATE Threads::Threads maya_warnings)
  add_test(NAME ik2_hosted_call_test COMMAND ik2_hosted_call_test)
  # the picture tower's encode over the fake reader (ik2-pictures-144): the seat's contract on CPU - the IMG1
  # blob's pictures to the reader one at a time, its SVE1 records joined in prompt order, its refusals said by
  # name, the READY width check, set_gpu / release / release_idle's lifecycle.  No GPU, no model, no card.
  add_executable(ik2_fake_vision tests/ik2_fake_vision.cpp)
  target_link_libraries(ik2_fake_vision PRIVATE maya_warnings)
  add_executable(ik2_tower_test tests/ik2_tower_test.cpp)
  target_include_directories(ik2_tower_test PRIVATE ${PROJECT_SOURCE_DIR}/runtime/sched/include)   # img1.hpp
  target_link_libraries(ik2_tower_test PRIVATE ik2_model Threads::Threads maya_warnings)
  add_dependencies(ik2_tower_test ik2_fake_vision)
  add_test(NAME ik2_tower_test COMMAND ik2_tower_test)
  # the family's drafters (ik2-draft-144's steps 2 / 3): the prompt lookup's proposals over synthetic text, the
  # DSpark wrapper's shape and its refusals without the engine, and the model's drafter() wiring. No GPU.
  add_executable(ik2_lookup_test tests/ik2_lookup_test.cpp)
  target_link_libraries(ik2_lookup_test PRIVATE ik2_model maya_warnings)
  add_test(NAME ik2_lookup_test COMMAND ik2_lookup_test)
  if(TARGET ik2_engine)   # (a card check, run by hand: REPORT-ik2-host-143.md)
    add_executable(ik2_card_test tests/ik2_card_test.cpp)
    target_link_libraries(ik2_card_test PRIVATE ik2_model ${_maya_gpu_runtime_target} maya_warnings)
  endif()
endif()
