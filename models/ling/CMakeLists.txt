# models/ling/CMakeLists.txt - Ling-3.2-air (bailingmoe3) on the model host: the declaration (ling_spec.hpp), the
# registration, and over ling_engine (src/ling, the root CMakeLists) the Model.  A build without ling_engine declares
# and plans; its bind() refuses by name.
set(_ling_inc ${PROJECT_SOURCE_DIR}/models ${PROJECT_SOURCE_DIR}/src/ling ${PROJECT_SOURCE_DIR}/include
              ${PROJECT_SOURCE_DIR}/runtime/mem/include ${PROJECT_SOURCE_DIR}/runtime/exec/include
              ${PROJECT_SOURCE_DIR}/runtime/sample/include ${PROJECT_SOURCE_DIR}/runtime/experts/include
              ${PROJECT_SOURCE_DIR}/runtime/sched/include)
add_library(ling_model STATIC register.cpp)
target_include_directories(ling_model PRIVATE ${_ling_inc} INTERFACE ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(ling_model PRIVATE maya_warnings)
if(TARGET ling_engine)
  target_sources(ling_model PRIVATE ling_host.cu)
  target_compile_definitions(ling_model PRIVATE LING_HOST_ENGINE=1)
  target_link_libraries(ling_model PRIVATE ling_engine)
  if(MAYA_ENABLE_HIP)   # (the root's HIP GLOB covers src/ bench/ tests/ only)
    set_source_files_properties(ling_host.cu PROPERTIES LANGUAGE HIP)
    target_link_libraries(ling_model PRIVATE maya_hip_runtime)
  endif()
  get_target_property(_ling_cuda_archs ling_engine CUDA_ARCHITECTURES)
  if(_ling_cuda_archs)
    set_target_properties(ling_model PROPERTIES CUDA_ARCHITECTURES "${_ling_cuda_archs}")
  endif()
endif()

if(MAYA_BUILD_TESTS)
  # a made-up GGUF (headers and a few KB of rows): the geometry, the parts, the placement, the plan, the refusals; the
  # parts through the conversation store (grow, checkpoint, park, save, load)
  add_executable(ling_spec_test tests/ling_spec_test.cpp register.cpp ${PROJECT_SOURCE_DIR}/runtime/conv/src/store.cpp
                                ${PROJECT_SOURCE_DIR}/runtime/conv/src/session_io.cpp ${PROJECT_SOURCE_DIR}/runtime/conv/src/session_log.cpp
                                ${PROJECT_SOURCE_DIR}/runtime/mem/src/part_memory_host.cpp)
  target_include_directories(ling_spec_test PRIVATE ${_ling_inc} ${PROJECT_SOURCE_DIR}/runtime/conv/include)
  find_package(Threads REQUIRED)
  target_link_libraries(ling_spec_test PRIVATE Threads::Threads)
  add_test(NAME ling_spec_test COMMAND ling_spec_test)

  # unit 3 (PLAN-ling-experts-144): the experts on the shared expert tiers - the layout from the GGUF, the RAM
  # store and the drive's read cache behind one source, the give-way and its way back.  No GPU, no engine: the
  # tier is host code (src/ling/ling_expert_tier.hpp over runtime/experts).
  add_executable(ling_expert_tier_test tests/ling_expert_tier_test.cpp)
  target_include_directories(ling_expert_tier_test PRIVATE ${_ling_inc} ${PROJECT_SOURCE_DIR}/runtime/experts/include)
  target_link_libraries(ling_expert_tier_test PRIVATE saguaro_experts_tier Threads::Threads)
  add_test(NAME ling_expert_tier_test COMMAND ling_expert_tier_test)
  # the drafter's and the window's rules with no card: what a decode window commits after the host has chosen, when
  # the KDA states roll back, where the drafter's catch-up starts, and what LingDrafter hands the host
  add_executable(ling_draft_test tests/ling_draft_test.cpp)
  target_include_directories(ling_draft_test PRIVATE ${_ling_inc})
  add_test(NAME ling_draft_test COMMAND ling_draft_test)
  # the shared step's rules with no card (ling-batch-144 step 1): when a step's rows run in one forward, and the
  # sentinels their state positions carry while the call runs
  add_executable(ling_rows_test tests/ling_rows_test.cpp)
  target_include_directories(ling_rows_test PRIVATE ${_ling_inc})
  add_test(NAME ling_rows_test COMMAND ling_rows_test)
  # pictures' positions: a prompt read in pieces, cut or stopped anywhere, has the positions of one whole read
  add_executable(ling_mrope_test tests/ling_mrope_test.cpp)
  target_include_directories(ling_mrope_test PRIVATE ${_ling_inc})
  add_test(NAME ling_mrope_test COMMAND ling_mrope_test)
  # LingTower's place() (REVIEW-RESULT F1, unit 5): R1's order as a pure function of the facts - a request the
  # facts place off the card ends that request only, so the next request with the room it needs now is placed on
  # the card again.  place() reads the facts and the backend flag alone: no card, no encode, the tower never
  # loads.  The seat adapter lives in ling_host.cu, so the test runs over the engine build - on the host.
  if(TARGET ling_engine)
    add_executable(ling_tower_test tests/ling_tower_test.cpp)
    target_include_directories(ling_tower_test PRIVATE ${_ling_inc})
    target_link_libraries(ling_tower_test PRIVATE ling_model)
    add_test(NAME ling_tower_test COMMAND ling_tower_test)
  endif()
endif()
