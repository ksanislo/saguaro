# models/ds4/CMakeLists.txt - the DS4 family (DeepSeek-V4.1-Flash; docs/design/DS4-ON-HOST.md): what the model host
# links on every build - the pack's sizes, the declaration, the registration (ds4_pack.hpp, register.cpp; no device
# code) - and the family's CPU tests. The Model over the engine (ds4_runtime.cpp) needs the engine's objects: the root
# CMakeLists compiles it into maya-ds4 and, with SAGUARO_HOST_DS4, links it into saguaro-model.
add_library(ds4_model STATIC register.cpp)
target_include_directories(ds4_model PUBLIC ${PROJECT_SOURCE_DIR}/models ${PROJECT_SOURCE_DIR}/include
                                            ${PROJECT_SOURCE_DIR}/runtime/mem/include
                                            ${PROJECT_SOURCE_DIR}/runtime/exec/include
                                            ${PROJECT_SOURCE_DIR}/runtime/sample/include)
target_link_libraries(ds4_model PRIVATE maya_warnings)

if(MAYA_BUILD_TESTS)
  # the declaration: the state parts, the caps, the compiled answer_reserve, the KV arithmetic (the
  # engine's ds4_kernels.cuh:33 rows re-derived), the pack's ds4.txt parser - synthetic geometry + a
  # fixture ds4.txt (no GPU, no engine, no pack)
  add_executable(ds4_spec_test tests/ds4_spec_test.cpp)
  # the declaration's headers reach the runtime's seats through saguaro/model/model.hpp (the planner's
  # verdict, the exec plan, the sampler's window type) - the include seats the runtime targets carry
  target_include_directories(ds4_spec_test PRIVATE ${PROJECT_SOURCE_DIR}/models
                           ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/runtime/mem/include
                           ${PROJECT_SOURCE_DIR}/runtime/exec/include ${PROJECT_SOURCE_DIR}/runtime/sample/include)
  target_link_libraries(ds4_spec_test PRIVATE maya_warnings)
  add_test(NAME ds4_spec_test COMMAND ds4_spec_test)

  # the Ledger route (src/ds4/ds4_mem_route.hpp): the record/un-record pairing against the Ledger
  # (the owner rows, the per-slot backed bytes, the ambient scope's tag) - no GPU, no engine (the fake
  # is the route's own refusing backend; the pointers are integers, never touched)
  add_executable(ds4_mem_route_test tests/ds4_mem_route_test.cpp)
  target_include_directories(ds4_mem_route_test PRIVATE ${PROJECT_SOURCE_DIR}/src/ds4
                           ${PROJECT_SOURCE_DIR}/runtime/mem/include ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(ds4_mem_route_test PRIVATE maya_warnings)
  add_test(NAME ds4_mem_route_test COMMAND ds4_mem_route_test)

  # the `ds4-describe` CLI (PLAN-p7-ds4-port-2 unit 2; MANAGER RULING 12-21 Q2): the DS4 ModelSpec's pure
  # describe()/to_json() over a pack's ds4.txt, CPU-only - ARCH 3's `saguaro-<family> --describe <pack>`
  # until the engine binary carries the flag. The engine needs a GPU toolkit to build, so the CLI lands
  # here first (the mem-plan precedent: runtime/mem/src/plan_main.cpp). The same include seats ds4_spec_test
  # carries (the declaration reaches the runtime's seats through saguaro/model/model.hpp); no GPU, no engine.
  add_executable(ds4_describe describe_main.cpp)
  target_include_directories(ds4_describe PRIVATE ${PROJECT_SOURCE_DIR}/models
                           ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/runtime/mem/include
                           ${PROJECT_SOURCE_DIR}/runtime/exec/include ${PROJECT_SOURCE_DIR}/runtime/sample/include)
  target_link_libraries(ds4_describe PRIVATE maya_warnings)
  # the CLI's own end-to-end check: a synthetic pack's ds4.txt -> the ModelSpec JSON (the same fixture the
  # declaration's test writes), asserting the JSON's family / answer_reserve / KV rows and the exit code.
  add_test(NAME ds4_describe_test COMMAND ds4_describe --describe ${PROJECT_SOURCE_DIR}/models/ds4/tests/fixture)
  set_tests_properties(ds4_describe_test PROPERTIES PASS_REGULAR_EXPRESSION "\"family\": \"ds4\"")

  # the pack's sizes, the host's declaration, what it refuses, the state through the host's Store (a made-up pack)
  add_executable(ds4_pack_test tests/ds4_pack_test.cpp ${PROJECT_SOURCE_DIR}/runtime/conv/src/store.cpp
                 ${PROJECT_SOURCE_DIR}/runtime/conv/src/session_io.cpp ${PROJECT_SOURCE_DIR}/runtime/conv/src/session_log.cpp
                 ${PROJECT_SOURCE_DIR}/runtime/mem/src/part_memory_host.cpp)
  target_include_directories(ds4_pack_test PRIVATE ${PROJECT_SOURCE_DIR}/runtime/conv/include)
  target_link_libraries(ds4_pack_test PRIVATE ds4_model Threads::Threads maya_warnings)
  add_test(NAME ds4_pack_test COMMAND ds4_pack_test)

  # (ds4-pictures-144 unit 6) the seat adapter over the engine's tower (ds4_tower.cpp): the IMG1 reader, the
  # SVE1 records the tower answers, the BF16 <-> f32 round trip, a refused picture (and the partial file gone),
  # and the facts the seat reports (peak_bytes / tokens_per_picture / place / on_gpu / device) - against a fake
  # span encoder (the fake card: the seated callback the Ds4Model seats over Model::encode_image).  The tower is
  # pure (no engine, no device), so no GPU and no engine here, as the declaration's test above.
  add_executable(ds4_tower_test tests/ds4_tower_test.cpp ${PROJECT_SOURCE_DIR}/models/ds4/ds4_tower.cpp)
  target_include_directories(ds4_tower_test PRIVATE ${PROJECT_SOURCE_DIR}/models
                           ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/runtime/mem/include
                           ${PROJECT_SOURCE_DIR}/runtime/exec/include ${PROJECT_SOURCE_DIR}/runtime/sample/include
                           ${PROJECT_SOURCE_DIR}/runtime/sched/include)
  target_link_libraries(ds4_tower_test PRIVATE maya_warnings)
  add_test(NAME ds4_tower_test COMMAND ds4_tower_test)

  # (ds4-tiers-145 step 1) the family's experts' store settings (ds4_settings.hpp): each value the old program's
  # flag meant, the settings block over the environment, a bad value refused by name - no engine, no pack, no card
  add_executable(ds4_settings_test tests/ds4_settings_test.cpp)
  target_include_directories(ds4_settings_test PRIVATE ${PROJECT_SOURCE_DIR}/models/ds4
                           ${PROJECT_SOURCE_DIR}/models ${PROJECT_SOURCE_DIR}/include
                           ${PROJECT_SOURCE_DIR}/runtime/mem/include ${PROJECT_SOURCE_DIR}/runtime/exec/include
                           ${PROJECT_SOURCE_DIR}/runtime/sample/include ${PROJECT_SOURCE_DIR}/src/ds4)
  target_link_libraries(ds4_settings_test PRIVATE maya_warnings)
  add_test(NAME ds4_settings_test COMMAND ds4_settings_test)

  # (ds4-elastic-arena-145 step 3) the seat's give-way (DS4_HOST_GIVE_WAY unit 2) over a fake engine: the
  # give_way()/take_back() contract - the engine's card answered only, CacheRoom first then the engine's experts on
  # the give and the other way round on the take, the bytes accounted - and that both run under the engine's mutex,
  # the gap DS4-ON-HOST.md "The mutex, and the gap beside it" names closed.  The engine's objects are the model
  # host's, so the test compiles the seat (ds4_runtime.cpp, its tower ds4_tower.cpp) over a fake maya::ds4::Model
  # defined in the test - no GPU, no engine.  The pair's card test is owed when the switch is measured.
  add_executable(ds4_giveway_test tests/ds4_giveway_test.cpp ${PROJECT_SOURCE_DIR}/models/ds4/ds4_runtime.cpp
                 ${PROJECT_SOURCE_DIR}/models/ds4/ds4_tower.cpp)
  target_include_directories(ds4_giveway_test PRIVATE ${PROJECT_SOURCE_DIR}/models
                           ${PROJECT_SOURCE_DIR}/src/ds4
                           ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/runtime/mem/include
                           ${PROJECT_SOURCE_DIR}/runtime/exec/include ${PROJECT_SOURCE_DIR}/runtime/sample/include
                           ${PROJECT_SOURCE_DIR}/runtime/sched/include)
  target_link_libraries(ds4_giveway_test PRIVATE Threads::Threads maya_warnings)
  add_test(NAME ds4_giveway_test COMMAND ds4_giveway_test)
endif()
