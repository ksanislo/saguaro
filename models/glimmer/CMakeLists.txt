# Muse Glimmer family. GL0.1: the reference fixtures every GL0 kernel test reads.
add_library(glimmer_ref INTERFACE)
target_include_directories(glimmer_ref INTERFACE ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(glimmer_ref INTERFACE maya_artifact)
target_compile_definitions(glimmer_ref INTERFACE GLIMMER_FIXTURE_DIR="${PROJECT_BINARY_DIR}/glimmer-fixtures")

# GL0.2: the loader + describe() + --describe CLI. The library is the header under loader/ (reachable through
# glimmer_ref's include path, like ref/fixture.hpp); this is the family's one executable.
add_executable(glimmer_describe loader/describe_main.cpp)
target_link_libraries(glimmer_describe PRIVATE glimmer_ref)

if(MAYA_BUILD_TESTS)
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
    # GL0.2: the loader's C++ test (the tiny + slice fixtures, the real geometry at the plan's section 3
    # numbers, the mmproj, the unsupported-type lines, the refusals) and the CLI's Python test (synthetic
    # real-geometry headers: every published type maps or is refused with one line naming tensor and type)
    add_executable(glimmer_loader_test tests/loader_test.cpp)
    target_link_libraries(glimmer_loader_test PRIVATE glimmer_ref)
    add_test(NAME glimmer_loader_test COMMAND glimmer_loader_test)
    set_tests_properties(glimmer_loader_test PROPERTIES FIXTURES_REQUIRED glimmer_fixtures LABELS glimmer)
    add_test(NAME glimmer_loader_py
             COMMAND ${MAYA_PYTHON3} ${PROJECT_SOURCE_DIR}/tools/glimmer/test_loader.py
                     --describe-bin $<TARGET_FILE:glimmer_describe>)
    set_tests_properties(glimmer_loader_py PROPERTIES LABELS glimmer)
  else()
    message(WARNING "glimmer: python3 not found - glimmer_fixtures, glimmer_ref_test, glimmer_loader_test "
                    "and glimmer_loader_py are NOT registered")
  endif()
endif()
