# NemoChonk (Mistral 5 Nano) family. N0.1: the reference fixtures every N0 kernel test reads.
add_library(nemochonk_ref INTERFACE)
target_include_directories(nemochonk_ref INTERFACE ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(nemochonk_ref INTERFACE maya_artifact)
target_compile_definitions(nemochonk_ref INTERFACE NEMOCHONK_FIXTURE_DIR="${PROJECT_BINARY_DIR}/nemochonk-fixtures")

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
  else()
    message(WARNING "nemochonk: python3 not found - nemochonk_fixtures and nemochonk_ref_test are NOT registered")
  endif()
endif()
