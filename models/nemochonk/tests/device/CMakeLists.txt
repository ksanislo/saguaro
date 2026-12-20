# NemoChonk's device kernels on the CPU: kernels/dsa.cu is ordinary C++ once tests/device/cuda_runtime.h stands in
# for CUDA's keywords, so this target compiles the SAME source as C++ (the LANGUAGE property is scoped to this
# subdirectory, so the family's GPU build still compiles it with nvcc / hipcc) and runs the kernels one thread
# at a time - blockDim 1, which is exactly when a block's __shared__ array and a local one are the same thing -
# against the CPU core the fixtures already pin.
add_executable(nemochonk_dsa_device_test dsa_device_test.cpp ${CMAKE_CURRENT_SOURCE_DIR}/../../kernels/dsa.cu)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/../../kernels/dsa.cu PROPERTIES LANGUAGE CXX)
target_include_directories(nemochonk_dsa_device_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(nemochonk_dsa_device_test PRIVATE nemochonk_kernels maya_warnings)
add_test(NAME nemochonk_dsa_device_test COMMAND nemochonk_dsa_device_test)
set_tests_properties(nemochonk_dsa_device_test PROPERTIES LABELS nemochonk)

# N0.6: the same for the MQA kernels (kernels/mqa.cu as C++), driven one thread at a time against the host
# entries the fixtures' test pins (kernels/mqa.cpp).
add_executable(nemochonk_mqa_device_test mqa_device_test.cpp ${CMAKE_CURRENT_SOURCE_DIR}/../../kernels/mqa.cu)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/../../kernels/mqa.cu PROPERTIES LANGUAGE CXX)
target_include_directories(nemochonk_mqa_device_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/models)
target_link_libraries(nemochonk_mqa_device_test PRIVATE nemochonk_kernels maya_warnings)
add_test(NAME nemochonk_mqa_device_test COMMAND nemochonk_mqa_device_test)
set_tests_properties(nemochonk_mqa_device_test PROPERTIES LABELS nemochonk)
