# src/tests/CMakeLists.txt

# Test executable
add_executable(tests
    placeholder.cpp
)

# Link with core and utils libraries
target_link_libraries(tests core utils)

# Test source files will be added here
# target_sources(tests PRIVATE
#     test_wmma.cpp
#     test_tensor_core.cpp
#     test_shared_memory.cpp
#     test_matrix_load_store.cpp
#     test_logger.cpp
#     test_perf_metrics.cpp
# )