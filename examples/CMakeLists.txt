# Examples directory

# Simple WMMA example
add_executable(simple_wmma_example
    simple_wmma_example.cpp
)

# Data flow test
add_executable(test_data_flow
    test_data_flow.cpp
)

# Shared memory basic test
add_executable(test_shared_memory_basic
    test_shared_memory_basic.cpp
)


# Link libraries for simple example
target_link_libraries(simple_wmma_example
    PRIVATE
        arch_explore_core
        arch_explore_utils
        arch_explore_memory
        arch_explore_wmma
)

# Link libraries for data flow test
target_link_libraries(test_data_flow
    PRIVATE
        arch_explore_core
        arch_explore_utils
        arch_explore_memory
        arch_explore_wmma
)

# Link libraries for shared memory test
target_link_libraries(test_shared_memory_basic
    PRIVATE
        arch_explore_core
        arch_explore_utils
        arch_explore_memory
)


# Include directories
target_include_directories(simple_wmma_example
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
)

target_include_directories(test_data_flow
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
)


# Compiler flags
target_compile_options(simple_wmma_example
    PRIVATE
        -Wall
        -Wextra
        -Werror
        -pedantic
        -std=c++17
)

target_compile_options(test_data_flow
    PRIVATE
        -Wall
        -Wextra
        -Werror
        -pedantic
        -std=c++17
)

