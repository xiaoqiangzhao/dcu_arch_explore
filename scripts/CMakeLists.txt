# Benchmark runner executable
add_executable(run_benchmarks
    run_benchmarks.cpp
)

# Link libraries
target_link_libraries(run_benchmarks
    PRIVATE
        arch_explore_core
        arch_explore_utils
        arch_explore_memory
        arch_explore_wmma
)

# Include directories
target_include_directories(run_benchmarks
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
)

# Compiler flags
target_compile_options(run_benchmarks
    PRIVATE
        -Wall
        -Wextra
        -Werror
        -pedantic
        -std=c++17
)