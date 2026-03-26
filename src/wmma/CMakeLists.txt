# WMMA components library
add_library(arch_explore_wmma
    tensor_core.cpp
    # wmma_instruction.cpp
    # performance.cpp
)

# Link dependencies
target_link_libraries(arch_explore_wmma
    PRIVATE
        arch_explore_core
        arch_explore_memory
)

# Include directories
target_include_directories(arch_explore_wmma
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
)

# Compiler flags
target_compile_options(arch_explore_wmma
    PRIVATE
        -Wall
        -Wextra
        -Werror
        -pedantic
        -std=c++17
)