# Memory system components
add_library(arch_explore_memory STATIC
    shared_memory.cpp
    register_file.cpp
    memory_access_pattern.cpp
    address_generator.cpp
)

target_include_directories(arch_explore_memory
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(arch_explore_memory
    PRIVATE
        arch_explore_core
        arch_explore_utils
)

# Add warnings and standards
target_compile_options(arch_explore_memory PRIVATE
    -Wall -Wextra -Werror
    -Wno-unused-parameter
)

target_compile_features(arch_explore_memory PRIVATE cxx_std_17)