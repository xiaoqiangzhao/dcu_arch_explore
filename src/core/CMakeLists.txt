# src/core/CMakeLists.txt
# Core utilities library
add_library(arch_explore_core_utils)

# Source files will be added in later tasks
target_sources(arch_explore_core_utils
    PRIVATE
        dummy.cpp
)

# Link to main library
target_link_libraries(arch_explore_core
    INTERFACE
        arch_explore_core_utils
)