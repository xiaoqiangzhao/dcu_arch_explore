# src/CMakeLists.txt
# Main library target (interface library since it just aggregates other libs)
add_library(arch_explore_core INTERFACE)

# Add subdirectories
add_subdirectory(core)
add_subdirectory(utils)
add_subdirectory(memory)
add_subdirectory(wmma)
add_subdirectory(tests)

# Public include directory
target_include_directories(arch_explore_core
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>
        $<INSTALL_INTERFACE:include>
)