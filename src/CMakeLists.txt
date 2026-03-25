# src/CMakeLists.txt
# Main library target
add_library(arch_explore_core)

# Add subdirectories
add_subdirectory(core)
add_subdirectory(utils)
add_subdirectory(tests)

# Public include directory
target_include_directories(arch_explore_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>
        $<INSTALL_INTERFACE:include>
)