# src/utils/CMakeLists.txt
# Utilities library (logging, etc.)
add_library(arch_explore_utils)

# Add to src/utils/CMakeLists.txt after add_library line
target_sources(arch_explore_utils
    PRIVATE
        logging/logger.cpp
        logging/public_interface.cpp  # Add this
)

target_include_directories(arch_explore_utils
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)

# Link to main library
target_link_libraries(arch_explore_core
    INTERFACE
        arch_explore_utils
)