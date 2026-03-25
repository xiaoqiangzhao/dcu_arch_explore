# src/core/CMakeLists.txt

# Core library for WMMA hardware models
add_library(core STATIC
    placeholder.cpp
)

# Target properties
target_include_directories(core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

# Source files will be added here as we implement the WMMA components
# target_sources(core PRIVATE
#     wmma.cpp
#     tensor_core.cpp
#     shared_memory.cpp
#     matrix_load_store.cpp
# )