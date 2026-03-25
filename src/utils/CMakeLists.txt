# src/utils/CMakeLists.txt

# Utility library for logging, debugging, and performance measurement
add_library(utils STATIC
    placeholder.cpp
)

# Target properties
target_include_directories(utils PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

# Source files will be added here as we implement utilities
# target_sources(utils PRIVATE
#     logger.cpp
#     debug.cpp
#     perf_metrics.cpp
#     data_layout.cpp
# )