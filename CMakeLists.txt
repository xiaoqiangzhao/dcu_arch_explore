# Root CMakeLists.txt
cmake_minimum_required(VERSION 3.10)
project(arch_explore VERSION 0.1.0 LANGUAGES CXX)

# Set policy to allow linking to targets in parent directories (required for CMake 3.13+)
cmake_policy(SET CMP0079 NEW)

# C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Warnings
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wall -Wextra -Wpedantic -Werror)
endif()

# Build types
set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS Debug Release)

# Enable testing
enable_testing()

# Add subdirectories
add_subdirectory(src)

# Add scripts directory if it exists
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/scripts/CMakeLists.txt)
    add_subdirectory(scripts)
endif()

# Add examples directory if it exists
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/examples/CMakeLists.txt)
    add_subdirectory(examples)
endif()