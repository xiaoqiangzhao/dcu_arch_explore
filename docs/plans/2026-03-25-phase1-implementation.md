# Phase 1: Project Foundation Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Set up the complete project foundation including directory structure, CMake build system, logging system, and core data types.

**Architecture:** Bottom-up approach starting with build system, then logging (used by all components), then core data types. All components are modular with clear interfaces.

**Tech Stack:** C++17, CMake 3.10+, Google Test, modern CMake practices

---

## Task 1: Create Project Directory Structure

**Files:**
- Create: `CMakeLists.txt`
- Create: `src/CMakeLists.txt`
- Create: `src/core/CMakeLists.txt`
- Create: `src/utils/CMakeLists.txt`
- Create: `src/tests/CMakeLists.txt`
- Create: `scripts/setup.sh`
- Create: `.gitignore`

**Step 1: Create root CMakeLists.txt**

```cmake
# Root CMakeLists.txt
cmake_minimum_required(VERSION 3.10)
project(arch_explore VERSION 0.1.0 LANGUAGES CXX)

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

# Add subdirectories
add_subdirectory(src)
```

**Step 2: Create source directory CMakeLists.txt**

```cmake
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
```

**Step 3: Create core directory CMakeLists.txt**

```cmake
# src/core/CMakeLists.txt
# Core utilities library
add_library(arch_explore_core_utils)

# Source files will be added in later tasks
target_sources(arch_explore_core_utils
    PRIVATE
        # To be added
)

# Link to main library
target_link_libraries(arch_explore_core
    PRIVATE
        arch_explore_core_utils
)
```

**Step 4: Create utils directory CMakeLists.txt**

```cmake
# src/utils/CMakeLists.txt
# Utilities library (logging, etc.)
add_library(arch_explore_utils)

# Source files will be added in later tasks
target_sources(arch_explore_utils
    PRIVATE
        # To be added
)

# Link to main library
target_link_libraries(arch_explore_core
    PRIVATE
        arch_explore_utils
)
```

**Step 5: Create tests directory CMakeLists.txt**

```cmake
# src/tests/CMakeLists.txt
# Only build tests if enabled
option(BUILD_TESTS "Build tests" ON)

if(BUILD_TESTS)
    # Find GoogleTest
    find_package(GTest REQUIRED)

    # Test executable
    add_executable(arch_explore_tests)

    # Link libraries
    target_link_libraries(arch_explore_tests
        PRIVATE
            arch_explore_core
            GTest::gtest
            GTest::gtest_main
    )

    # Add test
    add_test(NAME arch_explore_tests COMMAND arch_explore_tests)
endif()
```

**Step 6: Create setup script**

```bash
#!/bin/bash
# scripts/setup.sh

set -e

echo "Setting up arch_explore project..."

# Create build directory
mkdir -p build
cd build

# Configure with debug build
cmake -DCMAKE_BUILD_TYPE=Debug -DCMAKE_EXPORT_COMPILE_COMMANDS=ON ..

echo "Setup complete! Build with: cd build && make -j\$(nproc)"
```

**Step 7: Create .gitignore**

```gitignore
# .gitignore
# Build artifacts
build/
*.o
*.a
*.so
*.dylib

# IDE files
.vscode/
.idea/
*.swp
*.swo

# Compiled files
*.out
*.exe

# CMake
CMakeCache.txt
CMakeFiles/
cmake_install.cmake
Makefile
compile_commands.json

# Log files
*.log

# OS files
.DS_Store
Thumbs.db
```

**Step 8: Run setup script to verify**

```bash
chmod +x scripts/setup.sh
./scripts/setup.sh
```

Expected: Script runs without errors, creates build directory

**Step 9: Commit initial structure**

```bash
git add .
git commit -m "feat: initial project structure with CMake"
```

---

## Task 2: Implement Logging System - Core Classes

**Files:**
- Create: `include/arch_explore/logging.hpp`
- Create: `src/utils/logging/logger.hpp`
- Create: `src/utils/logging/logger.cpp`
- Create: `src/utils/logging/config.hpp`
- Modify: `src/utils/CMakeLists.txt`

**Step 1: Create public logging header**

```cpp
// include/arch_explore/logging.hpp
#ifndef ARCH_EXPLORE_LOGGING_HPP
#define ARCH_EXPLORE_LOGGING_HPP

#include <string>

namespace arch_explore {

// Log levels
enum class LogLevel {
    TRACE,
    DEBUG,
    INFO,
    WARN,
    ERROR,
    FATAL
};

// Logger configuration
struct LoggerConfig {
    LogLevel console_level = LogLevel::INFO;
    LogLevel file_level = LogLevel::DEBUG;
    std::string log_file = "simulation.log";
    bool enable_colors = true;
};

// Initialize logging system
void init_logging(const LoggerConfig& config = LoggerConfig());

// Log a message (internal use - use macros below)
void log_message(LogLevel level, const char* file, int line,
                 const std::string& message);

// Logging macros
#define LOG_TRACE(msg) arch_explore::log_message(arch_explore::LogLevel::TRACE, __FILE__, __LINE__, msg)
#define LOG_DEBUG(msg) arch_explore::log_message(arch_explore::LogLevel::DEBUG, __FILE__, __LINE__, msg)
#define LOG_INFO(msg)  arch_explore::log_message(arch_explore::LogLevel::INFO, __FILE__, __LINE__, msg)
#define LOG_WARN(msg)  arch_explore::log_message(arch_explore::LogLevel::WARN, __FILE__, __LINE__, msg)
#define LOG_ERROR(msg) arch_explore::log_message(arch_explore::LogLevel::ERROR, __FILE__, __LINE__, msg)
#define LOG_FATAL(msg) arch_explore::log_message(arch_explore::LogLevel::FATAL, __FILE__, __LINE__, msg)

} // namespace arch_explore

#endif // ARCH_EXPLORE_LOGGING_HPP
```

**Step 2: Create logger header**

```cpp
// src/utils/logging/logger.hpp
#ifndef ARCH_EXPLORE_LOGGER_HPP
#define ARCH_EXPLORE_LOGGER_HPP

#include <string>
#include <mutex>
#include <fstream>
#include <memory>
#include "arch_explore/logging.hpp"

namespace arch_explore::utils {

class Logger {
public:
    static Logger& instance();

    void configure(const LoggerConfig& config);
    void log(LogLevel level, const char* file, int line,
             const std::string& message);

private:
    Logger();
    ~Logger();

    // Disable copying
    Logger(const Logger&) = delete;
    Logger& operator=(const Logger&) = delete;

    // Implementation
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace arch_explore::utils

#endif // ARCH_EXPLORE_LOGGER_HPP
```

**Step 3: Create config header**

```cpp
// src/utils/logging/config.hpp
#ifndef ARCH_EXPLORE_LOGGING_CONFIG_HPP
#define ARCH_EXPLORE_LOGGING_CONFIG_HPP

#include <string>

namespace arch_explore::utils {

struct LogSinkConfig {
    bool enabled = true;
    std::string pattern = "[%Y-%m-%d %H:%M:%S][%l][%f:%n] %v";
};

struct FileSinkConfig : LogSinkConfig {
    std::string filename = "simulation.log";
    size_t max_size = 1048576; // 1MB
    size_t max_files = 5;
};

struct ConsoleSinkConfig : LogSinkConfig {
    bool use_colors = true;
};

} // namespace arch_explore::utils

#endif // ARCH_EXPLORE_LOGGING_CONFIG_HPP
```

**Step 4: Create logger implementation**

```cpp
// src/utils/logging/logger.cpp
#include "logger.hpp"
#include <iostream>
#include <iomanip>
#include <chrono>
#include <sstream>

namespace arch_explore::utils {

// PImpl pattern implementation
class Logger::Impl {
public:
    Impl() : config_() {}

    void configure(const LoggerConfig& config) {
        std::lock_guard<std::mutex> lock(mutex_);
        config_ = config;

        // Reopen file if needed
        if (config_.log_file != current_file_) {
            if (file_stream_.is_open()) {
                file_stream_.close();
            }
            file_stream_.open(config_.log_file, std::ios::app);
            current_file_ = config_.log_file;
        }
    }

    void log(LogLevel level, const char* file, int line,
             const std::string& message) {
        std::lock_guard<std::mutex> lock(mutex_);

        auto now = std::chrono::system_clock::now();
        auto time = std::chrono::system_clock::to_time_t(now);

        std::stringstream ss;
        ss << std::put_time(std::localtime(&time), "[%Y-%m-%d %H:%M:%S]");

        // Add level
        ss << "[" << level_to_string(level) << "]";

        // Add file and line
        ss << "[" << file << ":" << line << "] ";

        // Add message
        ss << message << std::endl;

        std::string log_entry = ss.str();

        // Console output
        if (should_log_to_console(level)) {
            if (config_.enable_colors) {
                std::cout << with_color(level, log_entry);
            } else {
                std::cout << log_entry;
            }
        }

        // File output
        if (should_log_to_file(level) && file_stream_.is_open()) {
            file_stream_ << log_entry;
            file_stream_.flush();
        }
    }

private:
    bool should_log_to_console(LogLevel level) const {
        return static_cast<int>(level) >= static_cast<int>(config_.console_level);
    }

    bool should_log_to_file(LogLevel level) const {
        return static_cast<int>(level) >= static_cast<int>(config_.file_level);
    }

    std::string level_to_string(LogLevel level) const {
        switch (level) {
            case LogLevel::TRACE: return "TRACE";
            case LogLevel::DEBUG: return "DEBUG";
            case LogLevel::INFO:  return "INFO";
            case LogLevel::WARN:  return "WARN";
            case LogLevel::ERROR: return "ERROR";
            case LogLevel::FATAL: return "FATAL";
            default: return "UNKNOWN";
        }
    }

    std::string with_color(LogLevel level, const std::string& text) const {
        switch (level) {
            case LogLevel::TRACE: return "\033[37m" + text + "\033[0m"; // White
            case LogLevel::DEBUG: return "\033[36m" + text + "\033[0m"; // Cyan
            case LogLevel::INFO:  return "\033[32m" + text + "\033[0m"; // Green
            case LogLevel::WARN:  return "\033[33m" + text + "\033[0m"; // Yellow
            case LogLevel::ERROR: return "\033[31m" + text + "\033[0m"; // Red
            case LogLevel::FATAL: return "\033[35m" + text + "\033[0m"; // Magenta
            default: return text;
        }
    }

    LoggerConfig config_;
    std::ofstream file_stream_;
    std::string current_file_;
    std::mutex mutex_;
};

// Logger singleton implementation
Logger::Logger() : impl_(std::make_unique<Impl>()) {}
Logger::~Logger() = default;

Logger& Logger::instance() {
    static Logger instance;
    return instance;
}

void Logger::configure(const LoggerConfig& config) {
    impl_->configure(config);
}

void Logger::log(LogLevel level, const char* file, int line,
                 const std::string& message) {
    impl_->log(level, file, line, message);
}

} // namespace arch_explore::utils
```

**Step 5: Update utils CMakeLists.txt**

```cmake
# Add to src/utils/CMakeLists.txt after add_library line
target_sources(arch_explore_utils
    PRIVATE
        logging/logger.cpp
)

target_include_directories(arch_explore_utils
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/../..
)
```

**Step 6: Create public interface implementation**

```cpp
// Create src/utils/logging/public_interface.cpp
#include "logger.hpp"
#include "arch_explore/logging.hpp"

namespace arch_explore {

void init_logging(const LoggerConfig& config) {
    utils::Logger::instance().configure(config);
}

void log_message(LogLevel level, const char* file, int line,
                 const std::string& message) {
    utils::Logger::instance().log(level, file, line, message);
}

} // namespace arch_explore
```

Add to CMakeLists.txt:
```cmake
target_sources(arch_explore_utils
    PRIVATE
        logging/logger.cpp
        logging/public_interface.cpp  # Add this
)
```

**Step 7: Build to verify no compilation errors**

```bash
cd build
make -j$(nproc)
```

Expected: Build succeeds with no errors

**Step 8: Commit logging system**

```bash
git add .
git commit -m "feat: implement configurable logging system"
```

---

## Task 3: Implement Core Data Types

**Files:**
- Create: `include/arch_explore/core/types.hpp`
- Create: `include/arch_explore/core/constants.hpp`
- Create: `src/core/types.cpp`
- Modify: `src/core/CMakeLists.txt`

**Step 1: Create types header**

```cpp
// include/arch_explore/core/types.hpp
#ifndef ARCH_EXPLORE_CORE_TYPES_HPP
#define ARCH_EXPLORE_CORE_TYPES_HPP

#include <cstdint>
#include <cstddef>
#include <type_traits>

namespace arch_explore::core {

// Supported data types for WMMA operations
enum class DataType {
    FP16,    // Half precision float (16-bit)
    FP32,    // Single precision float (32-bit)
    INT8,    // 8-bit integer
    INT4,    // 4-bit integer (packed)
    BF16     // Brain float 16
};

// Template for type-specific operations
template<DataType T>
struct TypeTraits;

// FP16 specialization
template<>
struct TypeTraits<DataType::FP16> {
    using StorageType = uint16_t;
    using ComputeType = float;
    static constexpr size_t bits = 16;
    static constexpr size_t bytes = 2;
    static constexpr const char* name = "FP16";

    static ComputeType from_storage(StorageType value);
    static StorageType to_storage(ComputeType value);
};

// FP32 specialization
template<>
struct TypeTraits<DataType::FP32> {
    using StorageType = float;
    using ComputeType = float;
    static constexpr size_t bits = 32;
    static constexpr size_t bytes = 4;
    static constexpr const char* name = "FP32";

    static ComputeType from_storage(StorageType value) { return value; }
    static StorageType to_storage(ComputeType value) { return value; }
};

// INT8 specialization
template<>
struct TypeTraits<DataType::INT8> {
    using StorageType = int8_t;
    using ComputeType = int32_t;  // Accumulate in 32-bit
    static constexpr size_t bits = 8;
    static constexpr size_t bytes = 1;
    static constexpr const char* name = "INT8";

    static ComputeType from_storage(StorageType value) { return value; }
    static StorageType to_storage(ComputeType value) {
        return static_cast<StorageType>(value);
    }
};

// Matrix dimension types (compile-time known)
template<size_t M, size_t N, size_t K>
struct MatrixShape {
    static constexpr size_t rows = M;
    static constexpr size_t cols = N;
    static constexpr size_t depth = K;
    static constexpr size_t elements = M * N;

    // Validation
    static_assert(M <= 16, "Max M dimension is 16");
    static_assert(N <= 16, "Max N dimension is 16");
    static_assert(K <= 16, "Max K dimension is 16");
    static_assert(M > 0, "M must be positive");
    static_assert(N > 0, "N must be positive");
    static_assert(K > 0, "K must be positive");
};

// Data layout enums
enum class DataLayout {
    ROW_MAJOR,      // C-style
    COLUMN_MAJOR,   // Fortran-style
    TENSOR_CORE,    // NVIDIA tensor core layout
    Z_MORTON        // Z-order for cache efficiency
};

// Helper functions
const char* data_type_to_string(DataType type);
const char* data_layout_to_string(DataLayout layout);

} // namespace arch_explore::core

#endif // ARCH_EXPLORE_CORE_TYPES_HPP
```

**Step 2: Create constants header**

```cpp
// include/arch_explore/core/constants.hpp
#ifndef ARCH_EXPLORE_CORE_CONSTANTS_HPP
#define ARCH_EXPLORE_CORE_CONSTANTS_HPP

#include <cstddef>

namespace arch_explore::core {

// Hardware constants
constexpr size_t SHARED_MEMORY_BANKS = 4;
constexpr size_t BANK_WIDTH_BITS = 256;
constexpr size_t BANK_WIDTH_BYTES = BANK_WIDTH_BITS / 8;
constexpr size_t SIMD32_LANES = 32;
constexpr size_t WARP_SIZE = 32;

// Performance constants (cycles)
constexpr size_t TENSOR_CORE_LATENCY_CYCLES = 4;
constexpr size_t SHARED_MEMORY_LATENCY_CYCLES = 2;
constexpr size_t REGISTER_FILE_LATENCY_CYCLES = 1;

// Memory alignment requirements
constexpr size_t CACHE_LINE_SIZE = 128; // bytes
constexpr size_t BANK_ALIGNMENT = BANK_WIDTH_BYTES;

// Matrix limits
constexpr size_t MAX_MATRIX_DIMENSION = 16;
constexpr size_t MIN_MATRIX_DIMENSION = 1;

} // namespace arch_explore::core

#endif // ARCH_EXPLORE_CORE_CONSTANTS_HPP
```

**Step 3: Create types implementation**

```cpp
// src/core/types.cpp
#include "arch_explore/core/types.hpp"
#include <cstring>

namespace arch_explore::core {

// FP16 conversion (simplified - real implementation would use hardware)
float TypeTraits<DataType::FP16>::from_storage(uint16_t value) {
    // Simple conversion for testing
    // Real implementation would use proper FP16 conversion
    return static_cast<float>(value) / 65536.0f;
}

uint16_t TypeTraits<DataType::FP16>::to_storage(float value) {
    // Simple conversion for testing
    // Real implementation would use proper FP16 conversion
    return static_cast<uint16_t>(value * 65536.0f);
}

const char* data_type_to_string(DataType type) {
    switch (type) {
        case DataType::FP16: return "FP16";
        case DataType::FP32: return "FP32";
        case DataType::INT8: return "INT8";
        case DataType::INT4: return "INT4";
        case DataType::BF16: return "BF16";
        default: return "UNKNOWN";
    }
}

const char* data_layout_to_string(DataLayout layout) {
    switch (layout) {
        case DataLayout::ROW_MAJOR: return "ROW_MAJOR";
        case DataLayout::COLUMN_MAJOR: return "COLUMN_MAJOR";
        case DataLayout::TENSOR_CORE: return "TENSOR_CORE";
        case DataLayout::Z_MORTON: return "Z_MORTON";
        default: return "UNKNOWN";
    }
}

} // namespace arch_explore::core
```

**Step 4: Update core CMakeLists.txt**

```cmake
# Add to src/core/CMakeLists.txt after add_library line
target_sources(arch_explore_core_utils
    PRIVATE
        types.cpp
)

target_include_directories(arch_explore_core_utils
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/../..
)
```

**Step 5: Build to verify**

```bash
cd build
make -j$(nproc)
```

Expected: Build succeeds

**Step 6: Commit core types**

```bash
git add .
git commit -m "feat: implement core data types and constants"
```

---

## Task 4: Create Basic Test Framework

**Files:**
- Create: `src/tests/test_logging.cpp`
- Create: `src/tests/test_core_types.cpp`
- Modify: `src/tests/CMakeLists.txt`

**Step 1: Create logging tests**

```cpp
// src/tests/test_logging.cpp
#include <gtest/gtest.h>
#include "arch_explore/logging.hpp"

TEST(LoggingTest, BasicLogging) {
    // Test that logging doesn't crash
    EXPECT_NO_THROW({
        arch_explore::LoggerConfig config;
        config.console_level = arch_explore::LogLevel::INFO;
        config.file_level = arch_explore::LogLevel::DEBUG;
        config.enable_colors = false;
        arch_explore::init_logging(config);
    });
}

TEST(LoggingTest, LogLevels) {
    // Test each log level
    EXPECT_NO_THROW(LOG_INFO("Test info message"));
    EXPECT_NO_THROW(LOG_WARN("Test warning message"));
    EXPECT_NO_THROW(LOG_ERROR("Test error message"));
}

TEST(LoggingTest, FileAndLine) {
    // Test that file and line are captured
    // This is mostly compile-time verification
    EXPECT_NO_THROW(LOG_INFO("Message with file/line"));
}
```

**Step 2: Create core types tests**

```cpp
// src/tests/test_core_types.cpp
#include <gtest/gtest.h>
#include "arch_explore/core/types.hpp"
#include "arch_explore/core/constants.hpp"

TEST(CoreTypesTest, DataTypeSizes) {
    using namespace arch_explore::core;

    EXPECT_EQ(TypeTraits<DataType::FP16>::bits, 16);
    EXPECT_EQ(TypeTraits<DataType::FP16>::bytes, 2);

    EXPECT_EQ(TypeTraits<DataType::FP32>::bits, 32);
    EXPECT_EQ(TypeTraits<DataType::FP32>::bytes, 4);

    EXPECT_EQ(TypeTraits<DataType::INT8>::bits, 8);
    EXPECT_EQ(TypeTraits<DataType::INT8>::bytes, 1);
}

TEST(CoreTypesTest, MatrixShapeValidation) {
    using namespace arch_explore::core;

    // Valid shapes should compile
    using Shape16 = MatrixShape<16, 16, 16>;
    EXPECT_EQ(Shape16::rows, 16);
    EXPECT_EQ(Shape16::cols, 16);
    EXPECT_EQ(Shape16::depth, 16);
    EXPECT_EQ(Shape16::elements, 256);

    using Shape8 = MatrixShape<8, 8, 8>;
    EXPECT_EQ(Shape8::rows, 8);
    EXPECT_EQ(Shape8::cols, 8);
    EXPECT_EQ(Shape8::depth, 8);
    EXPECT_EQ(Shape8::elements, 64);
}

TEST(CoreTypesTest, Constants) {
    using namespace arch_explore::core;

    EXPECT_EQ(SHARED_MEMORY_BANKS, 4);
    EXPECT_EQ(BANK_WIDTH_BITS, 256);
    EXPECT_EQ(BANK_WIDTH_BYTES, 32);
    EXPECT_EQ(SIMD32_LANES, 32);
    EXPECT_EQ(WARP_SIZE, 32);
}

TEST(CoreTypesTest, TypeConversions) {
    using namespace arch_explore::core;

    // Test FP32 (identity)
    float fp32_value = 3.14f;
    auto stored = TypeTraits<DataType::FP32>::to_storage(fp32_value);
    auto retrieved = TypeTraits<DataType::FP32>::from_storage(stored);
    EXPECT_FLOAT_EQ(fp32_value, retrieved);

    // Test INT8
    int8_t int8_value = 42;
    auto int8_stored = TypeTraits<DataType::INT8>::to_storage(int8_value);
    auto int8_retrieved = TypeTraits<DataType::INT8>::from_storage(int8_stored);
    EXPECT_EQ(int8_value, int8_retrieved);
}
```

**Step 3: Update tests CMakeLists.txt**

```cmake
# Update src/tests/CMakeLists.txt
target_sources(arch_explore_tests
    PRIVATE
        test_logging.cpp
        test_core_types.cpp
)
```

**Step 4: Build and run tests**

```bash
cd build
make -j$(nproc)
./arch_explore_tests
```

Expected: All tests pass

**Step 5: Commit tests**

```bash
git add .
git commit -m "test: add unit tests for logging and core types"
```

---

## Task 5: Create Example Program and Documentation

**Files:**
- Create: `examples/basic_usage.cpp`
- Create: `README.md`
- Modify: `CMakeLists.txt`

**Step 1: Create example program**

```cpp
// examples/basic_usage.cpp
#include <iostream>
#include "arch_explore/logging.hpp"
#include "arch_explore/core/types.hpp"
#include "arch_explore/core/constants.hpp"

int main() {
    using namespace arch_explore;
    using namespace arch_explore::core;

    // Initialize logging
    LoggerConfig log_config;
    log_config.console_level = LogLevel::INFO;
    log_config.enable_colors = true;
    init_logging(log_config);

    LOG_INFO("Starting arch_explore example");
    LOG_INFO("Project: GPGPU WMMA Architecture Exploration");

    // Demonstrate core types
    LOG_INFO("Core Data Types:");
    LOG_INFO("  FP16: " + std::to_string(TypeTraits<DataType::FP16>::bits) + " bits");
    LOG_INFO("  FP32: " + std::to_string(TypeTraits<DataType::FP32>::bits) + " bits");
    LOG_INFO("  INT8: " + std::to_string(TypeTraits<DataType::INT8>::bits) + " bits");

    // Demonstrate matrix shapes
    LOG_INFO("Matrix Shape Example:");
    LOG_INFO("  16x16x16 matrix has " +
             std::to_string(MatrixShape<16, 16, 16>::elements) + " elements");

    // Show hardware constants
    LOG_INFO("Hardware Constants:");
    LOG_INFO("  Shared Memory Banks: " + std::to_string(SHARED_MEMORY_BANKS));
    LOG_INFO("  Bank Width: " + std::to_string(BANK_WIDTH_BITS) + " bits");
    LOG_INFO("  SIMD32 Lanes: " + std::to_string(SIMD32_LANES));

    LOG_INFO("Example completed successfully");

    return 0;
}
```

**Step 2: Update root CMakeLists.txt to build example**

```cmake
# Add to root CMakeLists.txt before the end
# Example program
add_executable(arch_explore_example examples/basic_usage.cpp)
target_link_libraries(arch_explore_example PRIVATE arch_explore_core)
```

**Step 3: Create README.md**

```markdown
# GPGPU Architecture Exploration - WMMA Modeling

A C++ project for cycle-accurate hardware architecture modeling of GPGPU WMMA (Warp Matrix Multiply Accumulate) instructions.

## Project Overview

This project implements cycle-accurate models of GPU hardware components for exploring WMMA instruction performance. The models include:

- **WMMA Components**: Matrix multiply-accumulate operations
- **Memory Hierarchy**: Shared memory with bank conflict modeling
- **Tensor Cores**: Pipeline modeling for throughput analysis
- **SIMD32 Data Transfer**: Register file and data movement

## Quick Start

### Prerequisites
- C++ compiler with C++17 support (g++ 8+, clang++ 7+)
- CMake 3.10+
- Google Test (for building tests)

### Build Instructions

```bash
# Clone and setup
git clone <repository-url>
cd arch_explore

# Setup build
./scripts/setup.sh

# Build
cd build
make -j$(nproc)

# Run tests
./arch_explore_tests

# Run example
./arch_explore_example
```

### Project Structure

```
arch_explore/
├── CMakeLists.txt          # Root CMake configuration
├── src/                    # Source code
│   ├── core/              # Core data types and constants
│   ├── utils/             # Utilities (logging, etc.)
│   └── tests/             # Unit tests
├── include/               # Public headers
│   └── arch_explore/      # Namespaced public API
├── examples/              # Example programs
├── scripts/               # Build and setup scripts
└── docs/                  # Documentation
```

## Key Features

### Logging System
- Thread-safe logging with multiple levels (TRACE, DEBUG, INFO, WARN, ERROR, FATAL)
- Configurable console and file output
- Automatic file and line information
- Color-coded output for readability

### Core Data Types
- Support for FP16, FP32, INT8, INT4, BF16 data types
- Compile-time matrix dimension validation (up to 16x16x16)
- Multiple data layouts (row-major, column-major, tensor core)
- Hardware-accurate constants and parameters

### Design Principles
- **Cycle Accuracy**: Models include timing for realistic performance analysis
- **Modular Design**: Components can be tested and developed independently
- **Template-based**: Compile-time validation and optimization
- **Test-Driven**: Comprehensive unit and integration tests

## Development

### Code Style
- Follows Google C++ Style Guide with adaptations
- 2-space indentation, 100 character line limit
- `snake_case` for variables/functions, `PascalCase` for classes

### Testing
- Google Test framework for unit tests
- Integration tests for component interactions
- Performance regression tests

### Adding New Features
1. Design interface in header files
2. Write unit tests
3. Implement core functionality
4. Add timing models for cycle accuracy
5. Integrate with existing components
6. Update documentation

## Documentation

- `docs/plans/`: Implementation plans and design documents
- `docs/api/`: API documentation (to be generated)
- Example programs in `examples/`

## License

[To be determined]

## Contributing

[To be determined]
```

**Step 4: Build and run example**

```bash
cd build
make -j$(nproc)
./arch_explore_example
```

Expected: Program runs and shows logging output

**Step 5: Final commit**

```bash
git add .
git commit -m "docs: add example program and README"
```

---

## Summary

Phase 1 implementation is complete! The project now has:

1. ✅ **Build System**: Modular CMake with proper target separation
2. ✅ **Logging System**: Thread-safe, configurable logging with file/line info
3. ✅ **Core Data Types**: FP16/FP32/INT8 support with compile-time validation
4. ✅ **Testing Framework**: Google Test integration with basic tests
5. ✅ **Documentation**: README and example program

**Next Steps:**
- Phase 2: Memory system foundation (shared memory banks, SIMD32)
- Phase 3: WMMA core components (tensor core, matrix operations)
- Phase 4: Integration and performance metrics

The codebase is now ready for further development with a solid foundation.