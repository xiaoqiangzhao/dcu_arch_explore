# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a project to explore hardware architecture for a GPGPU processor. For now, we focus on WMMA (Warp Matrix Multiply Accumulate) instruction related modules.

## Development Setup

### Build System
This is a C++ project for cycle-accurate hardware architecture modeling. When starting development:
- Use CMake for build configuration (create `CMakeLists.txt` if not present)
- Compile with C++17 or later for modern features
- Enable all warnings and treat warnings as errors for quality
- Use `-O0` for debugging and `-O2`/`-O3` for performance measurements

### Common Development Commands
```bash
# Initialize build directory
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Debug ..
make -j$(nproc)

# Run tests (when implemented)
ctest --output-on-failure

# Clean build
rm -rf build && mkdir build && cd build && cmake ..

# Generate compile_commands.json for tooling
cmake -DCMAKE_EXPORT_COMPILE_COMMANDS=ON ..
```

### Dependencies
- C++ compiler with C++17 support (g++ 8+, clang++ 7+)
- CMake 3.10+
- Google Test for unit testing (when added)
- Python 3.x for scripting and analysis tools

## Project Architecture

### Directory Structure
```
src/                    # Source code
├── core/              # Core architecture components
├── wmma/              # WMMA-specific components
├── memory/            # Memory hierarchy (shared memory, banks)
├── tensor_core/       # Tensor core implementation
├── simd/              # SIMD32 data transfer logic
├── utils/             # Utilities (logging, debugging, performance)
└── tests/             # Unit tests
include/               # Public headers
build/                 # Build artifacts (gitignored)
scripts/               # Build, test, and analysis scripts
docs/                  # Documentation
```

### Key Components

#### Logging System
- Separate logging component with file/line information
- Multiple log levels (TRACE, DEBUG, INFO, WARN, ERROR, FATAL)
- Thread-safe logging for concurrent simulation
- Configurable output (console, file, both)

#### WMMA Component
- Cycle-accurate C++ model
- Supports data types: FP16, FP32, INT8, INT4
- Matrix shapes up to 16x16x16 (MxNxK)
- Multiple data layouts: row-major, column-major, tensor core specific
- Matrix load/store operations with address generation

#### Memory Hierarchy
- Shared memory with 4 banks, 256-bit width per bank
- Bank conflict detection and avoidance via swizzling
- Configurable latency models for memory access

#### Tensor Core
- Matrix multiply-accumulate operations
- Precision modes (mixed, full)
- Pipeline modeling for throughput analysis

#### SIMD32 Data Transfer
- Register file modeling
- Data movement between shared memory and tensor cores
- Lane-based operations for warp-level parallelism

### Design Patterns
- Use RAII for resource management
- Template-based configuration for data types and dimensions
- Policy-based design for pluggable components (memory models, logging)
- Event-driven simulation for cycle accuracy
- Visitor pattern for performance metric collection

## Development Workflow

### Code Style
- Follow Google C++ Style Guide with adaptations
- Use `snake_case` for variables and functions
- Use `PascalCase` for classes and structs
- Use `UPPER_CASE` for constants and macros
- 2-space indentation, 100 character line limit
- Always use braces for control structures

### Testing Strategy
- Unit tests for each component (Google Test)
- Integration tests for WMMA pipeline
- Cycle-accurate simulation tests
- Performance regression tests
- Use test fixtures for common setup

### Debugging Support
- Comprehensive debug output per component
- Data layout visualization tools
- Bank conflict analysis
- Pipeline stall reporting
- Memory access pattern visualization

### Performance Metrics
- Cycle count measurement per operation
- Throughput calculation (operations/cycle)
- Bank conflict statistics
- Memory bandwidth utilization
- Pipeline utilization metrics
- Automated performance regression detection

## Implementation Guidelines

### When Adding New Features
1. Start with interface design in header files
2. Implement core functionality with unit tests
3. Add cycle-accurate timing models
4. Integrate with existing components
5. Add performance measurement hooks
6. Update documentation

### When Modifying Existing Code
1. Ensure backward compatibility for existing tests
2. Update performance baselines if behavior changes
3. Maintain cycle accuracy guarantees
4. Update relevant documentation

### Common Pitfalls to Avoid
- Don't hardcode matrix dimensions - use templates
- Don't assume specific data layouts - make configurable
- Don't ignore bank conflicts - always model them
- Don't mix simulation time and real time
- Don't forget to update performance metrics when changing algorithms

## Tooling Integration

### Editor Configuration
- Use `compile_commands.json` for LSP support
- Configure clang-format with project style
- Use clang-tidy for static analysis
- Set up debug configurations for GDB/LLDB

### Continuous Integration (When Added)
- Build with multiple compilers (gcc, clang)
- Run full test suite on changes
- Performance regression testing
- Code coverage reporting

## Key Notes

### Log System Requirements
- Build separate log components to help debug and trace the code
- Need to provide line and file info for log message
- Need different log levels to help filter the log message

### WMMA Component Requirements
- Use C++ to build arch model - the model should be cycle accurate
- Support different datatype and different data layout
- Support different M,N,K shapes, max to 16x16x16
- Support matrix load/store with different data layout
- Support shared memory for wmma data with 4 banks with 256 bits width each bank
- Support swizzle to avoid bank conflict in shared memory
- Support tensor core for wmma computation
- Need to use SIMD32 to help transfer data from shared memory to tensor core through registers

### Debug Requirements
- Need to provide debug info for WMMA component
- Need to provide debug info for matrix load/store component
- Need to provide debug info for shared memory component
- Need to provide debug info for tensor core component
- Need to provide data layout for matrix of different shapes and data types inside shared memory and SIMD32 registers

### Performance Metrics Requirements
- Need to measure the performance of the wmma instruction with different data layout
- Need to measure the performance of the wmma instruction with different M,N,K shapes
- Need to measure the performance of the wmma instruction with different data type
- Need to measure the performance of the wmma instruction with different memory access pattern
- Need to measure the bank conflict of the wmma instruction with different data layout