# WMMA Architecture Exploration - Examples

This directory contains example programs demonstrating how to use the WMMA architecture exploration library.

## Available Examples

### 1. Simple WMMA Example (`simple_wmma_example.cpp`)
A basic example showing:
- Creating hardware components (tensor core, shared memory, register file)
- Configuring performance monitoring
- Running a simple matrix multiplication benchmark
- Displaying performance results
- Checking component status and capabilities

**To build and run:**
```bash
cd /path/to/arch_explore
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Debug ..
make simple_wmma_example
./examples/simple_wmma_example
```

### 2. Performance Benchmark Runner (`../scripts/run_benchmarks.cpp`)
A comprehensive benchmark suite that:
- Tests multiple data types (FP16, FP32, INT8, BF16)
- Tests different matrix sizes (4x4x4 to 16x16x16)
- Tests different precision modes (MIXED, FULL, INTEGER)
- Generates CSV output and detailed reports
- Performs performance validation

**To build and run:**
```bash
cd /path/to/arch_explore/build
make run_benchmarks
./scripts/run_benchmarks
```

## Key Concepts Demonstrated

### Hardware Components
- **TensorCore**: Matrix multiply-accumulate operations with pipeline modeling
- **SharedMemoryBank**: 4-bank shared memory with conflict detection
- **SIMD32RegisterFile**: 32-lane register file for data movement
- **WMMAExecutionUnit**: Instruction execution and coordination

### Performance Monitoring
- **PerformanceMonitor**: Tracks cycles, throughput, utilization, bandwidth
- **PerformanceConfig**: Configurable metrics tracking
- **BenchmarkMetrics**: Aggregated performance results
- **OperationMetrics**: Per-operation detailed metrics

### Data Types and Precision
- **Data Types**: FP16, FP32, INT8, INT4, BF16, INT32
- **Precision Modes**: FULL_PRECISION, MIXED_PRECISION, INTEGER_PRECISION
- **Matrix Shapes**: Up to 16x16x16 with compile-time validation

## Building Examples

All examples are built as part of the main CMake build system. To build all examples:

```bash
cd /path/to/arch_explore
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Debug ..
make -j$(nproc)
```

This will build:
- `simple_wmma_example` in the `examples/` directory
- `run_benchmarks` in the `scripts/` directory
- All unit tests in the `src/tests/` directory

## Example Output

The simple example produces output like:
```
=== Simple WMMA Architecture Example ===

1. Creating hardware components...
2. Configuring performance monitoring...
3. Running FP16 8x8x8 matrix multiplication benchmark...

4. Performance Results:
   Benchmark: FP16_8x8x8_MIXED
   Operations: 10
   Total cycles: 60
   Throughput: 0.167 ops/cycle
   Utilization: 33.3%
   Memory bandwidth: 85.33 Gbps

5. Generating performance report...
=== Performance Report ===

Benchmark: FP16_8x8x8_MIXED
Total operations: 10
Total cycles: 60
...
```

## Extending the Examples

To create your own examples:

1. Include the necessary headers:
```cpp
#include "arch_explore/wmma/performance.hpp"
#include "arch_explore/memory/shared_memory.hpp"
#include "arch_explore/core/types.hpp"
```

2. Create components:
```cpp
auto tensor_core = std::make_shared<TensorCore>();
auto shared_memory = std::make_shared<SharedMemoryBank>();
```

3. Configure and run benchmarks:
```cpp
PerformanceMonitor monitor(tensor_core, execution_unit, shared_memory, register_file);
monitor.start_measurement("MyBenchmark");
// ... run operations ...
auto metrics = monitor.stop_measurement();
```

4. Add your example to `examples/CMakeLists.txt` (when created)

## Next Steps

After running the examples, you can:
1. Modify the benchmark configurations in `run_benchmarks.cpp`
2. Create custom performance tests for specific use cases
3. Extend the components with new functionality
4. Integrate the library into larger simulation frameworks

See the main project documentation for more details on the architecture and API.