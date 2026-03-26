# WMMA Architecture Exploration - Quick Start Guide

## Getting Started in 5 Minutes

### 1. Build the Project
```bash
git clone <repository-url>
cd arch_explore
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Debug ..
make -j$(nproc)
```

### 2. Run Tests (Verify Installation)
```bash
./src/tests/arch_explore_tests
# Should show: [  PASSED  ] 54 tests.
```

### 3. Run a Simple Example
```bash
./examples/simple_wmma_example
```

### 4. Run Comprehensive Benchmarks
```bash
./scripts/run_benchmarks
```

### 5. Generate Visualizations
```bash
python3 ../scripts/visualize_benchmarks.py
# Open benchmark_report.html in your browser
```

## Core Concepts

### Key Components
1. **TensorCore**: Matrix multiply-accumulate operations with pipeline modeling
2. **SharedMemoryBank**: 4-bank shared memory with conflict detection
3. **SIMD32RegisterFile**: 32-lane register file for data movement
4. **WMMAExecutionUnit**: Instruction execution and coordination
5. **PerformanceMonitor**: Performance measurement and analysis

### Data Types Supported
- FP16, FP32 (floating point)
- INT8, INT4, INT32 (integer)
- BF16 (brain floating point)

### Matrix Dimensions
- Maximum: 16x16x16 (MxNxK)
- Compile-time validation
- Configurable at runtime

## Common Use Cases

### 1. Basic Performance Measurement
```cpp
#include "arch_explore/wmma/performance.hpp"

// Create components
auto tensor_core = std::make_shared<TensorCore>();
auto shared_memory = std::make_shared<SharedMemoryBank>();
auto register_file = std::make_shared<SIMD32RegisterFile>(SIMD32RegisterFileConfig(), shared_memory);
auto execution_unit = std::make_shared<WMMAExecutionUnit>(
    tensor_core, shared_memory, register_file);

// Create performance monitor
PerformanceConfig config;
config.track_throughput = true;
config.track_utilization = true;

auto monitor = std::make_shared<PerformanceMonitor>(
    tensor_core, execution_unit, shared_memory, register_file, config);

// Run measurement
monitor->start_measurement("MyBenchmark");
// ... run operations ...
auto metrics = monitor->stop_measurement();
std::cout << metrics.to_string() << std::endl;
```

### 2. Matrix Operation Scheduling
```cpp
// Schedule tensor core operation
MatrixOperation op;
op.data_type = DataType::FP16;
op.m = 8; op.n = 8; op.k = 8;
op.precision_mode = PrecisionMode::MIXED_PRECISION;

size_t operation_id = tensor_core->schedule_operation(op);

// Advance simulation
for (size_t i = 0; i < 10; ++i) {
    tensor_core->advance_cycle();
}
```

### 3. Memory Access Pattern Analysis
```cpp
// Analyze memory access patterns
MemoryAccessPattern::MatrixAccessPattern pattern;
pattern.data_type = DataType::FP16;
pattern.rows = 8; pattern.cols = 8;
pattern.layout = DataLayout::ROW_MAJOR;

auto addresses = MemoryAccessPattern::generate_addresses(pattern, 0x1000);
auto conflicts = MemoryAccessPattern::analyze_conflicts(addresses);

std::cout << "Bank conflicts: " << conflicts.size() << std::endl;
```

### 4. Instruction Execution
```cpp
// Create and execute WMMA instruction
WMMAInstruction instruction;
instruction.opcode = WMMAOpcode::MMA;
instruction.data_type = DataType::FP16;
instruction.m = 16; instruction.n = 16; instruction.k = 16;
instruction.precision_mode = PrecisionMode::MIXED_PRECISION;

size_t instruction_id = execution_unit->execute_instruction(instruction);

// Advance execution
while (execution_unit->is_busy()) {
    execution_unit->advance_cycle();
}
```

## Performance Metrics

### Key Metrics Tracked
- **Throughput**: Operations per cycle
- **Utilization**: Percentage of busy cycles
- **Memory Bandwidth**: Gbps (Gigabits per second)
- **Bank Conflicts**: Number of memory bank conflicts
- **Pipeline Stalls**: Number of pipeline stalls

### Example Output
```
Benchmark: FP16_8x8x8_MIXED
Total operations: 100
Total cycles: 600
Average throughput: 0.167 ops/cycle
Average utilization: 33.3%
Average memory bandwidth: 85.33 Gbps
Total bank conflicts: 20
Total pipeline stalls: 30
```

## Configuration Options

### Performance Monitoring
```cpp
PerformanceConfig config;
config.track_cycle_counts = true;      // Track cycle counts
config.track_throughput = true;        // Track throughput
config.track_utilization = true;       // Track utilization
config.track_memory_bandwidth = true;  // Track memory bandwidth
config.track_bank_conflicts = true;    // Track bank conflicts
config.track_pipeline_stalls = true;   // Track pipeline stalls
config.measurement_interval_cycles = 1000; // Update interval
```

### Tensor Core Configuration
```cpp
TensorCore::TensorCoreConfig tc_config;
tc_config.supported_data_types = {DataType::FP16, DataType::FP32};
tc_config.pipeline_depth = 4;
tc_config.max_matrix_dimension = 16;

auto tensor_core = std::make_shared<TensorCore>(tc_config);
```

### Memory System Configuration
```cpp
SharedMemoryBank::Config mem_config;
mem_config.num_banks = 4;
mem_config.bank_width_bytes = 32; // 256 bits
mem_config.total_size_bytes = 65536; // 64KB

auto shared_memory = std::make_shared<SharedMemoryBank>(mem_config);
```

## Troubleshooting

### Common Issues

1. **Build errors**: Ensure you have CMake 3.10+ and C++17 compiler
2. **Test failures**: Check compiler warnings and dependencies
3. **Performance issues**: Adjust measurement intervals or disable unused metrics
4. **Memory issues**: Check matrix dimensions (max 16x16x16)

### Debug Tips
- Enable all warnings (`-Wall -Wextra -Werror`)
- Use debug build for development (`-DCMAKE_BUILD_TYPE=Debug`)
- Check unit tests for usage examples
- Use `validate()` methods to check configuration

### Getting Help
1. Check the [API Documentation](API_DOCUMENTATION.md)
2. Review example code in `examples/` directory
3. Examine unit tests in `src/tests/`
4. Run benchmarks to verify functionality

## Next Steps

### Learning Path
1. **Beginner**: Run examples, examine output
2. **Intermediate**: Modify examples, create custom benchmarks
3. **Advanced**: Extend components, integrate with other systems

### Project Exploration
1. **Benchmark Analysis**: Run `./scripts/run_benchmarks` and analyze results
2. **Visualization**: Generate plots with `visualize_benchmarks.py`
3. **Custom Tests**: Create new test cases in `src/tests/`
4. **Component Extension**: Implement custom memory models or tensor cores

### Integration Ideas
- Connect to external simulation frameworks
- Add new data types or precision modes
- Implement advanced memory access patterns
- Create visualization tools for specific metrics

## Resources

### Documentation
- `docs/API_DOCUMENTATION.md`: Complete API reference
- `docs/SYSTEM_ARCHITECTURE.md`: System diagram and module interactions
- `docs/plans/`: Design documents and implementation plans
- `examples/README.md`: Example usage guide

### Code Examples
- `examples/simple_wmma_example.cpp`: Basic usage
- `scripts/run_benchmarks.cpp`: Comprehensive benchmarking
- `src/tests/`: Unit tests with usage patterns

### Tools
- `scripts/visualize_benchmarks.py`: Performance visualization
- Build system: CMake with test integration
- Benchmark suite: Automated performance testing

## Support

For questions, issues, or contributions:
1. Check existing documentation
2. Review example code
3. Submit issues with reproducible examples
4. Contact maintainers for specific questions

Happy exploring! 🚀