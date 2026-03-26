# WMMA Architecture Exploration - API Documentation

## Overview

This document provides comprehensive API documentation for the WMMA (Warp Matrix Multiply Accumulate) Architecture Exploration library. The library provides cycle-accurate C++ modeling of GPGPU tensor core operations.

## Table of Contents

1. [Core Data Types](#core-data-types)
2. [Memory System](#memory-system)
3. [Tensor Core](#tensor-core)
4. [WMMA Instructions](#wmma-instructions)
5. [Performance Monitoring](#performance-monitoring)
6. [Examples](#examples)
7. [Build System](#build-system)

## Core Data Types

### DataType Enum
```cpp
enum class DataType {
    FP16,   // 16-bit floating point
    FP32,   // 32-bit floating point
    INT8,   // 8-bit integer
    INT4,   // 4-bit integer (packed)
    BF16,   // Brain floating point 16
    INT32   // 32-bit integer
};
```

### DataLayout Enum
```cpp
enum class DataLayout {
    ROW_MAJOR,      // Row-major layout
    COLUMN_MAJOR,   // Column-major layout
    TENSOR_CORE,    // Tensor core optimized layout
    Z_MORTON        // Z-order Morton layout
};
```

### PrecisionMode Enum
```cpp
enum class PrecisionMode {
    FULL_PRECISION,     // Full precision (e.g., FP32)
    MIXED_PRECISION,    // Mixed precision (e.g., FP16 accumulation)
    INTEGER_PRECISION   // Integer precision
};
```

### TypeTraits Template
```cpp
template<DataType DT>
struct TypeTraits {
    static constexpr size_t size_in_bytes;
    static constexpr bool is_floating_point;
    static constexpr bool is_integer;

    static std::string to_string(DataType value);
    static DataType from_string(const std::string& str);
};
```

### MatrixShape Template
```cpp
template<size_t M, size_t N, size_t K>
struct MatrixShape {
    static constexpr size_t rows = M;
    static constexpr size_t cols = N;
    static constexpr size_t depth = K;
    static constexpr size_t total_elements = M * N * K;

    static_assert(M <= 16 && N <= 16 && K <= 16,
                  "Matrix dimensions must be <= 16");
};
```

## Memory System

### SharedMemoryBank Class
```cpp
class SharedMemoryBank {
public:
    // Configuration
    struct Config {
        size_t num_banks = 4;
        size_t bank_width_bytes = 32; // 256 bits
        size_t total_size_bytes = 65536; // 64KB
    };

    // Construction
    SharedMemoryBank(const Config& config = Config());

    // Basic operations
    void write(size_t address, const void* data, size_t size_bytes);
    void read(size_t address, void* data, size_t size_bytes) const;

    // SIMD operations
    void simd_write(size_t base_address, const std::vector<uint8_t>& data);
    std::vector<uint8_t> simd_read(size_t base_address, size_t num_lanes) const;

    // Bank conflict analysis
    size_t calculate_bank_index(size_t address) const;
    std::vector<size_t> analyze_conflicts(const std::vector<size_t>& addresses) const;

    // Performance statistics
    struct PerformanceStats {
        size_t total_accesses;
        size_t bank_conflicts;
        size_t total_cycles;

        double conflict_rate() const;
        std::string to_string() const;
    };

    PerformanceStats get_stats() const;
    void reset_stats();
};
```

### SIMD32RegisterFile Class
```cpp
class SIMD32RegisterFile {
public:
    // Construction
    SIMD32RegisterFile(size_t num_registers_per_lane = 256);

    // Lane operations
    void write_lane(size_t lane_id, size_t register_id, uint32_t value);
    uint32_t read_lane(size_t lane_id, size_t register_id) const;

    // SIMD operations
    void simd_write(size_t register_id, const std::vector<uint32_t>& values);
    std::vector<uint32_t> simd_read(size_t register_id) const;

    // Broadcast operations
    void broadcast_write(size_t register_id, uint32_t value);

    // Performance statistics
    struct PerformanceStats {
        size_t total_reads;
        size_t total_writes;
        size_t total_cycles;

        double utilization() const;
        std::string to_string() const;
    };

    PerformanceStats get_stats() const;
    void reset_stats();
};
```

### MemoryAccessPattern Class
```cpp
class MemoryAccessPattern {
public:
    struct MatrixAccessPattern {
        core::DataType data_type;
        size_t rows;
        size_t cols;
        core::DataLayout layout;
        size_t stride = 0; // 0 for default stride
    };

    // Generate memory addresses for matrix access
    static std::vector<size_t> generate_addresses(
        const MatrixAccessPattern& pattern,
        size_t base_address);

    // Analyze bank conflicts
    static std::vector<size_t> analyze_conflicts(
        const std::vector<size_t>& addresses,
        size_t num_banks = 4);

    // Suggest optimal layout to minimize conflicts
    static core::DataLayout suggest_optimal_layout(
        const MatrixAccessPattern& pattern,
        size_t num_banks = 4);

    // Predict performance
    struct PerformancePrediction {
        size_t estimated_cycles;
        size_t estimated_conflicts;
        double estimated_bandwidth_utilization;

        std::string to_string() const;
    };

    static PerformancePrediction predict_performance(
        const MatrixAccessPattern& pattern,
        size_t base_address,
        size_t num_banks = 4);

    // Get element size for data type
    static size_t get_element_size(core::DataType data_type);
};
```

## Tensor Core

### TensorCore Class
```cpp
class TensorCore {
public:
    // Configuration
    struct TensorCoreConfig {
        std::vector<core::DataType> supported_data_types = {
            core::DataType::FP16, core::DataType::FP32,
            core::DataType::INT8, core::DataType::BF16
        };
        size_t pipeline_depth = 4;
        size_t max_matrix_dimension = 16;

        bool validate() const;
    };

    // Matrix operation
    struct MatrixOperation {
        core::DataType data_type;
        size_t m, n, k;
        PrecisionMode precision_mode;

        bool validate() const;
        std::string to_string() const;
    };

    // Construction
    TensorCore(const TensorCoreConfig& config = TensorCoreConfig());

    // Operation scheduling
    size_t schedule_operation(const MatrixOperation& operation);

    // Pipeline management
    void advance_cycle();
    bool is_busy() const;
    size_t get_pipeline_depth() const;

    // Data type support
    bool supports_data_type(core::DataType data_type) const;
    bool is_valid_precision(core::DataType data_type,
                           PrecisionMode precision_mode) const;

    // Performance statistics
    struct PerformanceStats {
        size_t total_cycles;
        size_t total_operations;
        size_t completed_operations;
        size_t busy_cycles;
        size_t stall_cycles;

        double utilization() const;
        std::string to_string() const;
    };

    PerformanceStats get_stats() const;
    void reset_stats();
};
```

## WMMA Instructions

### WMMAOpcode Enum
```cpp
enum class WMMAOpcode {
    LOAD_A,      // Load matrix A from shared memory to registers
    LOAD_B,      // Load matrix B from shared memory to registers
    LOAD_C,      // Load matrix C from shared memory to registers (for accumulation)
    STORE_D,     // Store result matrix D from registers to shared memory
    MMA,         // Matrix multiply-accumulate: D = A * B + C
    SYNC,        // Synchronize warp (wait for previous operations)
    FENCE,       // Memory fence (ensure memory consistency)
    NOP          // No operation
};
```

### OperandType Enum
```cpp
enum class OperandType {
    MATRIX_A,    // Input matrix A
    MATRIX_B,    // Input matrix B
    MATRIX_C,    // Input/accumulator matrix C
    MATRIX_D,    // Output matrix D
    SCALAR,      // Scalar value
    IMMEDIATE    // Immediate value
};
```

### Operand Struct
```cpp
struct Operand {
    OperandType type;
    size_t register_id;      // For register operands
    size_t memory_address;   // For memory operands
    int64_t immediate_value; // For immediate operands
    core::DataType data_type;

    // For matrix operands
    size_t rows;
    size_t cols;
    core::DataLayout layout;

    bool is_register() const;
    bool is_memory() const;
    bool is_immediate() const;
};
```

### WMMAInstruction Struct
```cpp
struct WMMAInstruction {
    WMMAOpcode opcode;
    std::vector<Operand> operands;
    size_t instruction_id;
    size_t issue_cycle;
    size_t completion_cycle;
    bool completed;

    // Instruction metadata
    core::DataType data_type;
    PrecisionMode precision_mode;
    size_t m, n, k;  // Matrix dimensions

    std::string to_string() const;
    bool validate() const;
};
```

### InstructionDecoder Class
```cpp
class InstructionDecoder {
public:
    virtual ~InstructionDecoder() = default;

    // Decode instruction from binary
    virtual WMMAInstruction decode(uint64_t instruction_word) = 0;

    // Encode instruction to binary
    virtual uint64_t encode(const WMMAInstruction& instruction) = 0;

    // Validate instruction
    virtual bool validate(const WMMAInstruction& instruction) const;
};
```

### SimpleWMMADecoder Class
```cpp
class SimpleWMMADecoder : public InstructionDecoder {
public:
    SimpleWMMADecoder();

    WMMAInstruction decode(uint64_t instruction_word) override;
    uint64_t encode(const WMMAInstruction& instruction) override;
    bool validate(const WMMAInstruction& instruction) const override;

private:
    size_t next_instruction_id_ = 0;
};
```

### WMMAExecutionUnit Class
```cpp
class WMMAExecutionUnit {
public:
    // Construction
    WMMAExecutionUnit(
        std::shared_ptr<TensorCore> tensor_core,
        std::shared_ptr<memory::SharedMemoryBank> shared_memory,
        std::shared_ptr<memory::SIMD32RegisterFile> register_file);

    // Instruction execution
    size_t execute_instruction(const WMMAInstruction& instruction);
    void advance_cycle();

    // Status checking
    bool is_busy() const;
    size_t get_pipeline_depth() const;

    // Performance statistics
    struct ExecutionStats {
        size_t total_instructions;
        size_t completed_instructions;
        size_t total_cycles;
        size_t stall_cycles;

        double instruction_throughput() const;
        double utilization() const;
        std::string to_string() const;
    };

    ExecutionStats get_stats() const;
    void reset_stats();
};
```

## Performance Monitoring

### PerformanceConfig Struct
```cpp
struct PerformanceConfig {
    bool track_cycle_counts = true;
    bool track_throughput = true;
    bool track_utilization = true;
    bool track_memory_bandwidth = true;
    bool track_bank_conflicts = true;
    bool track_pipeline_stalls = true;
    size_t measurement_interval_cycles = 1000;

    // Performance targets (for validation)
    double min_throughput_ops_per_cycle = 0.1;
    double min_utilization_percent = 20.0;
    size_t max_bank_conflicts_per_operation = 10;
};
```

### OperationMetrics Struct
```cpp
struct OperationMetrics {
    size_t operation_id = 0;
    core::DataType data_type = core::DataType::FP32;
    size_t m = 0, n = 0, k = 0;
    PrecisionMode precision_mode = PrecisionMode::FULL_PRECISION;

    // Timing metrics
    size_t start_cycle = 0;
    size_t end_cycle = 0;
    size_t total_cycles = 0;

    // Resource utilization
    double tensor_core_utilization = 0.0;
    double memory_bandwidth_utilization = 0.0;
    size_t bank_conflicts = 0;
    size_t pipeline_stalls = 0;

    // Throughput
    double operations_per_cycle = 0.0;

    // Construction
    OperationMetrics() = default;
    OperationMetrics(size_t id, core::DataType dt, size_t m_val,
                    size_t n_val, size_t k_val, PrecisionMode pm);

    // Validation
    bool meets_targets(const PerformanceConfig& config) const;
    std::string to_string() const;
};
```

### BenchmarkMetrics Struct
```cpp
struct BenchmarkMetrics {
    std::string benchmark_name;
    size_t total_operations = 0;
    size_t total_cycles = 0;

    // Aggregate metrics
    double average_throughput_ops_per_cycle = 0.0;
    double average_utilization_percent = 0.0;
    double average_memory_bandwidth_gbps = 0.0;
    size_t total_bank_conflicts = 0;
    size_t total_pipeline_stalls = 0;

    // Per-operation metrics
    std::vector<OperationMetrics> operation_metrics;

    // Statistical analysis
    double throughput_variance = 0.0;
    double utilization_variance = 0.0;
    size_t min_operation_cycles = 0;
    size_t max_operation_cycles = 0;
    size_t median_operation_cycles = 0;

    // Construction
    BenchmarkMetrics() = default;
    explicit BenchmarkMetrics(const std::string& name);

    // Validation
    bool validate_against_theoretical(const PerformanceConfig& config) const;
    std::string to_string() const;
    std::string to_csv() const;
};
```

### PerformanceMonitor Class
```cpp
class PerformanceMonitor {
public:
    // Construction
    PerformanceMonitor(
        std::shared_ptr<TensorCore> tensor_core,
        std::shared_ptr<WMMAExecutionUnit> execution_unit,
        std::shared_ptr<memory::SharedMemoryBank> shared_memory,
        std::shared_ptr<memory::SIMD32RegisterFile> register_file,
        const PerformanceConfig& config = PerformanceConfig());

    // Disable copying
    PerformanceMonitor(const PerformanceMonitor&) = delete;
    PerformanceMonitor& operator=(const PerformanceMonitor&) = delete;

    // Measurement lifecycle
    void start_measurement(const std::string& benchmark_name = "");
    BenchmarkMetrics stop_measurement();

    // Operation tracking
    void record_operation_start(
        size_t operation_id,
        core::DataType data_type,
        size_t m, size_t n, size_t k,
        PrecisionMode precision_mode);

    void record_operation_completion(size_t operation_id);

    // Event recording
    void record_memory_access(size_t address, size_t size_bytes, bool is_read);
    void record_bank_conflict(size_t bank_id, size_t cycle);
    void record_pipeline_stall(size_t cycle, const std::string& reason);

    // Cycle advancement
    void advance_cycle();
    size_t get_current_cycle() const;

    // Metrics access
    BenchmarkMetrics get_current_metrics() const;

    // Reset
    void reset();

    // Validation
    struct ValidationResult {
        bool passed;
        std::vector<std::string> warnings;
        std::vector<std::string> errors;
        double throughput_deviation_percent;
        double utilization_deviation_percent;

        std::string to_string() const;
    };

    ValidationResult validate_performance(const PerformanceConfig& config) const;

    // Reporting
    std::string generate_report() const;
};
```

### BenchmarkRunner Class
```cpp
class BenchmarkRunner {
public:
    // Construction
    BenchmarkRunner(
        std::shared_ptr<PerformanceMonitor> monitor,
        std::shared_ptr<WMMAExecutionUnit> execution_unit);

    // Benchmark suite definition
    struct BenchmarkSuite {
        std::string suite_name;
        std::vector<core::DataType> data_types;
        std::vector<std::tuple<size_t, size_t, size_t>> matrix_shapes;
        std::vector<PrecisionMode> precision_modes;
        size_t operations_per_config = 10;
    };

    // Run benchmarks
    BenchmarkMetrics run_benchmark(
        const std::string& name,
        core::DataType data_type,
        size_t m, size_t n, size_t k,
        PrecisionMode precision_mode,
        size_t num_operations);

    std::vector<BenchmarkMetrics> run_benchmark_suite(const BenchmarkSuite& suite);

    // Performance comparison
    struct ComparisonResult {
        std::map<std::string, double> throughput_ratios;
        std::map<std::string, double> utilization_ratios;
        std::map<std::string, size_t> cycle_overheads;
        std::string summary;

        std::string to_string() const;
    };

    ComparisonResult compare_with_theoretical(
        const std::vector<BenchmarkMetrics>& metrics) const;

    // Reporting
    std::string generate_performance_report(
        const std::vector<BenchmarkMetrics>& metrics) const;
};
```

## Examples

### Basic Usage Example
```cpp
#include "arch_explore/wmma/performance.hpp"
#include "arch_explore/memory/shared_memory.hpp"

int main() {
    // Create components
    auto tensor_core = std::make_shared<TensorCore>();
    auto shared_memory = std::make_shared<SharedMemoryBank>();
    auto register_file = std::make_shared<SIMD32RegisterFile>(SIMD32RegisterFileConfig(), shared_memory);
    auto execution_unit = std::make_shared<WMMAExecutionUnit>(
        tensor_core, shared_memory, register_file);

    // Configure performance monitoring
    PerformanceConfig config;
    config.track_throughput = true;
    config.track_utilization = true;

    auto monitor = std::make_shared<PerformanceMonitor>(
        tensor_core, execution_unit, shared_memory, register_file, config);

    // Run benchmark
    monitor->start_measurement("FP16_8x8x8");

    for (size_t i = 0; i < 10; ++i) {
        monitor->record_operation_start(
            i, DataType::FP16, 8, 8, 8, PrecisionMode::MIXED_PRECISION);

        // Simulate execution
        for (size_t cycle = 0; cycle < 6; ++cycle) {
            monitor->advance_cycle();
        }

        monitor->record_operation_completion(i);
    }

    auto metrics = monitor->stop_measurement();
    std::cout << metrics.to_string() << std::endl;

    return 0;
}
```

### Running Benchmarks
```bash
# Build and run benchmark suite
cd /path/to/arch_explore
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Debug ..
make run_benchmarks
./scripts/run_benchmarks

# Generate visualizations
python3 ../scripts/visualize_benchmarks.py

# Run simple example
make simple_wmma_example
./examples/simple_wmma_example
```

## Build System

### CMake Configuration
The project uses CMake for building. Key configuration options:

```cmake
# Root CMakeLists.txt
cmake_minimum_required(VERSION 3.10)
project(arch_explore VERSION 0.1.0 LANGUAGES CXX)

# C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Warnings
add_compile_options(-Wall -Wextra -Wpedantic -Werror)

# Build types
set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type")

# Enable testing
enable_testing()

# Add subdirectories
add_subdirectory(src)
add_subdirectory(scripts)
add_subdirectory(examples)
```

### Building the Project
```bash
# Standard build
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Debug ..
make -j$(nproc)

# Run tests
./src/tests/arch_explore_tests

# Run benchmarks
./scripts/run_benchmarks

# Run example
./examples/simple_wmma_example
```

### Directory Structure
```
arch_explore/
├── CMakeLists.txt              # Root CMake configuration
├── include/                    # Public headers
│   └── arch_explore/
│       ├── core/              # Core types and constants
│       ├── memory/            # Memory system interfaces
│       └── wmma/              # WMMA components
├── src/                        # Source code
│   ├── core/                  # Core implementation
│   ├── memory/                # Memory system implementation
│   ├── wmma/                  # WMMA implementation
│   └── tests/                 # Unit tests
├── scripts/                    # Benchmark and utility scripts
├── examples/                   # Example programs
└── docs/                       # Documentation
```

## Error Handling

### Exception Types
The library uses standard C++ exceptions for error handling:

- `std::invalid_argument`: Invalid parameters or configuration
- `std::runtime_error`: Runtime errors (e.g., measurement already in progress)
- `std::out_of_range`: Out of bounds access

### Validation Methods
Most classes provide `validate()` methods that check internal consistency and throw appropriate exceptions.

## Thread Safety

### Thread Safety Guarantees
- **Not thread-safe**: Most classes are not thread-safe and should not be accessed concurrently from multiple threads.
- **Internal synchronization**: Some components may use internal synchronization for specific operations.
- **Performance monitoring**: `PerformanceMonitor` is designed for single-threaded simulation.

### Best Practices
- Use separate instances for concurrent simulations
- Synchronize access at application level if needed
- Consider thread-local storage for performance-critical sections

## Performance Considerations

### Memory Usage
- The library is designed for simulation, not production use
- Memory usage scales with simulation complexity
- Consider using `reset()` methods to reuse objects

### Computational Complexity
- Cycle-accurate simulation can be computationally intensive
- Use appropriate measurement intervals (`measurement_interval_cycles`)
- Consider disabling unused metrics tracking

### Optimization Tips
1. Reuse component instances when possible
2. Disable unused metrics tracking in `PerformanceConfig`
3. Use appropriate matrix sizes for your use case
4. Consider batch operations for better performance

## Extension Points

### Custom Components
The library is designed to be extensible:

1. **Custom memory models**: Implement `SharedMemoryBank` interface
2. **Custom tensor cores**: Implement `TensorCore` interface
3. **Custom instruction decoders**: Extend `InstructionDecoder`
4. **Custom performance metrics**: Extend `PerformanceMonitor`

### Integration with Other Systems
The library can be integrated with:
- External simulation frameworks
- Hardware description languages (HDL)
- Performance analysis tools
- Machine learning frameworks

## License and Attribution

This library is provided for educational and research purposes. See individual source files for license information.

When using this library in research, please cite:
```
WMMA Architecture Exploration Library
Cycle-accurate GPGPU tensor core modeling
https://github.com/your-username/arch_explore
```

## Support and Contributions

### Reporting Issues
- Use GitHub Issues for bug reports
- Include minimal reproducible examples
- Provide system information and build logs

### Contributing
1. Fork the repository
2. Create a feature branch
3. Write tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

### Getting Help
- Check the examples directory
- Review the API documentation
- Examine unit tests for usage patterns
- Contact maintainers for specific questions