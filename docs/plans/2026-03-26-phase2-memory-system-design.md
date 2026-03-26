# Phase 2: Memory System Foundation Design
**Date:** 2026-03-26
**Project:** GPGPU Architecture Exploration - WMMA Modeling
**Phase:** Phase 2 - Memory System Foundation
**Status:** Design Document
**Previous Phase:** Phase 1 Complete (Project Foundation)

## Overview
This document outlines the detailed design for Phase 2 of the GPGPU architecture exploration project, focusing on memory system foundation. Phase 2 will implement cycle-accurate models of shared memory banks, SIMD32 register files, and memory access patterns critical for WMMA performance analysis.

## Design Goals
1. **Accurate Bank Conflict Modeling**: Detect and quantify shared memory bank conflicts
2. **Efficient Data Layout Support**: Support multiple data layouts with efficient transformations
3. **Cycle-Accurate Latency**: Model memory access latencies for performance analysis
4. **Modular Architecture**: Clean interfaces between memory components
5. **Comprehensive Testing**: Unit tests for all memory system components

## Architecture Design

### 1. Shared Memory Bank System

#### 1.1 Bank Configuration
```
Shared Memory Configuration:
- Number of banks: 4
- Bank width: 256 bits (32 bytes)
- Total width: 1024 bits (128 bytes) per cycle
- Bank alignment: 32-byte boundaries
```

#### 1.2 Bank Conflict Detection
**Conflict Types:**
- **2-way conflict**: 2 threads access same bank
- **4-way conflict**: 4 threads access same bank
- **8-way conflict**: 8 threads access same bank
- **Bank serialization**: Conflicts cause serialized access

**Conflict Detection Algorithm:**
```cpp
// Pseudo-code for bank conflict detection
vector<BankAccess> accesses;  // Per-thread bank accesses
unordered_map<int, int> bank_counts;  // Bank -> access count

for (auto& access : accesses) {
    bank_counts[access.bank_index]++;
}

for (auto& [bank, count] : bank_counts) {
    if (count >= 2) conflict_2way++;
    if (count >= 4) conflict_4way++;
    if (count >= 8) conflict_8way++;
}
```

#### 1.3 Swizzling Patterns
**Supported Swizzling Patterns:**
1. **No Swizzling**: Direct mapping
2. **XOR Swizzling**: bank = (address >> 5) ^ thread_id
3. **Permutation Swizzling**: Bank permutation based on data layout
4. **Tensor Core Swizzling**: Optimized for 16x16 matrices

### 2. SIMD32 Register File

#### 2.1 Register File Structure
```
SIMD32 Register File:
- 32 lanes (one per thread in warp)
- Per-lane register sets
- Data types: FP16, FP32, INT8, INT4, BF16
- Register width: 32 bits per lane
- Parallel operations across all lanes
```

#### 2.2 Data Movement Operations
1. **Load from Shared Memory**: SIMD32-wide load with bank conflict awareness
2. **Store to Shared Memory**: SIMD32-wide store with bank conflict detection
3. **Register-to-Register**: Lane-based data movement
4. **Broadcast Operations**: Single value to all lanes

### 3. Memory Access Patterns

#### 3.1 Address Generation
**Matrix Address Calculation:**
```cpp
// For MxN matrix in row-major layout
address = base_address + (row * N + col) * element_size;

// For column-major layout
address = base_address + (col * M + row) * element_size;

// For tensor core layout (optimized for 16x16)
address = specialized_swizzle(base_address, row, col, element_size);
```

#### 3.2 Access Patterns for WMMA
**Matrix A (MxK) Access:**
- Typically column-major for tensor cores
- Stride access patterns
- Bank conflict analysis per column

**Matrix B (KxN) Access:**
- Typically row-major for tensor cores
- Broadcast patterns
- Bank conflict analysis per row

**Matrix C (MxN) Access:**
- Accumulation patterns
- Write conflict analysis

### 4. Latency Modeling

#### 4.1 Memory Access Latencies
```
Latency Constants (cycles):
- Shared memory read: 2 cycles
- Shared memory write: 2 cycles
- Register file read: 1 cycle
- Register file write: 1 cycle
- Bank conflict penalty: +1 cycle per conflicting access
```

#### 4.2 Pipeline Modeling
```
Memory Access Pipeline:
1. Address generation (cycle 0)
2. Bank arbitration (cycle 1)
3. Data transfer (cycle 2)
4. Register writeback (cycle 3)

With bank conflict:
1. Address generation (cycle 0)
2. Bank arbitration - conflict detected (cycle 1)
3. Serialized access 1 (cycle 2)
4. Serialized access 2 (cycle 3)
5. Data transfer (cycle 4)
6. Register writeback (cycle 5)
```

## Component Design

### 1. SharedMemoryBank Class

#### 1.1 Interface Design
```cpp
class SharedMemoryBank {
public:
    // Configuration
    struct Config {
        size_t num_banks = 4;
        size_t bank_width_bits = 256;
        size_t total_size_bytes = 65536; // 64KB typical
        SwizzleMode swizzle_mode = SwizzleMode::XOR;
    };

    // Construction
    explicit SharedMemoryBank(const Config& config);

    // Core operations
    template<typename T>
    T read(size_t address, size_t thread_id);

    template<typename T>
    void write(size_t address, T value, size_t thread_id);

    // SIMD operations
    template<typename T, size_t N>
    std::array<T, N> simd_read(size_t base_address,
                               const std::array<size_t, N>& thread_ids);

    // Bank conflict analysis
    struct BankAccessInfo {
        size_t bank_index;
        size_t thread_id;
        bool is_read;
        size_t address;
    };

    std::vector<BankConflict> analyze_accesses(
        const std::vector<BankAccessInfo>& accesses);

    // Performance metrics
    struct PerformanceStats {
        size_t total_accesses;
        size_t conflict_2way;
        size_t conflict_4way;
        size_t conflict_8way;
        size_t serialized_cycles;
        double bank_utilization;
    };

    PerformanceStats get_stats() const;
    void reset_stats();

private:
    // Implementation details
    size_t calculate_bank_index(size_t address, size_t thread_id) const;
    size_t apply_swizzle(size_t raw_bank, size_t thread_id) const;

    std::vector<std::vector<uint8_t>> banks_;
    Config config_;
    mutable PerformanceStats stats_;
    mutable std::mutex mutex_; // Thread safety
};
```

#### 1.2 Bank Index Calculation
```cpp
size_t SharedMemoryBank::calculate_bank_index(size_t address,
                                              size_t thread_id) const {
    // Basic bank calculation: address >> log2(bank_width_bytes)
    size_t raw_bank = (address / BANK_WIDTH_BYTES) % num_banks_;

    // Apply swizzling
    return apply_swizzle(raw_bank, thread_id);
}

size_t SharedMemoryBank::apply_swizzle(size_t raw_bank,
                                       size_t thread_id) const {
    switch (config_.swizzle_mode) {
        case SwizzleMode::NONE:
            return raw_bank;
        case SwizzleMode::XOR:
            return raw_bank ^ (thread_id % num_banks_);
        case SwizzleMode::PERMUTATION:
            // Permutation based on thread_id and data layout
            return permutation_table_[thread_id % num_banks_][raw_bank];
        case SwizzleMode::TENSOR_CORE:
            return tensor_core_swizzle(raw_bank, thread_id);
        default:
            return raw_bank;
    }
}
```

### 2. SIMD32RegisterFile Class

#### 2.1 Interface Design
```cpp
class SIMD32RegisterFile {
public:
    // Configuration
    struct Config {
        size_t num_lanes = 32;
        size_t registers_per_lane = 256; // Typical GPU
        DataType data_type = DataType::FP32;
    };

    // Construction
    explicit SIMD32RegisterFile(const Config& config);

    // Lane-based operations
    template<typename T>
    T read(size_t lane, size_t reg_index);

    template<typename T>
    void write(size_t lane, size_t reg_index, T value);

    // SIMD-wide operations
    template<typename T>
    std::array<T, 32> simd_read(size_t reg_index);

    template<typename T>
    void simd_write(size_t reg_index, const std::array<T, 32>& values);

    // Data movement from/to shared memory
    template<typename T>
    void load_from_shared_memory(size_t reg_index,
                                 const SharedMemoryBank& memory,
                                 size_t base_address,
                                 DataLayout layout);

    template<typename T>
    void store_to_shared_memory(size_t reg_index,
                                SharedMemoryBank& memory,
                                size_t base_address,
                                DataLayout layout);

    // Broadcast operations
    template<typename T>
    void broadcast(size_t reg_index, T value);

    // Performance metrics
    struct PerformanceStats {
        size_t read_operations;
        size_t write_operations;
        size_t simd_operations;
        size_t load_operations;
        size_t store_operations;
        size_t total_cycles;
    };

    PerformanceStats get_stats() const;
    void reset_stats();

private:
    // Register storage: lanes x registers
    std::vector<std::vector<uint8_t>> registers_;
    Config config_;
    mutable PerformanceStats stats_;
};
```

### 3. MemoryAccessPattern Class

#### 3.1 Interface Design
```cpp
class MemoryAccessPattern {
public:
    // Matrix access pattern generator
    struct MatrixAccessPattern {
        size_t rows;
        size_t cols;
        DataLayout layout;
        DataType data_type;
        size_t base_address;
    };

    // Generate addresses for matrix access
    static std::vector<size_t> generate_addresses(
        const MatrixAccessPattern& pattern,
        size_t thread_id);

    // Analyze bank conflicts for pattern
    static BankConflictAnalysis analyze_conflicts(
        const MatrixAccessPattern& pattern,
        const SharedMemoryBank& memory);

    // Optimize layout for minimal conflicts
    static DataLayout suggest_optimal_layout(
        const MatrixAccessPattern& pattern,
        const SharedMemoryBank& memory);

    // Performance prediction
    struct PerformancePrediction {
        size_t estimated_cycles;
        size_t expected_conflicts;
        double memory_bandwidth_utilization;
        size_t bank_serialization_cycles;
    };

    static PerformancePrediction predict_performance(
        const MatrixAccessPattern& pattern,
        const SharedMemoryBank& memory);
};
```

## Implementation Plan

### Week 1: Core Memory Components
1. **Day 1-2**: Implement `SharedMemoryBank` class with basic operations
2. **Day 3**: Implement bank conflict detection algorithms
3. **Day 4**: Implement swizzling patterns
4. **Day 5**: Unit tests for shared memory

### Week 2: Register File and Integration
1. **Day 6-7**: Implement `SIMD32RegisterFile` class
2. **Day 8**: Implement data movement operations
3. **Day 9**: Implement `MemoryAccessPattern` utilities
4. **Day 10**: Integration tests and performance benchmarks

## Testing Strategy

### 1. Unit Tests
- **SharedMemoryBankTest**: Bank conflict detection, swizzling correctness
- **SIMD32RegisterFileTest**: Data integrity, parallel operations
- **MemoryAccessPatternTest**: Address generation, conflict analysis

### 2. Integration Tests
- **LoadStoreTest**: Shared memory ↔ register file data movement
- **MatrixAccessTest**: Complete matrix access patterns
- **PerformanceTest**: Cycle-accurate timing validation

### 3. Validation Tests
- **BankConflictValidation**: Compare with theoretical conflict counts
- **LatencyValidation**: Verify cycle counts match specifications
- **ThroughputValidation**: Measure memory bandwidth utilization

## Performance Metrics

### 1. Key Metrics
1. **Bank Conflict Rate**: Percentage of accesses causing conflicts
2. **Memory Bandwidth Utilization**: Actual vs theoretical bandwidth
3. **Access Latency**: Average cycles per memory operation
4. **Pipeline Utilization**: Percentage of cycles with useful work

### 2. Measurement Tools
```cpp
class MemoryPerformanceMonitor {
public:
    void record_access(size_t address, size_t thread_id,
                       bool is_read, size_t cycles);
    void record_conflict(size_t bank, size_t conflict_level);
    void record_serialization(size_t additional_cycles);

    struct Report {
        double conflict_rate;
        double bandwidth_utilization;
        double average_latency;
        size_t total_serialized_cycles;
    };

    Report generate_report() const;
};
```

## Risk Analysis and Mitigation

### 1. Technical Risks
| Risk | Probability | Impact | Mitigation |
|------|------------|--------|------------|
| Bank conflict modeling inaccuracies | Medium | High | Start with simple patterns, validate against theoretical models |
| Swizzling algorithm complexity | High | Medium | Implement basic XOR swizzling first, add complexity incrementally |
| Performance measurement overhead | Low | Low | Use lightweight counters, optional detailed tracing |
| Thread safety issues | Medium | High | Use mutex protection, thorough concurrency testing |

### 2. Schedule Risks
| Risk | Probability | Impact | Mitigation |
|------|------------|--------|------------|
| Underestimating algorithm complexity | Medium | Medium | Buffer time in schedule, prioritize core functionality |
| Integration challenges | Low | High | Clear interfaces, integration tests from day 1 |
| Testing time overrun | Low | Medium | Automate tests, focus on critical path validation |

### 3. Validation Risks
| Risk | Probability | Impact | Mitigation |
|------|------------|--------|------------|
| Hardware correlation issues | Medium | High | Compare with published GPU specs, focus on relative performance |
| Performance metric misinterpretation | Low | Medium | Clear documentation, multiple metric types |

## Success Criteria

### 1. Functional Requirements
1. ✅ Shared memory bank model with accurate conflict detection
2. ✅ SIMD32 register file with lane-based operations
3. ✅ Multiple swizzling patterns implemented
4. ✅ Cycle-accurate latency modeling
5. ✅ Comprehensive test coverage (>90% line coverage)

### 2. Performance Requirements
1. ✅ Bank conflict detection matches theoretical predictions
2. ✅ Memory access latencies within ±1 cycle of target
3. ✅ Swizzling reduces conflicts by >50% for typical patterns
4. ✅ Register file operations complete in 1 cycle

### 3. Quality Requirements
1. ✅ Zero compiler warnings with `-Wall -Wextra -Werror`
2. ✅ All unit tests pass
3. ✅ Memory leak free (valgrind clean)
4. ✅ Thread-safe operations
5. ✅ Clean, documented interfaces

## Dependencies and Constraints

### 1. Dependencies
- **Phase 1 Components**: Data types, constants, logging system
- **Build System**: CMake, Google Test
- **Compiler**: C++17 compatible compiler

### 2. Constraints
- **Matrix Dimensions**: Max 16x16x16 (from Phase 1)
- **Data Types**: FP16, FP32, INT8, INT4, BF16
- **Bank Configuration**: 4 banks, 256-bit width
- **SIMD Width**: 32 lanes

## Next Steps

### Immediate Actions (Day 1)
1. Create directory structure for memory components
2. Implement `SharedMemoryBank` header interface
3. Write initial unit test framework
4. Set up performance measurement infrastructure

### Follow-up Actions
1. Weekly progress reviews against this design
2. Regular integration testing
3. Performance benchmarking at key milestones
4. Design validation with stakeholders

## References
1. **NVIDIA Turing Architecture Whitepaper** - Shared memory organization
2. **CUDA Programming Guide** - Memory access patterns
3. **Phase 1 Design Document** - Core data types and constants
4. **Project CLAUDE.md** - Overall project guidelines

---
**Design Approved By:** Claude Code Assistant
**Approval Date:** 2026-03-26
**Next Review:** After Week 1 implementation (2026-04-02)