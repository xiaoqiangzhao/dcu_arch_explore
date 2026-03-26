# WMMA Architecture Exploration - System Architecture

## Overview

This document describes the system architecture and module interaction relationships for the WMMA (Warp Matrix Multiply Accumulate) Architecture Exploration project. The system provides cycle-accurate C++ modeling of GPGPU tensor core operations with comprehensive performance monitoring.

## System Block Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        WMMA Architecture Exploration System                 │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                      Application Layer                              │   │
│  │  ┌─────────────┐  ┌─────────────┐  ┌──────────────────────────┐    │   │
│  │  │   Examples  │  │ Benchmarks  │  │ Visualization Tools      │    │   │
│  │  │  (C++/CLI)  │  │   (C++)     │  │     (Python)             │    │   │
│  │  └──────┬──────┘  └──────┬──────┘  └────────────┬─────────────┘    │   │
│  │         │                │                       │                  │   │
│  │         └────────────────┼───────────────────────┘                  │   │
│  │                          │                                          │   │
│  └──────────────────────────┼──────────────────────────────────────────┘   │
│                             │                                              │
│  ┌──────────────────────────▼──────────────────────────────────────────┐   │
│  │                      Core Simulation Layer                          │   │
│  │                                                                     │   │
│  │  ┌──────────────────────────────────────────────────────────────┐  │   │
│  │  │                 WMMAExecutionUnit                            │  │   │
│  │  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐  │  │   │
│  │  │  │ Instruction │  │   Operand   │  │   Control Logic     │  │  │   │
│  │  │  │   Decoder   │  │   Manager   │  │                     │  │  │   │
│  │  │  └──────┬──────┘  └──────┬──────┘  └──────────┬──────────┘  │  │   │
│  │  │         │                │                     │             │  │   │
│  │  └─────────┼────────────────┼─────────────────────┼─────────────┘  │   │
│  │            │                │                     │                │   │
│  │  ┌─────────▼────┐  ┌───────▼─────────┐  ┌────────▼────────────┐   │   │
│  │  │   TensorCore │  │ SharedMemoryBank│  │ SIMD32RegisterFile  │   │   │
│  │  │              │  │                 │  │                    │   │   │
│  │  │ ┌──────────┐ │  │ ┌────────────┐ │  │ ┌────────────────┐ │   │   │
│  │  │ │ 4-Stage  │ │  │ │ 4 Banks    │ │  │ │ 32 Lanes      │ │   │   │
│  │  │ │ Pipeline │ │  │ │ 256-bit    │ │  │ │ Per Lane:     │ │   │   │
│  │  │ │ (FDEW)   │ │  │ │ Width      │ │  │ │ - Registers   │ │   │   │
│  │  │ └──────────┘ │  │ │ Bank       │ │  │ │ - Data        │ │   │   │
│  │  │              │  │ │ Conflict   │ │  │ │ - Status      │ │   │   │
│  │  │ ┌──────────┐ │  │ │ Detection  │ │  │ └────────────────┘ │   │   │
│  │  │ │ Matrix   │ │  │ └────────────┘ │  │                    │   │   │
│  │  │ │ Multiply │ │  │                 │  │ ┌────────────────┐ │   │   │
│  │  │ │ Accumulate│ │  │ ┌────────────┐ │  │ │ Data Movement │ │   │   │
│  │  │ └──────────┘ │  │ │ Swizzling  │ │  │ │ Logic         │ │   │   │
│  │  │              │  │ │ Logic      │ │  │ └────────────────┘ │   │   │
│  │  └──────────────┘  │ └────────────┘ │  └────────────────────┘   │   │
│  │                    │                 │                          │   │
│  └────────────────────┼─────────────────┼──────────────────────────┘   │
│                       │                 │                              │
│  ┌────────────────────▼─────────────────▼──────────────────────────┐   │
│  │                  Performance Monitoring Layer                   │   │
│  │                                                                 │   │
│  │  ┌──────────────────────────────────────────────────────────┐  │   │
│  │  │               PerformanceMonitor                         │  │   │
│  │  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────────┐  │  │   │
│  │  │  │   Metrics   │  │   Analysis  │  │   Reporting    │  │  │   │
│  │  │  │  Collector  │  │   Engine    │  │   Generator    │  │  │   │
│  │  │  └──────┬──────┘  └──────┬──────┘  └─────────┬───────┘  │  │   │
│  │  │         │                │                   │          │  │   │
│  │  └─────────┼────────────────┼───────────────────┼──────────┘  │   │
│  │            │                │                   │             │   │
│  │  ┌─────────▼────┐  ┌───────▼─────────┐  ┌──────▼────────┐    │   │
│  │  │ Throughput   │  │   Utilization   │  │ Memory Band-  │    │   │
│  │  │  Tracker     │  │    Tracker      │  │ width Tracker │    │   │
│  │  └──────────────┘  └─────────────────┘  └───────────────┘    │   │
│  │                                                               │   │
│  │  ┌──────────────────────────────────────────────────────────┐ │   │
│  │  │           BenchmarkRunner & Validation                   │ │   │
│  │  └──────────────────────────────────────────────────────────┘ │   │
│  └───────────────────────────────────────────────────────────────┘   │
│                                                                       │
│  ┌─────────────────────────────────────────────────────────────────┐ │
│  │                     Foundation Layer                           │ │
│  │  ┌─────────────┐  ┌─────────────┐  ┌──────────────────────┐   │ │
│  │  │ Core Types  │  │  Constants  │  │   Logging System     │   │ │
│  │  │ & Templates │  │ & Hardware  │  │ (Thread-safe, Multi- │   │ │
│  │  │             │  │   Models    │  │   level, Config)     │   │ │
│  │  └─────────────┘  └─────────────┘  └──────────────────────┘   │ │
│  └───────────────────────────────────────────────────────────────┘ │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

## Module Interaction Relationships

### 1. Core Simulation Layer Interactions

#### WMMAExecutionUnit → TensorCore
- **Control Flow**: Execution unit schedules operations on tensor core
- **Data Flow**: Sends matrix operation parameters (M, N, K, data type, precision)
- **Timing**: Manages pipeline synchronization and stall conditions
- **Interface**: `schedule_operation()`, `advance_cycle()`, `is_busy()`

#### WMMAExecutionUnit → SharedMemoryBank
- **Data Flow**: Reads/Writes matrix data from/to shared memory
- **Address Generation**: Generates memory addresses based on data layout
- **Conflict Handling**: Detects and reports bank conflicts
- **Interface**: `read()`, `write()`, `analyze_conflicts()`

#### WMMAExecutionUnit → SIMD32RegisterFile
- **Data Movement**: Transfers data between shared memory and tensor core
- **Lane Management**: Manages 32 SIMD lanes for parallel data transfer
- **Register Allocation**: Allocates registers for intermediate values
- **Interface**: `load_from_memory()`, `store_to_memory()`, `get_lane()`

#### TensorCore ↔ SharedMemoryBank (via SIMD32RegisterFile)
- **Data Pipeline**: Matrix data flows through register file to tensor core
- **Double Buffering**: Enables overlapping computation and data transfer
- **Bandwidth Optimization**: Maximizes memory bandwidth utilization

### 2. Performance Monitoring Layer Interactions

#### PerformanceMonitor → All Core Components
- **Metrics Collection**: Monitors all components simultaneously
- **Event Tracking**: Records operation starts/completions, memory accesses
- **Cycle Counting**: Tracks simulation cycles across all components
- **Interface**: Event callbacks and periodic sampling

#### PerformanceMonitor → Application Layer
- **Reporting**: Provides metrics to benchmarks and visualization tools
- **Validation**: Compares actual vs theoretical performance
- **Analysis**: Identifies bottlenecks and optimization opportunities

### 3. Data Flow Through the System

```
Application Request
    │
    ▼
WMMAExecutionUnit
    │
    ├─────────────────┐
    │                 │
    ▼                 ▼
SharedMemoryBank   SIMD32RegisterFile
    │                 │
    └───────┬─────────┘
            │
            ▼
       TensorCore
            │
            ▼
    PerformanceMonitor
            │
            ▼
    Application Output
```

### 4. Control Flow Sequence

1. **Instruction Decode**: WMMAExecutionUnit decodes instruction
2. **Operand Fetch**: Reads operands from shared memory to registers
3. **Operation Scheduling**: Schedules tensor core operation
4. **Execution**: Tensor core processes matrix multiply-accumulate
5. **Result Writeback**: Stores results back to shared memory
6. **Performance Tracking**: PerformanceMonitor records all events

### 5. Key Interfaces and Dependencies

#### Header File Dependencies
```
include/arch_explore/
├── core/
│   ├── types.hpp           ← Used by ALL components
│   └── constants.hpp       ← Used by ALL components
├── memory/
│   ├── shared_memory.hpp   ← Used by WMMAExecutionUnit, PerformanceMonitor
│   └── register_file.hpp   ← Used by WMMAExecutionUnit, TensorCore
├── wmma/
│   ├── tensor_core.hpp     ← Used by WMMAExecutionUnit, PerformanceMonitor
│   ├── wmma_instruction.hpp ← Used by WMMAExecutionUnit
│   └── performance.hpp     ← Used by ALL application components
└── logging.hpp             ← Used by ALL components
```

#### Component Dependencies Graph
```
          Core Types
             │
             ▼
        Logging System
             │
        ┌────┴────┐
        ▼         ▼
SharedMemory   RegisterFile
        │         │
        └────┬────┘
             ▼
        TensorCore
             │
             ▼
    WMMAExecutionUnit
             │
             ▼
    PerformanceMonitor
             │
        ┌────┴────┐
        ▼         ▼
  Benchmarks   Examples
```

## Component Responsibilities

### 1. WMMAExecutionUnit (Orchestrator)
- **Primary Role**: Coordinate all other components
- **Responsibilities**:
  - Decode WMMA instructions
  - Manage operand movement between memory and registers
  - Schedule tensor core operations
  - Handle pipeline stalls and dependencies
  - Report completion status

### 2. TensorCore (Computation Engine)
- **Primary Role**: Perform matrix multiply-accumulate operations
- **Responsibilities**:
  - 4-stage pipeline (Fetch, Decode, Execute, Writeback)
  - Support multiple data types and precision modes
  - Track pipeline utilization and stalls
  - Report operation completion

### 3. SharedMemoryBank (Data Storage)
- **Primary Role**: Store matrix data with bank conflict detection
- **Responsibilities**:
  - 4-bank organization with 256-bit width per bank
  - Bank conflict detection and reporting
  - Swizzling logic for conflict avoidance
  - Configurable latency modeling

### 4. SIMD32RegisterFile (Data Movement)
- **Primary Role**: Transfer data between memory and tensor core
- **Responsibilities**:
  - 32-lane SIMD organization
  - Register allocation and management
  - Parallel data movement
  - Lane masking and predication

### 5. PerformanceMonitor (Analysis)
- **Primary Role**: Collect and analyze performance metrics
- **Responsibilities**:
  - Track throughput, utilization, memory bandwidth
  - Count bank conflicts and pipeline stalls
  - Validate against theoretical performance
  - Generate comprehensive reports

## Communication Patterns

### 1. Synchronous Calls (Direct Method Invocation)
- Used for: Control flow, immediate data access
- Examples: `tensor_core->schedule_operation()`, `shared_memory->read()`
- Characteristics: Blocking, immediate response

### 2. Asynchronous Events (Callbacks/Notifications)
- Used for: Performance monitoring, completion notifications
- Examples: `record_operation_completion()`, `record_bank_conflict()`
- Characteristics: Non-blocking, deferred processing

### 3. Periodic Sampling
- Used for: Performance metrics collection
- Examples: Throughput calculation every N cycles
- Characteristics: Time-based, statistical

### 4. Batch Processing
- Used for: Benchmark execution, data analysis
- Examples: Running multiple operations, generating reports
- Characteristics: Sequential, aggregated results

## Data Flow Examples

### Example 1: Simple Matrix Operation
```
1. Application: create_wmma_instruction(FP16, 8x8x8, MIXED)
2. ExecutionUnit: decode_instruction()
3. ExecutionUnit: load_operands_from_memory()
4. SharedMemory: read() → RegisterFile: store()
5. ExecutionUnit: schedule_operation()
6. TensorCore: process (4 cycles through pipeline)
7. ExecutionUnit: store_results_to_memory()
8. PerformanceMonitor: record all events
9. Application: get results and metrics
```

### Example 2: Performance Benchmark
```
1. BenchmarkRunner: create test configuration
2. PerformanceMonitor: start_measurement()
3. For each operation:
   - ExecutionUnit: execute full pipeline
   - PerformanceMonitor: collect metrics
4. PerformanceMonitor: stop_measurement()
5. BenchmarkRunner: generate_report()
6. Visualization: create plots from CSV data
```

## System Properties

### 1. Cycle Accuracy
- All components advance in lockstep simulation cycles
- Timing models for memory access, computation pipelines
- Synchronized cycle counting across all components

### 2. Modularity
- Clear interfaces between components
- Plug-and-play replacement of components
- Independent testing of each module

### 3. Extensibility
- Template-based configuration
- Policy-based design patterns
- Easy addition of new data types, memory models

### 4. Observability
- Comprehensive logging at all levels
- Detailed performance metrics
- Debug information for all components

### 5. Validation
- Unit tests for each component
- Integration tests for complete pipeline
- Performance validation against theoretical models

## Integration Points

### With External Systems
1. **Build System**: CMake for compilation and testing
2. **Testing Framework**: Google Test for unit and integration tests
3. **Visualization Tools**: Python/matplotlib for performance analysis
4. **Documentation**: Doxygen-style API documentation

### Configuration Options
- Data types: FP16, FP32, INT8, INT4, BF16, INT32
- Matrix dimensions: Up to 16x16x16
- Precision modes: Full, Mixed, Integer
- Memory models: Configurable banks, widths, latencies
- Performance tracking: Selectable metrics, sampling intervals

## Performance Characteristics

### Theoretical Limits
- Maximum throughput: 1 operation/cycle (ideal)
- Memory bandwidth: 512 Gbps (4 banks × 256 bits × 1 GHz)
- Register file bandwidth: 1024 bits/cycle (32 lanes × 32 bits)

### Measured Performance (Typical)
- Throughput: 0.083-0.250 ops/cycle (27-33% utilization)
- Bank conflicts: 0-20 per operation (configurable)
- Pipeline stalls: 0-30 per operation (data dependent)

## Error Handling and Diagnostics

### Error Detection
- Invalid matrix dimensions (compile-time and runtime)
- Unsupported data type combinations
- Bank conflict detection and reporting
- Pipeline stall detection and analysis

### Diagnostic Tools
- Detailed logging with file/line information
- Performance anomaly detection
- Memory access pattern visualization
- Pipeline stall reason tracking

## Future Extension Points

### 1. Additional Components
- Multi-warp execution modeling
- Cache hierarchy simulation
- Power consumption modeling
- Advanced memory access patterns

### 2. Enhanced Features
- Dynamic precision switching
- Adaptive memory scheduling
- Machine learning-based optimization
- Real-time performance tuning

### 3. Integration Targets
- CUDA/OpenCL simulation frameworks
- Hardware description languages (Verilog/VHDL)
- Architectural simulators (gem5, GPGPU-Sim)
- Performance analysis tools (nvprof, VTune)

## Conclusion

The WMMA Architecture Exploration system provides a comprehensive, cycle-accurate simulation framework for GPGPU tensor core research. The modular architecture with clear interfaces enables easy experimentation, performance analysis, and extension for future research directions.

The system diagram and interaction descriptions provide a complete understanding of how all components work together to model WMMA instruction execution with detailed performance monitoring and analysis capabilities.