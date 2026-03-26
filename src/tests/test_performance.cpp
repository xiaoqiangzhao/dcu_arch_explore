#include <gtest/gtest.h>
#include <iostream>
#include <memory>
#include "arch_explore/wmma/performance.hpp"
#include "arch_explore/wmma/tensor_core.hpp"
#include "arch_explore/memory/shared_memory.hpp"
#include "arch_explore/memory/register_file.hpp"

using namespace arch_explore::wmma;
using namespace arch_explore::memory;
using namespace arch_explore::core;

TEST(PerformanceMonitorTest, BasicConstruction) {
    // Create components
    auto tensor_core = std::make_shared<TensorCore>();
    auto shared_memory = std::make_shared<SharedMemoryBank>();
    auto register_file = std::make_shared<SIMD32RegisterFile>(SIMD32RegisterFileConfig(), shared_memory);

    // Create execution unit
    auto execution_unit = std::make_shared<WMMAExecutionUnit>(
        tensor_core, shared_memory, register_file);

    // Create performance monitor
    PerformanceConfig config;
    config.track_cycle_counts = true;
    config.track_throughput = true;
    config.track_utilization = true;

    PerformanceMonitor monitor(
        tensor_core, execution_unit, shared_memory, register_file, config);

    // Test basic properties
    EXPECT_NO_THROW(monitor.get_current_metrics());

    // Test reset
    EXPECT_NO_THROW(monitor.reset());
}

TEST(PerformanceMonitorTest, MeasurementLifecycle) {
    // Create components
    auto tensor_core = std::make_shared<TensorCore>();
    auto shared_memory = std::make_shared<SharedMemoryBank>();
    auto register_file = std::make_shared<SIMD32RegisterFile>(SIMD32RegisterFileConfig(), shared_memory);

    // Create execution unit
    auto execution_unit = std::make_shared<WMMAExecutionUnit>(
        tensor_core, shared_memory, register_file);

    // Create performance monitor
    PerformanceMonitor monitor(
        tensor_core, execution_unit, shared_memory, register_file);

    // Start measurement
    EXPECT_NO_THROW(monitor.start_measurement("TestBenchmark"));

    // Record some operations
    monitor.record_operation_start(1, DataType::FP32, 16, 16, 16,
                                  PrecisionMode::FULL_PRECISION);

    // Advance cycles
    for (size_t i = 0; i < 4; ++i) {
        monitor.advance_cycle();
    }

    // Complete operation
    monitor.record_operation_completion(1);

    // Record memory access
    monitor.record_memory_access(0x1000, 256, true); // Read 256 bytes

    // Record bank conflict
    monitor.record_bank_conflict(0, 2);

    // Record pipeline stall
    monitor.record_pipeline_stall(3, "Memory dependency");

    // Get metrics
    auto metrics = monitor.get_current_metrics();
    EXPECT_EQ(metrics.benchmark_name, "TestBenchmark");
    EXPECT_EQ(metrics.total_operations, 1);
    EXPECT_GT(metrics.total_cycles, 0);

    // Stop measurement
    auto final_metrics = monitor.stop_measurement();
    EXPECT_EQ(final_metrics.total_operations, 1);

    // Should not be able to stop again
    EXPECT_THROW(monitor.stop_measurement(), std::runtime_error);
}

TEST(PerformanceMonitorTest, OperationMetrics) {
    // Create components
    auto tensor_core = std::make_shared<TensorCore>();
    auto shared_memory = std::make_shared<SharedMemoryBank>();
    auto register_file = std::make_shared<SIMD32RegisterFile>(SIMD32RegisterFileConfig(), shared_memory);

    // Create execution unit
    auto execution_unit = std::make_shared<WMMAExecutionUnit>(
        tensor_core, shared_memory, register_file);

    // Create performance monitor
    PerformanceMonitor monitor(
        tensor_core, execution_unit, shared_memory, register_file);

    monitor.start_measurement("OperationTest");

    // Record multiple operations
    for (size_t i = 0; i < 3; ++i) {
        monitor.record_operation_start(
            i, DataType::FP16, 8, 8, 8, PrecisionMode::MIXED_PRECISION);

        for (size_t j = 0; j < 4; ++j) {
            monitor.advance_cycle();
        }

        monitor.record_operation_completion(i);
    }

    auto metrics = monitor.stop_measurement();

    EXPECT_EQ(metrics.total_operations, 3);
    EXPECT_GT(metrics.total_cycles, 0);
    EXPECT_GT(metrics.average_throughput_ops_per_cycle, 0.0);

    // Check operation metrics
    EXPECT_EQ(metrics.operation_metrics.size(), 3);

    for (const auto& op : metrics.operation_metrics) {
        EXPECT_EQ(op.m, 8);
        EXPECT_EQ(op.n, 8);
        EXPECT_EQ(op.k, 8);
        EXPECT_EQ(op.data_type, DataType::FP16);
        EXPECT_EQ(op.precision_mode, PrecisionMode::MIXED_PRECISION);
        EXPECT_GT(op.total_cycles, 0);
        EXPECT_GT(op.operations_per_cycle, 0.0);
    }
}

TEST(PerformanceMonitorTest, Validation) {
    // Create components
    auto tensor_core = std::make_shared<TensorCore>();
    auto shared_memory = std::make_shared<SharedMemoryBank>();
    auto register_file = std::make_shared<SIMD32RegisterFile>(SIMD32RegisterFileConfig(), shared_memory);

    // Create execution unit
    auto execution_unit = std::make_shared<WMMAExecutionUnit>(
        tensor_core, shared_memory, register_file);

    // Create performance monitor with lenient config
    PerformanceConfig config;
    config.min_throughput_ops_per_cycle = 0.01; // Very lenient
    config.min_utilization_percent = 1.0; // Very lenient
    config.max_bank_conflicts_per_operation = 100; // Very lenient

    PerformanceMonitor monitor(
        tensor_core, execution_unit, shared_memory, register_file, config);

    monitor.start_measurement("ValidationTest");

    // Record a good operation
    monitor.record_operation_start(1, DataType::FP32, 16, 16, 16,
                                  PrecisionMode::FULL_PRECISION);

    for (size_t i = 0; i < 4; ++i) {
        monitor.advance_cycle();
    }

    monitor.record_operation_completion(1);

    // Test that validation runs without crashing
    EXPECT_NO_THROW(monitor.validate_performance(config));

    monitor.stop_measurement();
}

TEST(PerformanceMonitorTest, PerformanceReport) {
    // Create components
    auto tensor_core = std::make_shared<TensorCore>();
    auto shared_memory = std::make_shared<SharedMemoryBank>();
    auto register_file = std::make_shared<SIMD32RegisterFile>(SIMD32RegisterFileConfig(), shared_memory);

    // Create execution unit
    auto execution_unit = std::make_shared<WMMAExecutionUnit>(
        tensor_core, shared_memory, register_file);

    // Create performance monitor
    PerformanceMonitor monitor(
        tensor_core, execution_unit, shared_memory, register_file);

    monitor.start_measurement("ReportTest");

    // Record some operations
    for (size_t i = 0; i < 5; ++i) {
        monitor.record_operation_start(
            i, DataType::INT8, 4, 4, 4, PrecisionMode::INTEGER_PRECISION);

        for (size_t j = 0; j < 3; ++j) {
            monitor.advance_cycle();
            if (j == 1) {
                monitor.record_bank_conflict(i % 4, monitor.get_current_metrics().total_cycles);
            }
        }

        monitor.record_operation_completion(i);
    }

    // Generate report
    std::string report = monitor.generate_report();

    // Check report contains expected sections
    EXPECT_NE(report.find("Performance Report"), std::string::npos);
    EXPECT_NE(report.find("Validation Results"), std::string::npos);
    EXPECT_NE(report.find("Configuration"), std::string::npos);
    EXPECT_NE(report.find("ReportTest"), std::string::npos);

    monitor.stop_measurement();
}

TEST(PerformanceMonitorTest, CSVOutput) {
    // Create components
    auto tensor_core = std::make_shared<TensorCore>();
    auto shared_memory = std::make_shared<SharedMemoryBank>();
    auto register_file = std::make_shared<SIMD32RegisterFile>(SIMD32RegisterFileConfig(), shared_memory);

    // Create execution unit
    auto execution_unit = std::make_shared<WMMAExecutionUnit>(
        tensor_core, shared_memory, register_file);

    // Create performance monitor
    PerformanceMonitor monitor(
        tensor_core, execution_unit, shared_memory, register_file);

    monitor.start_measurement("CSVTest");

    // Record an operation
    monitor.record_operation_start(1, DataType::BF16, 16, 16, 16,
                                  PrecisionMode::MIXED_PRECISION);

    for (size_t i = 0; i < 6; ++i) {
        monitor.advance_cycle();
    }

    monitor.record_operation_completion(1);

    auto metrics = monitor.stop_measurement();
    std::string csv = metrics.to_csv();

    // Check CSV format
    EXPECT_NE(csv.find("CSVTest"), std::string::npos);
    EXPECT_NE(csv.find(","), std::string::npos); // Should have commas

    // Count commas to verify CSV structure
    size_t comma_count = std::count(csv.begin(), csv.end(), ',');
    EXPECT_GE(comma_count, 10); // Should have at least 10 fields
}

TEST(PerformanceMonitorTest, OperationMetricsValidation) {
    OperationMetrics metrics;
    metrics.operation_id = 1;
    metrics.data_type = DataType::FP32;
    metrics.m = 16;
    metrics.n = 16;
    metrics.k = 16;
    metrics.precision_mode = PrecisionMode::FULL_PRECISION;
    metrics.start_cycle = 100;
    metrics.end_cycle = 104;
    metrics.total_cycles = 4;
    metrics.operations_per_cycle = 0.25;
    metrics.tensor_core_utilization = 0.8;
    metrics.bank_conflicts = 2;
    metrics.pipeline_stalls = 1;

    // Test string representation
    std::string str = metrics.to_string();
    EXPECT_NE(str.find("Operation 1"), std::string::npos);
    EXPECT_NE(str.find("16x16x16"), std::string::npos);
    EXPECT_NE(str.find("FP32"), std::string::npos);
    EXPECT_NE(str.find("FULL"), std::string::npos);
    // Check for throughput in string
    // The exact format might be "0.250 ops/cycle" or similar
    EXPECT_NE(str.find("ops/cycle"), std::string::npos);
    EXPECT_NE(str.find("80.0%"), std::string::npos);

    // Test target validation
    PerformanceConfig config;
    config.min_throughput_ops_per_cycle = 0.1;
    config.min_utilization_percent = 50.0;
    config.max_bank_conflicts_per_operation = 5;

    EXPECT_TRUE(metrics.meets_targets(config));

    // Test failing targets
    PerformanceConfig strict_config;
    strict_config.min_throughput_ops_per_cycle = 0.5;
    strict_config.min_utilization_percent = 90.0;
    strict_config.max_bank_conflicts_per_operation = 1;

    EXPECT_FALSE(metrics.meets_targets(strict_config));
}

TEST(PerformanceMonitorTest, BenchmarkMetricsValidation) {
    BenchmarkMetrics metrics;
    metrics.benchmark_name = "TestBenchmark";
    metrics.total_operations = 10;
    metrics.total_cycles = 100;
    metrics.average_throughput_ops_per_cycle = 0.1;
    metrics.average_utilization_percent = 75.0;
    metrics.average_memory_bandwidth_gbps = 128.0;
    metrics.total_bank_conflicts = 5;
    metrics.total_pipeline_stalls = 2;
    metrics.min_operation_cycles = 8;
    metrics.max_operation_cycles = 12;
    metrics.median_operation_cycles = 10;
    metrics.throughput_variance = 0.01;
    metrics.utilization_variance = 0.02;

    // Test string representation
    std::string str = metrics.to_string();
    EXPECT_NE(str.find("TestBenchmark"), std::string::npos);
    EXPECT_NE(str.find("Total operations: 10"), std::string::npos);
    EXPECT_NE(str.find("Total cycles: 100"), std::string::npos);
    EXPECT_NE(str.find("0.100 ops/cycle"), std::string::npos);
    EXPECT_NE(str.find("75.0%"), std::string::npos);

    // Test CSV output
    std::string csv = metrics.to_csv();
    EXPECT_NE(csv.find("TestBenchmark"), std::string::npos);
    EXPECT_NE(csv.find("10,100,0.100"), std::string::npos);

    // Test validation
    PerformanceConfig config;
    EXPECT_TRUE(metrics.validate_against_theoretical(config));

    // Test invalid metrics
    BenchmarkMetrics invalid_metrics;
    invalid_metrics.total_cycles = 0;
    invalid_metrics.total_operations = 0;
    EXPECT_FALSE(invalid_metrics.validate_against_theoretical(config));
}