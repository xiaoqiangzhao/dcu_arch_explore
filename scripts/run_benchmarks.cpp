#include <iostream>
#include <memory>
#include <vector>
#include <string>
#include <fstream>
#include <iomanip>
#include <chrono>
#include <limits>

#include "arch_explore/wmma/performance.hpp"
#include "arch_explore/memory/shared_memory.hpp"
#include "arch_explore/memory/register_file.hpp"
#include "arch_explore/core/types.hpp"

using namespace arch_explore::wmma;
using namespace arch_explore::memory;
using namespace arch_explore::core;

class PerformanceBenchmarkRunner {
public:
    PerformanceBenchmarkRunner() {
        // Create all components
        tensor_core = std::make_shared<TensorCore>();
        shared_memory = std::make_shared<SharedMemoryBank>();
        register_file = std::make_shared<SIMD32RegisterFile>(SIMD32RegisterFileConfig(), shared_memory);
        execution_unit = std::make_shared<WMMAExecutionUnit>(
            tensor_core, shared_memory, register_file);

        // Configure performance monitoring
        PerformanceConfig config;
        config.track_cycle_counts = true;
        config.track_throughput = true;
        config.track_utilization = true;
        config.track_memory_bandwidth = true;
        config.track_bank_conflicts = true;
        config.track_pipeline_stalls = true;
        config.measurement_interval_cycles = 1000;

        performance_monitor = std::make_shared<PerformanceMonitor>(
            tensor_core, execution_unit, shared_memory, register_file, config);
    }

    struct BenchmarkConfig {
        std::string name;
        DataType data_type;
        size_t m, n, k;
        PrecisionMode precision_mode;
        size_t num_operations;
        size_t cycles_per_operation;
    };

    BenchmarkMetrics run_benchmark(const BenchmarkConfig& config) {
        std::cout << "Running benchmark: " << config.name << std::endl;
        std::cout << "  Data type: " << data_type_to_string(config.data_type) << std::endl;
        std::cout << "  Matrix: " << config.m << "x" << config.n << "x" << config.k << std::endl;
        std::cout << "  Precision: " << (config.precision_mode == PrecisionMode::FULL_PRECISION ? "FULL" :
                                         config.precision_mode == PrecisionMode::MIXED_PRECISION ? "MIXED" : "INTEGER") << std::endl;
        std::cout << "  Operations: " << config.num_operations << std::endl;

        performance_monitor->start_measurement(config.name);

        for (size_t i = 0; i < config.num_operations; ++i) {
            // Record operation start
            performance_monitor->record_operation_start(
                i, config.data_type, config.m, config.n, config.k, config.precision_mode);

            // Schedule operation on tensor core
            MatrixOperation op;
            op.data_type = config.data_type;
            op.m = config.m;
            op.n = config.n;
            op.k = config.k;
            op.precision_mode = config.precision_mode;

            [[maybe_unused]] size_t operation_id = tensor_core->schedule_operation(op);

            // Simulate execution
            for (size_t cycle_in_op = 0; cycle_in_op < config.cycles_per_operation; ++cycle_in_op) {
                performance_monitor->advance_cycle();

                // Get current cycle from performance monitor
                size_t current_cycle = performance_monitor->get_current_cycle();

                // Simulate memory access (every few cycles)
                if (cycle_in_op % 4 == 0) {
                    size_t bytes = get_element_size(config.data_type) * config.m * config.n / 4;
                    performance_monitor->record_memory_access(
                        0x1000 + i * 4096 + cycle_in_op * 64, bytes, true);
                }

                // Occasionally record conflicts/stalls
                if (cycle_in_op == 2 && i % 5 == 0) {
                    performance_monitor->record_bank_conflict(i % 4, current_cycle);
                }

                if (cycle_in_op == 5 && i % 7 == 0) {
                    performance_monitor->record_pipeline_stall(current_cycle, "Resource conflict");
                }
            }

            // Record operation completion
            performance_monitor->record_operation_completion(i);
        }

        auto metrics = performance_monitor->stop_measurement();

        std::cout << "  Results:" << std::endl;
        std::cout << "    Total cycles: " << metrics.total_cycles << std::endl;
        std::cout << "    Throughput: " << std::fixed << std::setprecision(3)
                  << metrics.average_throughput_ops_per_cycle << " ops/cycle" << std::endl;
        std::cout << "    Utilization: " << std::setprecision(1)
                  << metrics.average_utilization_percent << "%" << std::endl;
        std::cout << "    Memory bandwidth: " << std::setprecision(2)
                  << metrics.average_memory_bandwidth_gbps << " Gbps" << std::endl;
        std::cout << std::endl;

        return metrics;
    }

    void run_benchmark_suite() {
        std::vector<BenchmarkConfig> benchmarks = {
            // FP16 benchmarks
            {"FP16_8x8x8_MIXED", DataType::FP16, 8, 8, 8, PrecisionMode::MIXED_PRECISION, 100, 6},
            {"FP16_16x16x16_MIXED", DataType::FP16, 16, 16, 16, PrecisionMode::MIXED_PRECISION, 50, 8},
            {"FP16_8x16x8_MIXED", DataType::FP16, 8, 16, 8, PrecisionMode::MIXED_PRECISION, 80, 7},

            // FP32 benchmarks
            {"FP32_8x8x8_FULL", DataType::FP32, 8, 8, 8, PrecisionMode::FULL_PRECISION, 80, 8},
            {"FP32_16x16x16_FULL", DataType::FP32, 16, 16, 16, PrecisionMode::FULL_PRECISION, 40, 12},

            // INT8 benchmarks
            {"INT8_4x4x4_INTEGER", DataType::INT8, 4, 4, 4, PrecisionMode::INTEGER_PRECISION, 200, 4},
            {"INT8_8x8x8_INTEGER", DataType::INT8, 8, 8, 8, PrecisionMode::INTEGER_PRECISION, 150, 6},
            {"INT8_16x16x16_INTEGER", DataType::INT8, 16, 16, 16, PrecisionMode::INTEGER_PRECISION, 100, 10},

            // BF16 benchmarks
            {"BF16_8x8x8_MIXED", DataType::BF16, 8, 8, 8, PrecisionMode::MIXED_PRECISION, 100, 6},
            {"BF16_16x16x16_MIXED", DataType::BF16, 16, 16, 16, PrecisionMode::MIXED_PRECISION, 50, 8},
        };

        std::vector<BenchmarkMetrics> results;
        std::ofstream csv_file("benchmark_results.csv");

        // Write CSV header
        csv_file << "Benchmark,Data Type,Matrix Size,Precision,Operations,Total Cycles,"
                 << "Throughput (ops/cycle),Utilization (%),Memory Bandwidth (Gbps),"
                 << "Bank Conflicts,Pipeline Stalls,Min Cycles,Max Cycles,Median Cycles,"
                 << "Throughput Variance,Utilization Variance" << std::endl;

        for (const auto& config : benchmarks) {
            auto metrics = run_benchmark(config);
            results.push_back(metrics);

            // Write to CSV
            csv_file << config.name << ","
                     << data_type_to_string(config.data_type) << ","
                     << config.m << "x" << config.n << "x" << config.k << ","
                     << (config.precision_mode == PrecisionMode::FULL_PRECISION ? "FULL" :
                         config.precision_mode == PrecisionMode::MIXED_PRECISION ? "MIXED" : "INTEGER") << ","
                     << config.num_operations << ","
                     << metrics.total_cycles << ","
                     << std::fixed << std::setprecision(3) << metrics.average_throughput_ops_per_cycle << ","
                     << std::setprecision(1) << metrics.average_utilization_percent << ","
                     << std::setprecision(2) << metrics.average_memory_bandwidth_gbps << ","
                     << metrics.total_bank_conflicts << ","
                     << metrics.total_pipeline_stalls << ","
                     << metrics.min_operation_cycles << ","
                     << metrics.max_operation_cycles << ","
                     << metrics.median_operation_cycles << ","
                     << std::setprecision(4) << metrics.throughput_variance << ","
                     << metrics.utilization_variance << std::endl;
        }

        csv_file.close();
        std::cout << "Benchmark results written to benchmark_results.csv" << std::endl;

        // Generate summary report
        generate_summary_report(results);
    }

    void generate_summary_report(const std::vector<BenchmarkMetrics>& results) {
        std::ofstream report_file("benchmark_summary.txt");

        report_file << "=== WMMA Performance Benchmark Summary ===\n\n";
        report_file << "Total benchmarks run: " << results.size() << "\n\n";

        // Find best and worst performers
        double max_throughput = 0.0;
        double min_throughput = std::numeric_limits<double>::max();
        std::string best_benchmark, worst_benchmark;

        double max_utilization = 0.0;
        double min_utilization = 100.0;
        std::string best_utilization_benchmark, worst_utilization_benchmark;

        size_t total_operations = 0;
        size_t total_cycles = 0;
        size_t total_bank_conflicts = 0;
        size_t total_pipeline_stalls = 0;

        for (const auto& metrics : results) {
            total_operations += metrics.total_operations;
            total_cycles += metrics.total_cycles;
            total_bank_conflicts += metrics.total_bank_conflicts;
            total_pipeline_stalls += metrics.total_pipeline_stalls;

            if (metrics.average_throughput_ops_per_cycle > max_throughput) {
                max_throughput = metrics.average_throughput_ops_per_cycle;
                best_benchmark = metrics.benchmark_name;
            }

            if (metrics.average_throughput_ops_per_cycle < min_throughput) {
                min_throughput = metrics.average_throughput_ops_per_cycle;
                worst_benchmark = metrics.benchmark_name;
            }

            if (metrics.average_utilization_percent > max_utilization) {
                max_utilization = metrics.average_utilization_percent;
                best_utilization_benchmark = metrics.benchmark_name;
            }

            if (metrics.average_utilization_percent < min_utilization) {
                min_utilization = metrics.average_utilization_percent;
                worst_utilization_benchmark = metrics.benchmark_name;
            }
        }

        report_file << "Overall Statistics:\n";
        report_file << "  Total operations: " << total_operations << "\n";
        report_file << "  Total cycles: " << total_cycles << "\n";
        report_file << "  Overall throughput: " << std::fixed << std::setprecision(3)
                   << (static_cast<double>(total_operations) / total_cycles) << " ops/cycle\n";
        report_file << "  Total bank conflicts: " << total_bank_conflicts << "\n";
        report_file << "  Total pipeline stalls: " << total_pipeline_stalls << "\n\n";

        report_file << "Best Performance:\n";
        report_file << "  Benchmark: " << best_benchmark << "\n";
        report_file << "  Throughput: " << std::fixed << std::setprecision(3) << max_throughput << " ops/cycle\n\n";

        report_file << "Worst Performance:\n";
        report_file << "  Benchmark: " << worst_benchmark << "\n";
        report_file << "  Throughput: " << std::fixed << std::setprecision(3) << min_throughput << " ops/cycle\n\n";

        report_file << "Best Utilization:\n";
        report_file << "  Benchmark: " << best_utilization_benchmark << "\n";
        report_file << "  Utilization: " << std::fixed << std::setprecision(1) << max_utilization << "%\n\n";

        report_file << "Worst Utilization:\n";
        report_file << "  Benchmark: " << worst_utilization_benchmark << "\n";
        report_file << "  Utilization: " << std::fixed << std::setprecision(1) << min_utilization << "%\n\n";

        report_file << "=== Detailed Results ===\n\n";
        for (const auto& metrics : results) {
            report_file << metrics.to_string() << "\n";

            // Run validation
            PerformanceConfig config;
            config.min_throughput_ops_per_cycle = 0.05;
            config.min_utilization_percent = 10.0;
            config.max_bank_conflicts_per_operation = 10;

            auto validation = performance_monitor->validate_performance(config);
            report_file << "Validation: " << (validation.passed ? "PASS" : "FAIL") << "\n";

            if (!validation.warnings.empty()) {
                report_file << "Warnings:\n";
                for (const auto& warning : validation.warnings) {
                    report_file << "  - " << warning << "\n";
                }
            }

            if (!validation.errors.empty()) {
                report_file << "Errors:\n";
                for (const auto& error : validation.errors) {
                    report_file << "  - " << error << "\n";
                }
            }

            report_file << "\n" << std::string(60, '-') << "\n\n";
        }

        report_file.close();
        std::cout << "Summary report written to benchmark_summary.txt" << std::endl;
    }

private:
    std::shared_ptr<TensorCore> tensor_core;
    std::shared_ptr<SharedMemoryBank> shared_memory;
    std::shared_ptr<SIMD32RegisterFile> register_file;
    std::shared_ptr<WMMAExecutionUnit> execution_unit;
    std::shared_ptr<PerformanceMonitor> performance_monitor;

    size_t get_element_size(DataType data_type) {
        switch (data_type) {
            case DataType::FP16:
            case DataType::BF16:
                return 2;
            case DataType::FP32:
            case DataType::INT32:
                return 4;
            case DataType::INT8:
                return 1;
            case DataType::INT4:
                return 1; // Packed
            default:
                return 4;
        }
    }
};

int main() {
    std::cout << "=== WMMA Performance Benchmark Runner ===\n\n";

    try {
        auto start_time = std::chrono::high_resolution_clock::now();

        PerformanceBenchmarkRunner runner;
        runner.run_benchmark_suite();

        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);

        std::cout << "\nBenchmark suite completed in " << duration.count() << " ms\n";
        std::cout << "Results saved to:\n";
        std::cout << "  - benchmark_results.csv (CSV format)\n";
        std::cout << "  - benchmark_summary.txt (Detailed report)\n";

    } catch (const std::exception& e) {
        std::cerr << "Error running benchmarks: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}