#ifndef ARCH_EXPLORE_WMMA_PERFORMANCE_HPP
#define ARCH_EXPLORE_WMMA_PERFORMANCE_HPP

#include <cstdint>
#include <cstddef>
#include <vector>
#include <string>
#include <map>
#include <memory>
#include <chrono>
#include "arch_explore/core/types.hpp"
#include "arch_explore/core/constants.hpp"
#include "arch_explore/wmma/tensor_core.hpp"
#include "arch_explore/wmma/wmma_instruction.hpp"
#include "arch_explore/memory/shared_memory.hpp"
#include "arch_explore/memory/register_file.hpp"

namespace arch_explore::wmma {

// Performance measurement configuration
struct PerformanceConfig {
    bool track_cycle_counts = true;
    bool track_throughput = true;
    bool track_utilization = true;
    bool track_memory_bandwidth = true;
    bool track_bank_conflicts = true;
    bool track_pipeline_stalls = true;
    size_t measurement_interval_cycles = 1000; // Measure every 1000 cycles

    // Performance targets (for validation)
    double min_throughput_ops_per_cycle = 0.1;
    double min_utilization_percent = 20.0;
    size_t max_bank_conflicts_per_operation = 10;
};

// Performance metrics for a single operation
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

    OperationMetrics() = default;

    OperationMetrics(size_t id, core::DataType dt, size_t m_val, size_t n_val, size_t k_val,
                    PrecisionMode pm)
        : operation_id(id), data_type(dt), m(m_val), n(n_val), k(k_val), precision_mode(pm) {}

    bool meets_targets(const PerformanceConfig& config) const;
    std::string to_string() const;
};

// Performance metrics for a benchmark run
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

    BenchmarkMetrics() = default;
    explicit BenchmarkMetrics(const std::string& name) : benchmark_name(name) {}

    bool validate_against_theoretical(const PerformanceConfig& config) const;
    std::string to_string() const;
    std::string to_csv() const;
};

// Performance measurement and analysis system
class PerformanceMonitor {
public:
    PerformanceMonitor(
        std::shared_ptr<TensorCore> tensor_core,
        std::shared_ptr<WMMAExecutionUnit> execution_unit,
        std::shared_ptr<memory::SharedMemoryBank> shared_memory,
        std::shared_ptr<memory::SIMD32RegisterFile> register_file,
        const PerformanceConfig& config = PerformanceConfig()
    );

    // Disable copying
    PerformanceMonitor(const PerformanceMonitor&) = delete;
    PerformanceMonitor& operator=(const PerformanceMonitor&) = delete;

    // Start measurement
    void start_measurement(const std::string& benchmark_name = "");

    // Stop measurement and get results
    BenchmarkMetrics stop_measurement();

    // Record operation start
    void record_operation_start(
        size_t operation_id,
        core::DataType data_type,
        size_t m, size_t n, size_t k,
        PrecisionMode precision_mode
    );

    // Record operation completion
    void record_operation_completion(size_t operation_id);

    // Record memory access
    void record_memory_access(size_t address, size_t size_bytes, bool is_read);

    // Record bank conflict
    void record_bank_conflict(size_t bank_id, size_t cycle);

    // Record pipeline stall
    void record_pipeline_stall(size_t cycle, const std::string& reason);

    // Advance simulation cycle
    void advance_cycle();

    // Get current cycle count
    size_t get_current_cycle() const { return current_cycle_; }

    // Get current metrics
    BenchmarkMetrics get_current_metrics() const;

    // Reset all measurements
    void reset();

    // Validate performance against theoretical models
    struct ValidationResult {
        bool passed;
        std::vector<std::string> warnings;
        std::vector<std::string> errors;
        double throughput_deviation_percent;
        double utilization_deviation_percent;

        std::string to_string() const;
    };

    ValidationResult validate_performance(const PerformanceConfig& config) const;

    // Generate performance report
    std::string generate_report() const;

private:
    std::shared_ptr<TensorCore> tensor_core_;
    std::shared_ptr<WMMAExecutionUnit> execution_unit_;
    std::shared_ptr<memory::SharedMemoryBank> shared_memory_;
    std::shared_ptr<memory::SIMD32RegisterFile> register_file_;
    PerformanceConfig config_;

    // Measurement state
    bool measuring_ = false;
    std::string current_benchmark_;
    size_t measurement_start_cycle_ = 0;
    size_t current_cycle_ = 0;

    // Collected metrics
    std::map<size_t, OperationMetrics> ongoing_operations_;
    std::vector<OperationMetrics> completed_operations_;
    std::vector<size_t> memory_access_sizes_;
    std::vector<size_t> bank_conflict_cycles_;
    std::vector<std::pair<size_t, std::string>> pipeline_stalls_;

    // Helper methods
    void update_aggregate_metrics();
    double calculate_theoretical_throughput(core::DataType data_type, size_t m, size_t n, size_t k) const;
    double calculate_theoretical_utilization() const;
    size_t calculate_theoretical_cycles(core::DataType data_type, size_t m, size_t n, size_t k) const;

    // Statistical helpers
    double calculate_variance(const std::vector<double>& values) const;
    size_t calculate_median_cycles() const;
};

// Benchmark runner for automated performance testing
class BenchmarkRunner {
public:
    BenchmarkRunner(
        std::shared_ptr<PerformanceMonitor> monitor,
        std::shared_ptr<WMMAExecutionUnit> execution_unit
    );

    // Run a single benchmark
    BenchmarkMetrics run_benchmark(
        const std::string& name,
        core::DataType data_type,
        size_t m, size_t n, size_t k,
        PrecisionMode precision_mode,
        size_t num_operations
    );

    // Run a suite of benchmarks
    struct BenchmarkSuite {
        std::string suite_name;
        std::vector<core::DataType> data_types;
        std::vector<std::tuple<size_t, size_t, size_t>> matrix_shapes; // (m, n, k)
        std::vector<PrecisionMode> precision_modes;
        size_t operations_per_config = 10;
    };

    std::vector<BenchmarkMetrics> run_benchmark_suite(const BenchmarkSuite& suite);

    // Compare against theoretical performance
    struct ComparisonResult {
        std::map<std::string, double> throughput_ratios; // actual / theoretical
        std::map<std::string, double> utilization_ratios;
        std::map<std::string, size_t> cycle_overheads;
        std::string summary;

        std::string to_string() const;
    };

    ComparisonResult compare_with_theoretical(const std::vector<BenchmarkMetrics>& metrics) const;

    // Generate comprehensive performance report
    std::string generate_performance_report(const std::vector<BenchmarkMetrics>& metrics) const;

private:
    std::shared_ptr<PerformanceMonitor> monitor_;
    std::shared_ptr<WMMAExecutionUnit> execution_unit_;

    // Helper to create WMMA instruction for benchmark
    WMMAInstruction create_benchmark_instruction(
        core::DataType data_type,
        size_t m, size_t n, size_t k,
        PrecisionMode precision_mode
    ) const;
};

} // namespace arch_explore::wmma

#endif // ARCH_EXPLORE_WMMA_PERFORMANCE_HPP