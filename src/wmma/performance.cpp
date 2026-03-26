#include "arch_explore/wmma/performance.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <sstream>
#include <iomanip>
#include <stdexcept>

namespace arch_explore::wmma {

// OperationMetrics implementation
bool OperationMetrics::meets_targets(const PerformanceConfig& config) const {
    if (config.track_throughput && operations_per_cycle < config.min_throughput_ops_per_cycle) {
        return false;
    }

    if (config.track_utilization && tensor_core_utilization * 100.0 < config.min_utilization_percent) {
        return false;
    }

    if (config.track_bank_conflicts && bank_conflicts > config.max_bank_conflicts_per_operation) {
        return false;
    }

    return true;
}

std::string OperationMetrics::to_string() const {
    std::ostringstream oss;
    oss << "Operation " << operation_id << ": "
        << m << "x" << n << "x" << k << " "
        << core::data_type_to_string(data_type) << " "
        << (precision_mode == PrecisionMode::FULL_PRECISION ? "FULL" :
            precision_mode == PrecisionMode::MIXED_PRECISION ? "MIXED" : "INTEGER")
        << "\n  Cycles: " << total_cycles << " (" << start_cycle << "->" << end_cycle << ")"
        << "\n  Throughput: " << std::fixed << std::setprecision(3) << operations_per_cycle << " ops/cycle"
        << "\n  Utilization: " << std::setprecision(1) << (tensor_core_utilization * 100.0) << "%"
        << "\n  Bank conflicts: " << bank_conflicts
        << "\n  Pipeline stalls: " << pipeline_stalls;
    return oss.str();
}

// BenchmarkMetrics implementation
bool BenchmarkMetrics::validate_against_theoretical([[maybe_unused]] const PerformanceConfig& config) const {
    // Simple validation: check if metrics are reasonable
    if (total_cycles == 0) return false;
    if (total_operations == 0) return false;
    if (average_throughput_ops_per_cycle <= 0.0) return false;
    if (average_utilization_percent < 0.0 || average_utilization_percent > 100.0) return false;

    // Check for extreme values that might indicate measurement errors
    if (max_operation_cycles > 1000) { // Arbitrary large value
        return false;
    }

    return true;
}

std::string BenchmarkMetrics::to_string() const {
    std::ostringstream oss;
    oss << "Benchmark: " << benchmark_name << "\n"
        << "Total operations: " << total_operations << "\n"
        << "Total cycles: " << total_cycles << "\n"
        << "Average throughput: " << std::fixed << std::setprecision(3)
        << average_throughput_ops_per_cycle << " ops/cycle\n"
        << "Average utilization: " << std::setprecision(1)
        << average_utilization_percent << "%\n"
        << "Average memory bandwidth: " << std::setprecision(2)
        << average_memory_bandwidth_gbps << " Gbps\n"
        << "Total bank conflicts: " << total_bank_conflicts << "\n"
        << "Total pipeline stalls: " << total_pipeline_stalls << "\n"
        << "Cycle range: " << min_operation_cycles << "-" << max_operation_cycles
        << " (median: " << median_operation_cycles << ")\n"
        << "Throughput variance: " << std::setprecision(4) << throughput_variance << "\n"
        << "Utilization variance: " << utilization_variance;
    return oss.str();
}

std::string BenchmarkMetrics::to_csv() const {
    std::ostringstream oss;
    oss << benchmark_name << ","
        << total_operations << ","
        << total_cycles << ","
        << std::fixed << std::setprecision(3) << average_throughput_ops_per_cycle << ","
        << std::setprecision(1) << average_utilization_percent << ","
        << std::setprecision(2) << average_memory_bandwidth_gbps << ","
        << total_bank_conflicts << ","
        << total_pipeline_stalls << ","
        << min_operation_cycles << ","
        << max_operation_cycles << ","
        << median_operation_cycles << ","
        << std::setprecision(4) << throughput_variance << ","
        << utilization_variance;
    return oss.str();
}

// PerformanceMonitor implementation
PerformanceMonitor::PerformanceMonitor(
    std::shared_ptr<TensorCore> tensor_core,
    std::shared_ptr<WMMAExecutionUnit> execution_unit,
    std::shared_ptr<memory::SharedMemoryBank> shared_memory,
    std::shared_ptr<memory::SIMD32RegisterFile> register_file,
    const PerformanceConfig& config
) : tensor_core_(std::move(tensor_core)),
    execution_unit_(std::move(execution_unit)),
    shared_memory_(std::move(shared_memory)),
    register_file_(std::move(register_file)),
    config_(config) {

    if (!tensor_core_ || !execution_unit_ || !shared_memory_ || !register_file_) {
        throw std::invalid_argument("All components must be provided");
    }
}

void PerformanceMonitor::start_measurement(const std::string& benchmark_name) {
    if (measuring_) {
        throw std::runtime_error("Measurement already in progress");
    }

    measuring_ = true;
    current_benchmark_ = benchmark_name;
    measurement_start_cycle_ = current_cycle_;
    reset();
}

BenchmarkMetrics PerformanceMonitor::stop_measurement() {
    if (!measuring_) {
        throw std::runtime_error("No measurement in progress");
    }

    measuring_ = false;
    return get_current_metrics();
}

void PerformanceMonitor::record_operation_start(
    size_t operation_id,
    core::DataType data_type,
    size_t m, size_t n, size_t k,
    PrecisionMode precision_mode
) {
    if (!measuring_) return;

    OperationMetrics metrics;
    metrics.operation_id = operation_id;
    metrics.data_type = data_type;
    metrics.m = m;
    metrics.n = n;
    metrics.k = k;
    metrics.precision_mode = precision_mode;
    metrics.start_cycle = current_cycle_;
    metrics.end_cycle = 0;
    metrics.total_cycles = 0;

    ongoing_operations_[operation_id] = metrics;
}

void PerformanceMonitor::record_operation_completion(size_t operation_id) {
    if (!measuring_) return;

    auto it = ongoing_operations_.find(operation_id);
    if (it == ongoing_operations_.end()) {
        return; // Operation not being tracked
    }

    OperationMetrics& metrics = it->second;
    metrics.end_cycle = current_cycle_;
    metrics.total_cycles = metrics.end_cycle - metrics.start_cycle;

    // Calculate simple metrics
    if (metrics.total_cycles > 0) {
        metrics.operations_per_cycle = 1.0 / metrics.total_cycles;
    } else {
        metrics.operations_per_cycle = 0.0;
    }

    // Get tensor core stats for utilization
    auto tc_stats = tensor_core_->get_stats();
    if (tc_stats.total_cycles > 0) {
        metrics.tensor_core_utilization = tc_stats.utilization();
    } else {
        metrics.tensor_core_utilization = 0.0;
    }

    // Count bank conflicts during this operation
    metrics.bank_conflicts = std::count_if(
        bank_conflict_cycles_.begin(),
        bank_conflict_cycles_.end(),
        [&metrics](size_t cycle) {
            return cycle >= metrics.start_cycle && cycle <= metrics.end_cycle;
        }
    );

    // Count pipeline stalls during this operation
    metrics.pipeline_stalls = std::count_if(
        pipeline_stalls_.begin(),
        pipeline_stalls_.end(),
        [&metrics](const auto& stall) {
            return stall.first >= metrics.start_cycle && stall.first <= metrics.end_cycle;
        }
    );

    completed_operations_.push_back(metrics);
    ongoing_operations_.erase(it);
}

void PerformanceMonitor::record_memory_access([[maybe_unused]] size_t address,
                                              size_t size_bytes,
                                              [[maybe_unused]] bool is_read) {
    if (!measuring_) return;
    memory_access_sizes_.push_back(size_bytes);
}

void PerformanceMonitor::record_bank_conflict([[maybe_unused]] size_t bank_id, size_t cycle) {
    if (!measuring_) return;
    bank_conflict_cycles_.push_back(cycle);
}

void PerformanceMonitor::record_pipeline_stall(size_t cycle, const std::string& reason) {
    if (!measuring_) return;
    pipeline_stalls_.emplace_back(cycle, reason);
}

void PerformanceMonitor::advance_cycle() {
    current_cycle_++;

    // Advance all components
    if (tensor_core_) tensor_core_->advance_cycle();
    if (execution_unit_) execution_unit_->advance_cycle();

    // Update aggregate metrics periodically
    if (config_.measurement_interval_cycles > 0 &&
        current_cycle_ % config_.measurement_interval_cycles == 0) {
        update_aggregate_metrics();
    }
}

BenchmarkMetrics PerformanceMonitor::get_current_metrics() const {
    BenchmarkMetrics metrics;
    metrics.benchmark_name = current_benchmark_;
    metrics.total_operations = completed_operations_.size();
    metrics.total_cycles = current_cycle_ - measurement_start_cycle_;

    if (metrics.total_cycles == 0 || metrics.total_operations == 0) {
        return metrics;
    }

    // Calculate aggregate metrics from completed operations
    std::vector<double> throughputs;
    std::vector<double> utilizations;
    std::vector<size_t> operation_cycles;

    for (const auto& op : completed_operations_) {
        throughputs.push_back(op.operations_per_cycle);
        utilizations.push_back(op.tensor_core_utilization);
        operation_cycles.push_back(op.total_cycles);
        metrics.total_bank_conflicts += op.bank_conflicts;
        metrics.total_pipeline_stalls += op.pipeline_stalls;
    }

    // Calculate averages
    if (!throughputs.empty()) {
        metrics.average_throughput_ops_per_cycle = std::accumulate(
            throughputs.begin(), throughputs.end(), 0.0) / throughputs.size();
        metrics.throughput_variance = calculate_variance(throughputs);
    }

    if (!utilizations.empty()) {
        metrics.average_utilization_percent = std::accumulate(
            utilizations.begin(), utilizations.end(), 0.0) / utilizations.size() * 100.0;
        metrics.utilization_variance = calculate_variance(utilizations);
    }

    // Calculate memory bandwidth (simplified)
    if (!memory_access_sizes_.empty() && metrics.total_cycles > 0) {
        size_t total_bytes = std::accumulate(
            memory_access_sizes_.begin(), memory_access_sizes_.end(), 0ULL);
        // Convert bytes/cycle to Gbps (1 byte = 8 bits, 1 Gbps = 1e9 bits/sec)
        // Assuming 1 cycle = 1ns (1GHz clock)
        double bytes_per_cycle = static_cast<double>(total_bytes) / metrics.total_cycles;
        metrics.average_memory_bandwidth_gbps = bytes_per_cycle * 8.0;
    }

    // Calculate cycle statistics
    if (!operation_cycles.empty()) {
        metrics.min_operation_cycles = *std::min_element(operation_cycles.begin(), operation_cycles.end());
        metrics.max_operation_cycles = *std::max_element(operation_cycles.begin(), operation_cycles.end());
        metrics.median_operation_cycles = calculate_median_cycles();
    }

    metrics.operation_metrics = completed_operations_;

    return metrics;
}

void PerformanceMonitor::reset() {
    ongoing_operations_.clear();
    completed_operations_.clear();
    memory_access_sizes_.clear();
    bank_conflict_cycles_.clear();
    pipeline_stalls_.clear();
}

PerformanceMonitor::ValidationResult PerformanceMonitor::validate_performance(
    const PerformanceConfig& config) const {

    ValidationResult result;
    result.passed = true;

    auto metrics = get_current_metrics();

    // Validate against theoretical models
    double theoretical_throughput = calculate_theoretical_throughput(
        core::DataType::FP32, 16, 16, 16); // Example
    double actual_throughput = metrics.average_throughput_ops_per_cycle;

    if (theoretical_throughput > 0.0) {
        result.throughput_deviation_percent =
            std::abs(actual_throughput - theoretical_throughput) / theoretical_throughput * 100.0;

        if (result.throughput_deviation_percent > 10.0) { // 10% tolerance
            result.warnings.push_back(
                "Throughput deviation exceeds 10%: " +
                std::to_string(result.throughput_deviation_percent) + "%");
        }
    }

    // Check utilization
    if (metrics.average_utilization_percent < config.min_utilization_percent) {
        result.errors.push_back(
            "Utilization below target: " +
            std::to_string(metrics.average_utilization_percent) + "% < " +
            std::to_string(config.min_utilization_percent) + "%");
        result.passed = false;
    }

    // Check bank conflicts
    if (metrics.total_bank_conflicts > config.max_bank_conflicts_per_operation * metrics.total_operations) {
        result.warnings.push_back(
            "High bank conflict count: " +
            std::to_string(metrics.total_bank_conflicts));
    }

    result.passed = result.errors.empty();
    return result;
}

std::string PerformanceMonitor::generate_report() const {
    std::ostringstream oss;

    auto metrics = get_current_metrics();
    auto validation = validate_performance(config_);

    oss << "=== Performance Report ===\n\n";
    oss << metrics.to_string() << "\n\n";

    oss << "=== Validation Results ===\n";
    oss << "Status: " << (validation.passed ? "PASS" : "FAIL") << "\n";

    if (!validation.warnings.empty()) {
        oss << "\nWarnings:\n";
        for (const auto& warning : validation.warnings) {
            oss << "  - " << warning << "\n";
        }
    }

    if (!validation.errors.empty()) {
        oss << "\nErrors:\n";
        for (const auto& error : validation.errors) {
            oss << "  - " << error << "\n";
        }
    }

    oss << "\n=== Configuration ===\n";
    oss << "Track cycle counts: " << (config_.track_cycle_counts ? "Yes" : "No") << "\n";
    oss << "Track throughput: " << (config_.track_throughput ? "Yes" : "No") << "\n";
    oss << "Track utilization: " << (config_.track_utilization ? "Yes" : "No") << "\n";
    oss << "Track memory bandwidth: " << (config_.track_memory_bandwidth ? "Yes" : "No") << "\n";
    oss << "Track bank conflicts: " << (config_.track_bank_conflicts ? "Yes" : "No") << "\n";
    oss << "Track pipeline stalls: " << (config_.track_pipeline_stalls ? "Yes" : "No") << "\n";
    oss << "Measurement interval: " << config_.measurement_interval_cycles << " cycles\n";

    return oss.str();
}

void PerformanceMonitor::update_aggregate_metrics() {
    // This method is called periodically to update aggregate metrics
    // Currently handled in get_current_metrics()
}

double PerformanceMonitor::calculate_theoretical_throughput(
    [[maybe_unused]] core::DataType data_type,
    [[maybe_unused]] size_t m,
    [[maybe_unused]] size_t n,
    [[maybe_unused]] size_t k) const {

    // Simplified theoretical throughput calculation
    // In real implementation, this would use hardware specifications
    // and mathematical models

    // Example: FP32 16x16x16 MMA on tensor core
    // Peak throughput = 1 operation per 4 cycles = 0.25 ops/cycle
    return 0.25;
}

double PerformanceMonitor::calculate_theoretical_utilization() const {
    // Theoretical maximum utilization (100%)
    return 1.0;
}

size_t PerformanceMonitor::calculate_theoretical_cycles(
    [[maybe_unused]] core::DataType data_type,
    [[maybe_unused]] size_t m,
    [[maybe_unused]] size_t n,
    [[maybe_unused]] size_t k) const {

    // Base latency for tensor core operation
    size_t base_latency = 4; // 4-cycle pipeline

    // Adjust for matrix size (simplified)
    size_t size_factor = (m * n * k) / (16 * 16 * 16); // Normalized to 16x16x16

    return base_latency * std::max<size_t>(1, size_factor);
}

double PerformanceMonitor::calculate_variance(const std::vector<double>& values) const {
    if (values.size() < 2) return 0.0;

    double mean = std::accumulate(values.begin(), values.end(), 0.0) / values.size();
    double variance = 0.0;

    for (double value : values) {
        double diff = value - mean;
        variance += diff * diff;
    }

    return variance / values.size();
}

size_t PerformanceMonitor::calculate_median_cycles() const {
    if (completed_operations_.empty()) return 0;

    std::vector<size_t> cycles;
    for (const auto& op : completed_operations_) {
        cycles.push_back(op.total_cycles);
    }

    std::sort(cycles.begin(), cycles.end());
    size_t mid = cycles.size() / 2;

    if (cycles.size() % 2 == 0) {
        return (cycles[mid - 1] + cycles[mid]) / 2;
    } else {
        return cycles[mid];
    }
}

// ValidationResult implementation
std::string PerformanceMonitor::ValidationResult::to_string() const {
    std::ostringstream oss;
    oss << "Validation " << (passed ? "PASSED" : "FAILED") << "\n";

    if (!warnings.empty()) {
        oss << "Warnings (" << warnings.size() << "):\n";
        for (const auto& warning : warnings) {
            oss << "  - " << warning << "\n";
        }
    }

    if (!errors.empty()) {
        oss << "Errors (" << errors.size() << "):\n";
        for (const auto& error : errors) {
            oss << "  - " << error << "\n";
        }
    }

    oss << "Throughput deviation: " << std::fixed << std::setprecision(2)
        << throughput_deviation_percent << "%\n";
    oss << "Utilization deviation: " << utilization_deviation_percent << "%";

    return oss.str();
}

// BenchmarkRunner implementation will be added in the next step
// This is a complex component that requires more implementation

} // namespace arch_explore::wmma