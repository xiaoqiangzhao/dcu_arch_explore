// Simple WMMA Example
// Demonstrates basic usage of the WMMA architecture exploration library

#include <iostream>
#include <memory>
#include <iomanip>

#include "arch_explore/wmma/performance.hpp"
#include "arch_explore/memory/shared_memory.hpp"
#include "arch_explore/memory/register_file.hpp"
#include "arch_explore/core/types.hpp"

using namespace arch_explore::wmma;
using namespace arch_explore::memory;
using namespace arch_explore::core;

int main() {
    std::cout << "=== Simple WMMA Architecture Example ===\n\n";

    try {
        // 1. Create hardware components
        std::cout << "1. Creating hardware components...\n";
        auto tensor_core = std::make_shared<TensorCore>();
        auto shared_memory = std::make_shared<SharedMemoryBank>();
        auto register_file = std::make_shared<SIMD32RegisterFile>(SIMD32RegisterFileConfig(), shared_memory);
        auto execution_unit = std::make_shared<WMMAExecutionUnit>(
            tensor_core, shared_memory, register_file);

        // 2. Configure performance monitoring
        std::cout << "2. Configuring performance monitoring...\n";
        PerformanceConfig perf_config;
        perf_config.track_cycle_counts = true;
        perf_config.track_throughput = true;
        perf_config.track_utilization = true;
        perf_config.track_memory_bandwidth = true;

        auto performance_monitor = std::make_shared<PerformanceMonitor>(
            tensor_core, execution_unit, shared_memory, register_file, perf_config);

        // 3. Run a simple benchmark
        std::cout << "3. Running FP16 8x8x8 matrix multiplication benchmark...\n";
        performance_monitor->start_measurement("FP16_8x8x8_MIXED");

        const size_t num_operations = 10;
        const size_t cycles_per_op = 6;

        for (size_t i = 0; i < num_operations; ++i) {
            // Record operation start
            performance_monitor->record_operation_start(
                i, DataType::FP16, 8, 8, 8, PrecisionMode::MIXED_PRECISION);

            // Schedule operation on tensor core
            MatrixOperation op;
            op.data_type = DataType::FP16;
            op.m = 8;
            op.n = 8;
            op.k = 8;
            op.precision_mode = PrecisionMode::MIXED_PRECISION;

            [[maybe_unused]] size_t operation_id = tensor_core->schedule_operation(op);

            // Simulate execution
            for (size_t cycle = 0; cycle < cycles_per_op; ++cycle) {
                performance_monitor->advance_cycle();

                // Simulate memory access
                if (cycle % 2 == 0) {
                    performance_monitor->record_memory_access(
                        0x1000 + i * 256 + cycle * 32, 64, true);
                }
            }

            // Record operation completion
            performance_monitor->record_operation_completion(i);
        }

        // 4. Get results
        auto metrics = performance_monitor->stop_measurement();

        std::cout << "\n4. Performance Results:\n";
        std::cout << "   Benchmark: " << metrics.benchmark_name << "\n";
        std::cout << "   Operations: " << metrics.total_operations << "\n";
        std::cout << "   Total cycles: " << metrics.total_cycles << "\n";
        std::cout << "   Throughput: " << std::fixed << std::setprecision(3)
                  << metrics.average_throughput_ops_per_cycle << " ops/cycle\n";
        std::cout << "   Utilization: " << std::setprecision(1)
                  << metrics.average_utilization_percent << "%\n";
        std::cout << "   Memory bandwidth: " << std::setprecision(2)
                  << metrics.average_memory_bandwidth_gbps << " Gbps\n";

        // 5. Generate report
        std::cout << "\n5. Generating performance report...\n";
        std::string report = performance_monitor->generate_report();

        // Print first few lines of report
        std::istringstream report_stream(report);
        std::string line;
        int lines_printed = 0;

        while (std::getline(report_stream, line) && lines_printed < 15) {
            std::cout << line << "\n";
            lines_printed++;
        }

        if (lines_printed >= 15) {
            std::cout << "... (report truncated)\n";
        }

        // 6. Demonstrate component capabilities
        std::cout << "\n6. Component Status:\n";
        std::cout << "   Tensor core pipeline depth: " << tensor_core->get_pipeline_depth() << "\n";
        std::cout << "   Tensor core busy: " << (tensor_core->is_busy() ? "Yes" : "No") << "\n";

        auto tc_stats = tensor_core->get_stats();
        std::cout << "   Tensor core stats:\n";
        std::cout << "     Total cycles: " << tc_stats.total_cycles << "\n";
        std::cout << "     Total operations: " << tc_stats.total_operations << "\n";
        std::cout << "     Completed operations: " << tc_stats.completed_operations << "\n";
        std::cout << "     Busy cycles: " << tc_stats.busy_cycles << "\n";
        std::cout << "     Stall cycles: " << tc_stats.stall_cycles << "\n";
        std::cout << "     Utilization: " << std::setprecision(1) << tc_stats.utilization() * 100.0 << "%\n";

        // 7. Show data type support
        std::cout << "\n7. Data Type Support:\n";
        std::vector<DataType> test_types = {
            DataType::FP16, DataType::FP32, DataType::INT8, DataType::BF16
        };

        for (auto dt : test_types) {
            bool supported = tensor_core->supports_data_type(dt);
            std::cout << "   " << data_type_to_string(dt) << ": "
                      << (supported ? "Supported" : "Not supported") << "\n";
        }

        std::cout << "\n=== Example Completed Successfully ===\n";

    } catch (const std::exception& e) {
        std::cerr << "\nError: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}