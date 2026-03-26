#ifndef ARCH_EXPLORE_WMMA_TENSOR_CORE_HPP
#define ARCH_EXPLORE_WMMA_TENSOR_CORE_HPP

#include <cstdint>
#include <cstddef>
#include <vector>
#include <array>
#include <string>
#include "arch_explore/core/types.hpp"
#include "arch_explore/core/constants.hpp"

namespace arch_explore::wmma {

// Tensor core precision modes
enum class PrecisionMode {
    FULL_PRECISION,     // Full precision (e.g., FP32 → FP32)
    MIXED_PRECISION,    // Mixed precision (e.g., FP16 → FP32)
    INTEGER_PRECISION   // Integer precision (e.g., INT8 → INT32)
};

// Tensor core pipeline stages
enum class PipelineStage {
    FETCH,      // Fetch operands from registers
    DECODE,     // Decode operation
    EXECUTE,    // Matrix multiply-accumulate
    WRITEBACK   // Write results to registers
};

// Tensor core configuration
struct TensorCoreConfig {
    size_t pipeline_latency_cycles = core::TENSOR_CORE_LATENCY_CYCLES; // 4 cycles
    std::vector<core::DataType> supported_data_types = {
        core::DataType::FP16,
        core::DataType::FP32,
        core::DataType::INT8,
        core::DataType::INT4,
        core::DataType::BF16,
        core::DataType::INT32
    };
    PrecisionMode default_precision_mode = PrecisionMode::MIXED_PRECISION;
    size_t max_matrix_dimension = core::MAX_MATRIX_DIMENSION; // 16

    bool validate() const {
        return pipeline_latency_cycles > 0 &&
               !supported_data_types.empty() &&
               max_matrix_dimension <= core::MAX_MATRIX_DIMENSION;
    }
};

// Pipeline stage information
struct PipelineStageInfo {
    PipelineStage stage;
    size_t start_cycle;
    size_t end_cycle;
    std::string description;
};

// Matrix operation description
struct MatrixOperation {
    core::DataType data_type;
    size_t m;  // Rows in matrix A and C
    size_t n;  // Columns in matrix B and C
    size_t k;  // Columns in A, rows in B
    PrecisionMode precision_mode;
    size_t operation_id;

    bool validate() const {
        return m > 0 && m <= core::MAX_MATRIX_DIMENSION &&
               n > 0 && n <= core::MAX_MATRIX_DIMENSION &&
               k > 0 && k <= core::MAX_MATRIX_DIMENSION;
    }
};

/**
 * @brief Cycle-accurate tensor core pipeline model
 *
 * Models 4-stage pipeline: fetch, decode, execute, writeback
 * Supports configurable latencies and precision modes
 */
class TensorCore {
public:
    explicit TensorCore(const TensorCoreConfig& config = TensorCoreConfig());

    // Disable copying
    TensorCore(const TensorCore&) = delete;
    TensorCore& operator=(const TensorCore&) = delete;

    // Get configuration
    TensorCoreConfig get_config() const { return config_; }

    // Get current simulation cycle
    size_t get_current_cycle() const { return current_cycle_; }

    // Advance simulation by one cycle
    void advance_cycle();

    // Check if tensor core supports a data type
    bool supports_data_type(core::DataType data_type) const;

    // Check if tensor core is busy (pipeline has operations)
    bool is_busy() const;

    // Get number of operations in pipeline
    size_t get_pipeline_depth() const;

    // Schedule a matrix operation
    size_t schedule_operation(const MatrixOperation& operation);

    // Get scheduled operations
    std::vector<MatrixOperation> get_scheduled_operations() const;

    // Get pipeline utilization (0.0 to 1.0)
    double get_pipeline_utilization() const;

    // Get throughput (operations per cycle)
    double get_throughput() const;

    // Performance statistics
    struct PerformanceStats {
        size_t total_operations = 0;
        size_t completed_operations = 0;
        size_t total_cycles = 0;
        size_t busy_cycles = 0;
        size_t stall_cycles = 0;

        double utilization() const {
            if (total_cycles == 0) return 0.0;
            return static_cast<double>(busy_cycles) / total_cycles;
        }

        double throughput() const {
            if (total_cycles == 0) return 0.0;
            return static_cast<double>(completed_operations) / total_cycles;
        }

        void reset() {
            total_operations = 0;
            completed_operations = 0;
            total_cycles = 0;
            busy_cycles = 0;
            stall_cycles = 0;
        }
    };

    PerformanceStats get_stats() const;
    void reset_stats();

    // Check if precision mode is valid for data type
    static bool is_valid_precision(core::DataType data_type, PrecisionMode mode);

    // Get accumulator data type for given precision mode
    static core::DataType get_accumulator_type(core::DataType data_type, PrecisionMode mode);

    // Data interface for register file
    /**
     * @brief Load operand A (matrix A) from register file
     * @tparam T Data type
     * @param data Data for all 32 lanes
     * @param operation_id Operation ID
     */
    template<typename T>
    void load_operand_a(const std::array<T, 32>& data, size_t operation_id);

    /**
     * @brief Load operand B (matrix B) from register file
     * @tparam T Data type
     * @param data Data for all 32 lanes
     * @param operation_id Operation ID
     */
    template<typename T>
    void load_operand_b(const std::array<T, 32>& data, size_t operation_id);

    /**
     * @brief Load operand C (accumulator matrix) from register file
     * @tparam T Data type
     * @param data Data for all 32 lanes
     * @param operation_id Operation ID
     */
    template<typename T>
    void load_operand_c(const std::array<T, 32>& data, size_t operation_id);

    /**
     * @brief Get result D (result matrix) after computation
     * @tparam T Data type
     * @param operation_id Operation ID
     * @return std::array<T, 32> Result data for all 32 lanes
     */
    template<typename T>
    std::array<T, 32> get_result_d(size_t operation_id);

    /**
     * @brief Execute operation with loaded operands
     * @param operation_id Operation ID
     * @return bool True if execution started successfully
     */
    bool execute_operation(size_t operation_id);

private:
    // Operation tracking
    struct OperationState {
        MatrixOperation operation;
        size_t operation_id;
        size_t start_cycle;
        size_t completion_cycle;
        bool completed;

        // Operand storage
        std::array<float, 32> operand_a_fp32;
        std::array<float, 32> operand_b_fp32;
        std::array<float, 32> operand_c_fp32;
        std::array<float, 32> result_d_fp32;

        std::array<uint16_t, 32> operand_a_fp16;
        std::array<uint16_t, 32> operand_b_fp16;
        std::array<uint16_t, 32> operand_c_fp16;
        std::array<uint16_t, 32> result_d_fp16;

        std::array<int8_t, 32> operand_a_int8;
        std::array<int8_t, 32> operand_b_int8;
        std::array<int8_t, 32> operand_c_int8;
        std::array<int8_t, 32> result_d_int8;

        bool operands_loaded;
        bool result_ready;

        OperationState() : operands_loaded(false), result_ready(false) {}
    };

    TensorCoreConfig config_;
    size_t current_cycle_ = 0;
    std::vector<PipelineStageInfo> pipeline_stages_;
    std::vector<OperationState> operations_;
    std::vector<size_t> completed_operation_ids_;

    // Update pipeline
    void update_pipeline();

    // Complete an operation
    void complete_operation(size_t operation_id);
};

} // namespace arch_explore::wmma

#endif // ARCH_EXPLORE_WMMA_TENSOR_CORE_HPP