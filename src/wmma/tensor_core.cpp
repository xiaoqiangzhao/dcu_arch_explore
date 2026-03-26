#include "arch_explore/wmma/tensor_core.hpp"
#include <algorithm>
#include <stdexcept>

namespace arch_explore::wmma {

TensorCore::TensorCore(const TensorCoreConfig& config)
    : config_(config) {

    if (!config_.validate()) {
        throw std::invalid_argument("Invalid tensor core configuration");
    }
}

void TensorCore::advance_cycle() {
    current_cycle_++;
    update_pipeline();
}

bool TensorCore::supports_data_type(core::DataType data_type) const {
    return std::find(config_.supported_data_types.begin(),
                     config_.supported_data_types.end(),
                     data_type) != config_.supported_data_types.end();
}

bool TensorCore::is_busy() const {
    return !pipeline_stages_.empty();
}

size_t TensorCore::get_pipeline_depth() const {
    return pipeline_stages_.size();
}

size_t TensorCore::schedule_operation(const MatrixOperation& operation) {
    if (!operation.validate()) {
        throw std::invalid_argument("Invalid matrix operation");
    }

    if (!supports_data_type(operation.data_type)) {
        throw std::invalid_argument("Unsupported data type");
    }

    if (!is_valid_precision(operation.data_type, operation.precision_mode)) {
        throw std::invalid_argument("Invalid precision mode for data type");
    }

    // Generate operation ID
    static size_t next_operation_id = 0;
    size_t operation_id = next_operation_id++;

    // Create operation state
    OperationState state;
    state.operation = operation;
    state.operation_id = operation_id;
    state.start_cycle = current_cycle_;
    state.completion_cycle = current_cycle_ + config_.pipeline_latency_cycles;
    state.completed = false;

    operations_.push_back(state);

    // Create pipeline stage info
    PipelineStageInfo stage_info;
    stage_info.stage = PipelineStage::FETCH;
    stage_info.start_cycle = current_cycle_;
    stage_info.end_cycle = state.completion_cycle;
    stage_info.description = "Operation " + std::to_string(operation_id);

    pipeline_stages_.push_back(stage_info);

    return operation_id;
}

void TensorCore::update_pipeline() {
    // Check for completed operations
    for (auto& state : operations_) {
        if (!state.completed && current_cycle_ >= state.completion_cycle) {
            complete_operation(state.operation_id);
        }
    }

    // Remove completed operations from pipeline stages
    auto it = std::remove_if(pipeline_stages_.begin(), pipeline_stages_.end(),
        [this](const PipelineStageInfo& stage) {
            return current_cycle_ >= stage.end_cycle;
        });
    pipeline_stages_.erase(it, pipeline_stages_.end());
}

void TensorCore::complete_operation(size_t operation_id) {
    for (auto& state : operations_) {
        if (state.operation_id == operation_id && !state.completed) {
            state.completed = true;
            completed_operation_ids_.push_back(operation_id);
            break;
        }
    }
}

std::vector<MatrixOperation> TensorCore::get_scheduled_operations() const {
    std::vector<MatrixOperation> ops;
    for (const auto& state : operations_) {
        ops.push_back(state.operation);
    }
    return ops;
}

double TensorCore::get_pipeline_utilization() const {
    if (current_cycle_ == 0) return 0.0;
    // Simple implementation: busy if pipeline has stages
    return is_busy() ? 1.0 : 0.0;
}

double TensorCore::get_throughput() const {
    if (current_cycle_ == 0) return 0.0;
    return static_cast<double>(completed_operation_ids_.size()) / current_cycle_;
}

TensorCore::PerformanceStats TensorCore::get_stats() const {
    PerformanceStats stats;
    stats.total_cycles = current_cycle_;
    stats.total_operations = operations_.size();
    stats.completed_operations = completed_operation_ids_.size();

    // Calculate busy cycles (simplified: busy if any operation in progress)
    for (size_t cycle = 0; cycle < current_cycle_; ++cycle) {
        bool busy = false;
        for (const auto& state : operations_) {
            if (cycle >= state.start_cycle && cycle < state.completion_cycle) {
                busy = true;
                break;
            }
        }
        if (busy) stats.busy_cycles++;
    }

    stats.stall_cycles = stats.total_cycles - stats.busy_cycles;
    return stats;
}

void TensorCore::reset_stats() {
    // Stats are calculated on the fly, nothing to reset
}

bool TensorCore::is_valid_precision(core::DataType data_type, PrecisionMode mode) {
    using core::DataType;

    switch (mode) {
        case PrecisionMode::FULL_PRECISION:
            // Full precision: input and output same type
            return data_type == DataType::FP16 ||
                   data_type == DataType::FP32 ||
                   data_type == DataType::BF16;

        case PrecisionMode::MIXED_PRECISION:
            // Mixed precision: lower precision input, higher precision output
            return data_type == DataType::FP16 ||
                   data_type == DataType::BF16 ||
                   data_type == DataType::INT8 ||
                   data_type == DataType::INT4;

        case PrecisionMode::INTEGER_PRECISION:
            // Integer precision: integer input, wider integer output
            return data_type == DataType::INT8 ||
                   data_type == DataType::INT4;

        default:
            return false;
    }
}

core::DataType TensorCore::get_accumulator_type(core::DataType data_type, PrecisionMode mode) {
    using core::DataType;

    switch (mode) {
        case PrecisionMode::FULL_PRECISION:
            // Same as input
            return data_type;

        case PrecisionMode::MIXED_PRECISION:
            // Higher precision accumulator
            switch (data_type) {
                case DataType::FP16:
                case DataType::BF16:
                    return DataType::FP32;
                case DataType::INT8:
                    return DataType::INT32;
                case DataType::INT4:
                    return DataType::INT32;
                default:
                    return data_type; // Fallback
            }

        case PrecisionMode::INTEGER_PRECISION:
            // Wider integer accumulator
            switch (data_type) {
                case DataType::INT8:
                case DataType::INT4:
                    return DataType::INT32;
                default:
                    return data_type; // Fallback
            }

        default:
            return data_type;
    }
}

} // namespace arch_explore::wmma