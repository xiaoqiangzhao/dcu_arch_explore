#include <gtest/gtest.h>
#include "arch_explore/wmma/tensor_core.hpp"

TEST(TensorCoreTest, BasicConstruction) {
    using namespace arch_explore::wmma;

    TensorCoreConfig config;
    config.pipeline_latency_cycles = 4;
    config.supported_data_types = {arch_explore::core::DataType::FP16, arch_explore::core::DataType::FP32};

    TensorCore tensor_core(config);

    EXPECT_EQ(tensor_core.get_config().pipeline_latency_cycles, 4);
    EXPECT_EQ(tensor_core.get_current_cycle(), 0);
}

TEST(TensorCoreTest, PipelineStageManagement) {
    using namespace arch_explore::wmma;

    TensorCore tensor_core;

    // Initially not busy
    EXPECT_FALSE(tensor_core.is_busy());
    EXPECT_EQ(tensor_core.get_pipeline_depth(), 0);

    // Advance cycle
    tensor_core.advance_cycle();
    EXPECT_EQ(tensor_core.get_current_cycle(), 1);
}

TEST(TensorCoreTest, MatrixOperationExecution) {
    using namespace arch_explore::wmma;

    TensorCore tensor_core;

    MatrixOperation op;
    op.data_type = arch_explore::core::DataType::FP32;
    op.m = 16;
    op.n = 16;
    op.k = 16;
    op.precision_mode = PrecisionMode::FULL_PRECISION;

    // Schedule operation
    [[maybe_unused]] size_t op_id = tensor_core.schedule_operation(op);
    EXPECT_TRUE(tensor_core.is_busy());

    // Check stats before completion
    auto stats = tensor_core.get_stats();
    EXPECT_EQ(stats.total_operations, 1);
    EXPECT_EQ(stats.completed_operations, 0);

    // Advance through pipeline (4 cycles)
    for (size_t i = 0; i < 4; ++i) {
        tensor_core.advance_cycle();
    }

    // After 4 cycles, operation should complete
    stats = tensor_core.get_stats();
    EXPECT_EQ(stats.completed_operations, 1);
    EXPECT_FALSE(tensor_core.is_busy()); // Pipeline empty

    // Check throughput
    EXPECT_GT(tensor_core.get_throughput(), 0.0);
    EXPECT_GT(stats.utilization(), 0.0);
}

TEST(TensorCoreTest, PrecisionModeSupport) {
    using namespace arch_explore::wmma;

    TensorCore tensor_core;

    // Test different precision modes
    MatrixOperation fp32_op;
    fp32_op.data_type = arch_explore::core::DataType::FP32;
    fp32_op.m = 8;
    fp32_op.n = 8;
    fp32_op.k = 8;
    fp32_op.precision_mode = PrecisionMode::FULL_PRECISION;

    MatrixOperation fp16_op;
    fp16_op.data_type = arch_explore::core::DataType::FP16;
    fp16_op.m = 8;
    fp16_op.n = 8;
    fp16_op.k = 8;
    fp16_op.precision_mode = PrecisionMode::MIXED_PRECISION;

    // Both should be schedulable
    EXPECT_NO_THROW(tensor_core.schedule_operation(fp32_op));
    EXPECT_NO_THROW(tensor_core.schedule_operation(fp16_op));

    // Test invalid precision mode for data type
    MatrixOperation invalid_op;
    invalid_op.data_type = arch_explore::core::DataType::INT8;
    invalid_op.m = 8;
    invalid_op.n = 8;
    invalid_op.k = 8;
    invalid_op.precision_mode = PrecisionMode::FULL_PRECISION;

    // Test accumulator type
    EXPECT_EQ(TensorCore::get_accumulator_type(arch_explore::core::DataType::FP16,
                                               PrecisionMode::MIXED_PRECISION),
              arch_explore::core::DataType::FP32);

    EXPECT_EQ(TensorCore::get_accumulator_type(arch_explore::core::DataType::INT8,
                                               PrecisionMode::INTEGER_PRECISION),
              arch_explore::core::DataType::INT32);

    // Test invalid precision mode
    EXPECT_THROW(tensor_core.schedule_operation(invalid_op), std::invalid_argument);
}