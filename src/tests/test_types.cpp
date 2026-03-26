// src/tests/test_types.cpp
#include <gtest/gtest.h>
#include "arch_explore/core/types.hpp"
#include "arch_explore/core/constants.hpp"

namespace arch_explore::core {

TEST(TypeTraitsTest, FP16Basic) {
    using Traits = TypeTraits<DataType::FP16>;

    EXPECT_EQ(Traits::bits, 16);
    EXPECT_EQ(Traits::bytes, 2);
    EXPECT_STREQ(Traits::name, "FP16");

    // Test conversion (simplified implementation maps [0,1] to [0,65535])
    float test_value = 0.75f;  // Within [0,1] range
    auto storage = Traits::to_storage(test_value);
    auto recovered = Traits::from_storage(storage);

    // Allow small tolerance for floating-point conversion
    EXPECT_NEAR(recovered, test_value, 0.0001f);
}

TEST(TypeTraitsTest, FP32Basic) {
    using Traits = TypeTraits<DataType::FP32>;

    EXPECT_EQ(Traits::bits, 32);
    EXPECT_EQ(Traits::bytes, 4);
    EXPECT_STREQ(Traits::name, "FP32");

    // FP32 should be exact (identity conversion)
    float test_value = 3.14159f;
    auto storage = Traits::to_storage(test_value);
    auto recovered = Traits::from_storage(storage);

    EXPECT_FLOAT_EQ(recovered, test_value);
}

TEST(TypeTraitsTest, INT8Basic) {
    using Traits = TypeTraits<DataType::INT8>;

    EXPECT_EQ(Traits::bits, 8);
    EXPECT_EQ(Traits::bytes, 1);
    EXPECT_STREQ(Traits::name, "INT8");

    // Test within INT8 range
    int32_t test_value = 42;
    auto storage = Traits::to_storage(test_value);
    auto recovered = Traits::from_storage(storage);

    EXPECT_EQ(recovered, test_value);
}

TEST(TypeTraitsTest, INT4Basic) {
    using Traits = TypeTraits<DataType::INT4>;

    EXPECT_EQ(Traits::bits, 4);
    EXPECT_EQ(Traits::bytes, 1);
    EXPECT_STREQ(Traits::name, "INT4");

    // Test within INT4 range (-8 to 7)
    int32_t test_value = 5;
    auto storage = Traits::to_storage(static_cast<float>(test_value));
    auto recovered = Traits::from_storage(storage);

    EXPECT_NEAR(recovered, test_value, 0.1f);
}

TEST(TypeTraitsTest, BF16Basic) {
    using Traits = TypeTraits<DataType::BF16>;

    EXPECT_EQ(Traits::bits, 16);
    EXPECT_EQ(Traits::bytes, 2);
    EXPECT_STREQ(Traits::name, "BF16");

    // Test conversion (simplified implementation maps [0,1] to [0,65535])
    float test_value = 0.5f;  // Within [0,1] range
    auto storage = Traits::to_storage(test_value);
    auto recovered = Traits::from_storage(storage);

    // Allow small tolerance for floating-point conversion
    EXPECT_NEAR(recovered, test_value, 0.0001f);
}

TEST(DataTypeToStringTest, AllTypes) {
    EXPECT_STREQ(data_type_to_string(DataType::FP16), "FP16");
    EXPECT_STREQ(data_type_to_string(DataType::FP32), "FP32");
    EXPECT_STREQ(data_type_to_string(DataType::INT8), "INT8");
    EXPECT_STREQ(data_type_to_string(DataType::INT4), "INT4");
    EXPECT_STREQ(data_type_to_string(DataType::BF16), "BF16");
    EXPECT_STREQ(data_type_to_string(static_cast<DataType>(999)), "UNKNOWN");
}

TEST(DataLayoutToStringTest, AllLayouts) {
    EXPECT_STREQ(data_layout_to_string(DataLayout::ROW_MAJOR), "ROW_MAJOR");
    EXPECT_STREQ(data_layout_to_string(DataLayout::COLUMN_MAJOR), "COLUMN_MAJOR");
    EXPECT_STREQ(data_layout_to_string(DataLayout::TENSOR_CORE), "TENSOR_CORE");
    EXPECT_STREQ(data_layout_to_string(DataLayout::Z_MORTON), "Z_MORTON");
    EXPECT_STREQ(data_layout_to_string(static_cast<DataLayout>(999)), "UNKNOWN");
}

TEST(MatrixShapeTest, BasicProperties) {
    using Shape = MatrixShape<8, 8, 16>;

    EXPECT_EQ(Shape::rows, 8);
    EXPECT_EQ(Shape::cols, 8);
    EXPECT_EQ(Shape::depth, 16);
    EXPECT_EQ(Shape::elements, 64); // 8 * 8
}

TEST(MatrixShapeTest, CompileTimeValidation) {
    // These should compile successfully
    using ValidShape1 = MatrixShape<1, 1, 1>;
    using ValidShape2 = MatrixShape<16, 16, 16>;

    EXPECT_EQ(ValidShape1::elements, 1);
    EXPECT_EQ(ValidShape2::elements, 256); // 16 * 16
}

TEST(ConstantsTest, HardwareConstants) {
    EXPECT_EQ(SHARED_MEMORY_BANKS, 4);
    EXPECT_EQ(BANK_WIDTH_BITS, 256);
    EXPECT_EQ(BANK_WIDTH_BYTES, 32); // 256 / 8
    EXPECT_EQ(SIMD32_LANES, 32);
    EXPECT_EQ(WARP_SIZE, 32);
}

TEST(ConstantsTest, PerformanceConstants) {
    EXPECT_EQ(TENSOR_CORE_LATENCY_CYCLES, 4);
    EXPECT_EQ(SHARED_MEMORY_LATENCY_CYCLES, 2);
    EXPECT_EQ(REGISTER_FILE_LATENCY_CYCLES, 1);
}

TEST(ConstantsTest, MemoryConstants) {
    EXPECT_EQ(CACHE_LINE_SIZE, 128);
    EXPECT_EQ(BANK_ALIGNMENT, 32); // BANK_WIDTH_BYTES
    EXPECT_EQ(MAX_MATRIX_DIMENSION, 16);
    EXPECT_EQ(MIN_MATRIX_DIMENSION, 1);
}

} // namespace arch_explore::core