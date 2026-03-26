// src/core/types.cpp
#include "arch_explore/core/types.hpp"
#include <cstring>

namespace arch_explore::core {

// FP16 conversion (simplified - real implementation would use hardware)
TypeTraits<DataType::FP16>::ComputeType TypeTraits<DataType::FP16>::from_storage(StorageType value) {
    // Simple conversion for testing: map [0, 65535] to [0.0f, 1.0f]
    // Real implementation would use proper FP16 conversion
    return static_cast<ComputeType>(value) / 65535.0f;
}

TypeTraits<DataType::FP16>::StorageType TypeTraits<DataType::FP16>::to_storage(ComputeType value) {
    // Simple conversion for testing: map [0.0f, 1.0f] to [0, 65535]
    // Real implementation would use proper FP16 conversion
    // Clamp to [0, 1] range
    ComputeType clamped = value;
    if (clamped < 0.0f) clamped = 0.0f;
    if (clamped > 1.0f) clamped = 1.0f;
    return static_cast<StorageType>(clamped * 65535.0f);
}

const char* data_type_to_string(DataType type) {
    switch (type) {
        case DataType::FP16: return "FP16";
        case DataType::FP32: return "FP32";
        case DataType::INT8: return "INT8";
        case DataType::INT4: return "INT4";
        case DataType::BF16: return "BF16";
        default: return "UNKNOWN";
    }
}

// INT4 conversion (packed storage)
TypeTraits<DataType::INT4>::ComputeType TypeTraits<DataType::INT4>::from_storage(StorageType value) {
    // Extract signed 4-bit value (range -8 to 7)
    int8_t signed_value = static_cast<int8_t>(value & 0x0F);
    if (signed_value & 0x08) {  // Negative (two's complement)
        signed_value |= 0xF0;   // Sign extend
    }
    return static_cast<ComputeType>(signed_value);
}

TypeTraits<DataType::INT4>::StorageType TypeTraits<DataType::INT4>::to_storage(ComputeType value) {
    // Clamp to INT4 range (-8 to 7) and convert
    int32_t int_value = static_cast<int32_t>(value);
    if (int_value > 7) int_value = 7;
    if (int_value < -8) int_value = -8;

    // Convert to 4-bit two's complement
    return static_cast<StorageType>(int_value & 0x0F);
}

// BF16 conversion (simplified - real implementation would use proper BF16)
TypeTraits<DataType::BF16>::ComputeType TypeTraits<DataType::BF16>::from_storage(StorageType value) {
    // Simple conversion for testing: map [0, 65535] to [0.0f, 1.0f]
    // Real implementation would use proper BF16 conversion
    return static_cast<ComputeType>(value) / 65535.0f;
}

TypeTraits<DataType::BF16>::StorageType TypeTraits<DataType::BF16>::to_storage(ComputeType value) {
    // Simple conversion for testing: map [0.0f, 1.0f] to [0, 65535]
    // Real implementation would use proper BF16 conversion
    // Clamp to [0, 1] range
    ComputeType clamped = value;
    if (clamped < 0.0f) clamped = 0.0f;
    if (clamped > 1.0f) clamped = 1.0f;
    return static_cast<StorageType>(clamped * 65535.0f);
}

const char* data_layout_to_string(DataLayout layout) {
    switch (layout) {
        case DataLayout::ROW_MAJOR: return "ROW_MAJOR";
        case DataLayout::COLUMN_MAJOR: return "COLUMN_MAJOR";
        case DataLayout::TENSOR_CORE: return "TENSOR_CORE";
        case DataLayout::Z_MORTON: return "Z_MORTON";
        default: return "UNKNOWN";
    }
}

} // namespace arch_explore::core