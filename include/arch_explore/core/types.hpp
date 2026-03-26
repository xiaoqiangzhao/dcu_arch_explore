// include/arch_explore/core/types.hpp
#ifndef ARCH_EXPLORE_CORE_TYPES_HPP
#define ARCH_EXPLORE_CORE_TYPES_HPP

#include <cstdint>
#include <cstddef>
#include <type_traits>

namespace arch_explore::core {

// Supported data types for WMMA operations
enum class DataType {
    FP16,    // Half precision float (16-bit)
    FP32,    // Single precision float (32-bit)
    INT8,    // 8-bit integer
    INT4,    // 4-bit integer (packed)
    BF16,    // Brain float 16
    INT32    // 32-bit integer (for accumulation)
};

// Template for type-specific operations
template<DataType T>
struct TypeTraits;

// FP16 specialization
template<>
struct TypeTraits<DataType::FP16> {
    using StorageType = uint16_t;
    using ComputeType = float;
    static constexpr size_t bits = 16;
    static constexpr size_t bytes = 2;
    static constexpr const char* name = "FP16";

    static ComputeType from_storage(StorageType value);
    static StorageType to_storage(ComputeType value);
};

// FP32 specialization
template<>
struct TypeTraits<DataType::FP32> {
    using StorageType = float;
    using ComputeType = float;
    static constexpr size_t bits = 32;
    static constexpr size_t bytes = 4;
    static constexpr const char* name = "FP32";

    static ComputeType from_storage(StorageType value) { return value; }
    static StorageType to_storage(ComputeType value) { return value; }
};

// INT8 specialization
template<>
struct TypeTraits<DataType::INT8> {
    using StorageType = int8_t;
    using ComputeType = int32_t;  // Accumulate in 32-bit
    static constexpr size_t bits = 8;
    static constexpr size_t bytes = 1;
    static constexpr const char* name = "INT8";

    static ComputeType from_storage(StorageType value) { return value; }
    static StorageType to_storage(ComputeType value) {
        return static_cast<StorageType>(value);
    }
};

// INT4 specialization (packed storage)
template<>
struct TypeTraits<DataType::INT4> {
    using StorageType = uint8_t;  // Packed: 2x4-bit values per byte
    using ComputeType = int32_t;  // Accumulate in 32-bit
    static constexpr size_t bits = 4;
    static constexpr size_t bytes = 1;  // For packed storage
    static constexpr const char* name = "INT4";

    static ComputeType from_storage(StorageType value);
    static StorageType to_storage(ComputeType value);
};

// BF16 specialization
template<>
struct TypeTraits<DataType::BF16> {
    using StorageType = uint16_t;
    using ComputeType = float;
    static constexpr size_t bits = 16;
    static constexpr size_t bytes = 2;
    static constexpr const char* name = "BF16";

    static ComputeType from_storage(StorageType value);
    static StorageType to_storage(ComputeType value);
};

// INT32 specialization
template<>
struct TypeTraits<DataType::INT32> {
    using StorageType = int32_t;
    using ComputeType = int32_t;
    static constexpr size_t bits = 32;
    static constexpr size_t bytes = 4;
    static constexpr const char* name = "INT32";

    static ComputeType from_storage(StorageType value) { return value; }
    static StorageType to_storage(ComputeType value) { return value; }
};

// Matrix dimension types (compile-time known)
template<size_t M, size_t N, size_t K>
struct MatrixShape {
    static constexpr size_t rows = M;
    static constexpr size_t cols = N;
    static constexpr size_t depth = K;
    static constexpr size_t elements = M * N;

    // Validation
    static_assert(M <= 16, "Max M dimension is 16");
    static_assert(N <= 16, "Max N dimension is 16");
    static_assert(K <= 16, "Max K dimension is 16");
    static_assert(M > 0, "M must be positive");
    static_assert(N > 0, "N must be positive");
    static_assert(K > 0, "K must be positive");
};

// Data layout enums
enum class DataLayout {
    ROW_MAJOR,      // C-style
    COLUMN_MAJOR,   // Fortran-style
    TENSOR_CORE,    // NVIDIA tensor core layout
    Z_MORTON        // Z-order for cache efficiency
};

// Helper functions
const char* data_type_to_string(DataType type);
const char* data_layout_to_string(DataLayout layout);

} // namespace arch_explore::core

#endif // ARCH_EXPLORE_CORE_TYPES_HPP