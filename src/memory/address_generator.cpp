#include "arch_explore/memory/address_generator.hpp"
#include <stdexcept>
#include <algorithm>

namespace arch_explore::memory {

// Calculate element size in bytes
size_t AddressGenerator::get_element_size(core::DataType data_type) {
    using core::DataType;

    switch (data_type) {
        case DataType::FP16:
        case DataType::BF16:
            return 2; // 16 bits = 2 bytes
        case DataType::FP32:
        case DataType::INT32:
            return 4; // 32 bits = 4 bytes
        case DataType::INT8:
            return 1; // 8 bits = 1 byte
        case DataType::INT4:
            return 1; // Packed: 2x4-bit per byte
        default:
            throw std::invalid_argument("Unknown data type");
    }
}

// Calculate stride for row-major layout
size_t AddressGenerator::get_row_major_stride(size_t cols, size_t element_size) {
    return cols * element_size;
}

// Calculate stride for column-major layout
size_t AddressGenerator::get_column_major_stride(size_t rows, size_t element_size) {
    return rows * element_size;
}

// Calculate stride for tensor core layout
size_t AddressGenerator::get_tensor_core_stride(size_t rows, size_t cols, size_t element_size) {
    // Tensor core layout is optimized for 16x16 matrices
    // For simplicity, use row-major with padding
    const size_t tile_size = 16;
    size_t padded_cols = ((cols + tile_size - 1) / tile_size) * tile_size;
    return padded_cols * element_size;
}

// Generate addresses for row-major layout
std::array<size_t, 32> AddressGenerator::generate_row_major_addresses(
    size_t base_address,
    size_t element_size,
    size_t rows, size_t cols
) {
    std::array<size_t, 32> addresses;
    size_t stride = get_row_major_stride(cols, element_size);

    // Each lane accesses a different element in the matrix
    for (size_t lane = 0; lane < 32; ++lane) {
        size_t row = lane / cols;
        size_t col = lane % cols;

        if (row < rows && col < cols) {
            addresses[lane] = base_address + (row * stride + col * element_size);
        } else {
            // Out of bounds - use a safe address
            addresses[lane] = base_address;
        }
    }

    return addresses;
}

// Generate addresses for column-major layout
std::array<size_t, 32> AddressGenerator::generate_column_major_addresses(
    size_t base_address,
    size_t element_size,
    size_t rows, size_t cols
) {
    std::array<size_t, 32> addresses;
    size_t stride = get_column_major_stride(rows, element_size);

    // Each lane accesses a different element in the matrix
    for (size_t lane = 0; lane < 32; ++lane) {
        size_t col = lane / rows;
        size_t row = lane % rows;

        if (row < rows && col < cols) {
            addresses[lane] = base_address + (col * stride + row * element_size);
        } else {
            // Out of bounds - use a safe address
            addresses[lane] = base_address;
        }
    }

    return addresses;
}

// Generate addresses for tensor core layout
std::array<size_t, 32> AddressGenerator::generate_tensor_core_addresses(
    size_t base_address,
    size_t element_size,
    size_t rows, size_t cols
) {
    std::array<size_t, 32> addresses;

    // Tensor core layout: elements are arranged in 16x16 tiles
    // For simplicity, we'll use a simplified pattern
    const size_t tile_size = 16;
    size_t padded_cols = ((cols + tile_size - 1) / tile_size) * tile_size;
    size_t stride = padded_cols * element_size;

    for (size_t lane = 0; lane < 32; ++lane) {
        // Map lane to position in 16x16 tile
        size_t tile_row = (lane / 8) % 4;  // 4 rows of 8 elements
        size_t tile_col = lane % 8;        // 8 columns

        size_t row = tile_row * 4;  // Scale up
        size_t col = tile_col * 2;  // Scale up

        if (row < rows && col < cols) {
            addresses[lane] = base_address + (row * stride + col * element_size);
        } else {
            addresses[lane] = base_address;
        }
    }

    return addresses;
}

// Generate addresses for Z-order Morton layout
std::array<size_t, 32> AddressGenerator::generate_z_morton_addresses(
    size_t base_address,
    size_t element_size,
    size_t rows, size_t cols
) {
    std::array<size_t, 32> addresses;

    // Z-order curve: interleave bits of row and column indices
    auto interleave_bits = [](size_t x, size_t y) -> size_t {
        size_t result = 0;
        for (size_t i = 0; i < sizeof(size_t) * 8 / 2; ++i) {
            result |= ((x & (1 << i)) << i) | ((y & (1 << i)) << (i + 1));
        }
        return result;
    };

    for (size_t lane = 0; lane < 32; ++lane) {
        size_t row = lane / cols;
        size_t col = lane % cols;

        if (row < rows && col < cols) {
            size_t morton_index = interleave_bits(row, col);
            addresses[lane] = base_address + morton_index * element_size;
        } else {
            addresses[lane] = base_address;
        }
    }

    return addresses;
}

// Main address generation method
std::array<size_t, 32> AddressGenerator::generate_matrix_addresses(
    size_t base_address,
    core::DataType data_type,
    core::DataLayout layout,
    size_t rows,
    size_t cols,
    size_t lane_id,
    size_t num_lanes
) {
    size_t element_size = get_element_size(data_type);

    switch (layout) {
        case core::DataLayout::ROW_MAJOR:
            return generate_row_major_addresses(base_address, element_size, rows, cols);
        case core::DataLayout::COLUMN_MAJOR:
            return generate_column_major_addresses(base_address, element_size, rows, cols);
        case core::DataLayout::TENSOR_CORE:
            return generate_tensor_core_addresses(base_address, element_size, rows, cols);
        case core::DataLayout::Z_MORTON:
            return generate_z_morton_addresses(base_address, element_size, rows, cols);
        default:
            throw std::invalid_argument("Unknown data layout");
    }
}

// Generate addresses for WMMA load operation
std::array<size_t, 32> AddressGenerator::generate_wmma_load_addresses(
    size_t base_address,
    core::DataType data_type,
    core::DataLayout layout,
    size_t m, size_t n, size_t k,
    const std::string& operand_type
) {
    size_t rows = 0, cols = 0;

    // Determine matrix dimensions based on operand type
    if (operand_type == "A") {
        // Matrix A: m x k
        rows = m;
        cols = k;
    } else if (operand_type == "B") {
        // Matrix B: k x n
        rows = k;
        cols = n;
    } else if (operand_type == "C") {
        // Matrix C: m x n (accumulator)
        rows = m;
        cols = n;
    } else {
        throw std::invalid_argument("Invalid operand type for WMMA load");
    }

    return generate_matrix_addresses(base_address, data_type, layout, rows, cols);
}

// Generate addresses for WMMA store operation
std::array<size_t, 32> AddressGenerator::generate_wmma_store_addresses(
    size_t base_address,
    core::DataType data_type,
    core::DataLayout layout,
    size_t m, size_t n
) {
    // Matrix D: m x n (result)
    return generate_matrix_addresses(base_address, data_type, layout, m, n);
}

} // namespace arch_explore::memory