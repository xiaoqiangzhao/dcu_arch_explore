#ifndef ARCH_EXPLORE_MEMORY_ADDRESS_GENERATOR_HPP
#define ARCH_EXPLORE_MEMORY_ADDRESS_GENERATOR_HPP

#include <cstdint>
#include <cstddef>
#include <array>
#include <vector>
#include <string>
#include "arch_explore/core/types.hpp"
#include "arch_explore/core/constants.hpp"

namespace arch_explore::memory {

/**
 * @brief Generates memory addresses for matrix data access
 *
 * Supports different data layouts and matrix dimensions for WMMA operations.
 */
class AddressGenerator {
public:
    /**
     * @brief Generate addresses for matrix access
     * @param base_address Base memory address
     * @param data_type Data type of matrix elements
     * @param layout Data layout (row-major, column-major, etc.)
     * @param rows Number of rows in matrix
     * @param cols Number of columns in matrix
     * @param lane_id SIMD lane ID (0-31)
     * @param num_lanes Total number of lanes (default 32)
     * @return std::array<size_t, 32> Addresses for all 32 lanes
     */
    static std::array<size_t, 32> generate_matrix_addresses(
        size_t base_address,
        core::DataType data_type,
        core::DataLayout layout,
        size_t rows,
        size_t cols,
        size_t lane_id = 0,
        size_t num_lanes = core::SIMD32_LANES
    );

    /**
     * @brief Calculate element size in bytes for a data type
     * @param data_type Data type
     * @return size_t Size in bytes
     */
    static size_t get_element_size(core::DataType data_type);

    /**
     * @brief Calculate stride for row-major layout
     * @param cols Number of columns
     * @param element_size Size of each element in bytes
     * @return size_t Stride in bytes
     */
    static size_t get_row_major_stride(size_t cols, size_t element_size);

    /**
     * @brief Calculate stride for column-major layout
     * @param rows Number of rows
     * @param element_size Size of each element in bytes
     * @return size_t Stride in bytes
     */
    static size_t get_column_major_stride(size_t rows, size_t element_size);

    /**
     * @brief Calculate stride for tensor core layout
     * @param rows Number of rows
     * @param cols Number of columns
     * @param element_size Size of each element in bytes
     * @return size_t Stride in bytes
     */
    static size_t get_tensor_core_stride(size_t rows, size_t cols, size_t element_size);

    /**
     * @brief Generate addresses for WMMA load operation
     * @param base_address Base memory address
     * @param data_type Data type
     * @param layout Data layout
     * @param m Rows in matrix A / output matrix D
     * @param n Columns in matrix B / output matrix D
     * @param k Columns in matrix A / rows in matrix B
     * @param operand_type Which operand (A, B, C, D)
     * @return std::array<size_t, 32> Addresses for all 32 lanes
     */
    static std::array<size_t, 32> generate_wmma_load_addresses(
        size_t base_address,
        core::DataType data_type,
        core::DataLayout layout,
        size_t m, size_t n, size_t k,
        const std::string& operand_type = "A"
    );

    /**
     * @brief Generate addresses for WMMA store operation
     * @param base_address Base memory address
     * @param data_type Data type
     * @param layout Data layout
     * @param m Rows in output matrix D
     * @param n Columns in output matrix D
     * @return std::array<size_t, 32> Addresses for all 32 lanes
     */
    static std::array<size_t, 32> generate_wmma_store_addresses(
        size_t base_address,
        core::DataType data_type,
        core::DataLayout layout,
        size_t m, size_t n
    );

private:
    // Helper methods for specific layouts
    static std::array<size_t, 32> generate_row_major_addresses(
        size_t base_address,
        size_t element_size,
        size_t rows, size_t cols
    );

    static std::array<size_t, 32> generate_column_major_addresses(
        size_t base_address,
        size_t element_size,
        size_t rows, size_t cols
    );

    static std::array<size_t, 32> generate_tensor_core_addresses(
        size_t base_address,
        size_t element_size,
        size_t rows, size_t cols
    );

    static std::array<size_t, 32> generate_z_morton_addresses(
        size_t base_address,
        size_t element_size,
        size_t rows, size_t cols
    );
};

} // namespace arch_explore::memory

#endif // ARCH_EXPLORE_MEMORY_ADDRESS_GENERATOR_HPP