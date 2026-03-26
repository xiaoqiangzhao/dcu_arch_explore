// include/arch_explore/memory/memory_access_pattern.hpp
#ifndef ARCH_EXPLORE_MEMORY_MEMORY_ACCESS_PATTERN_HPP
#define ARCH_EXPLORE_MEMORY_MEMORY_ACCESS_PATTERN_HPP

#include <cstdint>
#include <cstddef>
#include <vector>
#include <array>
#include <string>
#include "arch_explore/core/types.hpp"
#include "arch_explore/core/constants.hpp"
#include "arch_explore/memory/shared_memory.hpp"

namespace arch_explore::memory {

// Matrix access pattern description
struct MatrixAccessPattern {
    size_t rows;                    // M dimension
    size_t cols;                    // N dimension
    core::DataLayout layout;        // Data layout
    core::DataType data_type;       // Data type
    size_t base_address;            // Base memory address
    size_t stride = 0;              // Stride between rows/columns (0 for contiguous)

    bool validate() const {
        return rows > 0 &&
               cols > 0 &&
               rows <= core::MAX_MATRIX_DIMENSION &&
               cols <= core::MAX_MATRIX_DIMENSION;
    }
};

// Bank conflict analysis result
struct BankConflictAnalysis {
    size_t total_accesses = 0;
    size_t conflict_2way = 0;
    size_t conflict_4way = 0;
    size_t conflict_8way = 0;
    size_t serialized_cycles = 0;
    double conflict_rate = 0.0;

    std::string to_string() const {
        return "Accesses: " + std::to_string(total_accesses) +
               ", 2-way: " + std::to_string(conflict_2way) +
               ", 4-way: " + std::to_string(conflict_4way) +
               ", 8-way: " + std::to_string(conflict_8way) +
               ", Rate: " + std::to_string(conflict_rate) +
               ", Serialized: " + std::to_string(serialized_cycles) + " cycles";
    }
};

// Performance prediction
struct PerformancePrediction {
    size_t estimated_cycles = 0;
    size_t expected_conflicts = 0;
    double memory_bandwidth_utilization = 0.0;
    size_t bank_serialization_cycles = 0;
    size_t total_memory_accesses = 0;

    std::string to_string() const {
        return "Cycles: " + std::to_string(estimated_cycles) +
               ", Conflicts: " + std::to_string(expected_conflicts) +
               ", BW Util: " + std::to_string(memory_bandwidth_utilization) +
               ", Serialization: " + std::to_string(bank_serialization_cycles) + " cycles";
    }
};

/**
 * @brief Memory access pattern utilities for WMMA operations
 *
 * Provides tools for generating memory access patterns,
 * analyzing bank conflicts, and predicting performance.
 */
class MemoryAccessPattern {
public:
    /**
     * @brief Generate memory addresses for matrix access
     * @param pattern Matrix access pattern description
     * @param thread_id Thread ID (for SIMD32 lane)
     * @return std::vector<size_t> Generated memory addresses
     */
    static std::vector<size_t> generate_addresses(
        const MatrixAccessPattern& pattern,
        size_t thread_id);

    /**
     * @brief Generate addresses for all threads in a warp
     * @param pattern Matrix access pattern description
     * @return std::array<std::vector<size_t>, 32> Addresses for each thread
     */
    static std::array<std::vector<size_t>, 32> generate_warp_addresses(
        const MatrixAccessPattern& pattern);

    /**
     * @brief Analyze bank conflicts for a matrix access pattern
     * @param pattern Matrix access pattern
     * @param memory Shared memory bank model
     * @return BankConflictAnalysis Conflict analysis results
     */
    static BankConflictAnalysis analyze_conflicts(
        const MatrixAccessPattern& pattern,
        const SharedMemoryBank& memory);

    /**
     * @brief Suggest optimal data layout for minimal conflicts
     * @param pattern Matrix access pattern
     * @param memory Shared memory bank model
     * @return core::DataLayout Suggested optimal layout
     */
    static core::DataLayout suggest_optimal_layout(
        const MatrixAccessPattern& pattern,
        const SharedMemoryBank& memory);

    /**
     * @brief Predict performance for a matrix access pattern
     * @param pattern Matrix access pattern
     * @param memory Shared memory bank model
     * @return PerformancePrediction Performance prediction
     */
    static PerformancePrediction predict_performance(
        const MatrixAccessPattern& pattern,
        const SharedMemoryBank& memory);

    /**
     * @brief Calculate element size for a data type
     * @param data_type Data type
     * @return size_t Element size in bytes
     */
    static size_t get_element_size(core::DataType data_type);

    /**
     * @brief Calculate stride for matrix access
     * @param pattern Matrix access pattern
     * @param is_row_major True for row-major stride, false for column-major
     * @return size_t Stride in bytes
     */
    static size_t calculate_stride(const MatrixAccessPattern& pattern, bool is_row_major);

private:
    // Generate addresses for row-major layout
    static std::vector<size_t> generate_row_major_addresses(
        const MatrixAccessPattern& pattern,
        size_t thread_id);

    // Generate addresses for column-major layout
    static std::vector<size_t> generate_column_major_addresses(
        const MatrixAccessPattern& pattern,
        size_t thread_id);

    // Generate addresses for tensor core layout
    static std::vector<size_t> generate_tensor_core_addresses(
        const MatrixAccessPattern& pattern,
        size_t thread_id);

    // Generate addresses for Z-Morton layout
    static std::vector<size_t> generate_z_morton_addresses(
        const MatrixAccessPattern& pattern,
        size_t thread_id);

    // Calculate Z-Morton index
    static size_t calculate_z_morton_index(size_t x, size_t y, size_t max_dim);
};

} // namespace arch_explore::memory

#endif // ARCH_EXPLORE_MEMORY_MEMORY_ACCESS_PATTERN_HPP