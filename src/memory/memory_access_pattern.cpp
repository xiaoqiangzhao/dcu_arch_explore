// src/memory/memory_access_pattern.cpp
#include "arch_explore/memory/memory_access_pattern.hpp"
#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace arch_explore::memory {

// Generate memory addresses for matrix access
std::vector<size_t> MemoryAccessPattern::generate_addresses(
    const MatrixAccessPattern& pattern,
    size_t thread_id) {

    if (!pattern.validate()) {
        throw std::invalid_argument("Invalid matrix access pattern");
    }

    using core::DataLayout;

    switch (pattern.layout) {
        case DataLayout::ROW_MAJOR:
            return generate_row_major_addresses(pattern, thread_id);
        case DataLayout::COLUMN_MAJOR:
            return generate_column_major_addresses(pattern, thread_id);
        case DataLayout::TENSOR_CORE:
            return generate_tensor_core_addresses(pattern, thread_id);
        case DataLayout::Z_MORTON:
            return generate_z_morton_addresses(pattern, thread_id);
        default:
            throw std::invalid_argument("Unknown data layout");
    }
}

// Generate addresses for all threads in a warp
std::array<std::vector<size_t>, 32> MemoryAccessPattern::generate_warp_addresses(
    const MatrixAccessPattern& pattern) {

    std::array<std::vector<size_t>, 32> warp_addresses;

    for (size_t thread_id = 0; thread_id < 32; ++thread_id) {
        warp_addresses[thread_id] = generate_addresses(pattern, thread_id);
    }

    return warp_addresses;
}

// Analyze bank conflicts for a matrix access pattern
BankConflictAnalysis MemoryAccessPattern::analyze_conflicts(
    const MatrixAccessPattern& pattern,
    const SharedMemoryBank& memory) {

    BankConflictAnalysis analysis;
    auto warp_addresses = generate_warp_addresses(pattern);

    // Collect all accesses
    std::vector<BankAccessInfo> all_accesses;
    size_t element_size = get_element_size(pattern.data_type);

    for (size_t thread_id = 0; thread_id < 32; ++thread_id) {
        for (size_t address : warp_addresses[thread_id]) {
            size_t bank_index = memory.calculate_bank_index(address, thread_id);
            all_accesses.emplace_back(bank_index, thread_id, true, address, element_size);
        }
    }

    analysis.total_accesses = all_accesses.size();

    // Group by bank and analyze conflicts
    std::unordered_map<size_t, std::vector<size_t>> bank_to_threads;
    for (const auto& access : all_accesses) {
        bank_to_threads[access.bank_index].push_back(access.thread_id);
    }

    // Analyze each bank
    for (const auto& [bank_index, thread_ids] : bank_to_threads) {
        size_t access_count = thread_ids.size();

        if (access_count >= 8) {
            analysis.conflict_8way++;
            analysis.serialized_cycles += (access_count / 8) * 2; // 2 cycles per serialized group
        } else if (access_count >= 4) {
            analysis.conflict_4way++;
            analysis.serialized_cycles += (access_count / 4) * 2;
        } else if (access_count >= 2) {
            analysis.conflict_2way++;
            analysis.serialized_cycles += (access_count / 2) * 2;
        }
    }

    if (analysis.total_accesses > 0) {
        analysis.conflict_rate = static_cast<double>(
            analysis.conflict_2way + analysis.conflict_4way + analysis.conflict_8way
        ) / analysis.total_accesses;
    }

    return analysis;
}

// Suggest optimal data layout for minimal conflicts
core::DataLayout MemoryAccessPattern::suggest_optimal_layout(
    const MatrixAccessPattern& pattern,
    const SharedMemoryBank& memory) {

    using core::DataLayout;

    // For now, suggest based on matrix dimensions
    // Simple heuristic: row-major for tall matrices, column-major for wide matrices
    if (pattern.rows >= pattern.cols * 2) {
        return DataLayout::COLUMN_MAJOR;
    } else if (pattern.cols >= pattern.rows * 2) {
        return DataLayout::ROW_MAJOR;
    } else {
        // For square matrices, suggest tensor core layout if dimensions are power of 2
        if ((pattern.rows & (pattern.rows - 1)) == 0 &&
            (pattern.cols & (pattern.cols - 1)) == 0) {
            return DataLayout::TENSOR_CORE;
        } else {
            return DataLayout::ROW_MAJOR;
        }
    }
}

// Predict performance for a matrix access pattern
PerformancePrediction MemoryAccessPattern::predict_performance(
    const MatrixAccessPattern& pattern,
    const SharedMemoryBank& memory) {

    PerformancePrediction prediction;
    auto analysis = analyze_conflicts(pattern, memory);

    prediction.total_memory_accesses = analysis.total_accesses;
    prediction.expected_conflicts = analysis.conflict_2way +
                                    analysis.conflict_4way +
                                    analysis.conflict_8way;
    prediction.bank_serialization_cycles = analysis.serialized_cycles;

    // Basic cycle estimation
    size_t element_size = get_element_size(pattern.data_type);
    size_t elements_per_bank_access = memory.get_config().bank_width_bytes / element_size;
    size_t ideal_accesses = (analysis.total_accesses + elements_per_bank_access - 1) /
                            elements_per_bank_access;
    size_t ideal_cycles = ideal_accesses * 2; // 2 cycles per bank access

    prediction.estimated_cycles = ideal_cycles + analysis.serialized_cycles;

    // Bandwidth utilization
    double total_bytes = analysis.total_accesses * element_size;
    double ideal_bytes_per_cycle = memory.get_config().num_banks *
                                   memory.get_config().bank_width_bytes;
    double total_cycles = static_cast<double>(prediction.estimated_cycles);
    prediction.memory_bandwidth_utilization = total_bytes / (ideal_bytes_per_cycle * total_cycles);

    return prediction;
}

// Calculate element size for a data type
size_t MemoryAccessPattern::get_element_size(core::DataType data_type) {
    using core::DataType;

    switch (data_type) {
        case DataType::FP16:
        case DataType::BF16:
            return 2;
        case DataType::FP32:
            return 4;
        case DataType::INT8:
            return 1;
        case DataType::INT4:
            return 1; // Packed storage
        default:
            return 4;
    }
}

// Calculate stride for matrix access
size_t MemoryAccessPattern::calculate_stride(const MatrixAccessPattern& pattern,
                                             bool is_row_major) {
    size_t element_size = get_element_size(pattern.data_type);
    if (pattern.stride > 0) {
        return pattern.stride * element_size;
    }
    return (is_row_major ? pattern.cols : pattern.rows) * element_size;
}

// Generate addresses for row-major layout
std::vector<size_t> MemoryAccessPattern::generate_row_major_addresses(
    const MatrixAccessPattern& pattern,
    size_t thread_id) {

    std::vector<size_t> addresses;
    size_t element_size = get_element_size(pattern.data_type);
    size_t stride = calculate_stride(pattern, true);

    // Simple distribution: each thread handles a portion of rows
    size_t rows_per_thread = (pattern.rows + 31) / 32; // ceil(rows/32)
    size_t start_row = thread_id * rows_per_thread;
    size_t end_row = std::min(start_row + rows_per_thread, pattern.rows);

    for (size_t row = start_row; row < end_row; ++row) {
        for (size_t col = 0; col < pattern.cols; ++col) {
            size_t offset = row * stride + col * element_size;
            addresses.push_back(pattern.base_address + offset);
        }
    }

    return addresses;
}

// Generate addresses for column-major layout
std::vector<size_t> MemoryAccessPattern::generate_column_major_addresses(
    const MatrixAccessPattern& pattern,
    size_t thread_id) {

    std::vector<size_t> addresses;
    size_t element_size = get_element_size(pattern.data_type);
    size_t stride = calculate_stride(pattern, false);

    // Simple distribution: each thread handles a portion of columns
    size_t cols_per_thread = (pattern.cols + 31) / 32; // ceil(cols/32)
    size_t start_col = thread_id * cols_per_thread;
    size_t end_col = std::min(start_col + cols_per_thread, pattern.cols);

    for (size_t col = start_col; col < end_col; ++col) {
        for (size_t row = 0; row < pattern.rows; ++row) {
            size_t offset = col * stride + row * element_size;
            addresses.push_back(pattern.base_address + offset);
        }
    }

    return addresses;
}

// Generate addresses for tensor core layout
std::vector<size_t> MemoryAccessPattern::generate_tensor_core_addresses(
    const MatrixAccessPattern& pattern,
    size_t thread_id) {

    std::vector<size_t> addresses;
    size_t element_size = get_element_size(pattern.data_type);

    // Simplified tensor core layout for 16x16 matrices
    // Real implementation would be more complex
    if (pattern.rows == 16 && pattern.cols == 16) {
        // Each thread handles 8 elements in a specific pattern
        size_t elements_per_thread = 8;
        size_t start_element = thread_id * elements_per_thread;

        for (size_t i = 0; i < elements_per_thread; ++i) {
            size_t element_index = start_element + i;
            if (element_index < pattern.rows * pattern.cols) {
                size_t row = element_index / pattern.cols;
                size_t col = element_index % pattern.cols;

                // Tensor core specific swizzling
                size_t swizzled_row = (row ^ (col & 0x3)) & 0xF;
                size_t swizzled_col = (col ^ (row & 0x3)) & 0xF;
                size_t offset = (swizzled_row * pattern.cols + swizzled_col) * element_size;

                addresses.push_back(pattern.base_address + offset);
            }
        }
    } else {
        // Fall back to row-major for non-16x16 matrices
        return generate_row_major_addresses(pattern, thread_id);
    }

    return addresses;
}

// Generate addresses for Z-Morton layout
std::vector<size_t> MemoryAccessPattern::generate_z_morton_addresses(
    const MatrixAccessPattern& pattern,
    size_t thread_id) {

    std::vector<size_t> addresses;
    size_t element_size = get_element_size(pattern.data_type);

    // Simple distribution: each thread handles a portion of Z-order curve
    size_t total_elements = pattern.rows * pattern.cols;
    size_t elements_per_thread = (total_elements + 31) / 32;
    size_t start_element = thread_id * elements_per_thread;
    size_t end_element = std::min(start_element + elements_per_thread, total_elements);

    for (size_t i = start_element; i < end_element; ++i) {
        // Convert linear index to Z-order coordinates
        size_t x = 0, y = 0;
        size_t idx = i;

        // Interleave bits for Z-order
        for (size_t bit = 0; bit < sizeof(size_t) * 8; bit += 2) {
            x |= ((idx >> bit) & 1) << (bit / 2);
            y |= ((idx >> (bit + 1)) & 1) << (bit / 2);
        }

        // Ensure coordinates are within bounds
        if (x < pattern.cols && y < pattern.rows) {
            size_t offset = (y * pattern.cols + x) * element_size;
            addresses.push_back(pattern.base_address + offset);
        }
    }

    return addresses;
}

// Calculate Z-Morton index
size_t MemoryAccessPattern::calculate_z_morton_index(size_t x, size_t y, size_t max_dim) {
    size_t index = 0;
    size_t mask = 1;

    while (mask < max_dim) {
        index |= ((x & mask) << 1) | (y & mask);
        mask <<= 1;
    }

    return index;
}

} // namespace arch_explore::memory