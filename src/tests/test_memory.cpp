// src/tests/test_memory.cpp
#include <gtest/gtest.h>
#include "arch_explore/memory/shared_memory.hpp"
#include "arch_explore/memory/register_file.hpp"
#include "arch_explore/memory/memory_access_pattern.hpp"

namespace arch_explore::memory {

TEST(SharedMemoryBankTest, BasicConstruction) {
    SharedMemoryConfig config;
    config.total_size_bytes = 4096; // 4KB for testing

    SharedMemoryBank memory(config);

    EXPECT_EQ(memory.get_config().num_banks, 4);
    EXPECT_EQ(memory.get_config().bank_width_bits, 256);
    EXPECT_EQ(memory.get_config().bank_width_bytes, 32);
    EXPECT_EQ(memory.get_config().swizzle_mode, SwizzleMode::XOR);
}

TEST(SharedMemoryBankTest, ReadWriteBasic) {
    SharedMemoryBank memory;

    // Test basic read/write
    size_t address = 0;
    float write_value = 3.14159f;
    memory.write(address, write_value, 0);

    float read_value = memory.read<float>(address, 0);
    EXPECT_FLOAT_EQ(read_value, write_value);

    // Test different address
    address = 128;
    write_value = 2.71828f;
    memory.write(address, write_value, 1);
    read_value = memory.read<float>(address, 1);
    EXPECT_FLOAT_EQ(read_value, write_value);
}

TEST(SharedMemoryBankTest, BankIndexCalculation) {
    SharedMemoryBank memory;

    // Test bank index calculation
    size_t address1 = 0;      // Bank 0
    size_t address2 = 32;     // Bank 1 (32 bytes = bank width)
    size_t address3 = 64;     // Bank 2
    size_t address4 = 96;     // Bank 3
    size_t address5 = 128;    // Bank 0 (wraps around)

    size_t bank1 = memory.calculate_bank_index(address1, 0);
    size_t bank2 = memory.calculate_bank_index(address2, 0);
    size_t bank3 = memory.calculate_bank_index(address3, 0);
    size_t bank4 = memory.calculate_bank_index(address4, 0);
    size_t bank5 = memory.calculate_bank_index(address5, 0);

    // With XOR swizzling and thread_id 0, should get same bank
    EXPECT_EQ(bank1, 0);
    EXPECT_EQ(bank2, 1);
    EXPECT_EQ(bank3, 2);
    EXPECT_EQ(bank4, 3);
    EXPECT_EQ(bank5, 0);
}

TEST(SharedMemoryBankTest, SIMDReadWrite) {
    SharedMemoryBank memory;

    // Test SIMD read/write
    size_t base_address = 0;
    std::array<size_t, 4> thread_ids = {0, 1, 2, 3};
    std::array<float, 4> write_values = {1.0f, 2.0f, 3.0f, 4.0f};
    std::array<size_t, 4> strides = {0, sizeof(float), 2 * sizeof(float), 3 * sizeof(float)};

    memory.simd_write(base_address, write_values, thread_ids, strides);
    auto read_values = memory.simd_read<float, 4>(base_address, thread_ids, strides);

    for (size_t i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(read_values[i], write_values[i]);
    }
}

TEST(SharedMemoryBankTest, BankConflictAnalysis) {
    SharedMemoryBank memory;

    // Create accesses that cause bank conflicts
    std::vector<BankAccessInfo> accesses;

    // 4 threads accessing same bank (bank 0)
    for (size_t i = 0; i < 4; ++i) {
        accesses.emplace_back(0, i, true, i * 32, 4);
    }

    // 2 threads accessing bank 1
    for (size_t i = 0; i < 2; ++i) {
        accesses.emplace_back(1, i + 4, true, 32 + i * 32, 4);
    }

    auto conflicts = memory.analyze_conflicts(accesses);

    // Should have 2 conflicts: 4-way and 2-way
    EXPECT_EQ(conflicts.size(), 2);

    // Check conflict types
    bool found_4way = false;
    bool found_2way = false;
    for (const auto& conflict : conflicts) {
        if (conflict.type == BankConflictType::CONFLICT_4WAY) {
            found_4way = true;
            EXPECT_EQ(conflict.bank_index, 0);
            EXPECT_EQ(conflict.thread_ids.size(), 4);
        } else if (conflict.type == BankConflictType::CONFLICT_2WAY) {
            found_2way = true;
            EXPECT_EQ(conflict.bank_index, 1);
            EXPECT_EQ(conflict.thread_ids.size(), 2);
        }
    }

    EXPECT_TRUE(found_4way);
    EXPECT_TRUE(found_2way);
}

TEST(SharedMemoryBankTest, PerformanceStats) {
    SharedMemoryBank memory;

    // Perform some operations
    memory.write<float>(0, 1.0f, 0);
    memory.read<float>(32, 1);
    memory.write<float>(64, 2.0f, 2);
    memory.read<float>(96, 3);

    auto stats = memory.get_stats();

    EXPECT_EQ(stats.total_accesses, 4);
    EXPECT_EQ(stats.read_accesses, 2);
    EXPECT_EQ(stats.write_accesses, 2);
    EXPECT_GT(stats.total_cycles, 0);

    // Reset stats
    memory.reset_stats();
    stats = memory.get_stats();

    EXPECT_EQ(stats.total_accesses, 0);
    EXPECT_EQ(stats.read_accesses, 0);
    EXPECT_EQ(stats.write_accesses, 0);
    EXPECT_EQ(stats.total_cycles, 0);
}

TEST(SIMD32RegisterFileTest, BasicConstruction) {
    SIMD32RegisterFileConfig config;
    config.registers_per_lane = 128; // Reduced for testing

    SIMD32RegisterFile reg_file(config);

    EXPECT_EQ(reg_file.get_config().num_lanes, 32);
    EXPECT_EQ(reg_file.get_config().registers_per_lane, 128);
    EXPECT_EQ(reg_file.get_config().data_type, core::DataType::FP32);
}

TEST(SIMD32RegisterFileTest, ReadWriteBasic) {
    SIMD32RegisterFile reg_file;

    // Test basic read/write
    size_t lane = 0;
    size_t reg_index = 0;
    float write_value = 3.14159f;

    reg_file.write(lane, reg_index, write_value);
    float read_value = reg_file.read<float>(lane, reg_index);

    EXPECT_FLOAT_EQ(read_value, write_value);

    // Test different register
    reg_index = 10;
    write_value = 2.71828f;
    reg_file.write(lane, reg_index, write_value);
    read_value = reg_file.read<float>(lane, reg_index);

    EXPECT_FLOAT_EQ(read_value, write_value);
}

TEST(SIMD32RegisterFileTest, SIMDReadWrite) {
    SIMD32RegisterFile reg_file;

    // Test SIMD read/write
    size_t reg_index = 0;
    std::array<float, 32> write_values;

    // Fill with unique values
    for (size_t i = 0; i < 32; ++i) {
        write_values[i] = static_cast<float>(i);
    }

    reg_file.simd_write(reg_index, write_values);
    auto read_values = reg_file.simd_read<float>(reg_index);

    for (size_t i = 0; i < 32; ++i) {
        EXPECT_FLOAT_EQ(read_values[i], write_values[i]);
    }
}

TEST(SIMD32RegisterFileTest, Broadcast) {
    SIMD32RegisterFile reg_file;

    // Test broadcast
    size_t reg_index = 5;
    float broadcast_value = 42.0f;

    reg_file.broadcast(reg_index, broadcast_value);
    auto read_values = reg_file.simd_read<float>(reg_index);

    for (size_t i = 0; i < 32; ++i) {
        EXPECT_FLOAT_EQ(read_values[i], broadcast_value);
    }
}

TEST(SIMD32RegisterFileTest, PerformanceStats) {
    SIMD32RegisterFile reg_file;

    // Perform some operations
    reg_file.write<float>(0, 0, 1.0f);
    reg_file.read<float>(1, 0);
    auto values = reg_file.simd_read<float>(2);
    // Verify we read something (values should be initialized to 0)
    EXPECT_EQ(values[0], 0.0f);
    reg_file.broadcast<float>(3, 2.0f);

    auto stats = reg_file.get_stats();

    EXPECT_GT(stats.read_operations, 0);
    EXPECT_GT(stats.write_operations, 0);
    EXPECT_GT(stats.simd_operations, 0);
    EXPECT_GT(stats.total_cycles, 0);

    // Reset stats
    reg_file.reset_stats();
    stats = reg_file.get_stats();

    EXPECT_EQ(stats.read_operations, 0);
    EXPECT_EQ(stats.write_operations, 0);
    EXPECT_EQ(stats.simd_operations, 0);
    EXPECT_EQ(stats.total_cycles, 0);
}

TEST(MemoryAccessPatternTest, GenerateAddressesRowMajor) {
    MatrixAccessPattern pattern;
    pattern.rows = 4;
    pattern.cols = 4;
    pattern.layout = core::DataLayout::ROW_MAJOR;
    pattern.data_type = core::DataType::FP32;
    pattern.base_address = 0;

    auto addresses = MemoryAccessPattern::generate_addresses(pattern, 0);

    // Thread 0 should get first row (4 elements)
    EXPECT_EQ(addresses.size(), 4);

    // Check addresses are contiguous
    for (size_t i = 0; i < addresses.size() - 1; ++i) {
        EXPECT_EQ(addresses[i + 1] - addresses[i], 4); // FP32 = 4 bytes
    }
}

TEST(MemoryAccessPatternTest, GenerateAddressesColumnMajor) {
    MatrixAccessPattern pattern;
    pattern.rows = 4;
    pattern.cols = 4;
    pattern.layout = core::DataLayout::COLUMN_MAJOR;
    pattern.data_type = core::DataType::FP32;
    pattern.base_address = 0;

    auto addresses = MemoryAccessPattern::generate_addresses(pattern, 0);

    // Thread 0 should get first column (4 elements)
    EXPECT_EQ(addresses.size(), 4);

    // Check addresses are contiguous within a column
    // For column-major, elements in same column are contiguous in memory
    size_t element_size = 4; // FP32 = 4 bytes
    for (size_t i = 0; i < addresses.size() - 1; ++i) {
        EXPECT_EQ(addresses[i + 1] - addresses[i], element_size);
    }
}

TEST(MemoryAccessPatternTest, AnalyzeConflicts) {
    SharedMemoryBank memory;
    MatrixAccessPattern pattern;
    pattern.rows = 16;
    pattern.cols = 16;
    pattern.layout = core::DataLayout::ROW_MAJOR;
    pattern.data_type = core::DataType::FP32;
    pattern.base_address = 0;

    auto analysis = MemoryAccessPattern::analyze_conflicts(pattern, memory);

    EXPECT_GT(analysis.total_accesses, 0);
    EXPECT_GE(analysis.conflict_rate, 0.0);
    EXPECT_LE(analysis.conflict_rate, 1.0);
}

TEST(MemoryAccessPatternTest, SuggestOptimalLayout) {
    SharedMemoryBank memory;

    // Tall matrix -> column-major
    MatrixAccessPattern tall_pattern;
    tall_pattern.rows = 16;
    tall_pattern.cols = 4;
    tall_pattern.data_type = core::DataType::FP32;

    auto tall_layout = MemoryAccessPattern::suggest_optimal_layout(tall_pattern, memory);
    EXPECT_EQ(tall_layout, core::DataLayout::COLUMN_MAJOR);

    // Wide matrix -> row-major
    MatrixAccessPattern wide_pattern;
    wide_pattern.rows = 4;
    wide_pattern.cols = 16;
    wide_pattern.data_type = core::DataType::FP32;

    auto wide_layout = MemoryAccessPattern::suggest_optimal_layout(wide_pattern, memory);
    EXPECT_EQ(wide_layout, core::DataLayout::ROW_MAJOR);
}

TEST(MemoryAccessPatternTest, PredictPerformance) {
    SharedMemoryBank memory;
    MatrixAccessPattern pattern;
    pattern.rows = 8;
    pattern.cols = 8;
    pattern.layout = core::DataLayout::ROW_MAJOR;
    pattern.data_type = core::DataType::FP32;
    pattern.base_address = 0;

    auto prediction = MemoryAccessPattern::predict_performance(pattern, memory);

    EXPECT_GT(prediction.estimated_cycles, 0);
    EXPECT_GE(prediction.memory_bandwidth_utilization, 0.0);
    EXPECT_LE(prediction.memory_bandwidth_utilization, 1.0);
    EXPECT_GT(prediction.total_memory_accesses, 0);
}

TEST(MemoryAccessPatternTest, GetElementSize) {
    EXPECT_EQ(MemoryAccessPattern::get_element_size(core::DataType::FP16), 2);
    EXPECT_EQ(MemoryAccessPattern::get_element_size(core::DataType::BF16), 2);
    EXPECT_EQ(MemoryAccessPattern::get_element_size(core::DataType::FP32), 4);
    EXPECT_EQ(MemoryAccessPattern::get_element_size(core::DataType::INT8), 1);
    EXPECT_EQ(MemoryAccessPattern::get_element_size(core::DataType::INT4), 1);
}

} // namespace arch_explore::memory