// include/arch_explore/memory/register_file.hpp
#ifndef ARCH_EXPLORE_MEMORY_REGISTER_FILE_HPP
#define ARCH_EXPLORE_MEMORY_REGISTER_FILE_HPP

#include <cstdint>
#include <cstddef>
#include <vector>
#include <array>
#include <string>
#include <memory>
#include "arch_explore/core/types.hpp"
#include "arch_explore/core/constants.hpp"

namespace arch_explore::memory {

// Forward declaration
class SharedMemoryBank;

// SIMD32 register file configuration
struct SIMD32RegisterFileConfig {
    size_t num_lanes = core::SIMD32_LANES;      // 32 lanes
    size_t registers_per_lane = 256;            // Typical GPU register count
    core::DataType data_type = core::DataType::FP32;  // Default data type
    size_t read_latency_cycles = core::REGISTER_FILE_LATENCY_CYCLES;  // 1 cycle
    size_t write_latency_cycles = core::REGISTER_FILE_LATENCY_CYCLES; // 1 cycle

    bool validate() const {
        return num_lanes > 0 &&
               registers_per_lane > 0 &&
               read_latency_cycles > 0 &&
               write_latency_cycles > 0;
    }
};

// Performance statistics
struct RegisterFileStats {
    size_t read_operations = 0;
    size_t write_operations = 0;
    size_t simd_operations = 0;
    size_t load_operations = 0;
    size_t store_operations = 0;
    size_t total_cycles = 0;

    double operation_rate() const {
        if (total_cycles == 0) return 0.0;
        return static_cast<double>(read_operations + write_operations) / total_cycles;
    }

    void reset() {
        read_operations = 0;
        write_operations = 0;
        simd_operations = 0;
        load_operations = 0;
        store_operations = 0;
        total_cycles = 0;
    }
};

/**
 * @brief SIMD32 register file model for cycle-accurate simulation
 *
 * Models 32-lane register file with per-lane register sets.
 * Supports SIMD-wide operations and data movement to/from shared memory.
 */
class SIMD32RegisterFile {
public:
    /**
     * @brief Construct a new SIMD32RegisterFile object
     * @param config Configuration for the register file
     * @param shared_memory Shared memory bank for data movement
     */
    explicit SIMD32RegisterFile(
        const SIMD32RegisterFileConfig& config = SIMD32RegisterFileConfig(),
        std::shared_ptr<SharedMemoryBank> shared_memory = nullptr
    );

    // Disable copying
    SIMD32RegisterFile(const SIMD32RegisterFile&) = delete;
    SIMD32RegisterFile& operator=(const SIMD32RegisterFile&) = delete;

    /**
     * @brief Read a value from a register
     * @tparam T Type of value to read
     * @param lane Lane index (0-31)
     * @param reg_index Register index
     * @return T Read value
     */
    template<typename T>
    T read(size_t lane, size_t reg_index);

    /**
     * @brief Write a value to a register
     * @tparam T Type of value to write
     * @param lane Lane index (0-31)
     * @param reg_index Register index
     * @param value Value to write
     */
    template<typename T>
    void write(size_t lane, size_t reg_index, T value);

    /**
     * @brief SIMD-wide read from all lanes
     * @tparam T Type of value to read
     * @param reg_index Register index
     * @return std::array<T, 32> Array of values from all lanes
     */
    template<typename T>
    std::array<T, 32> simd_read(size_t reg_index);

    /**
     * @brief SIMD-wide write to all lanes
     * @tparam T Type of value to write
     * @param reg_index Register index
     * @param values Array of values for all lanes
     */
    template<typename T>
    void simd_write(size_t reg_index, const std::array<T, 32>& values);

    /**
     * @brief Broadcast a value to all lanes
     * @tparam T Type of value to broadcast
     * @param reg_index Register index
     * @param value Value to broadcast
     */
    template<typename T>
    void broadcast(size_t reg_index, T value);

    /**
     * @brief Load data from shared memory to register file
     * @tparam T Type of data to load
     * @param reg_index Starting register index
     * @param memory_base_addr Base address in shared memory
     * @param addresses Array of addresses for each lane (32 addresses)
     * @param data_type Data type for the operation
     * @param layout Data layout (row-major, column-major, etc.)
     */
    template<typename T>
    void load_from_memory(size_t reg_index,
                         size_t memory_base_addr,
                         const std::array<size_t, 32>& addresses,
                         core::DataType data_type,
                         core::DataLayout layout);

    /**
     * @brief Store data from register file to shared memory
     * @tparam T Type of data to store
     * @param reg_index Starting register index
     * @param memory_base_addr Base address in shared memory
     * @param addresses Array of addresses for each lane (32 addresses)
     * @param data_type Data type for the operation
     * @param layout Data layout (row-major, column-major, etc.)
     */
    template<typename T>
    void store_to_memory(size_t reg_index,
                        size_t memory_base_addr,
                        const std::array<size_t, 32>& addresses,
                        core::DataType data_type,
                        core::DataLayout layout);

    /**
     * @brief Get operand A for tensor core (matrix A)
     * @tparam T Type of data
     * @param reg_index Register index
     * @return std::array<T, 32> Data for all 32 lanes
     */
    template<typename T>
    std::array<T, 32> get_operand_a(size_t reg_index);

    /**
     * @brief Get operand B for tensor core (matrix B)
     * @tparam T Type of data
     * @param reg_index Register index
     * @return std::array<T, 32> Data for all 32 lanes
     */
    template<typename T>
    std::array<T, 32> get_operand_b(size_t reg_index);

    /**
     * @brief Get operand C for tensor core (accumulator matrix)
     * @tparam T Type of data
     * @param reg_index Register index
     * @return std::array<T, 32> Data for all 32 lanes
     */
    template<typename T>
    std::array<T, 32> get_operand_c(size_t reg_index);

    /**
     * @brief Set result D from tensor core (result matrix)
     * @tparam T Type of data
     * @param reg_index Register index
     * @param values Result values for all 32 lanes
     */
    template<typename T>
    void set_result_d(size_t reg_index, const std::array<T, 32>& values);

    /**
     * @brief Get performance statistics
     * @return RegisterFileStats Current statistics
     */
    RegisterFileStats get_stats() const;

    /**
     * @brief Reset performance statistics
     */
    void reset_stats();

    /**
     * @brief Get configuration
     * @return SIMD32RegisterFileConfig Current configuration
     */
    SIMD32RegisterFileConfig get_config() const { return config_; }

    /**
     * @brief Get current cycle count
     * @return size_t Current simulation cycle
     */
    size_t get_current_cycle() const { return current_cycle_; }

    /**
     * @brief Set shared memory reference for data movement
     * @param shared_memory Shared memory bank
     */
    void set_shared_memory(std::shared_ptr<SharedMemoryBank> shared_memory);

    /**
     * @brief Get shared memory reference
     * @return std::shared_ptr<SharedMemoryBank> Shared memory reference
     */
    std::shared_ptr<SharedMemoryBank> get_shared_memory() const { return shared_memory_; }

    /**
     * @brief Advance simulation by one cycle
     */
    void advance_cycle();

private:
    // Register storage: lanes x registers
    std::vector<std::vector<uint8_t>> registers_;

    // Configuration
    SIMD32RegisterFileConfig config_;

    // Shared memory for data movement
    std::shared_ptr<SharedMemoryBank> shared_memory_;

    // Performance statistics
    mutable RegisterFileStats stats_;

    // Simulation state
    size_t current_cycle_ = 0;

    // Calculate storage size for a register based on data type
    size_t get_register_size() const;
};

// Explicit template instantiations
extern template float SIMD32RegisterFile::read<float>(size_t, size_t);
extern template void SIMD32RegisterFile::write<float>(size_t, size_t, float);
extern template std::array<float, 32> SIMD32RegisterFile::simd_read<float>(size_t);
extern template void SIMD32RegisterFile::simd_write<float>(size_t, const std::array<float, 32>&);
extern template void SIMD32RegisterFile::broadcast<float>(size_t, float);

extern template uint16_t SIMD32RegisterFile::read<uint16_t>(size_t, size_t);
extern template void SIMD32RegisterFile::write<uint16_t>(size_t, size_t, uint16_t);
extern template std::array<uint16_t, 32> SIMD32RegisterFile::simd_read<uint16_t>(size_t);
extern template void SIMD32RegisterFile::simd_write<uint16_t>(size_t, const std::array<uint16_t, 32>&);
extern template void SIMD32RegisterFile::broadcast<uint16_t>(size_t, uint16_t);

extern template int8_t SIMD32RegisterFile::read<int8_t>(size_t, size_t);
extern template void SIMD32RegisterFile::write<int8_t>(size_t, size_t, int8_t);
extern template std::array<int8_t, 32> SIMD32RegisterFile::simd_read<int8_t>(size_t);
extern template void SIMD32RegisterFile::simd_write<int8_t>(size_t, const std::array<int8_t, 32>&);
extern template void SIMD32RegisterFile::broadcast<int8_t>(size_t, int8_t);

// New template instantiations for data movement
extern template void SIMD32RegisterFile::load_from_memory<float>(size_t, size_t, const std::array<size_t, 32>&, core::DataType, core::DataLayout);
extern template void SIMD32RegisterFile::store_to_memory<float>(size_t, size_t, const std::array<size_t, 32>&, core::DataType, core::DataLayout);
extern template std::array<float, 32> SIMD32RegisterFile::get_operand_a<float>(size_t);
extern template std::array<float, 32> SIMD32RegisterFile::get_operand_b<float>(size_t);
extern template std::array<float, 32> SIMD32RegisterFile::get_operand_c<float>(size_t);
extern template void SIMD32RegisterFile::set_result_d<float>(size_t, const std::array<float, 32>&);

extern template void SIMD32RegisterFile::load_from_memory<uint16_t>(size_t, size_t, const std::array<size_t, 32>&, core::DataType, core::DataLayout);
extern template void SIMD32RegisterFile::store_to_memory<uint16_t>(size_t, size_t, const std::array<size_t, 32>&, core::DataType, core::DataLayout);
extern template std::array<uint16_t, 32> SIMD32RegisterFile::get_operand_a<uint16_t>(size_t);
extern template std::array<uint16_t, 32> SIMD32RegisterFile::get_operand_b<uint16_t>(size_t);
extern template std::array<uint16_t, 32> SIMD32RegisterFile::get_operand_c<uint16_t>(size_t);
extern template void SIMD32RegisterFile::set_result_d<uint16_t>(size_t, const std::array<uint16_t, 32>&);

} // namespace arch_explore::memory

#endif // ARCH_EXPLORE_MEMORY_REGISTER_FILE_HPP