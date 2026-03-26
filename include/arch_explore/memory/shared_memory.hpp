// include/arch_explore/memory/shared_memory.hpp
#ifndef ARCH_EXPLORE_MEMORY_SHARED_MEMORY_HPP
#define ARCH_EXPLORE_MEMORY_SHARED_MEMORY_HPP

#include <cstdint>
#include <cstddef>
#include <cstring>
#include <vector>
#include <array>
#include <mutex>
#include <string>
#include <stdexcept>
#include "arch_explore/core/types.hpp"
#include "arch_explore/core/constants.hpp"

namespace arch_explore::memory {

// Swizzling modes for bank conflict avoidance
enum class SwizzleMode {
    NONE,           // No swizzling
    XOR,            // XOR-based swizzling
    PERMUTATION,    // Permutation-based swizzling
    TENSOR_CORE     // Tensor core optimized swizzling
};

// Bank conflict types
enum class BankConflictType {
    NONE,           // No conflict
    CONFLICT_2WAY,  // 2 threads access same bank
    CONFLICT_4WAY,  // 4 threads access same bank
    CONFLICT_8WAY,  // 8 threads access same bank
    SERIALIZED      // Requires serialized access
};

// Bank access information for conflict analysis
struct BankAccessInfo {
    size_t bank_index;      // Bank index (0-3)
    size_t thread_id;       // Thread ID making the access
    bool is_read;           // True for read, false for write
    size_t address;         // Memory address
    size_t access_size;     // Size of access in bytes

    BankAccessInfo(size_t bank, size_t tid, bool read, size_t addr, size_t size)
        : bank_index(bank), thread_id(tid), is_read(read), address(addr), access_size(size) {}
};

// Bank conflict analysis result
struct BankConflict {
    BankConflictType type;          // Type of conflict
    size_t bank_index;              // Bank with conflict
    std::vector<size_t> thread_ids; // Threads involved in conflict
    size_t serialization_cycles;    // Additional cycles needed

    BankConflict(BankConflictType t, size_t bank,
                 const std::vector<size_t>& threads, size_t cycles = 0)
        : type(t), bank_index(bank), thread_ids(threads), serialization_cycles(cycles) {}
};

// Performance statistics
struct SharedMemoryStats {
    size_t total_accesses = 0;
    size_t read_accesses = 0;
    size_t write_accesses = 0;
    size_t conflict_2way = 0;
    size_t conflict_4way = 0;
    size_t conflict_8way = 0;
    size_t serialized_cycles = 0;
    size_t total_cycles = 0;

    // Calculated metrics
    double conflict_rate() const {
        if (total_accesses == 0) return 0.0;
        return static_cast<double>(conflict_2way + conflict_4way + conflict_8way)
               / total_accesses;
    }

    double bank_utilization() const {
        if (total_cycles == 0) return 0.0;
        return static_cast<double>(total_accesses) / (4 * total_cycles);
    }

    void reset() {
        total_accesses = 0;
        read_accesses = 0;
        write_accesses = 0;
        conflict_2way = 0;
        conflict_4way = 0;
        conflict_8way = 0;
        serialized_cycles = 0;
        total_cycles = 0;
    }
};

// Shared memory bank configuration
struct SharedMemoryConfig {
    size_t num_banks = core::SHARED_MEMORY_BANKS;      // 4 banks
    size_t bank_width_bits = core::BANK_WIDTH_BITS;    // 256 bits
    size_t bank_width_bytes = core::BANK_WIDTH_BYTES;  // 32 bytes
    size_t total_size_bytes = 65536;                   // 64KB typical shared memory
    SwizzleMode swizzle_mode = SwizzleMode::XOR;       // Default swizzling
    size_t read_latency_cycles = core::SHARED_MEMORY_LATENCY_CYCLES;  // 2 cycles
    size_t write_latency_cycles = core::SHARED_MEMORY_LATENCY_CYCLES; // 2 cycles

    // Validation
    bool validate() const {
        return num_banks > 0 &&
               bank_width_bits > 0 &&
               bank_width_bytes == bank_width_bits / 8 &&
               total_size_bytes >= bank_width_bytes;
    }
};

/**
 * @brief Shared memory bank model for cycle-accurate simulation
 *
 * Models 4-bank shared memory with 256-bit width per bank.
 * Supports bank conflict detection, swizzling, and performance statistics.
 */
class SharedMemoryBank {
public:
    /**
     * @brief Construct a new SharedMemoryBank object
     * @param config Configuration for the shared memory
     */
    explicit SharedMemoryBank(const SharedMemoryConfig& config = SharedMemoryConfig());

    // Disable copying
    SharedMemoryBank(const SharedMemoryBank&) = delete;
    SharedMemoryBank& operator=(const SharedMemoryBank&) = delete;

    /**
     * @brief Read a value from shared memory
     * @tparam T Type of value to read
     * @param address Memory address
     * @param thread_id Thread ID making the access
     * @return T Read value
     */
    template<typename T>
    T read(size_t address, size_t thread_id);

    /**
     * @brief Write a value to shared memory
     * @tparam T Type of value to write
     * @param address Memory address
     * @param value Value to write
     * @param thread_id Thread ID making the access
     */
    template<typename T>
    void write(size_t address, T value, size_t thread_id);

    /**
     * @brief SIMD read operation for multiple threads
     * @tparam T Type of value to read
     * @tparam N Number of threads
     * @param base_address Base memory address
     * @param thread_ids Array of thread IDs
     * @param strides Optional address strides per thread
     * @return std::array<T, N> Array of read values
     */
    template<typename T, size_t N>
    std::array<T, N> simd_read(size_t base_address,
                               const std::array<size_t, N>& thread_ids,
                               const std::array<size_t, N>& strides = {});

    /**
     * @brief SIMD write operation for multiple threads
     * @tparam T Type of value to write
     * @tparam N Number of threads
     * @param base_address Base memory address
     * @param values Array of values to write
     * @param thread_ids Array of thread IDs
     * @param strides Optional address strides per thread
     */
    template<typename T, size_t N>
    void simd_write(size_t base_address,
                    const std::array<T, N>& values,
                    const std::array<size_t, N>& thread_ids,
                    const std::array<size_t, N>& strides = {});

    /**
     * @brief Analyze bank conflicts for a set of accesses
     * @param accesses Vector of bank access information
     * @return std::vector<BankConflict> List of detected conflicts
     */
    std::vector<BankConflict> analyze_conflicts(
        const std::vector<BankAccessInfo>& accesses) const;

    /**
     * @brief Calculate bank index for a given address and thread
     * @param address Memory address
     * @param thread_id Thread ID
     * @return size_t Bank index (0-3)
     */
    size_t calculate_bank_index(size_t address, size_t thread_id) const;

    /**
     * @brief Get performance statistics
     * @return SharedMemoryStats Current statistics
     */
    SharedMemoryStats get_stats() const;

    /**
     * @brief Reset performance statistics
     */
    void reset_stats();

    /**
     * @brief Get configuration
     * @return SharedMemoryConfig Current configuration
     */
    SharedMemoryConfig get_config() const { return config_; }

    /**
     * @brief Set swizzling mode
     * @param mode New swizzling mode
     */
    void set_swizzle_mode(SwizzleMode mode) { config_.swizzle_mode = mode; }

    /**
     * @brief Get current cycle count
     * @return size_t Current simulation cycle
     */
    size_t get_current_cycle() const { return current_cycle_; }

    /**
     * @brief Advance simulation by one cycle
     */
    void advance_cycle();

    /**
     * @brief Get string representation of swizzle mode
     * @param mode Swizzle mode
     * @return std::string String representation
     */
    static std::string swizzle_mode_to_string(SwizzleMode mode);

    /**
     * @brief Get string representation of conflict type
     * @param type Conflict type
     * @return std::string String representation
     */
    static std::string conflict_type_to_string(BankConflictType type);

private:
    // Apply swizzling to bank index
    size_t apply_swizzle(size_t raw_bank, size_t thread_id) const;

    // Tensor core specific swizzling
    size_t tensor_core_swizzle(size_t raw_bank, size_t thread_id) const;

    // Check address alignment
    bool check_alignment(size_t address, size_t size) const;

    // Update statistics for an access
    void record_access(bool is_read, size_t bank_index,
                       const std::vector<BankConflict>& conflicts);

    // Bank storage
    std::vector<std::vector<uint8_t>> banks_;

    // Configuration
    SharedMemoryConfig config_;

    // Performance statistics
    mutable SharedMemoryStats stats_;

    // Thread safety
    mutable std::mutex mutex_;

    // Simulation state
    size_t current_cycle_ = 0;

    // Permutation table for permutation swizzling
    static constexpr std::array<std::array<size_t, 4>, 4> permutation_table_ = {{
        {0, 1, 2, 3},  // Thread 0
        {1, 2, 3, 0},  // Thread 1
        {2, 3, 0, 1},  // Thread 2
        {3, 0, 1, 2}   // Thread 3
    }};
};

// Template method implementations (included in header for compilation)
template<typename T>
T SharedMemoryBank::read(size_t address, size_t thread_id) {
    std::lock_guard<std::mutex> lock(mutex_);

    // Check alignment
    if (!check_alignment(address, sizeof(T))) {
        throw std::runtime_error("Unaligned memory access");
    }

    // Calculate bank index
    size_t bank_index = calculate_bank_index(address, thread_id);

    // Calculate offset within bank
    size_t bank_offset = address % config_.bank_width_bytes;

    // Read from bank
    const auto& bank = banks_[bank_index];
    T value;
    std::memcpy(&value, &bank[bank_offset], sizeof(T));

    // Record access and analyze conflicts (single access has no conflict)
    std::vector<BankAccessInfo> accesses;
    accesses.emplace_back(bank_index, thread_id, true, address, sizeof(T));
    auto conflicts = analyze_conflicts(accesses);
    record_access(true, bank_index, conflicts);

    // Advance cycles based on latency
    current_cycle_ += config_.read_latency_cycles;

    return value;
}

template<typename T>
void SharedMemoryBank::write(size_t address, T value, size_t thread_id) {
    std::lock_guard<std::mutex> lock(mutex_);

    // Check alignment
    if (!check_alignment(address, sizeof(T))) {
        throw std::runtime_error("Unaligned memory access");
    }

    // Calculate bank index
    size_t bank_index = calculate_bank_index(address, thread_id);

    // Calculate offset within bank
    size_t bank_offset = address % config_.bank_width_bytes;

    // Write to bank
    auto& bank = banks_[bank_index];
    std::memcpy(&bank[bank_offset], &value, sizeof(T));

    // Record access and analyze conflicts (single access has no conflict)
    std::vector<BankAccessInfo> accesses;
    accesses.emplace_back(bank_index, thread_id, false, address, sizeof(T));
    auto conflicts = analyze_conflicts(accesses);
    record_access(false, bank_index, conflicts);

    // Advance cycles based on latency
    current_cycle_ += config_.write_latency_cycles;
}

template<typename T, size_t N>
std::array<T, N> SharedMemoryBank::simd_read(
    size_t base_address,
    const std::array<size_t, N>& thread_ids,
    const std::array<size_t, N>& strides) {

    std::lock_guard<std::mutex> lock(mutex_);
    std::array<T, N> results;
    std::vector<BankAccessInfo> accesses;

    // Perform all reads
    for (size_t i = 0; i < N; ++i) {
        size_t address = base_address + (strides.empty() ? 0 : strides[i]);

        // Check alignment
        if (!check_alignment(address, sizeof(T))) {
            throw std::runtime_error("Unaligned memory access");
        }

        // Calculate bank index
        size_t bank_index = calculate_bank_index(address, thread_ids[i]);

        // Calculate offset within bank
        size_t bank_offset = address % config_.bank_width_bytes;

        // Read from bank
        const auto& bank = banks_[bank_index];
        std::memcpy(&results[i], &bank[bank_offset], sizeof(T));

        // Record access for conflict analysis
        accesses.emplace_back(bank_index, thread_ids[i], true, address, sizeof(T));
    }

    // Analyze conflicts
    auto conflicts = analyze_conflicts(accesses);

    // Record statistics for each access
    for (const auto& access : accesses) {
        // Find conflicts for this bank
        std::vector<BankConflict> bank_conflicts;
        for (const auto& conflict : conflicts) {
            if (conflict.bank_index == access.bank_index) {
                bank_conflicts.push_back(conflict);
            }
        }
        record_access(true, access.bank_index, bank_conflicts);
    }

    // Advance cycles based on latency and conflicts
    size_t max_serialization = 0;
    for (const auto& conflict : conflicts) {
        max_serialization = std::max(max_serialization, conflict.serialization_cycles);
    }
    current_cycle_ += config_.read_latency_cycles + max_serialization;

    return results;
}

template<typename T, size_t N>
void SharedMemoryBank::simd_write(
    size_t base_address,
    const std::array<T, N>& values,
    const std::array<size_t, N>& thread_ids,
    const std::array<size_t, N>& strides) {

    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<BankAccessInfo> accesses;

    // Perform all writes
    for (size_t i = 0; i < N; ++i) {
        size_t address = base_address + (strides.empty() ? 0 : strides[i]);

        // Check alignment
        if (!check_alignment(address, sizeof(T))) {
            throw std::runtime_error("Unaligned memory access");
        }

        // Calculate bank index
        size_t bank_index = calculate_bank_index(address, thread_ids[i]);

        // Calculate offset within bank
        size_t bank_offset = address % config_.bank_width_bytes;

        // Write to bank
        auto& bank = banks_[bank_index];
        std::memcpy(&bank[bank_offset], &values[i], sizeof(T));

        // Record access for conflict analysis
        accesses.emplace_back(bank_index, thread_ids[i], false, address, sizeof(T));
    }

    // Analyze conflicts
    auto conflicts = analyze_conflicts(accesses);

    // Record statistics for each access
    for (const auto& access : accesses) {
        // Find conflicts for this bank
        std::vector<BankConflict> bank_conflicts;
        for (const auto& conflict : conflicts) {
            if (conflict.bank_index == access.bank_index) {
                bank_conflicts.push_back(conflict);
            }
        }
        record_access(false, access.bank_index, bank_conflicts);
    }

    // Advance cycles based on latency and conflicts
    size_t max_serialization = 0;
    for (const auto& conflict : conflicts) {
        max_serialization = std::max(max_serialization, conflict.serialization_cycles);
    }
    current_cycle_ += config_.write_latency_cycles + max_serialization;
}

} // namespace arch_explore::memory

#endif // ARCH_EXPLORE_MEMORY_SHARED_MEMORY_HPP