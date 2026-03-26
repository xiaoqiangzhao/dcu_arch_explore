// src/memory/shared_memory.cpp
#include "arch_explore/memory/shared_memory.hpp"
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

namespace arch_explore::memory {

// Constructor
SharedMemoryBank::SharedMemoryBank(const SharedMemoryConfig& config)
    : config_(config) {

    if (!config_.validate()) {
        throw std::invalid_argument("Invalid shared memory configuration");
    }

    // Initialize banks
    size_t bank_size = config_.total_size_bytes / config_.num_banks;
    banks_.resize(config_.num_banks);
    for (auto& bank : banks_) {
        bank.resize(bank_size, 0);
    }

    // Initialize statistics
    stats_.reset();
}

// Analyze bank conflicts
std::vector<BankConflict> SharedMemoryBank::analyze_conflicts(
    const std::vector<BankAccessInfo>& accesses) const {

    std::vector<BankConflict> conflicts;

    // Group accesses by bank
    std::unordered_map<size_t, std::vector<size_t>> bank_to_threads;
    for (const auto& access : accesses) {
        bank_to_threads[access.bank_index].push_back(access.thread_id);
    }

    // Analyze each bank
    for (const auto& [bank_index, thread_ids] : bank_to_threads) {
        size_t access_count = thread_ids.size();

        if (access_count == 1) {
            // No conflict
            continue;
        }

        // Determine conflict type
        BankConflictType type = BankConflictType::NONE;
        size_t serialization_cycles = 0;

        if (access_count >= 8) {
            type = BankConflictType::CONFLICT_8WAY;
            // 8-way conflict: serialized in groups of 8
            serialization_cycles = (access_count / 8) * config_.read_latency_cycles;
        } else if (access_count >= 4) {
            type = BankConflictType::CONFLICT_4WAY;
            // 4-way conflict: serialized in groups of 4
            serialization_cycles = (access_count / 4) * config_.read_latency_cycles;
        } else if (access_count >= 2) {
            type = BankConflictType::CONFLICT_2WAY;
            // 2-way conflict: serialized in groups of 2
            serialization_cycles = (access_count / 2) * config_.read_latency_cycles;
        }

        if (type != BankConflictType::NONE) {
            conflicts.emplace_back(type, bank_index, thread_ids, serialization_cycles);
        }
    }

    return conflicts;
}

// Calculate bank index
size_t SharedMemoryBank::calculate_bank_index(size_t address, size_t thread_id) const {
    // Basic bank calculation: address / bank_width_bytes
    size_t raw_bank = (address / config_.bank_width_bytes) % config_.num_banks;

    // Apply swizzling
    return apply_swizzle(raw_bank, thread_id);
}

// Apply swizzling
size_t SharedMemoryBank::apply_swizzle(size_t raw_bank, size_t thread_id) const {
    switch (config_.swizzle_mode) {
        case SwizzleMode::NONE:
            return raw_bank;

        case SwizzleMode::XOR:
            // XOR with thread_id modulo num_banks
            return raw_bank ^ (thread_id % config_.num_banks);

        case SwizzleMode::PERMUTATION:
            // Use permutation table
            if (thread_id < permutation_table_.size() &&
                raw_bank < permutation_table_[0].size()) {
                return permutation_table_[thread_id % permutation_table_.size()][raw_bank];
            }
            return raw_bank;

        case SwizzleMode::TENSOR_CORE:
            return tensor_core_swizzle(raw_bank, thread_id);

        default:
            return raw_bank;
    }
}

// Tensor core specific swizzling
size_t SharedMemoryBank::tensor_core_swizzle(size_t raw_bank, size_t thread_id) const {
    // Tensor core optimized swizzling for 16x16 matrices
    // This is a simplified version - real implementation would be more complex
    if (config_.num_banks == 4) {
        // For 4 banks, use XOR with modified pattern
        size_t lane_id = thread_id % 32;
        (void)thread_id; // Mark thread_id as used (we use lane_id)

        // Different patterns for different warp positions
        if (lane_id < 16) {
            // First half of warp
            return (raw_bank + lane_id) % config_.num_banks;
        } else {
            // Second half of warp
            return (raw_bank + lane_id + 1) % config_.num_banks;
        }
    }

    return raw_bank;
}

// Check address alignment
bool SharedMemoryBank::check_alignment(size_t address, size_t size) const {
    // Check if address is aligned to access size
    if (address % size != 0) {
        return false;
    }

    // Check if address is within bank boundaries
    size_t bank_offset = address % config_.bank_width_bytes;

    // Check if access crosses bank boundary
    if (bank_offset + size > config_.bank_width_bytes) {
        return false;
    }

    return true;
}

// Update statistics
void SharedMemoryBank::record_access(bool is_read, size_t bank_index,
                                     const std::vector<BankConflict>& conflicts) {
    stats_.total_accesses++;
    if (is_read) {
        stats_.read_accesses++;
    } else {
        stats_.write_accesses++;
    }

    // Update conflict statistics
    for (const auto& conflict : conflicts) {
        switch (conflict.type) {
            case BankConflictType::CONFLICT_2WAY:
                stats_.conflict_2way++;
                break;
            case BankConflictType::CONFLICT_4WAY:
                stats_.conflict_4way++;
                break;
            case BankConflictType::CONFLICT_8WAY:
                stats_.conflict_8way++;
                break;
            case BankConflictType::SERIALIZED:
                // Already counted in other conflict types
                break;
            default:
                break;
        }
        stats_.serialized_cycles += conflict.serialization_cycles;
    }

    // Update total cycles (basic access + serialization)
    size_t max_serialization = 0;
    for (const auto& conflict : conflicts) {
        max_serialization = std::max(max_serialization, conflict.serialization_cycles);
    }
    size_t access_cycles = is_read ? config_.read_latency_cycles
                                   : config_.write_latency_cycles;
    stats_.total_cycles += access_cycles + max_serialization;
}

// Get performance statistics
SharedMemoryStats SharedMemoryBank::get_stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}

// Reset performance statistics
void SharedMemoryBank::reset_stats() {
    std::lock_guard<std::mutex> lock(mutex_);
    stats_.reset();
}

// Advance simulation by one cycle
void SharedMemoryBank::advance_cycle() {
    std::lock_guard<std::mutex> lock(mutex_);
    current_cycle_++;
}

// Convert swizzle mode to string
std::string SharedMemoryBank::swizzle_mode_to_string(SwizzleMode mode) {
    switch (mode) {
        case SwizzleMode::NONE: return "NONE";
        case SwizzleMode::XOR: return "XOR";
        case SwizzleMode::PERMUTATION: return "PERMUTATION";
        case SwizzleMode::TENSOR_CORE: return "TENSOR_CORE";
        default: return "UNKNOWN";
    }
}

// Convert conflict type to string
std::string SharedMemoryBank::conflict_type_to_string(BankConflictType type) {
    switch (type) {
        case BankConflictType::NONE: return "NONE";
        case BankConflictType::CONFLICT_2WAY: return "CONFLICT_2WAY";
        case BankConflictType::CONFLICT_4WAY: return "CONFLICT_4WAY";
        case BankConflictType::CONFLICT_8WAY: return "CONFLICT_8WAY";
        case BankConflictType::SERIALIZED: return "SERIALIZED";
        default: return "UNKNOWN";
    }
}

} // namespace arch_explore::memory