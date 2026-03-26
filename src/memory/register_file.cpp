// src/memory/register_file.cpp
#include "arch_explore/memory/register_file.hpp"
#include "arch_explore/memory/shared_memory.hpp"
#include <stdexcept>
#include <cstring>

namespace arch_explore::memory {

// Constructor
SIMD32RegisterFile::SIMD32RegisterFile(const SIMD32RegisterFileConfig& config,
                                       std::shared_ptr<SharedMemoryBank> shared_memory)
    : config_(config), shared_memory_(shared_memory) {

    if (!config_.validate()) {
        throw std::invalid_argument("Invalid register file configuration");
    }

    // Initialize registers
    size_t register_size = get_register_size();
    registers_.resize(config_.num_lanes);
    for (auto& lane : registers_) {
        lane.resize(config_.registers_per_lane * register_size, 0);
    }

    // Initialize statistics
    stats_.reset();
}

// Get register size based on data type
size_t SIMD32RegisterFile::get_register_size() const {
    using core::DataType;

    switch (config_.data_type) {
        case DataType::FP16:
        case DataType::BF16:
            return 2; // 16 bits = 2 bytes
        case DataType::FP32:
            return 4; // 32 bits = 4 bytes
        case DataType::INT8:
            return 1; // 8 bits = 1 byte
        case DataType::INT4:
            return 1; // Packed: 2x4-bit per byte
        default:
            return 4; // Default to 32-bit
    }
}

// Template method implementations (included in source file for compilation)

namespace {

// Helper function to get storage pointer
uint8_t* get_storage_ptr(std::vector<uint8_t>& lane_registers,
                         size_t reg_index, size_t register_size) {
    return &lane_registers[reg_index * register_size];
}

const uint8_t* get_storage_ptr(const std::vector<uint8_t>& lane_registers,
                               size_t reg_index, size_t register_size) {
    return &lane_registers[reg_index * register_size];
}

} // anonymous namespace

// Read a value from a register
template<typename T>
T SIMD32RegisterFile::read(size_t lane, size_t reg_index) {
    if (lane >= config_.num_lanes || reg_index >= config_.registers_per_lane) {
        throw std::out_of_range("Invalid lane or register index");
    }

    size_t register_size = get_register_size();
    const auto& lane_registers = registers_[lane];
    const uint8_t* storage = get_storage_ptr(lane_registers, reg_index, register_size);

    T value;
    std::memcpy(&value, storage, sizeof(T));

    // Update statistics
    stats_.read_operations++;
    stats_.total_cycles += config_.read_latency_cycles;
    current_cycle_ += config_.read_latency_cycles;

    return value;
}

// Write a value to a register
template<typename T>
void SIMD32RegisterFile::write(size_t lane, size_t reg_index, T value) {
    if (lane >= config_.num_lanes || reg_index >= config_.registers_per_lane) {
        throw std::out_of_range("Invalid lane or register index");
    }

    size_t register_size = get_register_size();
    auto& lane_registers = registers_[lane];
    uint8_t* storage = get_storage_ptr(lane_registers, reg_index, register_size);

    std::memcpy(storage, &value, sizeof(T));

    // Update statistics
    stats_.write_operations++;
    stats_.total_cycles += config_.write_latency_cycles;
    current_cycle_ += config_.write_latency_cycles;
}

// SIMD-wide read from all lanes
template<typename T>
std::array<T, 32> SIMD32RegisterFile::simd_read(size_t reg_index) {
    if (reg_index >= config_.registers_per_lane) {
        throw std::out_of_range("Invalid register index");
    }

    std::array<T, 32> results;
    size_t register_size = get_register_size();

    for (size_t lane = 0; lane < config_.num_lanes; ++lane) {
        const auto& lane_registers = registers_[lane];
        const uint8_t* storage = get_storage_ptr(lane_registers, reg_index, register_size);
        std::memcpy(&results[lane], storage, sizeof(T));
    }

    // Update statistics
    stats_.read_operations += config_.num_lanes;
    stats_.simd_operations++;
    stats_.total_cycles += config_.read_latency_cycles;
    current_cycle_ += config_.read_latency_cycles;

    return results;
}

// SIMD-wide write to all lanes
template<typename T>
void SIMD32RegisterFile::simd_write(size_t reg_index, const std::array<T, 32>& values) {
    if (reg_index >= config_.registers_per_lane) {
        throw std::out_of_range("Invalid register index");
    }

    size_t register_size = get_register_size();

    for (size_t lane = 0; lane < config_.num_lanes; ++lane) {
        auto& lane_registers = registers_[lane];
        uint8_t* storage = get_storage_ptr(lane_registers, reg_index, register_size);
        std::memcpy(storage, &values[lane], sizeof(T));
    }

    // Update statistics
    stats_.write_operations += config_.num_lanes;
    stats_.simd_operations++;
    stats_.total_cycles += config_.write_latency_cycles;
    current_cycle_ += config_.write_latency_cycles;
}

// Broadcast a value to all lanes
template<typename T>
void SIMD32RegisterFile::broadcast(size_t reg_index, T value) {
    if (reg_index >= config_.registers_per_lane) {
        throw std::out_of_range("Invalid register index");
    }

    size_t register_size = get_register_size();

    for (size_t lane = 0; lane < config_.num_lanes; ++lane) {
        auto& lane_registers = registers_[lane];
        uint8_t* storage = get_storage_ptr(lane_registers, reg_index, register_size);
        std::memcpy(storage, &value, sizeof(T));
    }

    // Update statistics
    stats_.write_operations += config_.num_lanes;
    stats_.simd_operations++;
    stats_.total_cycles += config_.write_latency_cycles;
    current_cycle_ += config_.write_latency_cycles;
}

// Explicit template instantiations
template float SIMD32RegisterFile::read<float>(size_t, size_t);
template void SIMD32RegisterFile::write<float>(size_t, size_t, float);
template std::array<float, 32> SIMD32RegisterFile::simd_read<float>(size_t);
template void SIMD32RegisterFile::simd_write<float>(size_t, const std::array<float, 32>&);
template void SIMD32RegisterFile::broadcast<float>(size_t, float);

template uint16_t SIMD32RegisterFile::read<uint16_t>(size_t, size_t);
template void SIMD32RegisterFile::write<uint16_t>(size_t, size_t, uint16_t);
template std::array<uint16_t, 32> SIMD32RegisterFile::simd_read<uint16_t>(size_t);
template void SIMD32RegisterFile::simd_write<uint16_t>(size_t, const std::array<uint16_t, 32>&);
template void SIMD32RegisterFile::broadcast<uint16_t>(size_t, uint16_t);

template int8_t SIMD32RegisterFile::read<int8_t>(size_t, size_t);
template void SIMD32RegisterFile::write<int8_t>(size_t, size_t, int8_t);
template std::array<int8_t, 32> SIMD32RegisterFile::simd_read<int8_t>(size_t);
template void SIMD32RegisterFile::simd_write<int8_t>(size_t, const std::array<int8_t, 32>&);
template void SIMD32RegisterFile::broadcast<int8_t>(size_t, int8_t);

// Get performance statistics
RegisterFileStats SIMD32RegisterFile::get_stats() const {
    return stats_;
}

// Reset performance statistics
void SIMD32RegisterFile::reset_stats() {
    stats_.reset();
}

// Set shared memory reference
void SIMD32RegisterFile::set_shared_memory(std::shared_ptr<SharedMemoryBank> shared_memory) {
    shared_memory_ = shared_memory;
}

// Advance simulation by one cycle
void SIMD32RegisterFile::advance_cycle() {
    current_cycle_++;
}

// New data movement method implementations

template<typename T>
void SIMD32RegisterFile::load_from_memory(size_t reg_index,
                                         size_t memory_base_addr,
                                         const std::array<size_t, 32>& addresses,
                                         core::DataType data_type,
                                         core::DataLayout layout) {
    if (!shared_memory_) {
        throw std::runtime_error("Shared memory not set for register file");
    }

    stats_.load_operations++;
    stats_.total_cycles += config_.read_latency_cycles;

    // Read data from shared memory for each lane
    for (size_t lane = 0; lane < config_.num_lanes; ++lane) {
        // Read value from shared memory
        T value = shared_memory_->read<T>(addresses[lane], lane);

        // Write to register
        write<T>(lane, reg_index + lane, value);
    }
}

template<typename T>
void SIMD32RegisterFile::store_to_memory(size_t reg_index,
                                        size_t memory_base_addr,
                                        const std::array<size_t, 32>& addresses,
                                        core::DataType data_type,
                                        core::DataLayout layout) {
    if (!shared_memory_) {
        throw std::runtime_error("Shared memory not set for register file");
    }

    stats_.store_operations++;
    stats_.total_cycles += config_.write_latency_cycles;

    // Write data to shared memory for each lane
    for (size_t lane = 0; lane < config_.num_lanes; ++lane) {
        // Read value from register
        T value = read<T>(lane, reg_index + lane);

        // Write to shared memory
        shared_memory_->write<T>(addresses[lane], value, lane);
    }
}

template<typename T>
std::array<T, 32> SIMD32RegisterFile::get_operand_a(size_t reg_index) {
    // Read operand A (matrix A) from registers
    std::array<T, 32> result;
    for (size_t lane = 0; lane < 32; ++lane) {
        result[lane] = read<T>(lane, reg_index + lane);
    }
    stats_.read_operations += 32;
    return result;
}

template<typename T>
std::array<T, 32> SIMD32RegisterFile::get_operand_b(size_t reg_index) {
    // Read operand B (matrix B) from registers
    std::array<T, 32> result;
    for (size_t lane = 0; lane < 32; ++lane) {
        result[lane] = read<T>(lane, reg_index + 32 + lane); // Different register range
    }
    stats_.read_operations += 32;
    return result;
}

template<typename T>
std::array<T, 32> SIMD32RegisterFile::get_operand_c(size_t reg_index) {
    // Read operand C (accumulator matrix) from registers
    std::array<T, 32> result;
    for (size_t lane = 0; lane < 32; ++lane) {
        result[lane] = read<T>(lane, reg_index + 64 + lane); // Different register range
    }
    stats_.read_operations += 32;
    return result;
}

template<typename T>
void SIMD32RegisterFile::set_result_d(size_t reg_index, const std::array<T, 32>& values) {
    // Write result D (result matrix) to registers
    for (size_t lane = 0; lane < 32; ++lane) {
        write<T>(lane, reg_index + 96 + lane, values[lane]); // Different register range
    }
    stats_.write_operations += 32;
}

// Explicit template instantiations for new methods
template void SIMD32RegisterFile::load_from_memory<float>(size_t, size_t, const std::array<size_t, 32>&, core::DataType, core::DataLayout);
template void SIMD32RegisterFile::store_to_memory<float>(size_t, size_t, const std::array<size_t, 32>&, core::DataType, core::DataLayout);
template std::array<float, 32> SIMD32RegisterFile::get_operand_a<float>(size_t);
template std::array<float, 32> SIMD32RegisterFile::get_operand_b<float>(size_t);
template std::array<float, 32> SIMD32RegisterFile::get_operand_c<float>(size_t);
template void SIMD32RegisterFile::set_result_d<float>(size_t, const std::array<float, 32>&);

template void SIMD32RegisterFile::load_from_memory<uint16_t>(size_t, size_t, const std::array<size_t, 32>&, core::DataType, core::DataLayout);
template void SIMD32RegisterFile::store_to_memory<uint16_t>(size_t, size_t, const std::array<size_t, 32>&, core::DataType, core::DataLayout);
template std::array<uint16_t, 32> SIMD32RegisterFile::get_operand_a<uint16_t>(size_t);
template std::array<uint16_t, 32> SIMD32RegisterFile::get_operand_b<uint16_t>(size_t);
template std::array<uint16_t, 32> SIMD32RegisterFile::get_operand_c<uint16_t>(size_t);
template void SIMD32RegisterFile::set_result_d<uint16_t>(size_t, const std::array<uint16_t, 32>&);

template void SIMD32RegisterFile::load_from_memory<int8_t>(size_t, size_t, const std::array<size_t, 32>&, core::DataType, core::DataLayout);
template void SIMD32RegisterFile::store_to_memory<int8_t>(size_t, size_t, const std::array<size_t, 32>&, core::DataType, core::DataLayout);
template std::array<int8_t, 32> SIMD32RegisterFile::get_operand_a<int8_t>(size_t);
template std::array<int8_t, 32> SIMD32RegisterFile::get_operand_b<int8_t>(size_t);
template std::array<int8_t, 32> SIMD32RegisterFile::get_operand_c<int8_t>(size_t);
template void SIMD32RegisterFile::set_result_d<int8_t>(size_t, const std::array<int8_t, 32>&);

} // namespace arch_explore::memory