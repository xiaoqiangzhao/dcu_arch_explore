// src/memory/register_file.cpp
#include "arch_explore/memory/register_file.hpp"
#include <stdexcept>
#include <cstring>

namespace arch_explore::memory {

// Constructor
SIMD32RegisterFile::SIMD32RegisterFile(const SIMD32RegisterFileConfig& config)
    : config_(config) {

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

// Advance simulation by one cycle
void SIMD32RegisterFile::advance_cycle() {
    current_cycle_++;
}

} // namespace arch_explore::memory