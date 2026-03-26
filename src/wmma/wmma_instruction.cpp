#include "arch_explore/wmma/wmma_instruction.hpp"
#include <algorithm>
#include <stdexcept>
#include <sstream>
#include <iomanip>

namespace arch_explore::wmma {

// WMMAInstruction methods
std::string WMMAInstruction::to_string() const {
    std::ostringstream oss;

    // Opcode
    switch (opcode) {
        case WMMAOpcode::LOAD_A: oss << "LOAD_A"; break;
        case WMMAOpcode::LOAD_B: oss << "LOAD_B"; break;
        case WMMAOpcode::LOAD_C: oss << "LOAD_C"; break;
        case WMMAOpcode::STORE_D: oss << "STORE_D"; break;
        case WMMAOpcode::MMA: oss << "MMA"; break;
        case WMMAOpcode::SYNC: oss << "SYNC"; break;
        case WMMAOpcode::FENCE: oss << "FENCE"; break;
        case WMMAOpcode::NOP: oss << "NOP"; break;
    }

    // Dimensions and type
    oss << " " << m << "x" << n << "x" << k;
    oss << " " << core::data_type_to_string(data_type);

    // Precision mode
    switch (precision_mode) {
        case PrecisionMode::FULL_PRECISION: oss << " FULL"; break;
        case PrecisionMode::MIXED_PRECISION: oss << " MIXED"; break;
        case PrecisionMode::INTEGER_PRECISION: oss << " INTEGER"; break;
    }

    // Status
    oss << " [ID: " << instruction_id;
    oss << ", Issue: " << issue_cycle;
    oss << ", Complete: " << completion_cycle;
    oss << ", Done: " << (completed ? "Yes" : "No") << "]";

    return oss.str();
}

bool WMMAInstruction::validate() const {
    // Validate matrix dimensions
    if (m == 0 || m > core::MAX_MATRIX_DIMENSION) return false;
    if (n == 0 || n > core::MAX_MATRIX_DIMENSION) return false;
    if (k == 0 || k > core::MAX_MATRIX_DIMENSION) return false;

    // Validate data type
    switch (data_type) {
        case core::DataType::FP16:
        case core::DataType::FP32:
        case core::DataType::INT8:
        case core::DataType::INT4:
        case core::DataType::BF16:
        case core::DataType::INT32:
            break;
        default:
            return false;
    }

    // Validate precision mode
    if (!TensorCore::is_valid_precision(data_type, precision_mode)) {
        return false;
    }

    // Validate operands based on opcode
    switch (opcode) {
        case WMMAOpcode::LOAD_A:
        case WMMAOpcode::LOAD_B:
        case WMMAOpcode::LOAD_C:
            // Load instructions need memory source and register destination
            if (operands.size() != 2) return false;
            // First operand should be memory, second should be register
            if (!operands[0].is_memory() || !operands[1].is_register()) return false;
            break;

        case WMMAOpcode::STORE_D:
            // Store instruction needs register source and memory destination
            if (operands.size() != 2) return false;
            if (!operands[0].is_register() || !operands[1].is_memory()) return false;
            break;

        case WMMAOpcode::MMA:
            // MMA needs 3 register inputs and 1 register output
            if (operands.size() != 4) return false;
            for (size_t i = 0; i < 3; ++i) {
                if (!operands[i].is_register()) return false;
            }
            if (!operands[3].is_register()) return false;
            break;

        case WMMAOpcode::SYNC:
        case WMMAOpcode::FENCE:
        case WMMAOpcode::NOP:
            // No operands needed
            if (!operands.empty()) return false;
            break;

        default:
            return false;
    }

    return true;
}

// WMMAExecutionUnit implementation
WMMAExecutionUnit::WMMAExecutionUnit(
    std::shared_ptr<TensorCore> tensor_core,
    std::shared_ptr<memory::SharedMemoryBank> shared_memory,
    std::shared_ptr<memory::SIMD32RegisterFile> register_file
) : tensor_core_(std::move(tensor_core)),
    shared_memory_(std::move(shared_memory)),
    register_file_(std::move(register_file)) {

    if (!tensor_core_ || !shared_memory_ || !register_file_) {
        throw std::invalid_argument("All components must be provided");
    }
}

bool WMMAExecutionUnit::execute(const WMMAInstruction& instruction) {
    if (!instruction.validate()) {
        throw std::invalid_argument("Invalid WMMA instruction");
    }

    // Update stats
    stats_.total_instructions++;
    switch (instruction.opcode) {
        case WMMAOpcode::LOAD_A:
        case WMMAOpcode::LOAD_B:
        case WMMAOpcode::LOAD_C:
            stats_.load_instructions++;
            break;
        case WMMAOpcode::STORE_D:
            stats_.store_instructions++;
            break;
        case WMMAOpcode::MMA:
            stats_.mma_instructions++;
            break;
        default:
            break;
    }

    // Add to pipeline
    WMMAInstruction instr_copy = instruction;
    instr_copy.instruction_id = instruction_pipeline_.size();
    instr_copy.issue_cycle = current_cycle_;

    // Estimate completion cycle (simplified)
    switch (instruction.opcode) {
        case WMMAOpcode::LOAD_A:
        case WMMAOpcode::LOAD_B:
        case WMMAOpcode::LOAD_C:
        case WMMAOpcode::STORE_D:
            // Memory operations: 4 cycles (shared memory latency)
            instr_copy.completion_cycle = current_cycle_ + 4;
            break;
        case WMMAOpcode::MMA:
            // MMA operation: tensor core pipeline latency
            instr_copy.completion_cycle = current_cycle_ + tensor_core_->get_config().pipeline_latency_cycles;
            break;
        case WMMAOpcode::SYNC:
        case WMMAOpcode::FENCE:
        case WMMAOpcode::NOP:
            // Control operations: 1 cycle
            instr_copy.completion_cycle = current_cycle_ + 1;
            break;
    }

    instr_copy.completed = false;
    instruction_pipeline_.push_back(instr_copy);

    return true;
}

bool WMMAExecutionUnit::execute_load([[maybe_unused]] const WMMAInstruction& instruction) {
    // Simplified load implementation
    // In real implementation, this would coordinate data movement
    // from shared memory to registers

    // For now, just log and return success
    return true;
}

bool WMMAExecutionUnit::execute_store([[maybe_unused]] const WMMAInstruction& instruction) {
    // Simplified store implementation
    return true;
}

bool WMMAExecutionUnit::execute_mma(const WMMAInstruction& instruction) {
    // Create matrix operation for tensor core
    MatrixOperation op;
    op.data_type = instruction.data_type;
    op.m = instruction.m;
    op.n = instruction.n;
    op.k = instruction.k;
    op.precision_mode = instruction.precision_mode;

    try {
        // Schedule operation on tensor core
        tensor_core_->schedule_operation(op);
        return true;
    } catch (const std::exception& e) {
        // Log error
        return false;
    }
}

bool WMMAExecutionUnit::execute_sync([[maybe_unused]] const WMMAInstruction& instruction) {
    // Synchronization operation
    // In real implementation, this would wait for all pending operations
    return true;
}

void WMMAExecutionUnit::advance_cycle() {
    current_cycle_++;
    stats_.total_cycles++;

    // Update tensor core
    tensor_core_->advance_cycle();

    // Update shared memory and register file
    // (they don't have advance_cycle methods yet, but would in real implementation)

    update_pipeline();
}

void WMMAExecutionUnit::update_pipeline() {
    // Check for completed instructions
    for (auto& instr : instruction_pipeline_) {
        if (!instr.completed && current_cycle_ >= instr.completion_cycle) {
            instr.completed = true;
            completed_instruction_ids_.push_back(instr.instruction_id);
            stats_.completed_instructions++;
        }
    }

    // Remove completed instructions from pipeline
    auto it = std::remove_if(instruction_pipeline_.begin(), instruction_pipeline_.end(),
        [](const WMMAInstruction& instr) {
            return instr.completed;
        });
    instruction_pipeline_.erase(it, instruction_pipeline_.end());
}

bool WMMAExecutionUnit::is_busy() const {
    return !instruction_pipeline_.empty() || tensor_core_->is_busy();
}

size_t WMMAExecutionUnit::get_pipeline_depth() const {
    return instruction_pipeline_.size();
}

WMMAExecutionUnit::ExecutionStats WMMAExecutionUnit::get_stats() const {
    ExecutionStats stats = stats_;

    // Add tensor core busy cycles
    auto tc_stats = tensor_core_->get_stats();
    stats.busy_cycles = std::max(stats.busy_cycles, tc_stats.busy_cycles);

    return stats;
}

void WMMAExecutionUnit::reset_stats() {
    stats_.reset();
    tensor_core_->reset_stats();
}

// SimpleWMMADecoder implementation
SimpleWMMADecoder::SimpleWMMADecoder() {
    // Initialize decoder tables if needed
}

WMMAInstruction SimpleWMMADecoder::decode(uint64_t instruction_word) const {
    WMMAInstruction instruction;

    // Extract fields from instruction word
    uint8_t opcode_bits = (instruction_word >> 56) & 0xFF;
    uint8_t type_bits = (instruction_word >> 48) & 0xFF;
    uint8_t precision_bits = (instruction_word >> 40) & 0xFF;
    uint8_t m_bits = (instruction_word >> 32) & 0xFF;
    uint8_t n_bits = (instruction_word >> 24) & 0xFF;
    uint8_t k_bits = (instruction_word >> 16) & 0xFF;

    // Decode basic fields
    instruction.opcode = decode_opcode(opcode_bits);
    instruction.data_type = decode_data_type(type_bits);
    instruction.precision_mode = decode_precision_mode(precision_bits);
    instruction.m = m_bits;
    instruction.n = n_bits;
    instruction.k = k_bits;

    // Decode operands based on opcode
    switch (instruction.opcode) {
        case WMMAOpcode::LOAD_A: {
            Operand src, dst;
            src.type = OperandType::SCALAR;
            dst.type = OperandType::MATRIX_A;
            instruction.operands = {src, dst};
            break;
        }
        case WMMAOpcode::LOAD_B: {
            Operand src, dst;
            src.type = OperandType::SCALAR;
            dst.type = OperandType::MATRIX_B;
            instruction.operands = {src, dst};
            break;
        }
        case WMMAOpcode::LOAD_C: {
            Operand src, dst;
            src.type = OperandType::SCALAR;
            dst.type = OperandType::MATRIX_C;
            instruction.operands = {src, dst};
            break;
        }
        case WMMAOpcode::STORE_D: {
            Operand src, dst;
            src.type = OperandType::MATRIX_D;
            dst.type = OperandType::SCALAR;
            instruction.operands = {src, dst};
            break;
        }
        case WMMAOpcode::MMA: {
            Operand a, b, c, d;
            a.type = OperandType::MATRIX_A;
            b.type = OperandType::MATRIX_B;
            c.type = OperandType::MATRIX_C;
            d.type = OperandType::MATRIX_D;
            instruction.operands = {a, b, c, d};
            break;
        }
        case WMMAOpcode::SYNC:
        case WMMAOpcode::FENCE:
        case WMMAOpcode::NOP:
            // No operands
            break;
    }

    instruction.instruction_id = 0;
    instruction.issue_cycle = 0;
    instruction.completion_cycle = 0;
    instruction.completed = false;

    return instruction;
}

uint64_t SimpleWMMADecoder::encode(const WMMAInstruction& instruction) const {
    if (!instruction.validate()) {
        throw std::invalid_argument("Cannot encode invalid instruction");
    }

    uint64_t instruction_word = 0;

    // Encode basic fields
    instruction_word |= static_cast<uint64_t>(encode_opcode(instruction.opcode)) << 56;
    instruction_word |= static_cast<uint64_t>(encode_data_type(instruction.data_type)) << 48;
    instruction_word |= static_cast<uint64_t>(encode_precision_mode(instruction.precision_mode)) << 40;
    instruction_word |= static_cast<uint64_t>(instruction.m) << 32;
    instruction_word |= static_cast<uint64_t>(instruction.n) << 24;
    instruction_word |= static_cast<uint64_t>(instruction.k) << 16;

    return instruction_word;
}

bool SimpleWMMADecoder::validate_encoding(uint64_t instruction_word) const {
    try {
        WMMAInstruction instruction = decode(instruction_word);
        return instruction.validate();
    } catch (...) {
        return false;
    }
}

WMMAOpcode SimpleWMMADecoder::decode_opcode(uint8_t opcode_bits) const {
    switch (opcode_bits) {
        case 0x01: return WMMAOpcode::LOAD_A;
        case 0x02: return WMMAOpcode::LOAD_B;
        case 0x03: return WMMAOpcode::LOAD_C;
        case 0x04: return WMMAOpcode::STORE_D;
        case 0x05: return WMMAOpcode::MMA;
        case 0x06: return WMMAOpcode::SYNC;
        case 0x07: return WMMAOpcode::FENCE;
        case 0x00: return WMMAOpcode::NOP;
        default: throw std::invalid_argument("Invalid opcode");
    }
}

core::DataType SimpleWMMADecoder::decode_data_type(uint8_t type_bits) const {
    switch (type_bits) {
        case 0x01: return core::DataType::FP16;
        case 0x02: return core::DataType::FP32;
        case 0x03: return core::DataType::INT8;
        case 0x04: return core::DataType::INT4;
        case 0x05: return core::DataType::BF16;
        case 0x06: return core::DataType::INT32;
        default: throw std::invalid_argument("Invalid data type");
    }
}

PrecisionMode SimpleWMMADecoder::decode_precision_mode(uint8_t precision_bits) const {
    switch (precision_bits) {
        case 0x01: return PrecisionMode::FULL_PRECISION;
        case 0x02: return PrecisionMode::MIXED_PRECISION;
        case 0x03: return PrecisionMode::INTEGER_PRECISION;
        default: throw std::invalid_argument("Invalid precision mode");
    }
}

Operand SimpleWMMADecoder::decode_operand([[maybe_unused]] uint16_t operand_bits, OperandType expected_type) const {
    Operand operand;
    operand.type = expected_type;
    // Simplified decoding
    return operand;
}

uint8_t SimpleWMMADecoder::encode_opcode(WMMAOpcode opcode) const {
    switch (opcode) {
        case WMMAOpcode::LOAD_A: return 0x01;
        case WMMAOpcode::LOAD_B: return 0x02;
        case WMMAOpcode::LOAD_C: return 0x03;
        case WMMAOpcode::STORE_D: return 0x04;
        case WMMAOpcode::MMA: return 0x05;
        case WMMAOpcode::SYNC: return 0x06;
        case WMMAOpcode::FENCE: return 0x07;
        case WMMAOpcode::NOP: return 0x00;
        default: throw std::invalid_argument("Invalid opcode");
    }
}

uint8_t SimpleWMMADecoder::encode_data_type(core::DataType data_type) const {
    switch (data_type) {
        case core::DataType::FP16: return 0x01;
        case core::DataType::FP32: return 0x02;
        case core::DataType::INT8: return 0x03;
        case core::DataType::INT4: return 0x04;
        case core::DataType::BF16: return 0x05;
        case core::DataType::INT32: return 0x06;
        default: throw std::invalid_argument("Invalid data type");
    }
}

uint8_t SimpleWMMADecoder::encode_precision_mode(PrecisionMode mode) const {
    switch (mode) {
        case PrecisionMode::FULL_PRECISION: return 0x01;
        case PrecisionMode::MIXED_PRECISION: return 0x02;
        case PrecisionMode::INTEGER_PRECISION: return 0x03;
        default: throw std::invalid_argument("Invalid precision mode");
    }
}

uint16_t SimpleWMMADecoder::encode_operand([[maybe_unused]] const Operand& operand) const {
    // Simplified encoding
    return 0;
}

} // namespace arch_explore::wmma