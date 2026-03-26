#ifndef ARCH_EXPLORE_WMMA_WMMA_INSTRUCTION_HPP
#define ARCH_EXPLORE_WMMA_INSTRUCTION_HPP

#include <cstdint>
#include <cstddef>
#include <vector>
#include <string>
#include <memory>
#include "arch_explore/core/types.hpp"
#include "arch_explore/core/constants.hpp"
#include "arch_explore/wmma/tensor_core.hpp"
#include "arch_explore/memory/shared_memory.hpp"
#include "arch_explore/memory/register_file.hpp"
#include "arch_explore/memory/address_generator.hpp"

namespace arch_explore::wmma {

// WMMA instruction opcodes
enum class WMMAOpcode {
    LOAD_A,      // Load matrix A from shared memory to registers
    LOAD_B,      // Load matrix B from shared memory to registers
    LOAD_C,      // Load matrix C from shared memory to registers (for accumulation)
    STORE_D,     // Store result matrix D from registers to shared memory
    MMA,         // Matrix multiply-accumulate: D = A * B + C
    SYNC,        // Synchronize warp (wait for previous operations)
    FENCE,       // Memory fence (ensure memory consistency)
    NOP          // No operation
};

// WMMA instruction operand types
enum class OperandType {
    MATRIX_A,    // Input matrix A
    MATRIX_B,    // Input matrix B
    MATRIX_C,    // Input/accumulator matrix C
    MATRIX_D,    // Output matrix D
    SCALAR,      // Scalar value
    IMMEDIATE    // Immediate value
};

// Instruction operand
struct Operand {
    OperandType type;
    size_t register_id;      // For register operands
    size_t memory_address;   // For memory operands
    int64_t immediate_value; // For immediate operands
    core::DataType data_type;

    // For matrix operands
    size_t rows;
    size_t cols;
    core::DataLayout layout;

    bool is_register() const { return type == OperandType::MATRIX_A ||
                                      type == OperandType::MATRIX_B ||
                                      type == OperandType::MATRIX_C ||
                                      type == OperandType::MATRIX_D; }
    bool is_memory() const { return type == OperandType::SCALAR; }
    bool is_immediate() const { return type == OperandType::IMMEDIATE; }
};

// WMMA instruction representation
struct WMMAInstruction {
    WMMAOpcode opcode;
    std::vector<Operand> operands;
    size_t instruction_id;
    size_t issue_cycle;
    size_t completion_cycle;
    bool completed;

    // Instruction metadata
    core::DataType data_type;
    PrecisionMode precision_mode;
    size_t m, n, k;  // Matrix dimensions

    std::string to_string() const;
    bool validate() const;
};

// Instruction decoder interface
class InstructionDecoder {
public:
    virtual ~InstructionDecoder() = default;

    // Decode instruction from binary representation
    virtual WMMAInstruction decode(uint64_t instruction_word) const = 0;

    // Encode instruction to binary representation
    virtual uint64_t encode(const WMMAInstruction& instruction) const = 0;

    // Validate instruction encoding
    virtual bool validate_encoding(uint64_t instruction_word) const = 0;
};

// WMMA instruction execution unit
class WMMAExecutionUnit {
public:
    WMMAExecutionUnit(
        std::shared_ptr<TensorCore> tensor_core,
        std::shared_ptr<memory::SharedMemoryBank> shared_memory,
        std::shared_ptr<memory::SIMD32RegisterFile> register_file
    );

    // Disable copying
    WMMAExecutionUnit(const WMMAExecutionUnit&) = delete;
    WMMAExecutionUnit& operator=(const WMMAExecutionUnit&) = delete;

    // Execute a WMMA instruction
    bool execute(const WMMAInstruction& instruction);

    // Get execution statistics
    struct ExecutionStats {
        size_t total_instructions = 0;
        size_t completed_instructions = 0;
        size_t load_instructions = 0;
        size_t store_instructions = 0;
        size_t mma_instructions = 0;
        size_t total_cycles = 0;
        size_t busy_cycles = 0;

        double utilization() const {
            if (total_cycles == 0) return 0.0;
            return static_cast<double>(busy_cycles) / total_cycles;
        }

        double throughput() const {
            if (total_cycles == 0) return 0.0;
            return static_cast<double>(completed_instructions) / total_cycles;
        }

        void reset() {
            total_instructions = 0;
            completed_instructions = 0;
            load_instructions = 0;
            store_instructions = 0;
            mma_instructions = 0;
            total_cycles = 0;
            busy_cycles = 0;
        }
    };

    ExecutionStats get_stats() const;
    void reset_stats();

    // Advance simulation by one cycle
    void advance_cycle();

    // Check if execution unit is busy
    bool is_busy() const;

    // Get number of instructions in pipeline
    size_t get_pipeline_depth() const;

private:
    std::shared_ptr<TensorCore> tensor_core_;
    std::shared_ptr<memory::SharedMemoryBank> shared_memory_;
    std::shared_ptr<memory::SIMD32RegisterFile> register_file_;

    // Instruction pipeline
    std::vector<WMMAInstruction> instruction_pipeline_;
    std::vector<size_t> completed_instruction_ids_;

    size_t current_cycle_ = 0;
    ExecutionStats stats_;

    // Helper methods
    bool execute_load(const WMMAInstruction& instruction);
    bool execute_store(const WMMAInstruction& instruction);
    bool execute_mma(const WMMAInstruction& instruction);
    bool execute_sync(const WMMAInstruction& instruction);

    // Update pipeline
    void update_pipeline();
};

// Simple WMMA instruction decoder (basic implementation)
class SimpleWMMADecoder : public InstructionDecoder {
public:
    SimpleWMMADecoder();

    WMMAInstruction decode(uint64_t instruction_word) const override;
    uint64_t encode(const WMMAInstruction& instruction) const override;
    bool validate_encoding(uint64_t instruction_word) const override;

private:
    // Decode helpers
    WMMAOpcode decode_opcode(uint8_t opcode_bits) const;
    core::DataType decode_data_type(uint8_t type_bits) const;
    PrecisionMode decode_precision_mode(uint8_t precision_bits) const;
    Operand decode_operand(uint16_t operand_bits, OperandType expected_type) const;

    // Encode helpers
    uint8_t encode_opcode(WMMAOpcode opcode) const;
    uint8_t encode_data_type(core::DataType data_type) const;
    uint8_t encode_precision_mode(PrecisionMode mode) const;
    uint16_t encode_operand(const Operand& operand) const;
};

} // namespace arch_explore::wmma

#endif // ARCH_EXPLORE_WMMA_WMMA_INSTRUCTION_HPP