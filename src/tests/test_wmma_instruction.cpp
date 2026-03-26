#include <gtest/gtest.h>
#include <memory>
#include "arch_explore/wmma/wmma_instruction.hpp"
#include "arch_explore/wmma/tensor_core.hpp"
#include "arch_explore/memory/shared_memory.hpp"
#include "arch_explore/memory/register_file.hpp"

using namespace arch_explore::wmma;
using namespace arch_explore::memory;
using namespace arch_explore::core;

TEST(WMMAInstructionTest, InstructionValidation) {
    WMMAInstruction instr;

    // Test valid MMA instruction
    instr.opcode = WMMAOpcode::MMA;
    instr.data_type = DataType::FP32;
    instr.precision_mode = PrecisionMode::FULL_PRECISION;
    instr.m = 16;
    instr.n = 16;
    instr.k = 16;

    // Add operands for MMA
    Operand a, b, c, d;
    a.type = OperandType::MATRIX_A;
    b.type = OperandType::MATRIX_B;
    c.type = OperandType::MATRIX_C;
    d.type = OperandType::MATRIX_D;
    instr.operands = {a, b, c, d};

    EXPECT_TRUE(instr.validate());

    // Test invalid dimensions
    WMMAInstruction invalid_instr = instr;
    invalid_instr.m = 32;  // Too large
    EXPECT_FALSE(invalid_instr.validate());

    // Test invalid operand count for MMA
    WMMAInstruction wrong_operands = instr;
    wrong_operands.operands = {a, b};  // Missing operands
    EXPECT_FALSE(wrong_operands.validate());

    // Test valid LOAD instruction
    WMMAInstruction load_instr;
    load_instr.opcode = WMMAOpcode::LOAD_A;
    load_instr.data_type = DataType::FP16;
    load_instr.precision_mode = PrecisionMode::MIXED_PRECISION;
    load_instr.m = 8;
    load_instr.n = 8;
    load_instr.k = 8;

    Operand src, dst;
    src.type = OperandType::SCALAR;
    dst.type = OperandType::MATRIX_A;
    load_instr.operands = {src, dst};

    EXPECT_TRUE(load_instr.validate());
}

TEST(WMMAInstructionTest, InstructionToString) {
    WMMAInstruction instr;
    instr.opcode = WMMAOpcode::MMA;
    instr.data_type = DataType::FP32;
    instr.precision_mode = PrecisionMode::FULL_PRECISION;
    instr.m = 16;
    instr.n = 16;
    instr.k = 16;
    instr.instruction_id = 42;
    instr.issue_cycle = 100;
    instr.completion_cycle = 104;
    instr.completed = false;

    Operand a, b, c, d;
    a.type = OperandType::MATRIX_A;
    b.type = OperandType::MATRIX_B;
    c.type = OperandType::MATRIX_C;
    d.type = OperandType::MATRIX_D;
    instr.operands = {a, b, c, d};

    std::string str = instr.to_string();
    EXPECT_NE(str.find("MMA"), std::string::npos);
    EXPECT_NE(str.find("16x16x16"), std::string::npos);
    EXPECT_NE(str.find("FP32"), std::string::npos);
    EXPECT_NE(str.find("FULL"), std::string::npos);
    EXPECT_NE(str.find("ID: 42"), std::string::npos);
}

TEST(WMMAInstructionTest, SimpleDecoder) {
    SimpleWMMADecoder decoder;

    // Test encoding/decoding round trip
    WMMAInstruction original;
    original.opcode = WMMAOpcode::MMA;
    original.data_type = DataType::FP16;
    original.precision_mode = PrecisionMode::MIXED_PRECISION;
    original.m = 8;
    original.n = 8;
    original.k = 8;

    Operand a, b, c, d;
    a.type = OperandType::MATRIX_A;
    b.type = OperandType::MATRIX_B;
    c.type = OperandType::MATRIX_C;
    d.type = OperandType::MATRIX_D;
    original.operands = {a, b, c, d};

    // Encode
    uint64_t encoded = decoder.encode(original);
    EXPECT_TRUE(decoder.validate_encoding(encoded));

    // Decode
    WMMAInstruction decoded = decoder.decode(encoded);

    // Verify fields
    EXPECT_EQ(decoded.opcode, original.opcode);
    EXPECT_EQ(decoded.data_type, original.data_type);
    EXPECT_EQ(decoded.precision_mode, original.precision_mode);
    EXPECT_EQ(decoded.m, original.m);
    EXPECT_EQ(decoded.n, original.n);
    EXPECT_EQ(decoded.k, original.k);

    // Test invalid encoding
    uint64_t invalid_encoding = 0xFFFFFFFFFFFFFFFF;
    EXPECT_FALSE(decoder.validate_encoding(invalid_encoding));
}

TEST(WMMAExecutionUnitTest, BasicConstruction) {
    // Create components
    auto tensor_core = std::make_shared<TensorCore>();
    auto shared_memory = std::make_shared<SharedMemoryBank>();
    auto register_file = std::make_shared<SIMD32RegisterFile>(SIMD32RegisterFileConfig(), shared_memory);

    // Create execution unit
    WMMAExecutionUnit exec_unit(tensor_core, shared_memory, register_file);

    // Test basic properties
    EXPECT_FALSE(exec_unit.is_busy());
    EXPECT_EQ(exec_unit.get_pipeline_depth(), 0);

    // Test stats
    auto stats = exec_unit.get_stats();
    EXPECT_EQ(stats.total_instructions, 0);
    EXPECT_EQ(stats.completed_instructions, 0);
    EXPECT_EQ(stats.total_cycles, 0);
}

TEST(WMMAExecutionUnitTest, InstructionExecution) {
    // Create components
    auto tensor_core = std::make_shared<TensorCore>();
    auto shared_memory = std::make_shared<SharedMemoryBank>();
    auto register_file = std::make_shared<SIMD32RegisterFile>(SIMD32RegisterFileConfig(), shared_memory);

    // Create execution unit
    WMMAExecutionUnit exec_unit(tensor_core, shared_memory, register_file);

    // Create a simple MMA instruction
    WMMAInstruction mma_instr;
    mma_instr.opcode = WMMAOpcode::MMA;
    mma_instr.data_type = DataType::FP32;
    mma_instr.precision_mode = PrecisionMode::FULL_PRECISION;
    mma_instr.m = 16;
    mma_instr.n = 16;
    mma_instr.k = 16;

    Operand a, b, c, d;
    a.type = OperandType::MATRIX_A;
    b.type = OperandType::MATRIX_B;
    c.type = OperandType::MATRIX_C;
    d.type = OperandType::MATRIX_D;
    mma_instr.operands = {a, b, c, d};

    // Execute instruction
    EXPECT_NO_THROW(exec_unit.execute(mma_instr));
    EXPECT_TRUE(exec_unit.is_busy());
    EXPECT_EQ(exec_unit.get_pipeline_depth(), 1);

    // Check stats
    auto stats = exec_unit.get_stats();
    EXPECT_EQ(stats.total_instructions, 1);
    EXPECT_EQ(stats.mma_instructions, 1);
    EXPECT_EQ(stats.completed_instructions, 0);

    // Advance cycles to complete instruction
    for (size_t i = 0; i < 4; ++i) {
        exec_unit.advance_cycle();
    }

    // Should be completed now
    stats = exec_unit.get_stats();
    EXPECT_EQ(stats.completed_instructions, 1);
    EXPECT_FALSE(exec_unit.is_busy());
    EXPECT_EQ(exec_unit.get_pipeline_depth(), 0);
}

TEST(WMMAExecutionUnitTest, MultipleInstructions) {
    // Create components
    auto tensor_core = std::make_shared<TensorCore>();
    auto shared_memory = std::make_shared<SharedMemoryBank>();
    auto register_file = std::make_shared<SIMD32RegisterFile>(SIMD32RegisterFileConfig(), shared_memory);

    // Create execution unit
    WMMAExecutionUnit exec_unit(tensor_core, shared_memory, register_file);

    // Create multiple instructions
    WMMAInstruction load_instr;
    load_instr.opcode = WMMAOpcode::LOAD_A;
    load_instr.data_type = DataType::FP16;
    load_instr.precision_mode = PrecisionMode::MIXED_PRECISION;
    load_instr.m = 8;
    load_instr.n = 8;
    load_instr.k = 8;

    Operand src, dst;
    src.type = OperandType::SCALAR;
    dst.type = OperandType::MATRIX_A;
    load_instr.operands = {src, dst};

    WMMAInstruction mma_instr;
    mma_instr.opcode = WMMAOpcode::MMA;
    mma_instr.data_type = DataType::FP16;
    mma_instr.precision_mode = PrecisionMode::MIXED_PRECISION;
    mma_instr.m = 8;
    mma_instr.n = 8;
    mma_instr.k = 8;

    Operand a, b, c, d;
    a.type = OperandType::MATRIX_A;
    b.type = OperandType::MATRIX_B;
    c.type = OperandType::MATRIX_C;
    d.type = OperandType::MATRIX_D;
    mma_instr.operands = {a, b, c, d};

    // Execute both instructions
    EXPECT_NO_THROW(exec_unit.execute(load_instr));
    EXPECT_NO_THROW(exec_unit.execute(mma_instr));

    EXPECT_TRUE(exec_unit.is_busy());
    EXPECT_EQ(exec_unit.get_pipeline_depth(), 2);

    // Check stats
    auto stats = exec_unit.get_stats();
    EXPECT_EQ(stats.total_instructions, 2);
    EXPECT_EQ(stats.load_instructions, 1);
    EXPECT_EQ(stats.mma_instructions, 1);

    // Advance enough cycles to complete all instructions
    // Load: 4 cycles, MMA: 4 cycles, but they can overlap
    for (size_t i = 0; i < 8; ++i) {
        exec_unit.advance_cycle();
    }

    stats = exec_unit.get_stats();
    EXPECT_EQ(stats.completed_instructions, 2);
    EXPECT_FALSE(exec_unit.is_busy());
    EXPECT_EQ(exec_unit.get_pipeline_depth(), 0);
}

TEST(WMMAExecutionUnitTest, InvalidInstruction) {
    // Create components
    auto tensor_core = std::make_shared<TensorCore>();
    auto shared_memory = std::make_shared<SharedMemoryBank>();
    auto register_file = std::make_shared<SIMD32RegisterFile>(SIMD32RegisterFileConfig(), shared_memory);

    // Create execution unit
    WMMAExecutionUnit exec_unit(tensor_core, shared_memory, register_file);

    // Create invalid instruction (missing operands)
    WMMAInstruction invalid_instr;
    invalid_instr.opcode = WMMAOpcode::MMA;
    invalid_instr.data_type = DataType::FP32;
    invalid_instr.precision_mode = PrecisionMode::FULL_PRECISION;
    invalid_instr.m = 16;
    invalid_instr.n = 16;
    invalid_instr.k = 16;
    // No operands - invalid

    EXPECT_THROW(exec_unit.execute(invalid_instr), std::invalid_argument);
}

TEST(WMMAExecutionUnitTest, ResetStats) {
    // Create components
    auto tensor_core = std::make_shared<TensorCore>();
    auto shared_memory = std::make_shared<SharedMemoryBank>();
    auto register_file = std::make_shared<SIMD32RegisterFile>(SIMD32RegisterFileConfig(), shared_memory);

    // Create execution unit
    WMMAExecutionUnit exec_unit(tensor_core, shared_memory, register_file);

    // Execute some instructions
    WMMAInstruction instr;
    instr.opcode = WMMAOpcode::MMA;
    instr.data_type = DataType::FP32;
    instr.precision_mode = PrecisionMode::FULL_PRECISION;
    instr.m = 16;
    instr.n = 16;
    instr.k = 16;

    Operand a, b, c, d;
    a.type = OperandType::MATRIX_A;
    b.type = OperandType::MATRIX_B;
    c.type = OperandType::MATRIX_C;
    d.type = OperandType::MATRIX_D;
    instr.operands = {a, b, c, d};

    exec_unit.execute(instr);
    exec_unit.advance_cycle();

    // Check stats are non-zero
    auto stats = exec_unit.get_stats();
    EXPECT_GT(stats.total_instructions, 0);
    EXPECT_GT(stats.total_cycles, 0);

    // Reset stats
    exec_unit.reset_stats();

    // Check stats are zero
    stats = exec_unit.get_stats();
    EXPECT_EQ(stats.total_instructions, 0);
    EXPECT_EQ(stats.total_cycles, 0);
}