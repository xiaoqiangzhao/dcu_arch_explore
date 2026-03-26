// include/arch_explore/core/constants.hpp
#ifndef ARCH_EXPLORE_CORE_CONSTANTS_HPP
#define ARCH_EXPLORE_CORE_CONSTANTS_HPP

#include <cstddef>

namespace arch_explore::core {

// Hardware constants
constexpr size_t SHARED_MEMORY_BANKS = 4;
constexpr size_t BANK_WIDTH_BITS = 256;
constexpr size_t BANK_WIDTH_BYTES = BANK_WIDTH_BITS / 8;
constexpr size_t SIMD32_LANES = 32;
constexpr size_t WARP_SIZE = 32;

// Performance constants (cycles)
constexpr size_t TENSOR_CORE_LATENCY_CYCLES = 4;
constexpr size_t SHARED_MEMORY_LATENCY_CYCLES = 2;
constexpr size_t REGISTER_FILE_LATENCY_CYCLES = 1;

// Memory alignment requirements
constexpr size_t CACHE_LINE_SIZE = 128; // bytes
constexpr size_t BANK_ALIGNMENT = BANK_WIDTH_BYTES;

// Matrix limits
constexpr size_t MAX_MATRIX_DIMENSION = 16;
constexpr size_t MIN_MATRIX_DIMENSION = 1;

} // namespace arch_explore::core

#endif // ARCH_EXPLORE_CORE_CONSTANTS_HPP