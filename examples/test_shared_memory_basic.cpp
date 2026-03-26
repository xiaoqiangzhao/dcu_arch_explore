#include <iostream>
#include <memory>
#include "arch_explore/memory/shared_memory.hpp"

using namespace arch_explore;

int main() {
    std::cout << "=== Testing Shared Memory Basic Functionality ===\n\n";

    try {
        // 1. Initialize shared memory
        std::cout << "1. Initializing shared memory...\n";
        memory::SharedMemoryConfig config;
        config.total_size_bytes = 65536; // 64KB
        auto shared_memory = std::make_shared<memory::SharedMemoryBank>(config);
        std::cout << "   Shared memory initialized.\n\n";

        // 2. Test basic write and read
        std::cout << "2. Testing basic write and read operations...\n";

        size_t test_address = 0x1000;
        float test_value = 42.5f;
        size_t thread_id = 0;

        // Write a value
        std::cout << "   Writing value " << test_value << " to address 0x"
                 << std::hex << test_address << std::dec << "...\n";
        shared_memory->write<float>(test_address, test_value, thread_id);

        // Read it back
        float read_value = shared_memory->read<float>(test_address, thread_id);
        std::cout << "   Read value " << read_value << " from address 0x"
                 << std::hex << test_address << std::dec << "...\n";

        if (read_value == test_value) {
            std::cout << "   SUCCESS: Write and read match!\n";
        } else {
            std::cout << "   FAILURE: Expected " << test_value << ", got " << read_value << "\n";
        }

        std::cout << "\n";

        // 3. Test multiple writes and reads
        std::cout << "3. Testing multiple writes and reads...\n";

        bool all_correct = true;
        for (size_t i = 0; i < 10; ++i) {
            size_t addr = test_address + i * sizeof(float);
            float value = static_cast<float>(i * 10);

            shared_memory->write<float>(addr, value, i % 4);
            float read_back = shared_memory->read<float>(addr, i % 4);

            if (read_back != value) {
                std::cout << "   ERROR: Address 0x" << std::hex << addr << std::dec
                         << ": Expected " << value << ", got " << read_back << "\n";
                all_correct = false;
            }
        }

        if (all_correct) {
            std::cout << "   SUCCESS: All multiple writes and reads match!\n";
        }

        std::cout << "\n";

        // 4. Test alignment
        std::cout << "4. Testing alignment...\n";

        try {
            // Try to write to unaligned address (float requires 4-byte alignment)
            size_t unaligned_addr = 0x1001; // Not 4-byte aligned
            shared_memory->write<float>(unaligned_addr, 1.0f, 0);
            std::cout << "   WARNING: Write to unaligned address succeeded (should have thrown)\n";
        } catch (const std::exception& e) {
            std::cout << "   SUCCESS: Caught expected exception: " << e.what() << "\n";
        }

        std::cout << "\n";

        // 5. Test SIMD operations
        std::cout << "5. Testing SIMD operations...\n";

        std::array<size_t, 4> thread_ids = {0, 1, 2, 3};
        std::array<float, 4> write_values = {10.0f, 20.0f, 30.0f, 40.0f};
        std::array<size_t, 4> strides = {0, sizeof(float), 2 * sizeof(float), 3 * sizeof(float)};

        size_t base_addr = 0x2000;

        // SIMD write
        shared_memory->simd_write<float, 4>(base_addr, write_values, thread_ids, strides);

        // SIMD read
        auto read_values = shared_memory->simd_read<float, 4>(base_addr, thread_ids, strides);

        bool simd_correct = true;
        for (size_t i = 0; i < 4; ++i) {
            if (read_values[i] != write_values[i]) {
                std::cout << "   ERROR: SIMD element " << i << ": Expected "
                         << write_values[i] << ", got " << read_values[i] << "\n";
                simd_correct = false;
            }
        }

        if (simd_correct) {
            std::cout << "   SUCCESS: SIMD operations work correctly!\n";
        }

        std::cout << "\n";

        // 6. Print statistics
        std::cout << "6. Shared memory statistics:\n";
        auto stats = shared_memory->get_stats();
        std::cout << "   Total accesses: " << stats.total_accesses << "\n";
        std::cout << "   Read accesses: " << stats.read_accesses << "\n";
        std::cout << "   Write accesses: " << stats.write_accesses << "\n";
        std::cout << "   Conflict rate: " << stats.conflict_rate() * 100.0 << "%\n";
        std::cout << "   Bank utilization: " << stats.bank_utilization() * 100.0 << "%\n";

        std::cout << "\n=== Shared Memory Test Completed ===\n";
        return 0;

    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}