# src/tests/CMakeLists.txt
# Only build tests if enabled
option(BUILD_TESTS "Build tests" ON)

if(BUILD_TESTS)
    # Find GoogleTest
    find_package(GTest REQUIRED)

    # Test executable
    add_executable(arch_explore_tests
        dummy_test.cpp
        test_types.cpp
        test_memory.cpp
        test_tensor_core.cpp
        test_wmma_instruction.cpp
        test_performance.cpp
        test_integration.cpp
    )

    # Link libraries
    target_link_libraries(arch_explore_tests
        PRIVATE
            arch_explore_core
            arch_explore_memory
            arch_explore_wmma
            GTest::gtest
            GTest::gtest_main
    )

    # Add test
    add_test(NAME arch_explore_tests COMMAND arch_explore_tests)
endif()