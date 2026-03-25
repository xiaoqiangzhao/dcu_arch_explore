#!/bin/bash
# scripts/setup.sh

set -e

echo "Setting up arch_explore project..."

# Create build directory
mkdir -p build
cd build

# Configure with debug build
cmake -DCMAKE_BUILD_TYPE=Debug -DCMAKE_EXPORT_COMPILE_COMMANDS=ON ..

echo "Setup complete! Build with: cd build && make -j\$(nproc)"