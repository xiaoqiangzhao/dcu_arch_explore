#!/bin/bash

# Setup script for arch_explore project
# Creates build directory and runs cmake

set -e

echo "Setting up arch_explore project..."

# Create build directory if it doesn't exist
if [ ! -d "build" ]; then
    echo "Creating build directory..."
    mkdir -p build
fi

# Run cmake
cd build
echo "Running cmake..."
cmake ..

echo "Setup complete!"
echo "To build the project, run: cd build && make"