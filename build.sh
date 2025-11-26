#!/bin/bash
# 构建脚本（Linux/Mac）

set -e

echo "Creating build directory..."
mkdir -p build
cd build

echo "Configuring CMake..."
cmake ..

echo "Building..."
cmake --build . -j$(nproc)

echo "Build complete!"
echo "Run tests with:"
echo "  ./build/test_matrix"
echo "  ./build/test_activation"
echo "Run example with:"
echo "  ./build/xor_example"

