#!/bin/bash
# Example script for running PTX benchmarks

echo "Building PTX benchmarks..."
make clean
make

if [ $? -ne 0 ]; then
    echo "Build failed!"
    exit 1
fi

echo ""
echo "Running example benchmarks..."
echo "=============================="
echo ""

# Example 1: Default wgmma benchmark
echo "Example 1: Default wgmma benchmark"
echo "Command: ./bin/ptx_benchmark wgmma"
./bin/ptx_benchmark wgmma

echo ""
echo "=============================="
echo ""

# Example 2: Custom dimensions
echo "Example 2: Custom dimensions (512x512x512)"
echo "Command: ./bin/ptx_benchmark -M 512 -N 512 -K 512 wgmma"
./bin/ptx_benchmark -M 512 -N 512 -K 512 wgmma

echo ""
echo "=============================="
echo ""

# Example 3: High iteration count
echo "Example 3: High iteration count"
echo "Command: ./bin/ptx_benchmark -M 1024 -N 1024 -K 1024 -w 20 -i 200 wgmma"
./bin/ptx_benchmark -M 1024 -N 1024 -K 1024 -w 20 -i 200 wgmma

echo ""
echo "=============================="
echo ""
echo "All benchmarks completed!"

