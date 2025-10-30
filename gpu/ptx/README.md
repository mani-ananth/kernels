# PTX Microbenchmark Suite

A suite of PTX microbenchmarks designed for characterizing power consumption of NVIDIA GPUs, particularly the H100 architecture.

## Overview

This benchmark suite tests various GPU execution units:
- **Tensor Cores**: wgmma instructions for matrix operations
- **SIMT Units**: Future addition
- **TMA (Tensor Memory Accelerator)**: Future addition
- And other execution units as needed

## Features

- Generic framework for adding new instruction benchmarks
- Configurable warmup and benchmark iterations
- Toggles between different input data to maximize power consumption
- Prevents compiler optimization by writing results outside benchmark loops
- Supports H100 tensor core operations (wgmma)

## Building

### Prerequisites

- NVIDIA GPU with Compute Capability 9.0+ (H100)
- CUDA Toolkit 11.8+
- GCC compiler
- Make

### Build Instructions

```bash
# Build the benchmark
make

# Clean build artifacts
make clean

# Rebuild from scratch
make rebuild
```

The binary will be created in `./bin/ptx_benchmark`.

## Usage

### Basic Usage

```bash
# Run wgmma benchmark with default settings
./bin/ptx_benchmark wgmma

# Run with custom dimensions
./bin/ptx_benchmark -M 2048 -N 2048 -K 2048 wgmma

# Run with more iterations
./bin/ptx_benchmark -M 1024 -N 1024 -K 1024 -w 50 -i 1000 wgmma
```

### Command-line Options

```
-M <int>       Matrix M dimension (default: 1024)
-N <int>       Matrix N dimension (default: 1024)
-K <int>       Matrix K dimension (default: 1024)
-w <int>       Warmup iterations (default: 10)
-i <int>       Benchmark iterations (default: 100)
-h             Show help message
```

### Example

```bash
# Benchmark wgmma operations on 2048x2048x2048 matrices
# with 50 warmup iterations and 500 benchmark iterations
./bin/ptx_benchmark -M 2048 -N 2048 -K 2048 -w 50 -i 500 wgmma
```

## Benchmarks

### wgmma - Tensor Core Operations

Tests H100 tensor core matrix multiply-accumulate operations using actual **inline PTX wgmma.mma.sync** instruction.

**Features:**
- Loads data into shared memory
- Uses **actual H100 tensor cores** via inline PTX assembly
- Executes `wgmma.mma.sync.aligned.m16n16k16.col.row.f32.f32.f32.f32` instruction
- Toggles between different input data to maximize power consumption
- Writes results to prevent compiler optimization

**PTX Instruction Used:**
```ptx
wgmma.mma.sync.aligned.m16n16k16.col.row.f32.f32.f32.f32 
{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9, %10, %11}, {%12, %13, %14, %15}
```
This is the actual PTX instruction that invokes the tensor core hardware on H100.

**Usage:**
```bash
./bin/ptx_benchmark wgmma
./bin/ptx_benchmark -M 2048 -N 2048 -K 2048 -i 1000 wgmma
```

## Architecture

```
.
├── main.c              # Main entry point with argument parsing
├── utils.h              # Utility function declarations
├── utils.c              # Utility implementations
├── wgmma_kernel.cu     # wgmma tensor core kernel
├── Makefile            # Build configuration
└── README.md           # This file
```

### Adding New Benchmarks

To add a new instruction benchmark:

1. Create a new kernel file: `new_instruction_kernel.cu`
2. Implement the kernel with:
   - Warmup kernel function
   - Benchmark kernel function
   - Host wrapper functions
3. Add kernel invocation in `main.c`
4. Update the help text with the new kernel name
5. Rebuild: `make rebuild`

Example kernel structure:

```cuda
extern "C" {
    __global__ void new_instruction_kernel_warmup(...) { /* warmup */ }
    __global__ void new_instruction_kernel_benchmark(...) { /* benchmark */ }
    
    void new_instruction_benchmark_warmup(...) { /* host wrapper */ }
    void new_instruction_benchmark_run(...) { /* host wrapper */ }
}
```

## Power Characterization

The benchmarks are designed for power consumption analysis:

1. **Warmup Phase**: Ensures cache and execution units are warmed up
2. **Benchmark Phase**: Maintains consistent workload to measure steady-state power
3. **Data Toggling**: Alternates between different memory regions to maximize dynamic power
4. **Result Storage**: Writes outputs to prevent compiler dead code elimination

## Requirements

- **GPU**: NVIDIA H100 (SM 9.0) or compatible
- **CUDA**: 11.8 or later
- **Memory**: Sufficient global memory for benchmark sizes

## License

See the main LICENSE file in the repository root.

## Contributing

When adding new benchmarks:

1. Follow the existing code structure
2. Include proper error checking
3. Use the CUDA_CHECK macro for error handling
4. Document the instruction being tested
5. Update this README with the new benchmark

