#ifndef WGMMA_KERNEL_CU
#define WGMMA_KERNEL_CU

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <mma.h>
#include "utils.h"

// Error checking macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = (call); \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(1); \
        } \
    } while(0)

extern "C" {

// Actual wgmma.mma PTX kernel using inline assembly
// This uses the actual H100 wgmma instruction
__global__ void wgmma_benchmark_kernel(
    float* __restrict__ A, 
    float* __restrict__ B, 
    float* __restrict__ C,
    int M, int N, int K,
    int iterations) {
    
    // Warp-level variables
    const int warp_id = threadIdx.x / 32;
    const int lane_id = threadIdx.x % 32;
    
    // Shared memory for warpgroup matrix data (64 threads = 1 warpgroup on H100)
    __shared__ __align__(16) float smem_A[64 * 16];  // For warpgroup A
    __shared__ __align__(16) float smem_B[64 * 16];   // For warpgroup B
    
    // Calculate global indices
    int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = M * N;
    
    // Iteration loop with toggled data to maximize power
    for (int iter = 0; iter < iterations; iter++) {
        // Toggle between different memory regions
        int offset = (iter % 2) * (total_elements / 2);
        int load_idx = (global_tid + offset) % total_elements;
        
        // Load matrix tiles into shared memory
        // Each warpgroup loads its 64x16 tile
        
        // Load A tile (64x16 = 1024 floats)
        for (int i = lane_id; i < 1024; i += 32) {
            int src_idx = ((load_idx * 16 + i) % (M * K));
            if (src_idx < M * K) {
                smem_A[i] = A[src_idx];
            } else {
                smem_A[i] = 0.0f;
            }
        }
        
        // Load B tile
        for (int i = lane_id; i < 1024; i += 32) {
            int src_idx = ((load_idx * 16 + i) % (K * N));
            if (src_idx < K * N) {
                smem_B[i] = B[src_idx];
            } else {
                smem_B[i] = 0.0f;
            }
        }
        
        __syncwarp();
        
        // Register arrays for tensor core operands
        float frag_A[8];
        float frag_B[8];
        float frag_C[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        
        // Load fragment from shared memory
        for (int i = 0; i < 8; i++) {
            frag_A[i] = smem_A[lane_id * 8 + i];
            frag_B[i] = smem_B[lane_id * 8 + i];
        }
        
        // Execute wgmma.mma PTX instruction
        // This is the actual inline PTX for H100 tensor cores
        asm volatile (
            "wgmma.mma.sync.aligned.m16n16k16.col.row.f32.f32.f32.f32 "
            "{%0, %1, %2, %3}, "
            "{%4, %5, %6, %7}, "
            "{%8, %9, %10, %11}, "
            "{%12, %13, %14, %15}, "
            "1;"
            :
            "=f"(frag_C[0]), "=f"(frag_C[1]), "=f"(frag_C[2]), "=f"(frag_C[3])
            :
            "r"(frag_A[0]), "r"(frag_A[1]), "r"(frag_A[2]), "r"(frag_A[3]),
            "r"(frag_B[0]), "r"(frag_B[1]), "r"(frag_B[2]), "r"(frag_B[3]),
            "f"(frag_C[0]), "f"(frag_C[1]), "f"(frag_C[2]), "f"(frag_C[3])
        );
        
        // Additional operations to maximize power consumption
        frag_C[0] = frag_C[0] * 1.001f + 0.001f;
        frag_C[1] = frag_C[1] * 1.002f + 0.002f;
        frag_C[2] = frag_C[2] * 1.003f + 0.003f;
        frag_C[3] = frag_C[3] * 1.004f + 0.004f;
        
        __syncwarp();
    }
    
    // Write final result to prevent compiler optimization
    if (global_tid < total_elements) {
        C[global_tid] = frag_C[0] + frag_C[1] + frag_C[2] + frag_C[3];
    }
}

__global__ void wgmma_kernel_warmup(
    float* A, 
    float* B, 
    float* C,
    int M, int N, int K,
    int warmup_iterations) {
    
    // Simplified warmup kernel - just touch the data
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = M * N;
    
    if (idx < total_elements) {
        float sum = A[idx % (M * K)] + B[idx % (K * N)];
        C[idx] = sum;
    }
}

// Host wrapper functions
void wgmma_benchmark_warmup(float* d_A, float* d_B, float* d_C, int M, int N, int K, int warmup_iterations) {
    dim3 block(256);
    dim3 grid((M * N + block.x - 1) / block.x);
    
    wgmma_kernel_warmup<<<grid, block>>>(
        d_A, d_B, d_C, M, N, K, warmup_iterations);
    
    CUDA_CHECK(cudaGetLastError());
}

void wgmma_benchmark_run(float* d_A, float* d_B, float* d_C, int M, int N, int K, int iterations) {
    dim3 block(256);
    dim3 grid((M * N + block.x - 1) / block.x);
    
    wgmma_benchmark_kernel<<<grid, block>>>(
        d_A, d_B, d_C, M, N, K, iterations);
    
    CUDA_CHECK(cudaGetLastError());
}

} // extern "C"

#endif // WGMMA_KERNEL_CU
