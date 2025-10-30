#ifndef PTX_UTILS_H
#define PTX_UTILS_H

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
#include <cuda_runtime.h>

// Macro for error checking
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = (call); \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(1); \
        } \
    } while(0)

// Memory allocation helpers
void* allocate_host_memory(size_t size);
void* allocate_device_memory(size_t size);
void free_memory(void* ptr, int is_host);

// Timer helpers
typedef struct {
    cudaEvent_t start;
    cudaEvent_t stop;
} BenchmarkTimer;

BenchmarkTimer* create_timer();
void destroy_timer(BenchmarkTimer* timer);
void start_timer(BenchmarkTimer* timer);
double stop_timer(BenchmarkTimer* timer);

// Random data generation
void generate_random_data(void* data, size_t size, float min_val, float max_val);

// Benchmark configuration
typedef struct {
    int iterations;           // Number of benchmark iterations
    int warmup_iterations;    // Number of warmup iterations
    int block_size;           // Block size for kernel launch
    int grid_size;            // Grid size for kernel launch
    size_t data_size;         // Data size in bytes
} BenchmarkConfig;

#endif // PTX_UTILS_H

