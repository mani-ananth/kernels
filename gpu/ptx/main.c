#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <cuda_runtime.h>
#include "utils.h"

// Forward declarations for CUDA kernels
void wgmma_benchmark_warmup(float* d_A, float* d_B, float* d_C, int M, int N, int K, int warmup_iterations);
void wgmma_benchmark_run(float* d_A, float* d_B, float* d_C, int M, int N, int K, int iterations);

typedef struct {
    char* kernel_name;
    int M;
    int N;
    int K;
    int warmup_iterations;
    int benchmark_iterations;
    float min_val;
    float max_val;
} BenchmarkArgs;

void print_usage(const char* program_name) {
    printf("Usage: %s [OPTIONS] kernel_name\n", program_name);
    printf("\nOptions:\n");
    printf("  -M <int>       Matrix M dimension (default: 1024)\n");
    printf("  -N <int>       Matrix N dimension (default: 1024)\n");
    printf("  -K <int>       Matrix K dimension (default: 1024)\n");
    printf("  -w <int>       Warmup iterations (default: 10)\n");
    printf("  -i <int>       Benchmark iterations (default: 100)\n");
    printf("  -h             Show this help message\n");
    printf("\nAvailable kernels:\n");
    printf("  wgmma          H100 tensor core wgmma operations\n");
    printf("\nExample:\n");
    printf("  %s -M 2048 -N 2048 -K 2048 -i 1000 wgmma\n", program_name);
}

BenchmarkArgs parse_args(int argc, char* argv[]) {
    BenchmarkArgs args = {
        .kernel_name = NULL,
        .M = 1024,
        .N = 1024,
        .K = 1024,
        .warmup_iterations = 10,
        .benchmark_iterations = 100,
        .min_val = -1.0f,
        .max_val = 1.0f
    };
    
    int opt;
    while ((opt = getopt(argc, argv, "M:N:K:w:i:h")) != -1) {
        switch (opt) {
            case 'M':
                args.M = atoi(optarg);
                if (args.M <= 0) {
                    fprintf(stderr, "Error: M must be positive\n");
                    exit(1);
                }
                break;
            case 'N':
                args.N = atoi(optarg);
                if (args.N <= 0) {
                    fprintf(stderr, "Error: N must be positive\n");
                    exit(1);
                }
                break;
            case 'K':
                args.K = atoi(optarg);
                if (args.K <= 0) {
                    fprintf(stderr, "Error: K must be positive\n");
                    exit(1);
                }
                break;
            case 'w':
                args.warmup_iterations = atoi(optarg);
                if (args.warmup_iterations < 0) {
                    fprintf(stderr, "Error: warmup iterations must be non-negative\n");
                    exit(1);
                }
                break;
            case 'i':
                args.benchmark_iterations = atoi(optarg);
                if (args.benchmark_iterations <= 0) {
                    fprintf(stderr, "Error: benchmark iterations must be positive\n");
                    exit(1);
                }
                break;
            case 'h':
                print_usage(argv[0]);
                exit(0);
            default:
                fprintf(stderr, "Try '%s -h' for more information.\n", argv[0]);
                exit(1);
        }
    }
    
    if (optind >= argc) {
        fprintf(stderr, "Error: kernel name required\n");
        print_usage(argv[0]);
        exit(1);
    }
    
    args.kernel_name = argv[optind];
    return args;
}

void run_wgmma_benchmark(const BenchmarkArgs* args) {
    printf("\n=== WGMMA Benchmark Configuration ===\n");
    printf("Matrix Dimensions: M=%d, N=%d, K=%d\n", args->M, args->N, args->K);
    printf("Warmup iterations: %d\n", args->warmup_iterations);
    printf("Benchmark iterations: %d\n", args->benchmark_iterations);
    
    // Calculate memory sizes
    size_t size_A = args->M * args->K * sizeof(float);
    size_t size_B = args->K * args->N * sizeof(float);
    size_t size_C = args->M * args->N * sizeof(float);
    
    printf("Memory usage: A=%.2f MB, B=%.2f MB, C=%.2f MB\n", 
           size_A / 1e6, size_B / 1e6, size_C / 1e6);
    
    // Allocate host memory
    float* h_A = (float*)allocate_host_memory(size_A);
    float* h_B = (float*)allocate_host_memory(size_B);
    float* h_C = (float*)allocate_host_memory(size_C);
    
    // Generate random data
    printf("\nGenerating random data...\n");
    generate_random_data(h_A, size_A, args->min_val, args->max_val);
    generate_random_data(h_B, size_B, args->min_val, args->max_val);
    memset(h_C, 0, size_C);
    
    // Allocate device memory
    float* d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, size_A));
    CUDA_CHECK(cudaMalloc(&d_B, size_B));
    CUDA_CHECK(cudaMalloc(&d_C, size_C));
    
    // Copy data to device
    CUDA_CHECK(cudaMemcpy(d_A, h_A, size_A, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, size_B, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_C, 0, size_C));
    
    // Sync before warmup
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Warmup loop
    if (args->warmup_iterations > 0) {
        printf("\nRunning warmup...\n");
        for (int i = 0; i < args->warmup_iterations; i++) {
            wgmma_benchmark_warmup(d_A, d_B, d_C, args->M, args->N, args->K, 1);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    
    // Benchmark loop
    printf("\nRunning benchmark...\n");
    BenchmarkTimer* timer = create_timer();
    
    start_timer(timer);
    for (int i = 0; i < args->benchmark_iterations; i++) {
        wgmma_benchmark_run(d_A, d_B, d_C, args->M, args->N, args->K, 100);
    }
    double total_time = stop_timer(timer);
    
    // Verify results by copying back
    CUDA_CHECK(cudaMemcpy(h_C, d_C, size_C, cudaMemcpyDeviceToHost));
    
    // Print results
    printf("\n=== Results ===\n");
    printf("Total time: %.6f seconds\n", total_time);
    printf("Time per iteration: %.6f seconds\n", total_time / args->benchmark_iterations);
    printf("Throughput: %.2f iterations/sec\n", args->benchmark_iterations / total_time);
    printf("Bandwidth: %.2f GB/s\n", (size_A + size_B + size_C) * args->benchmark_iterations / total_time / 1e9);
    
    // Sample output for verification
    printf("Sample output values: C[0]=%.6f, C[1000]=%.6f, C[%d]=%.6f\n", 
           h_C[0], h_C[1000], args->M * args->N - 1, h_C[args->M * args->N - 1]);
    
    // Cleanup
    destroy_timer(timer);
    free_memory(h_A, 1);
    free_memory(h_B, 1);
    free_memory(h_C, 1);
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
}

int main(int argc, char* argv[]) {
    printf("PTX Microbenchmark Suite for NVIDIA GPU Power Characterization\n");
    printf("==============================================================\n");
    
    BenchmarkArgs args = parse_args(argc, argv);
    
    // Print GPU info
    int device_count;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count == 0) {
        fprintf(stderr, "Error: No CUDA devices found\n");
        exit(1);
    }
    
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("\nGPU Information:\n");
    printf("  Name: %s\n", prop.name);
    printf("  Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("  Global Memory: %.2f GB\n", prop.totalGlobalMem / 1e9);
    printf("  Multiprocessors: %d\n", prop.multiProcessorCount);
    
    // Launch appropriate kernel
    if (strcmp(args.kernel_name, "wgmma") == 0) {
        run_wgmma_benchmark(&args);
    } else {
        fprintf(stderr, "Error: Unknown kernel '%s'\n", args.kernel_name);
        printf("Available kernels: wgmma\n");
        exit(1);
    }
    
    printf("\nBenchmark completed successfully.\n");
    return 0;
}

