#include "utils.h"

void* allocate_host_memory(size_t size) {
    void* ptr = malloc(size);
    if (!ptr) {
        fprintf(stderr, "Failed to allocate host memory: %zu bytes\n", size);
        exit(1);
    }
    return ptr;
}

void* allocate_device_memory(size_t size) {
    void* ptr;
    CUDA_CHECK(cudaMalloc(&ptr, size));
    return ptr;
}

void free_memory(void* ptr, int is_host) {
    if (is_host) {
        free(ptr);
    } else {
        CUDA_CHECK(cudaFree(ptr));
    }
}

BenchmarkTimer* create_timer() {
    BenchmarkTimer* timer = (BenchmarkTimer*)malloc(sizeof(BenchmarkTimer));
    CUDA_CHECK(cudaEventCreate(&timer->start));
    CUDA_CHECK(cudaEventCreate(&timer->stop));
    return timer;
}

void destroy_timer(BenchmarkTimer* timer) {
    CUDA_CHECK(cudaEventDestroy(timer->start));
    CUDA_CHECK(cudaEventDestroy(timer->stop));
    free(timer);
}

void start_timer(BenchmarkTimer* timer) {
    CUDA_CHECK(cudaEventRecord(timer->start));
}

double stop_timer(BenchmarkTimer* timer) {
    float milliseconds = 0.0;
    CUDA_CHECK(cudaEventRecord(timer->stop));
    CUDA_CHECK(cudaEventSynchronize(timer->stop));
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, timer->start, timer->stop));
    return milliseconds * 1e-3; // Convert to seconds
}

void generate_random_data(void* data, size_t size, float min_val, float max_val) {
    float* float_data = (float*)data;
    size_t num_elements = size / sizeof(float);
    
    srand(time(NULL));
    for (size_t i = 0; i < num_elements; i++) {
        float_data[i] = min_val + (max_val - min_val) * ((float)rand() / RAND_MAX);
    }
}

