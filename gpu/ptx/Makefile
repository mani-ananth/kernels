# Makefile for PTX Microbenchmarks

# Compiler and flags
NVCC = nvcc
CC = gcc
CUDAFLAGS = -arch=sm_90 -O3 -std=c++17 --compiler-options -Wall -lineinfo
CFLAGS = -Wall -Wextra -O3
INCLUDES = -I.
LIBS = -lcudart -lcurand

# Directories
SRC_DIR = .
OBJ_DIR = ./obj
BIN_DIR = ./bin

# Source files
CUDA_SOURCES = wgmma_kernel.cu
C_SOURCES = main.c utils.c

# Object files
CUDA_OBJECTS = $(patsubst %.cu, $(OBJ_DIR)/%.o, $(CUDA_SOURCES))
C_OBJECTS = $(patsubst %.c, $(OBJ_DIR)/%.o, $(C_SOURCES))
ALL_OBJECTS = $(CUDA_OBJECTS) $(C_OBJECTS)

# Target binary
TARGET = $(BIN_DIR)/ptx_benchmark

# Default target
all: $(TARGET)

# Create directories
$(OBJ_DIR):
	mkdir -p $(OBJ_DIR)

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

# Compile CUDA sources
$(OBJ_DIR)/%.o: $(SRC_DIR)/%.cu | $(OBJ_DIR)
	$(NVCC) $(CUDAFLAGS) $(INCLUDES) -c $< -o $@

# Compile C sources
$(OBJ_DIR)/%.o: $(SRC_DIR)/%.c | $(OBJ_DIR)
	$(CC) $(CFLAGS) $(INCLUDES) -c $< -o $@

# Link everything
$(TARGET): $(ALL_OBJECTS) | $(BIN_DIR)
	$(NVCC) $(CUDAFLAGS) $(ALL_OBJECTS) -o $@ $(LIBS)

# Clean
clean:
	rm -rf $(OBJ_DIR) $(BIN_DIR)

# Rebuild
rebuild: clean all

# Install (optional)
install: $(TARGET)
	@echo "Installing to /usr/local/bin..."
	cp $(TARGET) /usr/local/bin/

# Help
help:
	@echo "PTX Microbenchmark Suite Build System"
	@echo ""
	@echo "Targets:"
	@echo "  all       - Build the benchmark binary (default)"
	@echo "  clean     - Remove build artifacts"
	@echo "  rebuild   - Clean and rebuild"
	@echo "  install   - Install to /usr/local/bin"
	@echo "  help      - Show this help message"
	@echo ""
	@echo "Usage:"
	@echo "  make                    # Build the benchmark"
	@echo "  make clean              # Clean build artifacts"
	@echo "  ./bin/ptx_benchmark -h  # See benchmark options"

.PHONY: all clean rebuild install help

