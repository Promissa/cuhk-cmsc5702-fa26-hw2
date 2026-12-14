# Compiler
NVCC = nvcc

# Directories & Files
CUDA_PATH = /usr/local/cuda-13.4
SRC_CU = ccl_cuda.cu
SRC_C = helpers.c
TARGET = ccl_cuda

# Compiler flags
NVCC_FLAGS = -O3
DEBUG_FLAGS = -g -G -DDEBUG

# Set environment variables
export PATH := $(CUDA_PATH)/bin:$(PATH)
export LD_LIBRARY_PATH := $(CUDA_PATH)/lib64:$(LD_LIBRARY_PATH)

# Determine the output target and flags depending on whether DEBUG is set
ifeq ($(DEBUG), 1)
    TARGET := $(TARGET)_db
    NVCC_FLAGS = $(DEBUG_FLAGS)
endif

# Build the executable
$(TARGET): $(SRC_CU) $(SRC_C) helpers.h
	$(NVCC) $(NVCC_FLAGS) $(SRC_CU) $(SRC_C) -o $(TARGET)

# Clean the build
.PHONY: clean
clean:
	rm -f $(TARGET) $(TARGET)_db ccl_cuda_db