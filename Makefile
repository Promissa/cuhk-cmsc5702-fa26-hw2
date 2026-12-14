# From the repository root, write binaries to build/. Also support a flat
# cluster directory containing this Makefile, helpers and the CCL sources.
SRC_DIR := $(if $(wildcard src/helpers.h),src,.)
BUILD_DIR ?= $(if $(filter src,$(SRC_DIR)),build,.)
CC = gcc
CFLAGS ?= -O3
NVCC ?= nvcc
NVCC_FLAGS ?= -O3
CUDA_PATH ?= /usr/local/cuda-13.4
export PATH := $(CUDA_PATH)/bin:$(PATH)
export LD_LIBRARY_PATH := $(CUDA_PATH)/lib64:$(LD_LIBRARY_PATH)

# The course launcher uses Open MPI. A C++ wrapper must compile these files as C.
MPICXX ?= $(shell command -v mpic++.openmpi || command -v mpic++ || command -v mpicxx.openmpi || command -v mpicxx)
MPICC ?= $(shell command -v mpicc.openmpi || command -v mpicc)
MPI_CC = $(if $(MPICC),$(MPICC),$(if $(MPICXX),$(MPICXX) -x c,$(error No MPI compiler found. Load Open MPI or set MPICC or MPICXX)))

ifeq ($(DEBUG),1)
CUDA_TARGET := ccl_cuda_db
NVCC_FLAGS = -g -G -DDEBUG
else
CUDA_TARGET := ccl_cuda
endif

PROGRAMS := ccl_seq ccl_mpi $(CUDA_TARGET)
HELPERS := $(SRC_DIR)/helpers.c $(SRC_DIR)/helpers.h

.PHONY: all seq mpi cuda clean
# Preserve the starter's CUDA-only build when only CUDA sources are staged.
all: $(if $(wildcard $(SRC_DIR)/ccl_seq.c),seq) $(if $(wildcard $(SRC_DIR)/ccl_mpi.c),mpi) cuda
seq: $(BUILD_DIR)/ccl_seq
mpi: $(BUILD_DIR)/ccl_mpi
cuda: $(BUILD_DIR)/$(CUDA_TARGET)

ifneq ($(BUILD_DIR),.)
.PHONY: $(PROGRAMS)
$(PROGRAMS): %: $(BUILD_DIR)/%
$(BUILD_DIR):
	mkdir -p $@
endif

$(BUILD_DIR)/ccl_seq: $(SRC_DIR)/ccl_seq.c $(HELPERS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) $< $(SRC_DIR)/helpers.c -o $@

$(BUILD_DIR)/ccl_mpi: $(SRC_DIR)/ccl_mpi.c $(HELPERS) | $(BUILD_DIR)
	$(MPI_CC) $(CFLAGS) $< $(SRC_DIR)/helpers.c -o $@

$(BUILD_DIR)/$(CUDA_TARGET): $(SRC_DIR)/ccl_cuda.cu $(HELPERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $< $(SRC_DIR)/helpers.c -o $@

clean:
	rm -f $(addprefix $(BUILD_DIR)/,ccl_seq ccl_mpi ccl_cuda ccl_cuda_db)
