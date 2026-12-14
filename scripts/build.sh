#!/usr/bin/env bash
# Build whatever sources exist into ./build (local only; never touches Slurm).
#   scripts/build.sh            -> build/ccl_seq, build/ccl_mpi (if src/ccl_mpi.c), build/ccl_cuda (if src/ccl_cuda.cu)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "$ROOT/scripts/toolchain.sh"
mkdir -p "$ROOT/build"; cd "$ROOT/build"
cp "$ROOT/src/helpers.c" "$ROOT/src/helpers.h" .
gcc -O3 "$ROOT/src/ccl_seq.c" helpers.c -o ccl_seq && echo "built ccl_seq"
if [ -f "$ROOT/src/ccl_mpi.c" ]; then
  mpicc -O3 -Wall "$ROOT/src/ccl_mpi.c" helpers.c -o ccl_mpi && echo "built ccl_mpi"
fi
if [ -f "$ROOT/src/ccl_cuda.cu" ]; then
  cp "$ROOT/src/ccl_cuda.cu" "$ROOT/Makefile" .
  make -s NVCC_FLAGS="-O3 ${NVCC_ARCH:--arch=native}" && echo "built ccl_cuda"
fi
