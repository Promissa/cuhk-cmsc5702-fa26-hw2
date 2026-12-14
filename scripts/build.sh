#!/usr/bin/env bash
# Usage: scripts/build.sh [--cluster] [seq|mpi|cuda|all ...]
set -euo pipefail
cd "$(dirname "$0")/.."
cluster=0
if [[ ${1:-} == --cluster ]]; then
    cluster=1
    shift
    source scripts/cluster_env.sh
    cd "$CCL_CLUSTER_ROOT"
fi
if (( ! $# )); then set -- all; fi
for kind in "$@"; do
    [[ $kind =~ ^(seq|mpi|cuda|all)$ ]] || { echo "Unknown target: $kind" >&2; exit 2; }
done
mkdir -p build log
exec > >(tee "$PWD/log/build-$(date +%Y%m%d-%H%M%S)-$$.log") 2>&1
if (( ! cluster )); then
    source scripts/toolchain.sh
    make -B CFLAGS="-O3 -Wall" NVCC_FLAGS="-O3 ${NVCC_ARCH:--arch=native}" "$@"
    exit
fi
# Tutorial 2, pp. 23–24. Run from the shared root, with sources in src/.
targets=" $* "
if [[ $targets == *" all "* || $targets == *" mpi "* ]]; then
    export SLURM_CONF=/opt1/slurm/hpc-slurm.conf
    sinfo -p cmsc5702_hpc
    srun -p cmsc5702_hpc -q cmsc5702 \
        --nodes=1 --ntasks=1 --time=00:10:00 \
        /usr/bin/mpicc.openmpi -O3 \
        src/ccl_mpi.c src/helpers.c -o build/ccl_mpi
fi
if [[ $targets == *" all "* || $targets == *" seq "* ]]; then
    cc -O3 src/ccl_seq.c src/helpers.c -o build/ccl_seq
fi
if [[ $targets == *" all "* || $targets == *" cuda "* ]]; then
    export SLURM_CONF=/opt1/slurm/gpu-slurm.conf
    srun -q cmsc5702 -p cmsc5702_gpu --gres=gpu:1 \
        make -B NVCC_FLAGS=-O3 cuda
fi
