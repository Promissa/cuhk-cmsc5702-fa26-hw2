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
for kind in seq mpi cuda; do
    [[ " $* " == *" all "* || " $* " == *" $kind "* ]] || continue
    export SLURM_CONF=/opt1/slurm/hpc-slurm.conf
    opts=(-p cmsc5702_hpc)
    flags=(CC=cc MPICC=/usr/bin/mpicc.openmpi)
    if [[ $kind == cuda ]]; then
        export SLURM_CONF=/opt1/slurm/gpu-slurm.conf
        opts=(-p cmsc5702_gpu --gres=gpu:1)
        flags=(NVCC_FLAGS=-O3)
    fi
    srun -q cmsc5702 -N1 -n1 --time=00:10:00 "${opts[@]}" --chdir="$CCL_CLUSTER_ROOT" \
        make -B "${flags[@]}" "$kind"
done
