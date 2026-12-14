#!/usr/bin/env bash
# Benchmark sweep for the CMSC5702 cluster.  RUN THIS ON THE CLUSTER, from the
# directory that holds ccl_seq, ccl_mpi, ccl_cuda, sbatch_ccl_mpi.sh and A-D.pgm.
#
# DRY RUN BY DEFAULT: it only prints what it would do. Nothing is submitted
# unless you pass --submit.
#
#   ./cluster_sweep.sh [--submit] [mpi|seq|cuda|all] [runs=5]
#
#   mpi  : 4 images x 7 process counts x <runs> jobs via sbatch_ccl_mpi.sh
#          (node layout matches the Excel template, plus p = 1 as 1 node x 1 task).
#          Output: CCL_MPI_<nodes>n_<tpn>t_<X>_<jobid>.out (written by that script).
#   seq  : srun ccl_seq, one CPU of an HPC node -> results/seq_<X>_r<k>.out
#   cuda : srun ccl_cuda, one GPU                -> results/cuda_<X>_r<k>.out
#
# Before the first real run: edit the /uac/msc/username/... paths inside
# sbatch_ccl_mpi.sh, and build everything with -O3 on the cluster.
# Optional: export CCL_K=<k> to override the MPI convergence-check interval
# (read by rank 0 and broadcast, so it reaches every node).
set -euo pipefail

SUBMIT=0
if [ "${1:-}" = "--submit" ]; then SUBMIT=1; shift; fi
WHAT=${1:-all}
RUNS=${2:-5}
IMAGES=(A B C D)
# nodes:tasks_per_node for p = 1, 2, 4, 8, 16, 32, 64 (template layout)
LAYOUTS=(1:1 1:2 1:4 2:4 4:4 4:8 4:16)

run() {
  if [ $SUBMIT -eq 1 ]; then echo "+ $*"; "$@"; else echo "[dry-run] $*"; fi
}

mkdir -p results

if [ "$WHAT" = mpi ] || [ "$WHAT" = all ]; then
  for r in $(seq 1 "$RUNS"); do
    for img in "${IMAGES[@]}"; do
      for lay in "${LAYOUTS[@]}"; do
        run ./sbatch_ccl_mpi.sh "${lay%%:*}" "${lay##*:}" "$img"
      done
    done
  done
fi

if [ "$WHAT" = seq ] || [ "$WHAT" = all ]; then
  for r in $(seq 1 "$RUNS"); do
    for img in "${IMAGES[@]}"; do
      if [ $SUBMIT -eq 1 ]; then
        echo "+ srun ccl_seq $img (run $r)"
        srun -p cmsc5702_hpc -q cmsc5702 -c 1 ./ccl_seq "$img.pgm" > "results/seq_${img}_r${r}.out" 2>&1 || true
      else
        echo "[dry-run] srun -p cmsc5702_hpc -q cmsc5702 -c 1 ./ccl_seq $img.pgm > results/seq_${img}_r${r}.out"
      fi
    done
  done
fi

if [ "$WHAT" = cuda ] || [ "$WHAT" = all ]; then
  for r in $(seq 1 "$RUNS"); do
    for img in "${IMAGES[@]}"; do
      if [ $SUBMIT -eq 1 ]; then
        echo "+ srun ccl_cuda $img (run $r)"
        srun -q cmsc5702 -p cmsc5702_gpu --gres=gpu:1 ./ccl_cuda "$img.pgm" > "results/cuda_${img}_r${r}.out" 2>&1 || true
      else
        echo "[dry-run] srun -q cmsc5702 -p cmsc5702_gpu --gres=gpu:1 ./ccl_cuda $img.pgm > results/cuda_${img}_r${r}.out"
      fi
    done
  done
fi

[ $SUBMIT -eq 1 ] || echo "(dry run only -- re-run with --submit on the cluster to execute)"
