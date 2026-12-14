#!/usr/bin/env bash
# Course MPI submitter. Slurm copies the batch script, so pass the project
# root as the working directory instead of looking it up inside the job.
set -euo pipefail
source "$(dirname "$0")/cluster_env.sh"
export SLURM_CONF=/opt1/slurm/hpc-slurm.conf
if (( $# < 3 || $# > 4 )) || [[ ! $1 =~ ^[1-9][0-9]*$ || ! $2 =~ ^[1-9][0-9]*$ || ! $3 =~ ^[A-D]$ || ! ${4:-ib} =~ ^(ib|eth)$ ]]; then
    echo "usage: $0 nodes tasks_per_node A|B|C|D [eth]" >&2
    exit 2
fi
cd "$CCL_CLUSTER_ROOT"
[[ -x build/ccl_mpi ]] || { echo "Missing $PWD/build/ccl_mpi. Run scripts/build.sh --cluster mpi" >&2; exit 1; }
[[ -r data/benchmark/input/$3.pgm && -r data/benchmark/output/${3}_labels_seq.csv ]] ||
    { echo "Missing benchmark input or reference for $3" >&2; exit 1; }
name="CCL_MPI_${1}n_${2}t_${3}"
dir="${CCL_LOG_DIR:-$CCL_CLUSTER_ROOT/log}"
if [[ ${4:-ib} == eth ]]; then name="ETH_$name"; fi
mkdir -p "$dir"
sbatch -p cmsc5702_hpc -q cmsc5702 --time=00:10:00 --chdir="$CCL_CLUSTER_ROOT" \
    --nodes="$1" --ntasks="$(( $1 * $2 ))" --ntasks-per-node="$2" \
    --job-name="$name" --output="$dir/${name}_%j.out" --error="$dir/${name}_%j.err" \
    "$CCL_CLUSTER_ROOT/scripts/run_benchmark.sh" mpi "$3" "$2" "${4:-ib}"
