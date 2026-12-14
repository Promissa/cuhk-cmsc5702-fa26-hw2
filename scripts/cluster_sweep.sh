#!/usr/bin/env bash
# Usage: scripts/cluster_sweep.sh [--submit] [mpi|seq|cuda|all] [runs]
set -euo pipefail
cd "$(dirname "$0")/.."
submit=0
if [[ ${1:-} == --submit ]]; then submit=1; shift; fi
what=${1:-all}
runs=${2:-5}
[[ $# -le 2 && $what =~ ^(mpi|seq|cuda|all)$ && $runs =~ ^[1-9][0-9]*$ ]] ||
    { echo "usage: $0 [--submit] [mpi|seq|cuda|all] [runs]" >&2; exit 2; }
dir="$PWD/log/dry-run"
if (( submit )); then
    for kind in mpi seq cuda; do
        if [[ $what == all || $what == "$kind" ]]; then
            [[ -x build/ccl_$kind ]] || { echo "Missing build/ccl_$kind" >&2; exit 1; }
        fi
    done
    mkdir -p log
    dir=$(mktemp -d "$PWD/log/sweep-$(date +%Y%m%d-%H%M%S).XXXXXX")
    echo "Logs: $dir"
fi
export CCL_LOG_DIR="$dir"
run() {
    if (( submit )); then
        "$@"
    else
        printf '[dry-run] %s\n' "$*"
    fi
}
for kind in mpi seq cuda; do
    [[ $what == all || $what == "$kind" ]] || continue
    export SLURM_CONF=/opt1/slurm/hpc-slurm.conf
    resources=(-p cmsc5702_hpc -c 1)
    if [[ $kind == cuda ]]; then
        export SLURM_CONF=/opt1/slurm/gpu-slurm.conf
        resources=(-p cmsc5702_gpu --gres=gpu:1)
    fi
    for ((r=1; r<=runs; r++)); do
        for img in A B C D; do
            if [[ $kind == mpi ]]; then
                for layout in 1:1 1:2 1:4 2:4 4:4 4:8 4:16; do
                    run scripts/sbatch_ccl_mpi.sh "${layout%:*}" "${layout#*:}" "$img"
                done
            else
                base="$dir/${kind}_${img}_r$r"
                run srun -q cmsc5702 "${resources[@]}" -N1 -n1 --chdir="$PWD" \
                    --output="$base.out" --error="$base.err" scripts/run_benchmark.sh "$kind" "$img"
            fi
        done
    done
done
