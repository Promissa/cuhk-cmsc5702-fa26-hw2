#!/usr/bin/env bash
# Usage: scripts/cluster_sweep.sh [--submit] [mpi|seq|cuda|all] [runs]
set -euo pipefail
source "$(dirname "$0")/cluster_env.sh"
submit=0
if [[ ${1:-} == --submit ]]; then submit=1; shift; fi
what=${1:-all}
runs=${2:-5}
[[ $# -le 2 && $what =~ ^(mpi|seq|cuda|all)$ && $runs =~ ^[1-9][0-9]*$ ]] ||
    { echo "usage: $0 [--submit] [mpi|seq|cuda|all] [runs]" >&2; exit 2; }
dir="$CCL_CLUSTER_ROOT/log/dry-run"
if (( submit )); then
    cd "$CCL_CLUSTER_ROOT"
    for kind in mpi seq cuda; do
        if [[ $what == all || $what == "$kind" ]]; then
            [[ -x build/ccl_$kind ]] || { echo "Missing build/ccl_$kind" >&2; exit 1; }
        fi
    done
    mkdir -p log
    dir=$(mktemp -d "$CCL_CLUSTER_ROOT/log/sweep-$(date +%Y%m%d-%H%M%S).XXXXXX")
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
                    run "$CCL_CLUSTER_ROOT/scripts/sbatch_ccl_mpi.sh" "${layout%:*}" "${layout#*:}" "$img"
                done
            else
                base="$dir/${kind}_${img}_r$r"
                run srun -q cmsc5702 "${resources[@]}" -N1 -n1 --chdir="$CCL_CLUSTER_ROOT" \
                    --output="$base.out" --error="$base.err" "$CCL_CLUSTER_ROOT/scripts/run_benchmark.sh" "$kind" "$img"
            fi
        done
    done
done
