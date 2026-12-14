#!/usr/bin/env bash
# Usage: scripts/cluster_sweep.sh [--submit] [mpi|seq|cuda|all] [runs]
# Resume MPI only: scripts/cluster_sweep.sh --resume log/sweep-... [runs]
set -euo pipefail
source "$(dirname "$0")/cluster_env.sh"
submit=0
resume=
if [[ ${1:-} == --resume ]]; then
    resume=${2:?provide the original log/sweep-... directory}
    shift 2
    set -- mpi "$@"
    submit=1
elif [[ ${1:-} == --submit ]]; then
    submit=1
    shift
fi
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
    if [[ -n $resume ]]; then
        dir=$(cd "$resume" && pwd)
        [[ $dir == "$CCL_CLUSTER_ROOT"/log/sweep-* ]] || { echo "Expected log/sweep-..." >&2; exit 2; }
    else
        dir=$(mktemp -d "$CCL_CLUSTER_ROOT/log/sweep-$(date +%Y%m%d-%H%M%S).XXXXXX")
    fi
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
# Count verified runs once, before submitting any new jobs. Wait for prior
# jobs to drain first because pending jobs may not yet have output files.
declare -A completed=()
wait_for_slot() {
    local limit=$1 jobs
    while true; do
        jobs=$(squeue -h -u "$USER" --qos=cmsc5702 -o '%i' | wc -l)
        (( jobs < limit )) && return 0
        echo "Waiting for a QoS slot ($jobs active, threshold $limit)" >&2
        sleep 30
    done
}

submit_mpi() {
    local result
    if (( ! submit )); then
        run "$CCL_CLUSTER_ROOT/scripts/sbatch_ccl_mpi.sh" "$@"
        return
    fi
    while true; do
        wait_for_slot "$limit"
        if result=$("$CCL_CLUSTER_ROOT/scripts/sbatch_ccl_mpi.sh" "$@" 2>&1); then
            echo "$result"
            return 0
        fi
        echo "$result" >&2
        [[ $result == *QOSMaxSubmitJobPerUserLimit* ]] || return 1
        sleep 30
    done
}

for kind in mpi seq cuda; do
    [[ $what == all || $what == "$kind" ]] || continue
    export SLURM_CONF=/opt1/slurm/hpc-slurm.conf
    resources=(-p cmsc5702_hpc -c 1)
    if [[ $kind == mpi && $submit == 1 ]]; then
        limit=${CCL_MAX_SUBMITTED:-4}
        [[ $limit =~ ^[1-9][0-9]*$ ]] || { echo "Invalid CCL_MAX_SUBMITTED" >&2; exit 2; }
        if [[ -n $resume ]]; then
            wait_for_slot 1
            for file in "$dir"/CCL_MPI_*.out; do
                [[ -f $file ]] || continue
                [[ ${file##*/} =~ ^CCL_MPI_([0-9]+)n_([0-9]+)t_([A-D])_[0-9]+\.out$ ]] || continue
                key="${BASH_REMATCH[1]}:${BASH_REMATCH[2]}:${BASH_REMATCH[3]}"
                if grep -Fxq 'CCL verification PASS' "$file"; then
                    completed[$key]=$(( ${completed[$key]:-0} + 1 ))
                fi
            done
        fi
    elif [[ $kind == seq && $what == all && $submit == 1 ]]; then
        wait_for_slot 1
    fi
    if [[ $kind == cuda ]]; then
        export SLURM_CONF=/opt1/slurm/gpu-slurm.conf
        resources=(-p cmsc5702_gpu --gres=gpu:1)
    fi
    for ((r=1; r<=runs; r++)); do
        for img in A B C D; do
            if [[ $kind == mpi ]]; then
                for layout in 1:1 1:2 1:4 2:4 4:4 4:8 4:16; do
                    key="$layout:$img"
                    if (( r <= ${completed[$key]:-0} )); then continue; fi
                    submit_mpi "${layout%:*}" "${layout#*:}" "$img"
                done
            else
                base="$dir/${kind}_${img}_r$r"
                run srun -q cmsc5702 "${resources[@]}" -N1 -n1 --chdir="$CCL_CLUSTER_ROOT" \
                    --output="$base.out" --error="$base.err" "$CCL_CLUSTER_ROOT/scripts/run_benchmark.sh" "$kind" "$img"
            fi
        done
    done
done
