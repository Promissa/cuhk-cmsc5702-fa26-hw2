#!/bin/bash
# Internal Slurm entry point. The working directory is the shared repo root.
set -euo pipefail
kind=$1
img=$2
[[ $kind =~ ^(seq|mpi|cuda)$ && $img =~ ^[A-D]$ ]] || exit 2
bin="$PWD/build/ccl_$kind"
ref="$PWD/data/benchmark/output/${img}_labels_seq.csv"
[[ -x $bin ]] || { echo "Cannot execute $bin on $(hostname)" >&2; exit 1; }
# helpers.c writes next to the input. Keep ranks on shared storage and
# isolate each run so concurrent jobs cannot overwrite each other's files.
work=$(mktemp -d "$PWD/build/run.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
cp "data/benchmark/input/$img.pgm" "$work/"
echo "Job ${SLURM_JOB_ID:-local} on ${SLURM_JOB_NODELIST:-$(hostname)}"
launcher=()
if [[ $kind == mpi ]]; then
    scontrol show hostnames "$SLURM_JOB_NODELIST" |
        awk -v slots="$3" '{print $0 " slots=" slots}' > "$work/hosts"
    cat "$work/hosts"
    if [[ $4 == eth ]]; then
        export UCX_NET_DEVICES=ens3f0np0 UCX_TLS=shm,tcp
        export OMPI_MCA_btl_tcp_if_exclude=lo,docker0
    else
        export OMPI_MCA_pml=ucx OMPI_MCA_osc=ucx OMPI_MCA_btl='^tcp,openib'
        export UCX_NET_DEVICES=mlx5_0:1 UCX_TLS=rc_x,rc,sm,self
    fi
    launcher=(mpiexec.openmpi --hostfile "$work/hosts" -n "$SLURM_NTASKS")
elif [[ $kind == cuda ]]; then
    export LD_LIBRARY_PATH="/usr/local/cuda-13.4/lib64:${LD_LIBRARY_PATH:-}"
fi
"${launcher[@]}" "$bin" "$work/$img.pgm" | tee "$work/stdout"
grep -q '^Converged successfully in ' "$work/stdout"
cmp "$work/${img}_labels_${kind}.csv" "$ref"
test -s "$work/${img}_labels_${kind}.ppm"
echo "CCL verification PASS"
