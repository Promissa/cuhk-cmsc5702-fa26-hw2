#!/usr/bin/env bash
# Correctness check against the sequential reference CSVs.
#   scripts/verify.sh seq|mpi|cuda [np]
# Runs build/ccl_<impl> on every test + benchmark image in a scratch copy and cmp's
# <img>_labels_<impl>.csv with data/*/output/<img>_labels_seq.csv.
set -euo pipefail
IMPL=${1:?usage: verify.sh seq|mpi|cuda [np]}; NP=${2:-4}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
[[ $IMPL =~ ^(mpi|seq|cuda)$ && $NP =~ ^[1-9][0-9]*$ ]] || exit 2
if [[ -z ${SLURM_JOB_ID:-} ]]; then source "$ROOT/scripts/toolchain.sh"; fi
mkdir -p "$ROOT/log"
exec > >(tee "$ROOT/log/verify_${IMPL}_$(date +%Y%m%d-%H%M%S)_$$.log") 2>&1
BIN="$ROOT/build/ccl_$IMPL"; [ -x "$BIN" ] || { echo "missing $BIN (run scripts/build.sh)"; exit 2; }
WORK=$(mktemp -d "$ROOT/build/verify_${IMPL}.XXXXXXXX")
trap 'rm -rf -- "$WORK"' EXIT
pass=0; fail=0
for set in test benchmark; do
  for img in "$ROOT"/data/$set/input/*; do
    name=$(basename "$img"); stem=${name%.*}
    ref="$ROOT/data/$set/output/${stem}_labels_seq.csv"
    cp "$img" "$WORK/"
    case $IMPL in
      mpi) cmd=(mpiexec --oversubscribe -n "$NP" "$BIN" "$WORK/$name") ;;
      *)   cmd=("$BIN" "$WORK/$name") ;;
    esac
    rc=0
    out=$("${cmd[@]}" 2>&1) || rc=$?
    iters=$(grep -o 'in [0-9]* iterations' <<<"$out" | grep -o '[0-9]*' || true)
    t=$(grep -o 'Elapsed time: [0-9.]*' <<<"$out" | grep -o '[0-9.]*$' || true)
    if [ ! -f "$ref" ]; then
      printf "%-6s %-22s (no reference; iters=%s)\n" "FAIL" "$name" "$iters"; fail=$((fail+1)); continue
    fi
    if [[ $rc == 0 && $out == *"Converged successfully"* ]] && cmp -s "$WORK/${stem}_labels_${IMPL}.csv" "$ref"; then
      printf "PASS   %-22s iters=%-6s t=%ss\n" "$name" "$iters" "$t"; pass=$((pass+1))
    else
      printf "FAIL   %-22s rc=%s\n" "$name" "$rc"; echo "$out" | tail -5 | sed 's/^/    /'; fail=$((fail+1))
    fi
  done
done
echo "== $IMPL${2:+ np=$NP}: $pass passed, $fail failed"
(( fail == 0 && pass > 0 ))
