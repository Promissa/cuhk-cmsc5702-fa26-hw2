#!/usr/bin/env bash
# Local build using the scratch toolchain. On the cluster, use make directly.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "$ROOT/scripts/toolchain.sh"
exec make -C "$ROOT" -B CFLAGS="-O3 -Wall" NVCC_FLAGS="-O3 ${NVCC_ARCH:--arch=native}" all
