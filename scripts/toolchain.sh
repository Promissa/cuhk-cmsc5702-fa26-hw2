# Source this file: puts the local (pip-installed, no-sudo) OpenMPI + nvcc on PATH.
#   source scripts/toolchain.sh
# Re-create if the scratchpad was wiped:
#   pip3 install --prefix $SP/mpi openmpi ; pip3 install --target $SP/tc nvidia-cuda-nvcc nvidia-cuda-runtime
SP=${CCL_TOOLCHAIN:-/tmp/claude-1000/s/191106858379/scratchpad}
if [ -d "$SP/mpi/local/bin" ]; then
    export OPAL_PREFIX="$SP/mpi/local"
    export PATH="$SP/mpi/local/bin:$PATH"
    export LD_LIBRARY_PATH="$SP/mpi/local/lib:$SP/mpi/local/lib/openmpi:${LD_LIBRARY_PATH:-}"
fi
if [ -d "$SP/tc/nvidia/cu13/bin" ]; then
    export PATH="$SP/tc/nvidia/cu13/bin:$SP/tc/bin:$PATH"
    export LD_LIBRARY_PATH="$SP/tc/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"
fi
