#!/bin/bash

# --- Check for correct number of arguments (3 required, 4th optional) ---
if [ "$#" -lt 3 ] || [ "$#" -gt 4 ]; then
    echo "Usage: $0 <num_nodes> <tasks_per_node> <problem_size> [eth]"
    exit 1
fi

# --- Assign command-line arguments to variables ---
NUM_NODES=$1
TASKS_PER_NODE=$2
PROBLEM_SIZE=$3
NET_CHOICE=${4:-ib} # Default to 'ib' if 4th argument is omitted
TOTAL_TASKS=$(( NUM_NODES * TASKS_PER_NODE ))

# --- Define job-specific variables ---
JOB_NAME="CCL_MPI_${NUM_NODES}n_${TASKS_PER_NODE}t_${PROBLEM_SIZE}"
OUTPUT_FILE="CCL_MPI_${NUM_NODES}n_${TASKS_PER_NODE}t_${PROBLEM_SIZE}_%j.out"
ERROR_FILE="CCL_MPI_${NUM_NODES}n_${TASKS_PER_NODE}t_${PROBLEM_SIZE}_%j.err"
EXECUTABLE="./ccl_mpi"

# --- Configure network interface: Default to InfiniBand; use TCP if 'eth' is passed ---
NET_ENV_CONFIG=""
if [ "$NET_CHOICE" == "eth" ]; then
    NET_ENV_CONFIG=$(cat <<EOF
export UCX_NET_DEVICES=ens3f0np0
export UCX_TLS=shm,tcp
# Bypass the Docker network
export OMPI_MCA_btl_tcp_if_exclude="lo,docker0"
EOF
)
else
    NET_ENV_CONFIG=$(cat <<EOF
export OMPI_MCA_pml=ucx
export OMPI_MCA_osc=ucx
export OMPI_MCA_btl="^tcp,openib"
export UCX_NET_DEVICES=mlx5_0:1
export UCX_TLS=rc_x,rc,sm,self
EOF
)
fi

# --- Create the Slurm job script using a heredoc ---
cat <<EOF > "ccl_mpi.job"
#!/bin/bash
#SBATCH --job-name=${JOB_NAME}
#SBATCH --output=/uac/msc/username/cmsc5702/a2/${OUTPUT_FILE}
#SBATCH --error=/uac/msc/username/cmsc5702/a2/${ERROR_FILE}
# #SBATCH --mail-user=username@cse.cuhk.edu.hk
# #SBATCH --mail-type=ALL
#SBATCH --time=00:10:00 # Wall-clock time limit (e.g., 10 minutes)

#SBATCH --nodes=${NUM_NODES}
#SBATCH --ntasks=${TOTAL_TASKS}
#SBATCH --ntasks-per-node=${TASKS_PER_NODE}

# Create a hostfile based on SLURM allocated nodes
scontrol show hostnames "\$SLURM_NODELIST" | awk '{print \$0" slots=${TASKS_PER_NODE}"}' > "hostfile_\$SLURM_JOB_ID.txt"

# Configure network interface
${NET_ENV_CONFIG}

# Run the MPI program
mpiexec.openmpi --hostfile "hostfile_\$SLURM_JOB_ID.txt" -n ${TOTAL_TASKS} ${EXECUTABLE} ${PROBLEM_SIZE}.pgm

# Clean up the hostfile
rm "hostfile_\$SLURM_JOB_ID.txt"
EOF

# --- Submit the generated job script ---
sbatch -p cmsc5702_hpc -q cmsc5702 ccl_mpi.job
