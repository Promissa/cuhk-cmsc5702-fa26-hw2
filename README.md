# CMSC5702 Assignment 2: Parallel Iterative Connected-Component Labeling

CUHK CMSC5702 (Advanced Topics in Parallel / Distributed Systems), 2026-27 Term 1.
Source of truth: `handout.pdf`. This file summarises it; check the PDF if anything here seems to disagree with it.

## Goal

Parallelise the supplied **sequential iterative CCL** program (`src/ccl_seq.c`) twice, then benchmark and analyse both versions:

1. **MPI** (`ccl_mpi.c`): distributed memory, 2-D block (checkerboard) decomposition, halo exchange.
2. **CUDA** (`ccl_cuda.cu`): one NVIDIA GPU, one thread per pixel (tiled shared-memory version is an optional challenge).
3. **Performance analysis**: speedup, efficiency, Karp-Flatt metric, isoefficiency relation, scalability function. Compare the model with measurements.

### Course learning objectives
- Advanced MPI: point-to-point / collective communication on a 2-D Cartesian process topology.
- Performance analysis (scalability, isoefficiency) through benchmarking.
- Implementing a parallel algorithm in CUDA on a GPGPU.

## The algorithm (must be preserved)

Minimum-label propagation with **4-connectivity** and Jacobi-style double buffering (`labels` → `next_labels`, then swap):

- Init: foreground pixel at `(r, c)` gets label `r*w + c + 1`; background gets `0`.
- Each iteration: every foreground pixel takes the minimum of its own label and its in-bounds foreground N/S/W/E neighbours. Count pixels whose label decreased.
- Stop when an iteration makes 0 changes (`MAX_ITERATIONS = 1000000`).
- Input is binarised by `load_netpbm_image(..., THRESHOLD_PCT = 50.0)`.
- Final labels = the minimum initial label in each component, so a correct parallel version gives **output that matches the sequential CSV exactly**, even if it runs a different number of iterations.

## Hard constraints

### General
- **Keep the iterative semantics.** Speedup must come from parallelisation alone. Do not use Union-Find, pointer jumping or other algorithmic shortcuts.
- Use the provided `helpers.c` / `helpers.h` for I/O (`load_netpbm_image`, `save_labels_ppm`, `save_labels_csv`, `get_output_filename`).
- Put your **name and student ID** at the top of each source file.
- Submit only one version of each program: the best-performing one that is correct.

### MPI (`ccl_mpi.c` or `ccl_mpi.cpp`)
- **Block-based 2-D domain decomposition**: the label array is split into a checkerboard of tiles, one per rank.
- Build a **Cartesian communicator**: `MPI_Dims_create` → `MPI_Cart_create` → `MPI_Cart_shift` (N/S/W/E neighbours, `MPI_PROC_NULL` at the edges) → `MPI_Cart_coords`. Use the rank in the **Cartesian communicator**, not the `MPI_COMM_WORLD` rank.
- Each tile has **ghost cells** (1 extra row/column on each side). Do a halo exchange with the 4 neighbours before each propagation step.
- Handle image sizes that do not divide evenly: every pixel goes to exactly one rank.
- Scatter the binary image, then build the initial labels on each rank from **global** indices.
- **Global convergence** via `MPI_Allreduce` on the change counts. Checking every *k* iterations is allowed.
- Gather the final labels to rank 0, which writes the PPM and CSV files.
- **Timing covers only the iterative labelling loop** (halo exchange and convergence checks included). Scatter and gather are excluded.
- Free to choose blocking or non-blocking communication and the convergence-check interval *k*.
- Required console format:
  ```
  [MPI Iterative CCL]
  Input file: test_image.pgm
  Image size: 8x8 (64 pixels)
  Process grid: 2x2 (4 ranks)          <- rows x cols of the Cartesian grid
  Converged successfully in 10 iterations
  Elapsed time: 0.001203 seconds
  Saved labels as color map to P6 PPM: test_image_labels_mpi.ppm
  Saved labels as matrix to CSV: test_image_labels_mpi.csv
  ```
  Output suffixes: `_labels_mpi.ppm`, `_labels_mpi.csv`.

### CUDA (`ccl_cuda.cu`)
- May start from `src/ccl_cuda_starter.cu` (fill in the TODOs) and change anything for performance.
- Kernels parallelise min-label propagation per pixel over its 4 neighbours.
- The global "changed" flag/counter must be updated **atomically** (`atomicExch` / `atomicAdd`). Reset it before each global iteration, and make sure the reset finishes before any thread writes to it.
- **Reported time excludes all host↔device transfers** (the notebook adds: including convergence-flag transfers. Synchronise at timer boundaries, or measure compute regions separately and sum them).
  - Note: the starter times the *whole* `iterative_ccl_cuda()` call, transfers included, so the timing must be restructured.
- **Forbidden:** NPP CCL routines (`nppiLabelMarkers_8u_C1IR`, `nppiLabelMarkersUF_8u32u_C1R`, their `_Ctx` variants) and any other prebuilt CCL library.
- Output suffixes: `_labels_cuda.ppm`, `_labels_cuda.csv`.
- **Optional challenge:** tile-based kernel. 2-D `dim3` grid and blocks, label tile in shared memory, block-local change flag (shared atomics or block reduction), one global atomic per block, `__syncthreads()` used correctly. Cross-tile propagation goes through global memory, with successive kernel launches as the global barrier.

### Benchmarking
- **Sequential baseline:** `ccl_seq` on one CPU of an HPC node (HPC11–HPC14) via Slurm. The same baseline is used for both MPI and CUDA speedups.
- **CUDA:** one GPU on a GPU node (GPU43–GPU53). Speedup = T_seq(HPC CPU) / T_CUDA.
- **MPI:** every combination of p ∈ {1, 2, 4, 8, 16, 32, 64} × images {A, B, C, D}, on the HPC cluster (InfiniBand by default) via `scripts/sbatch_ccl_mpi.sh`.
  - The Excel template has p = 2..64 only. **Add p = 1 rows** (the handout requires p = 1, and the notebook can read it).

  | Image | H × W | n (pixels) |
  |---|---|---|
  | A | 250 × 500 | 125,000 |
  | B | 500 × 1000 | 500,000 |
  | C | 1000 × 2000 | 2,000,000 |
  | D | 2000 × 4000 | 8,000,000 |
- **5 runs per configuration.** Report the average. Leave failed runs blank, never 0.
- Build everything with `-O3`.
- Problem size *n* = total pixel count.

### Analysis (MPI)
- Karp-Flatt metric, isoefficiency relation and scalability function, derived for **this implementation** (iteration count, halo cost for the actual grid shape, Allreduce every k iterations).
- Predict scaling in p and n, compare with the measurements, and discuss discrepancies.

## Deliverables (Blackboard, case-sensitive filenames)

| File | Contents |
|---|---|
| `ccl_mpi.c` (or `.cpp`) | MPI program |
| `ccl_cuda.cu` | CUDA program |
| `cmsc5702-2026-assignment2-times.xlsx` | Raw times (sheets: Sequential, MPI, CUDA; `runtime1`–`runtime5`) |
| `report.ipynb` | Tables, charts and discussion (Markdown cells), run top to bottom with outputs saved. A separate Word or PDF report is allowed for the discussion. |

## Academic integrity / Generative AI policy (Approach 3)

- AI tools are allowed **with explicit acknowledgement and citation**. Add the acknowledgement, citations and **key prompts** in Markdown cells of `report.ipynb`, using the template:
  > I acknowledge the use of (tool name and URL) to [describe assistance].

## Repository layout

```
handout.pdf                    assignment specification
Makefile                       Sequential, MPI and CUDA builds with -O3
src/ccl_seq.c                  sequential reference
src/helpers.{c,h}              Netpbm input, PPM/CSV output
src/ccl_cuda_starter.cu        CUDA starter with TODOs
scripts/sbatch_ccl_mpi.sh      Slurm submitter: <nodes> <tasks_per_node> <A|B|C|D> [eth]
data/benchmark/{input,output}  A–D images + sequential reference outputs
data/test/{input,output}       small/odd-shaped test images + sequential reference outputs
report/                        Excel template + report notebook
```

## Building

Run these commands from the repository root. Use the root Makefile for CCL.
The local scratch toolchain is optional. If installed, activate it first with
`source scripts/toolchain.sh`. On the cluster use the cluster toolchain.

```bash
make seq mpi           # CPU node
make cuda              # CUDA development environment
make -j3 all           # where all compilers are available
make DEBUG=1 cuda      # ccl_cuda_db
make clean             # remove compiled programs
```

Executables go into `build/`. Run `scripts/build.sh` for the local toolchain
and `scripts/verify.sh mpi 4` or `scripts/verify.sh cuda` for local checks.
Build and verification logs are saved under `log/`.

## Cluster workflow

The shared project root on linux5 and the compute nodes is
`/uac/msc/prwei26/cuhk-cmsc5702-fa26-hw2`. Keep the root Makefile, scripts,
benchmark inputs and references in their repository locations. Cluster commands
use `scripts/cluster_env.sh`; set `CCL_CLUSTER_ROOT` to override the absolute
path for a different deployment. Local builds use the local checkout.
Run the cluster build from linux5. Following Tutorial 2 (pp. 23–24, 38),
the script checks the HPC partition with `sinfo`, uses `srun` to invoke
`/usr/bin/mpicc.openmpi` directly, builds Sequential with `cc` on linux5,
and runs the CUDA Makefile target on a GPU node. An `Invalid qos specification`
error occurs during allocation, before compilation. Check the HPC configuration,
partition and account access to the course QoS with the course staff.

```bash
cd /uac/msc/prwei26/cuhk-cmsc5702-fa26-hw2
scripts/build.sh --cluster seq mpi
scripts/build.sh --cluster cuda
scripts/sbatch_ccl_mpi.sh 1 4 A
export SLURM_CONF=/opt1/slurm/hpc-slurm.conf
squeue -u "$USER"
ls -lt log/
```

For CUDA alone, run `scripts/build.sh --cluster cuda` from linux5 or inside
an interactive `cmsc5702_gpu` shell. The latter reuses the allocated GPU.
From linux5, test image A after building with the following commands.

```bash
export SLURM_CONF=/opt1/slurm/gpu-slurm.conf
srun -q cmsc5702 -p cmsc5702_gpu --gres=gpu:1 scripts/run_benchmark.sh cuda A
```

Check the job's `.err` and `.out` files under `log/`. Look for
`CCL verification PASS` and confirm completion with `sacct`. Each job
uses a unique temporary directory under `build/` and removes the copied
input and generated labels after checking the CSV and PPM. Reference
files under `data/` are read-only. Optional Ethernet runs use an
`ETH_` filename prefix and are excluded from formal results.

```bash
scripts/cluster_sweep.sh                 # preview all 180 runs
scripts/cluster_sweep.sh --submit all 5  # submit MPI, run sequential and CUDA
```

Each submission prints its own directory under `log/sweep-*/`. MPI jobs
are asynchronous. Wait for them to finish before collecting. For a single
implementation replace `all` with `mpi`, `seq` or `cuda`. Use the printed
directory in place of SWEEP below. The collector requires openpyxl.

```bash
python3 scripts/collect_results.py log/SWEEP --csv report/times.csv
```

Add `--also log/OTHER_SWEEP` for separately submitted implementations.
Only files directly in the selected directories are read. Old logs without
the verification marker are skipped. Check missing measurements before
using `report/collected.xlsx`. Keep a backup of the blank template and use
the required workbook filename for the notebook and final submission.
