# PLAN: Assignment 2 (Parallel Iterative CCL)

Objectives and constraints are in `README.md`. This file covers order of work, ownership and checkpoints.

---

## Phase 0: Setup and baseline (0.5 day)

| # | Task | Owner |
|---|---|---|
| 0.1 | Get toolchains working: OpenMPI (`mpicc`) and CUDA (`nvcc`). Locally (WSL2 has a GPU, but neither tool is installed) and/or on the cluster. | You (Claude can give install commands) |
| 0.2 | Build `ccl_seq` (`gcc -O3 src/ccl_seq.c src/helpers.c -o ccl_seq`). Run it on `data/test/*` and `data/benchmark/*`, and check that it reproduces the reference CSVs in `data/*/output/`. | Claude (tooling) |
| 0.3 | Write `scripts/verify.sh <impl> [np]`: runs the program on every test and benchmark image, `cmp`s each `_labels_<impl>.csv` against `_labels_seq.csv`, and prints PASS/FAIL. | Claude |
| 0.4 | Make the 8×8 example image from the handout (Figure 2) as a hand-checkable unit test (expect labels 14, 17, 60; 7 seq iterations). | Claude |
| 0.5 | Start `ai-log.md`. | You |

**Checkpoint:** `verify.sh seq` passes on all images.

## Phase 1: MPI implementation (2–3 days)

Build it in small, verifiable steps. Run `verify.sh mpi N` after each step for N ∈ {1, 2, 3, 4, 6, 8}. Odd N such as 3 and 6 matter because they give non-square grids and uneven splits.

| # | Step | Owner |
|---|---|---|
| 1.1 | Skeleton: `MPI_Init`, read the image on rank 0, broadcast `w, h`, `MPI_Dims_create` → `MPI_Cart_create` (non-periodic) → Cartesian rank → `MPI_Cart_coords` → `MPI_Cart_shift` ×2. Print the required header including `Process grid: RxC (P ranks)`. | You |
| 1.2 | Uneven block partition: per-rank `(row0, nrows, col0, ncols)`, giving the first `h % R` grid rows (and `w % C` grid columns) one extra row or column each. | You |
| 1.3 | Scatter image tiles (e.g. rank 0 packs per-rank tiles + `MPI_Scatterv`, or subarray datatypes + point-to-point). Rank-local `(nrows+2)×(ncols+2)` label buffers with zeroed ghosts. Init from **global** index `(row0+i)*w + (col0+j) + 1`. | You |
| 1.4 | Halo exchange: rows are contiguous, so send them directly. Columns are strided: use an `MPI_Type_vector` (or pack them). Exchange N/S/W/E with `MPI_PROC_NULL` at the edges. Start with `MPI_Sendrecv` (simple and deadlock-free). | You |
| 1.5 | Local propagation over interior cells using ghosts as neighbours. Ghost value 0 = out of bounds / background, which matches the sequential bounds check. Local change count, buffer swap. | You |
| 1.6 | Global convergence: `MPI_Allreduce(SUM or LOR)` every iteration first. Correctness before optimisation. | You |
| 1.7 | Timing: `MPI_Barrier` then `MPI_Wtime` around the loop only. Report the **max** over ranks (or rank 0 after a barrier). Scatter and gather stay outside the timed region. | You |
| 1.8 | Gather tiles to rank 0 (`MPI_Gatherv` + unpack, or subarray types). Write `_labels_mpi.{ppm,csv}`. | You |
| 1.9 | Review pass: deadlocks, off-by-one ghosts, tile mapping, rank mismatch (world vs. Cartesian). | Claude (review) |

**Checkpoint:** `verify.sh mpi N` passes for all N listed, on every test image including `tiny-*`, `seahorse.pbm` and `lena.ppm`.

### 1b. MPI optimisation (1–2 days, measure each change)
- Non-blocking halo exchange: `MPI_Irecv`/`MPI_Isend` for all 4 directions. Compute the **inner** tile while messages are in flight, then the boundary ring after `MPI_Waitall` (overlap communication with computation).
- Convergence check every *k* iterations. Sweep k ∈ {1, 4, 16, 64}, or make it adaptive. Weigh Allreduce latency (grows ~log p) against up to k−1 wasted iterations.
- Optionally overlap the Allreduce itself (`MPI_Iallreduce`) with the next iterations.
- Cheaper inner loop: pointer arithmetic, no branches on bounds (ghosts make it branch-free), `-O3 -march=native`.
- Grid shape: `MPI_Dims_create` balances ranks, not halo cost. For 1:2 images a grid like 4×8 vs. 8×4 changes the halo perimeter, so it's worth testing (keep the "rows × cols" print).
- Keep each kept version and its timings, so the report can explain why the final one is best.

## Phase 2: CUDA implementation (1.5–2 days)

| # | Step | Owner |
|---|---|---|
| 2.1 | Copy `src/ccl_cuda_starter.cu` → `ccl_cuda.cu`. Fill in `init_labels_kernel` and `propagate_labels_kernel` (1 thread per pixel, `atomicExch`/`atomicAdd` on the flag), H2D/D2H copies and launch config. | You |
| 2.2 | **Fix timing** so all H↔D transfers, including the per-iteration flag copy, fall outside the reported time. Options: CUDA events around kernel regions only, summing per-iteration kernel time; or move the flag reset onto the device and check it rarely. | You |
| 2.3 | `verify.sh cuda` on all images. Use `compute-sanitizer` (racecheck/memcheck) on small images. | You run; Claude helps debug |
| 2.4 | Optimise: remove the per-iteration `cudaDeviceSynchronize` + memcpy (check every k launches; device-side flag reset via `cudaMemsetAsync` or a tiny kernel); 2-D blocks for coalescing; early exit for background pixels; read-only/`__ldg` loads; tune block size. | You |
| 2.5 | *(Optional challenge)* Tiled kernel: shared-memory tile + 1-pixel apron, block-local flag, one `atomicExch` per block, correct `__syncthreads()`. Optionally several in-tile sweeps per launch. **Only if it keeps the iterative semantics.** Compare against 2.4. | You |
| 2.6 | Review: races, the reset-before-update ordering, a barrier inside a divergent branch. | Claude (review) |

**Checkpoint:** `verify.sh cuda` passes. Timing covers kernels only. No NPP or other CCL library linked.

## Phase 3: Benchmarking on the cluster (1–1.5 days, mostly waiting on the queue)

| # | Task | Owner |
|---|---|---|
| 3.1 | Check `scripts/sbatch_ccl_mpi.sh` with one job and inspect `log/`. Find the core count per HPC node to pick `<nodes> <tasks_per_node>` for each p ∈ {1,2,4,8,16,32,64}. Record node placement. | You (Claude can draft the sweep wrapper) |
| 3.2 | Sweep script: 4 images × 7 p × 5 runs = 140 MPI jobs, plus 4 × 5 seq runs and 4 × 5 CUDA runs. Parse `Elapsed time:` from `.out` files into a CSV. | Claude (tooling) |
| 3.3 | Sanity check: rerun outliers, verify outputs from the cluster runs too, and note the iteration counts (they matter for the model). | You |
| 3.4 | Fill in the Excel template. **Add p = 1 rows** to the MPI sheet. Leave failed runs blank, never 0. | You (Claude can script it) |

## Phase 4: Analysis and report (1.5–2 days)

| # | Task | Owner |
|---|---|---|
| 4.1 | Move the Excel file next to `report.ipynb`. Restart & Run All. Check tables: S, E, Karp-Flatt e. | You |
| 4.2 | Build the model for **your** code: W(n) = I(n)·n·t_c, where I(n) = propagation rounds (depends on component geometry, e.g. the longest geodesic path; measure it). T_p = I·[compute n/p + halo ∝ perimeter of tile (R, C, h, w) + (Allreduce ∝ log p)/k]. T_o = pT_p − W. | **You** (Claude checks the algebra) |
| 4.3 | Isoefficiency: solve T_o ≤ K·W for n(p). Scalability function: M(f(p))/p, using the course definition (M(n) = memory per pixel). Predict scaling in p and n. | **You** |
| 4.4 | Compare with measurements: Karp-Flatt trend (rising e means overhead, flat e means a serial fraction), efficiency vs. n at fixed p, and discrepancies (cache effects / superlinearity on small tiles, inter-node vs. intra-node, iteration count growth, noise). | **You** |
| 4.5 | CUDA discussion: speedup vs. n, launch config, memory access, sync and convergence-check cost, what the excluded transfers would add. | **You** |
| 4.6 | Fill in "environment and timing method", the interpretations and the conclusions. Add the **AI acknowledgement + key prompts** from `ai-log.md`. | You |
| 4.7 | Proofread for concision and consistency with the numbers. | Claude (review) |

## Phase 5: Submission checklist
- [ ] `ccl_mpi.c` (name + ID header), compiles with `mpicc -O3 ... helpers.c`. Console format matches the spec exactly.
- [ ] `ccl_cuda.cu` (name + ID header), builds with the provided `Makefile`. No NPP/CCL library.
- [ ] Both pass `verify.sh` against the sequential CSVs on all test and benchmark images.
- [ ] `cmsc5702-2026-assignment2-times.xlsx`: Sequential, MPI (p = 1..64, incl. p = 1), CUDA, 5 runs each.
- [ ] `report.ipynb`: run top to bottom with outputs saved, all "[complete here]" sections filled, AI acknowledgement included.
- [ ] Filenames exactly as specified (case-sensitive). Upload to Blackboard before the deadline (check the date there).

## Risks and mitigations
| Risk | Mitigation |
|---|---|
| Cluster queue congestion near the deadline | Finish a correct v1 early and benchmark it, then re-benchmark only the final version. |
| A long run (D at p = 1) hits the 10-minute Slurm limit | Time `ccl_seq` on D first. Raise `--time` if needed. |
| Wrong labels only for uneven splits / particular grid shapes | `verify.sh` with p = 3, 5, 6, 7 and the odd-sized test images. |
| CUDA time accidentally includes transfers | Separate event pairs. Cross-check with Nsight Systems / `nsys`. |
| The check-every-k change alters the iteration count printed | Expected (the handout's 2×2 example prints 10 vs. 7). The labels must still match exactly. |
| AI-policy breach | Ownership column above + `ai-log.md`. |

## Rough timeline (~8–10 working days)
Phase 0 → day 1 · Phase 1 → days 2–4 · Phase 1b → days 5 · Phase 2 → days 5–7 · Phase 3 → days 7–8 (overlaps) · Phase 4 → days 8–10 · Submit with a buffer.
