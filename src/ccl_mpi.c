
/*
 * Parallel iterative connected-component labeling (CCL) using MPI
 *
 * Algorithm: minimum-label propagation, 4-connectivity, Jacobi double
 * buffering -- identical semantics to the supplied ccl_seq.c.
 *
 * Parallelisation:
 *   - 2-D block (checkerboard) decomposition on a non-periodic Cartesian
 *     communicator (MPI_Dims_create -> MPI_Cart_create -> MPI_Cart_coords ->
 *     MPI_Cart_shift). Uneven sizes: the first (h % R) process rows get one
 *     extra image row, the first (w % C) process columns one extra column.
 *   - The R x C factors come from MPI_Dims_create; the factor pair is then
 *     oriented (R x C or C x R) to minimise the per-tile halo perimeter for
 *     the image's aspect ratio. The printed grid is always rows x cols.
 *   - Each tile has one ghost row/column per side. Ghosts that face the image
 *     border (MPI_PROC_NULL neighbour) stay 0 forever, which reproduces the
 *     sequential bounds check, so the inner loop needs no bounds tests.
 *   - Halo exchange with persistent non-blocking requests (one set per label
 *     buffer). The tile interior is updated while halo messages are in
 *     flight; the 1-pixel boundary ring is updated after MPI_Waitall.
 *   - Global convergence: MPI_Allreduce(SUM) of the change count of the most
 *     recent iteration, every CHECK_INTERVAL iterations (override at run time
 *     with environment variable CCL_K). Once an iteration makes no change
 *     anywhere, no later iteration can, so at most K-1 extra iterations run.
 *   - Timing covers only the iterative loop (halo exchange + convergence
 *     checks); reported time is the maximum over all ranks.
 *
 * Compile:
 *   mpicc -O3 ccl_mpi.c helpers.c -o ccl_mpi
 *
 * Execute:
 *   mpiexec -n <p> ./ccl_mpi <input_filename>
 *
 * Outputs:
 *   <input_basename>_labels_mpi.csv
 *   <input_basename>_labels_mpi.ppm
 */

#include "helpers.h"
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define THRESHOLD_PCT 50.0
#define MAX_ITERATIONS 1000000

#ifndef CHECK_INTERVAL
#define CHECK_INTERVAL 16
#endif

/* Message tags = direction of travel */
enum { TAG_NORTH = 0, TAG_SOUTH = 1, TAG_WEST = 2, TAG_EAST = 3 };

/* Split n items into `parts` blocks; block `idx` gets [*start, *start+*len). */
static void block_range(int n, int parts, int idx, int* start, int* len)
{
    int base = n / parts, rem = n % parts;
    *len = base + (idx < rem ? 1 : 0);
    *start = idx * base + (idx < rem ? idx : rem);
}

/* Approximate halo volume (ints sent by an interior tile) for an R x C grid. */
static long halo_cost(int h, int w, int R, int C)
{
    long th = (h + R - 1) / R, tw = (w + C - 1) / C;
    return (C > 1 ? 2 * th : 0) + (R > 1 ? 2 * tw : 0);
}

/*
 * One Jacobi step over local rows [r0, r1] x cols [c0, c1] (1-based, inside
 * the ghost frame). W is the padded row stride. Returns the number of labels
 * that decreased.
 *
 * Branch-free minimum over positive labels: map label x -> x - 1 as unsigned,
 * so background (0) becomes UINT_MAX and never wins the minimum.
 */
static int propagate(const int* restrict L, int* restrict N, int W,
                     int r0, int r1, int c0, int c1)
{
    int changes = 0;
    for (int r = r0; r <= r1; ++r) {
        const unsigned* row = (const unsigned*)L + (size_t)r * W;
        const unsigned* up = row - W;
        const unsigned* dn = row + W;
        int* out = N + (size_t)r * W;
        for (int c = c0; c <= c1; ++c) {
            unsigned cur = row[c];
            unsigned m = cur - 1u, t;
            t = up[c] - 1u;      m = t < m ? t : m;
            t = dn[c] - 1u;      m = t < m ? t : m;
            t = row[c - 1] - 1u; m = t < m ? t : m;
            t = row[c + 1] - 1u; m = t < m ? t : m;
            int v = cur ? (int)(m + 1u) : 0;
            out[c] = v;
            changes += (v != (int)cur);
        }
    }
    return changes;
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int world_rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    if (argc < 2) {
        if (world_rank == 0)
            fprintf(stderr, "Usage: %s <input.pbm/.pgm/.ppm>\n", argv[0]);
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    const char* input_filename = argv[1];

    /* ---- Load image on world rank 0, broadcast its size ---- */
    unsigned char* image = NULL;
    int wh[2] = {0, 0}; /* w, h */
    if (world_rank == 0) {
        image = load_netpbm_image(input_filename, &wh[0], &wh[1], THRESHOLD_PCT);
        if (!image) {
            fprintf(stderr, "Failed to load input image.\n");
            wh[0] = wh[1] = 0;
        }
    }
    MPI_Bcast(wh, 2, MPI_INT, 0, MPI_COMM_WORLD);
    const int w = wh[0], h = wh[1];
    if (w <= 0 || h <= 0) {
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    /* ---- Process grid ---- */
    int dims[2] = {0, 0};
    MPI_Dims_create(world_size, 2, dims);
    {
        /* Orient the factor pair to minimise halo volume; reject grids that
         * would leave a rank with an empty tile. */
        int a = dims[0], b = dims[1];
        int ok_ab = (a <= h && b <= w), ok_ba = (b <= h && a <= w);
        if (!ok_ab && !ok_ba) {
            if (world_rank == 0)
                fprintf(stderr, "Error: %d ranks is too many for a %dx%d image.\n",
                        world_size, h, w);
            free(image);
            MPI_Finalize();
            return EXIT_FAILURE;
        }
        if (!ok_ab || (ok_ba && halo_cost(h, w, b, a) < halo_cost(h, w, a, b))) {
            dims[0] = b;
            dims[1] = a;
        }
    }
    const int R = dims[0], C = dims[1];

    int periods[2] = {0, 0};
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &cart);

    int rank, size, coords[2];
    MPI_Comm_rank(cart, &rank);
    MPI_Comm_size(cart, &size);
    MPI_Cart_coords(cart, rank, 2, coords);

    int north, south, west, east;
    MPI_Cart_shift(cart, 0, 1, &north, &south);
    MPI_Cart_shift(cart, 1, 1, &west, &east);

    /* Cartesian rank 0 is the root; hand it the image if reordering moved it. */
    int root_world = 0, mine = (rank == 0) ? world_rank : 0;
    MPI_Allreduce(&mine, &root_world, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (root_world != 0) {
        if (world_rank == 0) {
            MPI_Send(image, w * h, MPI_UNSIGNED_CHAR, root_world, 99, MPI_COMM_WORLD);
            free(image);
            image = NULL;
        } else if (world_rank == root_world) {
            image = (unsigned char*)malloc((size_t)w * h);
            MPI_Recv(image, w * h, MPI_UNSIGNED_CHAR, 0, 99, MPI_COMM_WORLD,
                     MPI_STATUS_IGNORE);
        }
    }

    int k = CHECK_INTERVAL;
    if (rank == 0) {
        const char* env = getenv("CCL_K");
        if (env && atoi(env) > 0) k = atoi(env);
        printf("[MPI Iterative CCL]\n");
        printf("Input file: %s\n", input_filename);
        printf("Image size: %dx%d (%d pixels)\n", h, w, w * h);
        printf("Process grid: %dx%d (%d ranks)\n", R, C, size);
        fflush(stdout);
    }
    MPI_Bcast(&k, 1, MPI_INT, 0, cart);

    /* ---- Local tile geometry ---- */
    int row0, nr, col0, nc;
    block_range(h, R, coords[0], &row0, &nr);
    block_range(w, C, coords[1], &col0, &nc);
    const int W = nc + 2;                       /* padded stride */
    const size_t padded = (size_t)(nr + 2) * W;

    /* ---- Scatter image tiles (root packs per-rank tiles contiguously) ---- */
    int* counts = NULL;
    int* displs = NULL;
    unsigned char* packed = NULL;
    if (rank == 0) {
        counts = (int*)malloc(size * sizeof(int));
        displs = (int*)malloc(size * sizeof(int));
        packed = (unsigned char*)malloc((size_t)w * h);
        int off = 0;
        for (int p = 0; p < size; ++p) {
            int pc[2], pr0, pnr, pc0, pnc;
            MPI_Cart_coords(cart, p, 2, pc);
            block_range(h, R, pc[0], &pr0, &pnr);
            block_range(w, C, pc[1], &pc0, &pnc);
            counts[p] = pnr * pnc;
            displs[p] = off;
            for (int i = 0; i < pnr; ++i)
                memcpy(packed + off + (size_t)i * pnc,
                       image + (size_t)(pr0 + i) * w + pc0, pnc);
            off += counts[p];
        }
    }
    unsigned char* tile = (unsigned char*)malloc((size_t)nr * nc);
    MPI_Scatterv(packed, counts, displs, MPI_UNSIGNED_CHAR,
                 tile, nr * nc, MPI_UNSIGNED_CHAR, 0, cart);

    /* ---- Initial labels from GLOBAL indices; ghosts zeroed ---- */
    int* buf[2];
    buf[0] = (int*)calloc(padded, sizeof(int));
    buf[1] = (int*)calloc(padded, sizeof(int));
    if (!tile || !buf[0] || !buf[1]) {
        fprintf(stderr, "Rank %d: out of memory\n", rank);
        MPI_Abort(cart, EXIT_FAILURE);
    }
    for (int i = 0; i < nr; ++i)
        for (int j = 0; j < nc; ++j)
            buf[0][(size_t)(i + 1) * W + (j + 1)] =
                tile[(size_t)i * nc + j] ? (row0 + i) * w + (col0 + j) + 1 : 0;
    free(tile);

    /* ---- Persistent halo requests for each buffer ---- */
    MPI_Datatype col_t;
    MPI_Type_vector(nr, 1, W, MPI_INT, &col_t);
    MPI_Type_commit(&col_t);

    MPI_Request req[2][8];
    for (int b = 0; b < 2; ++b) {
        int* L = buf[b];
        MPI_Recv_init(L + 1,                  nc, MPI_INT, north, TAG_SOUTH, cart, &req[b][0]);
        MPI_Recv_init(L + (size_t)(nr + 1) * W + 1, nc, MPI_INT, south, TAG_NORTH, cart, &req[b][1]);
        MPI_Recv_init(L + W,                   1, col_t,   west,  TAG_EAST,  cart, &req[b][2]);
        MPI_Recv_init(L + W + nc + 1,          1, col_t,   east,  TAG_WEST,  cart, &req[b][3]);
        MPI_Send_init(L + W + 1,              nc, MPI_INT, north, TAG_NORTH, cart, &req[b][4]);
        MPI_Send_init(L + (size_t)nr * W + 1, nc, MPI_INT, south, TAG_SOUTH, cart, &req[b][5]);
        MPI_Send_init(L + W + 1,               1, col_t,   west,  TAG_WEST,  cart, &req[b][6]);
        MPI_Send_init(L + W + nc,              1, col_t,   east,  TAG_EAST,  cart, &req[b][7]);
    }

    /* ---- Iterative labelling (timed) ---- */
    int iterations = 0, converged = 0, cur = 0;

    MPI_Barrier(cart);
    double t0 = MPI_Wtime();

    for (int iter = 0; iter < MAX_ITERATIONS; ++iter) {
        int* L = buf[cur];
        int* N = buf[cur ^ 1];

        MPI_Startall(8, req[cur]);

        /* Interior: needs no ghost data */
        int local = 0;
        if (nr >= 3 && nc >= 3)
            local += propagate(L, N, W, 2, nr - 1, 2, nc - 1);

        MPI_Waitall(8, req[cur], MPI_STATUSES_IGNORE);

        /* Boundary ring: top row, bottom row, left/right columns */
        local += propagate(L, N, W, 1, 1, 1, nc);
        if (nr > 1) local += propagate(L, N, W, nr, nr, 1, nc);
        if (nr > 2) {
            local += propagate(L, N, W, 2, nr - 1, 1, 1);
            if (nc > 1) local += propagate(L, N, W, 2, nr - 1, nc, nc);
        }

        cur ^= 1;
        iterations = iter + 1;

        if (iterations % k == 0 || iterations == MAX_ITERATIONS) {
            int global = 0;
            MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_SUM, cart);
            if (global == 0) {
                converged = 1;
                break;
            }
        }
    }

    double elapsed = MPI_Wtime() - t0, max_elapsed = 0.0;
    MPI_Reduce(&elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, cart);

    for (int b = 0; b < 2; ++b)
        for (int i = 0; i < 8; ++i) MPI_Request_free(&req[b][i]);
    MPI_Type_free(&col_t);

    /* ---- Gather final labels to root ---- */
    int* L = buf[cur];
    int* mytile = (int*)malloc((size_t)nr * nc * sizeof(int));
    for (int i = 0; i < nr; ++i)
        memcpy(mytile + (size_t)i * nc, L + (size_t)(i + 1) * W + 1, nc * sizeof(int));

    int* gathered = NULL;
    if (rank == 0) gathered = (int*)malloc((size_t)w * h * sizeof(int));
    MPI_Gatherv(mytile, nr * nc, MPI_INT, gathered, counts, displs, MPI_INT, 0, cart);

    if (rank == 0) {
        int* labels = (int*)malloc((size_t)w * h * sizeof(int));
        for (int p = 0; p < size; ++p) {
            int pc[2], pr0, pnr, pc0, pnc;
            MPI_Cart_coords(cart, p, 2, pc);
            block_range(h, R, pc[0], &pr0, &pnr);
            block_range(w, C, pc[1], &pc0, &pnc);
            for (int i = 0; i < pnr; ++i)
                memcpy(labels + (size_t)(pr0 + i) * w + pc0,
                       gathered + displs[p] + (size_t)i * pnc, pnc * sizeof(int));
        }

        if (converged) {
            printf("Converged successfully in %d iterations\n", iterations);
        } else {
            printf("Warning: CCL did not converge in %d iterations.\n", MAX_ITERATIONS);
            printf("The result may represent incomplete labeling.\n");
        }
        printf("Elapsed time: %.6f seconds\n", max_elapsed);

        char ppm_filename[512];
        char csv_filename[512];
        get_output_filename(input_filename, "_labels_mpi.ppm", ppm_filename, sizeof(ppm_filename));
        get_output_filename(input_filename, "_labels_mpi.csv", csv_filename, sizeof(csv_filename));
        save_labels_ppm(ppm_filename, labels, w, h);
        save_labels_csv(csv_filename, labels, w, h);

        free(labels);
        free(gathered);
        free(packed);
        free(counts);
        free(displs);
    }

    free(mytile);
    free(buf[0]);
    free(buf[1]);
    free(image);
    MPI_Comm_free(&cart);
    MPI_Finalize();
    return EXIT_SUCCESS;
}
