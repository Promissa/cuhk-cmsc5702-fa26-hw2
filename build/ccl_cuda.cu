/*
 * Student name:
 * Student ID:
 */

/*
 * Parallel iterative connected-component labeling (CCL) using CUDA
 *
 * Algorithm: minimum-label propagation, 4-connectivity, Jacobi double
 * buffering (labels -> next_labels, swap) -- same semantics as ccl_seq.c.
 * One thread per pixel, 2-D grid of 2-D thread blocks.
 *
 * Kernels (select with env CCL_KERNEL=global|tiled; default global, faster):
 *   tiled  : (optional challenge) each block stages its BY x BX label tile plus
 *            a 1-pixel apron in shared memory, then updates from shared memory.
 *            Cross-tile propagation goes through global memory; successive
 *            kernel launches in one stream are the global barrier.
 *   global : straight global-memory stencil with read-only (__ldg) loads.
 *
 * Change detection: each block reduces its threads' "label decreased" bits
 * with __syncthreads_or() (block-local flag), and one thread per block sets
 * the global flag with atomicExch(). Two flags alternate between iterations:
 * the kernel for iteration i writes flag[i & 1] and (block 0, thread 0)
 * resets flag[(i + 1) & 1] for the next iteration. Kernel boundaries in one
 * stream order that reset before any update by the next iteration's kernel,
 * so the flag is reset before every global iteration.
 *
 * Convergence check: the host reads the flag of the last iteration of each
 * batch of K iterations (env CCL_K, even). The K launches of a batch are
 * recorded once into a CUDA graph and replayed (env CCL_GRAPH=0 disables).
 * Once an iteration changes nothing, no later one can, so at most K-1 extra
 * iterations run and the labels are identical to the sequential result.
 *
 * Timing: CUDA events bracket only device compute (flag memset + init kernel,
 * then each batch of propagation kernels). Every host<->device transfer,
 * including the per-batch flag read-back, falls outside the event pairs and
 * the reported time is the sum of the compute intervals.
 *
 * Compile:
 *   nvcc -O3 ccl_cuda.cu helpers.c -o ccl_cuda
 *
 * Execute:
 *   ./ccl_cuda <input_filename>
 *
 * Outputs:
 *   <input_basename>_labels_cuda.csv
 *   <input_basename>_labels_cuda.ppm
 */

#include "helpers.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>

#define THRESHOLD_PCT 50.0
#define MAX_ITERATIONS 1000000

#ifndef BLOCK_X
#define BLOCK_X 32
#endif
#ifndef BLOCK_Y
#define BLOCK_Y 8
#endif
#ifndef CHECK_INTERVAL
#define CHECK_INTERVAL 32
#endif
#ifndef DEFAULT_TILED
#define DEFAULT_TILED 0
#endif

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err = (call);                                            \
        if (err != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error at %s:%d: %s\n",                     \
                    __FILE__, __LINE__, cudaGetErrorString(err));            \
            exit(EXIT_FAILURE);                                              \
        }                                                                    \
    } while (0)

/*
 * Minimum over positive labels without branches: x -> x - 1 (unsigned) maps
 * background 0 to UINT_MAX so it never wins. Returns the new label of a
 * pixel whose current label is cur (0 stays 0).
 */
__device__ __forceinline__ int min_label(unsigned cur, unsigned n, unsigned s,
                                         unsigned wv, unsigned e)
{
    unsigned m = cur - 1u;
    m = min(m, n - 1u);
    m = min(m, s - 1u);
    m = min(m, wv - 1u);
    m = min(m, e - 1u);
    return cur ? (int)(m + 1u) : 0;
}

/*
 * Block-level change aggregation + flag maintenance. Must be reached by
 * every thread of the block (contains a barrier).
 */
__device__ __forceinline__ void report_change(int diff, int* flags, int parity)
{
    int any = __syncthreads_or(diff);
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        if (any) atomicExch(&flags[parity], 1);
        if (blockIdx.x == 0 && blockIdx.y == 0) atomicExch(&flags[parity ^ 1], 0);
    }
}

/*
 * Kernel: initialize labels.
 * Foreground pixels get unique labels idx + 1, background pixels get 0.
 */
__global__ void init_labels_kernel(const unsigned char* image, int* labels, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) labels[i] = image[i] ? i + 1 : 0;
}

/*
 * Kernel: one Jacobi iteration of minimum-label propagation (global memory).
 */
__global__ void propagate_labels_kernel(const int* __restrict__ labels,
                                        int* __restrict__ next_labels,
                                        int w, int h, int* flags, int parity)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int diff = 0;

    if (r < h && c < w) {
        int idx = r * w + c;
        unsigned cur = __ldg(labels + idx);
        int v = 0;
        if (cur) {
            unsigned n = r > 0     ? __ldg(labels + idx - w) : 0u;
            unsigned s = r < h - 1 ? __ldg(labels + idx + w) : 0u;
            unsigned wv = c > 0     ? __ldg(labels + idx - 1) : 0u;
            unsigned e = c < w - 1 ? __ldg(labels + idx + 1) : 0u;
            v = min_label(cur, n, s, wv, e);
            diff = (v != (int)cur);
        }
        next_labels[idx] = v;
    }
    report_change(diff, flags, parity);
}

/*
 * Kernel: one Jacobi iteration, tile staged in shared memory with a 1-pixel
 * apron. Out-of-image cells are loaded as 0 (= background), which matches
 * the sequential bounds check. Requires blockDim == (BX, BY).
 */
template <int BX, int BY>
__global__ void propagate_labels_tiled_kernel(const int* __restrict__ labels,
                                              int* __restrict__ next_labels,
                                              int w, int h, int* flags, int parity)
{
    __shared__ int tile[BY + 2][BX + 2];

    const int tx = threadIdx.x, ty = threadIdx.y;
    const int c = blockIdx.x * BX + tx;
    const int r = blockIdx.y * BY + ty;
    const bool inside = (r < h && c < w);
    const int idx = r * w + c;

    tile[ty + 1][tx + 1] = inside ? __ldg(labels + idx) : 0;
    if (ty == 0)
        tile[0][tx + 1] = (c < w && r > 0 && r <= h) ? __ldg(labels + idx - w) : 0;
    if (ty == BY - 1)
        tile[BY + 1][tx + 1] = (c < w && r + 1 < h) ? __ldg(labels + idx + w) : 0;
    if (tx == 0)
        tile[ty + 1][0] = (r < h && c > 0 && c <= w) ? __ldg(labels + idx - 1) : 0;
    if (tx == BX - 1)
        tile[ty + 1][BX + 1] = (r < h && c + 1 < w) ? __ldg(labels + idx + 1) : 0;
    __syncthreads();

    int diff = 0;
    if (inside) {
        unsigned cur = tile[ty + 1][tx + 1];
        int v = min_label(cur, tile[ty][tx + 1], tile[ty + 2][tx + 1],
                          tile[ty + 1][tx], tile[ty + 1][tx + 2]);
        next_labels[idx] = v;
        diff = (v != (int)cur);
    }
    report_change(diff, flags, parity);
}

static int env_int(const char* name, int def)
{
    const char* s = getenv(name);
    return (s && *s) ? atoi(s) : def;
}

/*
 * CUDA iterative CCL using minimum label propagation.
 *
 * Returns:
 *   Host-allocated final label array on success, NULL on failure.
 *   *compute_ms receives the summed device compute time (no transfers).
 */
int* iterative_ccl_cuda(const unsigned char* image, int w, int h, float* compute_ms)
{
    int n = w * h;
    size_t image_bytes = (size_t)n * sizeof(unsigned char);
    size_t label_bytes = (size_t)n * sizeof(int);

    const char* kname = getenv("CCL_KERNEL");
    const int tiled = kname ? (strcmp(kname, "tiled") == 0) : DEFAULT_TILED;
    int K = env_int("CCL_K", CHECK_INTERVAL);
    if (K < 2) K = 2;
    K &= ~1; /* even: a batch returns to the same buffer/flag parity */
    const int use_graph = env_int("CCL_GRAPH", 1);

    unsigned char* d_image = NULL;
    int* d_buf[2] = {NULL, NULL};
    int* d_flags = NULL;
    int* h_flag = NULL;

    CUDA_CHECK(cudaMalloc((void**)&d_image, image_bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_buf[0], label_bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_buf[1], label_bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_flags, 2 * sizeof(int)));
    CUDA_CHECK(cudaMallocHost((void**)&h_flag, sizeof(int)));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));
    float total_ms = 0.0f, ms = 0.0f;

    /* H2D image copy (not timed) */
    CUDA_CHECK(cudaMemcpyAsync(d_image, image, image_bytes, cudaMemcpyHostToDevice, stream));

    /* Init (timed): reset both flags, initialise labels */
    CUDA_CHECK(cudaEventRecord(ev_start, stream));
    CUDA_CHECK(cudaMemsetAsync(d_flags, 0, 2 * sizeof(int), stream));
    init_labels_kernel<<<(n + 255) / 256, 256, 0, stream>>>(d_image, d_buf[0], n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev_stop, stream));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
    total_ms += ms;

    dim3 block(BLOCK_X, BLOCK_Y);
    dim3 grid((w + BLOCK_X - 1) / BLOCK_X, (h + BLOCK_Y - 1) / BLOCK_Y);

    /* Enqueue one batch of K iterations: iteration j reads buf[j&1],
     * writes buf[(j+1)&1] and flag[j&1]. */
    auto enqueue_batch = [&](cudaStream_t s) {
        for (int j = 0; j < K; ++j) {
            const int* in = d_buf[j & 1];
            int* out = d_buf[(j + 1) & 1];
            if (tiled)
                propagate_labels_tiled_kernel<BLOCK_X, BLOCK_Y>
                    <<<grid, block, 0, s>>>(in, out, w, h, d_flags, j & 1);
            else
                propagate_labels_kernel<<<grid, block, 0, s>>>(in, out, w, h, d_flags, j & 1);
        }
    };

    cudaGraphExec_t graph_exec = NULL;
    if (use_graph) {
        cudaGraph_t graph;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        enqueue_batch(stream);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, 0));
        CUDA_CHECK(cudaGraphDestroy(graph));
        CUDA_CHECK(cudaGraphUpload(graph_exec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    const int last_parity = (K - 1) & 1; /* flag written by a batch's last iteration */
    int iter = 0;
    int converged = 0;

    while (iter < MAX_ITERATIONS) {
        CUDA_CHECK(cudaEventRecord(ev_start, stream));
        if (use_graph)
            CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
        else
            enqueue_batch(stream);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev_stop, stream));

        /* D2H flag copy (not timed) */
        CUDA_CHECK(cudaMemcpyAsync(h_flag, d_flags + last_parity, sizeof(int),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        total_ms += ms;

        iter += K;
        if (*h_flag == 0) {
            converged = 1;
            break;
        }
    }

    if (converged) {
        printf("Converged successfully in %d iterations\n", iter);
    } else {
        printf("Warning: CCL did not converge in %d iterations.\n", MAX_ITERATIONS);
        printf("The result may represent incomplete labeling.\n");
    }

    int* h_labels = (int*)malloc(label_bytes);
    if (h_labels) /* D2H labels (not timed); K even => result in buf[0] */
        CUDA_CHECK(cudaMemcpy(h_labels, d_buf[iter & 1], label_bytes, cudaMemcpyDeviceToHost));

    if (graph_exec) cudaGraphExecDestroy(graph_exec);
    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
    cudaStreamDestroy(stream);
    cudaFreeHost(h_flag);
    cudaFree(d_image);
    cudaFree(d_buf[0]);
    cudaFree(d_buf[1]);
    cudaFree(d_flags);

    *compute_ms = total_ms;
    return h_labels;
}

int main(int argc, char** argv)
{
    int w = 0, h = 0;

    if (argc < 2) {
        fprintf(stderr, "Usage: %s <input.pbm/.pgm/.ppm>\n", argv[0]);
        return EXIT_FAILURE;
    }

    const char* input_filename = argv[1];
    unsigned char* image = load_netpbm_image(input_filename, &w, &h, THRESHOLD_PCT);
    if (!image) {
        fprintf(stderr, "Failed to load input image.\n");
        return EXIT_FAILURE;
    }

    printf("[CUDA Iterative CCL]\n");
    printf("Input file: %s\n", input_filename);
    printf("Image size: %dx%d (%d pixels)\n", h, w, w * h);

    /* Create the context and load all kernels (CUDA lazy loading would
     * otherwise load each module on its first launch, inside the timing). */
    CUDA_CHECK(cudaFree(0));
    cudaFuncAttributes attr;
    CUDA_CHECK(cudaFuncGetAttributes(&attr, init_labels_kernel));
    CUDA_CHECK(cudaFuncGetAttributes(&attr, propagate_labels_kernel));
    CUDA_CHECK(cudaFuncGetAttributes(&attr, propagate_labels_tiled_kernel<BLOCK_X, BLOCK_Y>));

    float elapsed_ms = 0.0f;
    int* labels = iterative_ccl_cuda(image, w, h, &elapsed_ms);
    if (!labels) {
        fprintf(stderr, "CUDA CCL failed.\n");
        free(image);
        return EXIT_FAILURE;
    }

    printf("Elapsed time: %.6f seconds\n", elapsed_ms / 1000.0f);

    char ppm_filename[512];
    char csv_filename[512];
    get_output_filename(input_filename, "_labels_cuda.ppm", ppm_filename, sizeof(ppm_filename));
    get_output_filename(input_filename, "_labels_cuda.csv", csv_filename, sizeof(csv_filename));

    save_labels_ppm(ppm_filename, labels, w, h);
    save_labels_csv(csv_filename, labels, w, h);

    free(labels);
    free(image);
    return EXIT_SUCCESS;
}
