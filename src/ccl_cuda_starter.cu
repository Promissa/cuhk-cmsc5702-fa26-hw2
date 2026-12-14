/*
 * Student name: 
 * Student ID: 
 */

/*
 * Parallel iterative connected-component labeling (CCL) using CUDA
 * 
 * Input: A Netpbm image (P1-P6), with nonzero pixels treated as
 *        foreground.
 *
 * Compile:
 *   nvcc ccl_cuda.cu helpers.c -o ccl_cuda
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
#include <cuda_runtime.h>

#define THRESHOLD_PCT 50.0
#define MAX_ITERATIONS 1000000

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
 * Kernel: initialize labels.
 * Foreground pixels get unique labels idx + 1, background pixels get 0.
 */
__global__ void init_labels_kernel(const unsigned char* image, int* labels, int n)
{
    // TODO: Add your code
    // Initialize the labels based on the image pixel values.
}

/*
 * Kernel: one Jacobi iteration of minimum-label propagation using 4-connectivity.
 *
 * Each thread handles one pixel:
 * - background => next_labels[idx] = 0
 * - foreground => min(current, north, south, west, east among foreground labels)
 *
 * If a label decreases, set *changed = 1.
 */
__global__ void propagate_labels_kernel(const int* labels, int* next_labels,
                                        int w, int h, int* changed)
{
    // TODO: Add your code
    // Perform iterative propagation of the minimum positive label across neighbors.
    // Set changed if a smaller label is found.
}

/*
 * CUDA iterative CCL using minimum label propagation.
 *
 * Returns:
 *   Host-allocated final label array on success.
 *   NULL on failure.
 */
int* iterative_ccl_cuda(const unsigned char* image, int w, int h)
{
    int n = w * h;
    size_t image_bytes = n * sizeof(unsigned char);
    size_t label_bytes = n * sizeof(int);

    unsigned char* d_image = NULL;
    int* d_labels = NULL;
    int* d_next_labels = NULL;
    int* d_changed = NULL;

    int* h_labels = NULL;

    CUDA_CHECK(cudaMalloc((void**)&d_image, image_bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_labels, label_bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_next_labels, label_bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_changed, sizeof(int)));

    // TODO: Add your code
    // Copy the image from Host to Device.

    // TODO: Add your code
    // Set the block size and grid size for your kernel launches.
    // Launch the init_labels_kernel to initialize the device labels.

    CUDA_CHECK(cudaGetLastError());

    int changed = 0;
    int iter;

    for (iter = 0; iter < MAX_ITERATIONS; ++iter) {
        changed = 0;
        CUDA_CHECK(cudaMemcpy(d_changed, &changed, sizeof(int), cudaMemcpyHostToDevice));

        // TODO: Add your code
        // Launch the propagate_labels_kernel to start labeling
        
        CUDA_CHECK(cudaGetLastError());
        
        CUDA_CHECK(cudaDeviceSynchronize());

        /* Swap buffers */
        int* tmp = d_labels;
        d_labels = d_next_labels;
        d_next_labels = tmp;

        CUDA_CHECK(cudaMemcpy(&changed, d_changed, sizeof(int), cudaMemcpyDeviceToHost));

        if (changed == 0) {
            printf("Converged successfully in %d iterations\n", iter + 1);
            break;
        }
    }

    if (changed != 0) {
        printf("Warning: CCL did not converge in %d iterations.\n", MAX_ITERATIONS);
        printf("The result may represent incomplete labeling.\n");
    }

    h_labels = (int*)malloc(label_bytes);
    if (!h_labels) {
        cudaFree(d_image);
        cudaFree(d_labels);
        cudaFree(d_next_labels);
        cudaFree(d_changed);
        return NULL;
    }

    // TODO:
    // Add code to copy the device labels to host labels.

    cudaFree(d_image);
    cudaFree(d_labels);
    cudaFree(d_next_labels);
    cudaFree(d_changed);

    return h_labels;
}

int main(int argc, char** argv)
{
    cudaEvent_t start, stop;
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

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    int* labels = iterative_ccl_cuda(image, w, h);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    if (!labels) {
        fprintf(stderr, "CUDA CCL failed.\n");
        free(image);
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
        return EXIT_FAILURE;
    }

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
    printf("Elapsed time: %.6f seconds\n", elapsed_ms / 1000.0f);

    char ppm_filename[512];
    char csv_filename[512];
    get_output_filename(input_filename, "_labels_cuda.ppm", ppm_filename, sizeof(ppm_filename));
    get_output_filename(input_filename, "_labels_cuda.csv", csv_filename, sizeof(csv_filename));

    save_labels_ppm(ppm_filename, labels, w, h);
    save_labels_csv(csv_filename, labels, w, h);

    free(labels);
    free(image);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return EXIT_SUCCESS;
}
