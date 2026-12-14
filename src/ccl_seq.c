#include "helpers.h"
#include <time.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>

#define THRESHOLD_PCT 50.0
#define MAX_ITERATIONS 1000000

/* Sequential Iterative Label Propagation Algorithm (4-connectivity) */
int* iterative_ccl(const unsigned char* image, int w, int h)
{
    /* Define neighbor offsets for 4-connectivity: North, South, West, East */
    const int dr[] = {-1,  1,  0,  0};
    const int dc[] = { 0,  0, -1,  1};

    int n = w * h;
    int* labels = (int*)malloc(n * sizeof(int));
    int* next_labels = (int*)malloc(n * sizeof(int));
    if (!labels || !next_labels) {
        free(labels);
        free(next_labels);
        return NULL;
    }

    /* Initialize each foreground pixel with its own unique flat index + 1 */
    for (int i = 0; i < n; ++i) {
        labels[i] = (image[i] != 0) ? (i + 1) : 0;
    }

    /* Iterative minimum label propagation until convergence */
    int max_iterations = MAX_ITERATIONS;
    int changes = 0;

    for (int iter = 0; iter < max_iterations; ++iter) {
        changes = 0;

        for (int r = 0; r < h; ++r) {
            for (int c = 0; c < w; ++c) {
                int idx = r * w + c;
                int current_label = labels[idx];

                /* Only process foreground pixels (labels > 0) */
                if (current_label > 0) {
                    int min_lbl = current_label;

                    /* Check all 4 neighbors using a single loop with offsets */
                    for (int i = 0; i < 4; ++i) {
                        int nr = r + dr[i];
                        int nc = c + dc[i];

                        if (nr >= 0 && nr < h && nc >= 0 && nc < w) {
                            int n_lbl = labels[nr * w + nc];
                            if (n_lbl > 0 && n_lbl < min_lbl) {
                                min_lbl = n_lbl;
                            }
                        }
                    }

                    next_labels[idx] = min_lbl;
                    if (min_lbl < current_label) {
                        changes++;
                    }
                } else {
                    next_labels[idx] = 0;
                }
            }
        }

        /* Swap label buffers for the next iteration */
        int* tmp = labels;
        labels = next_labels;
        next_labels = tmp;

        /* Termination check */
        if (changes == 0) {
            printf("Converged successfully in %d iterations\n", iter + 1);
            break;
        }
    }

    if (changes > 0) {
        printf("Warning: CCL did not converge in %d iterations.\n", max_iterations);
        printf("The result may represent incomplete labeling.\n");
    }

    free(next_labels);
    return labels;
}

int main(int argc, char** argv)
{
    struct timespec start, end;  /* Start and end times */
    int w = 0, h = 0;            /* Image width and height */

    if (argc < 2) {
        fprintf(stderr, "Usage: %s <input.pbm/.pgm/.ppm>\n", argv[0]);
        return EXIT_FAILURE;
    }

    /* Load the input image */
    const char* input_filename = argv[1];
    unsigned char* image = load_netpbm_image(input_filename, &w, &h, THRESHOLD_PCT);
    if (!image) {
        fprintf(stderr, "Failed to load input image.\n");
        return EXIT_FAILURE;
    }

    printf("[Sequential Iterative CCL]\n");
    printf("Input file: %s\n", input_filename);
    printf("Image size: %dx%d (%d pixels) \n", h, w, w * h);

    clock_gettime(CLOCK_MONOTONIC, &start);
    int* labels = iterative_ccl(image, w, h);
    clock_gettime(CLOCK_MONOTONIC, &end);

    if (!labels) {
        fprintf(stderr, "Memory allocation failed during CCL.\n");
        free(image);
        return EXIT_FAILURE;
    }

    double elapsed = (end.tv_sec - start.tv_sec) +
                     (end.tv_nsec - start.tv_nsec) / 1000000000.0;
    printf("Elapsed time: %.6f seconds\n", elapsed);

    /* Save the labeling result for verification */
    char ppm_filename[512];
    char csv_filename[512];
    get_output_filename(input_filename, "_labels_seq.ppm", ppm_filename, sizeof(ppm_filename));
    get_output_filename(input_filename, "_labels_seq.csv", csv_filename, sizeof(csv_filename));
    save_labels_ppm(ppm_filename, labels, w, h);
    save_labels_csv(csv_filename, labels, w, h);

    free(labels);
    free(image);
    return EXIT_SUCCESS;
}