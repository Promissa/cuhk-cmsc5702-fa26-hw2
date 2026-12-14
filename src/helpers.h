#ifndef HELPERS_H
#define HELPERS_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Helper function prototypes */
unsigned char* load_netpbm_image(const char* filename, int* w, int* h, double threshold_pct);
void save_labels_ppm(const char* filename, const int* labels, int w, int h);
void save_labels_csv(const char* filename, const int* labels, int w, int h);
void get_output_filename(const char* input_filename, const char* suffix, char* output_buf, size_t buf_size);

#ifdef __cplusplus
}
#endif

#endif