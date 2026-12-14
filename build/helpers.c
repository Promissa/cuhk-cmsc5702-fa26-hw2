#include "helpers.h"

/* Helper to skip whitespace and comments in Netpbm headers */
void skip_comments_and_whitespace(FILE* f) {
    int c;
    while ((c = fgetc(f)) != EOF) {
        if (isspace(c)) {
            continue;
        } else if (c == '#') {
            while ((c = fgetc(f)) != EOF && c != '\n');
        } else {
            ungetc(c, f);
            break;
        }
    }
}

/**
 * Loads P1-P6 Netpbm files into a binary mask array (1 = foreground, 0 = background).
 * 
 * @param filename      Path to the .pbm, .pgm, or .ppm file
 * @param w             Output pointer for image width
 * @param h             Output pointer for image height
 * @param threshold_pct Percentage of maxval (0.0 to 100.0) used for thresholding 
 *                      grayscale/color pixels into binary foreground.
 * @return              Allocated unsigned char array of size (w * h). Caller must free().
 */
unsigned char* load_netpbm_image(const char* filename, int* w, int* h, double threshold_pct) {
    FILE* f = fopen(filename, "rb");
    if (!f) {
        fprintf(stderr, "Error: Could not open file %s\n", filename);
        return NULL;
    }

    char magic[3];
    if (fscanf(f, "%2s", magic) != 1) {
        fclose(f);
        return NULL;
    }

    skip_comments_and_whitespace(f);
    if (fscanf(f, "%d", w) != 1) {
        fprintf(stderr, "Error: Invalid image dimensions in %s\n", filename);
        fclose(f);
        return NULL;
    }

    skip_comments_and_whitespace(f);
    if (fscanf(f, "%d", h) != 1) {
        fprintf(stderr, "Error: Invalid image dimensions in %s\n", filename);
        fclose(f);
        return NULL;
    }

    int num_pixels = (*w) * (*h);
    unsigned char* mask = (unsigned char*)malloc(num_pixels);
    if (!mask) {
        fclose(f);
        return NULL;
    }

    /* P1 (ASCII PBM) and P4 (Binary PBM) do not have a maxval header */
    if (strcmp(magic, "P1") == 0 || strcmp(magic, "P4") == 0) {
        if (strcmp(magic, "P1") == 0) {
            for (int i = 0; i < num_pixels; ++i) {
                int val;
                if (fscanf(f, "%d", &val) != 1) break;
                mask[i] = (val != 0) ? 1 : 0;
            }
        } else {
            skip_comments_and_whitespace(f);
            int row_bytes = (*w + 7) / 8;
            for (int r = 0; r < *h; ++r) {
                for (int byte_idx = 0; byte_idx < row_bytes; ++byte_idx) {
                    int b = fgetc(f);
                    if (b == EOF) break;
                    for (int bit = 0; bit < 8; ++bit) {
                        int c = byte_idx * 8 + bit;
                        if (c < *w) {
                            int bit_val = (b & (1 << (7 - bit))) ? 1 : 0;
                            mask[r * (*w) + c] = bit_val;
                        }
                    }
                }
            }
        }
        fclose(f);
        return mask;
    }

    /* For P2, P3, P5, P6, read maxval */
    skip_comments_and_whitespace(f);
    int maxval;
    if (fscanf(f, "%d", &maxval) != 1) {
        fprintf(stderr, "Error: Missing maxval in %s\n", filename);
        free(mask);
        fclose(f);
        return NULL;
    }

    fgetc(f); /* Consume single whitespace after maxval */
    double threshold = (maxval * threshold_pct) / 100.0;

    if (strcmp(magic, "P2") == 0) {
        /* P2: ASCII PGM (Grayscale) */
        for (int i = 0; i < num_pixels; ++i) {
            int val;
            if (fscanf(f, "%d", &val) != 1) break;
            mask[i] = (val <= threshold) ? 1 : 0;
        }
    } else if (strcmp(magic, "P3") == 0) {
        /* P3: ASCII PPM (Color RGB) */
        for (int i = 0; i < num_pixels; ++i) {
            int r, g, b;
            if (fscanf(f, "%d %d %d", &r, &g, &b) != 3) break;
            double luminance = 0.299 * r + 0.587 * g + 0.114 * b;
            mask[i] = (luminance <= threshold) ? 1 : 0;
        }
    } else if (strcmp(magic, "P5") == 0) {
        /* P5: Binary PGM (Grayscale raw bytes) */
        for (int i = 0; i < num_pixels; ++i) {
            int val = fgetc(f);
            if (maxval > 255) {
                int val2 = fgetc(f);
                val = (val << 8) | val2;
            }
            mask[i] = (val <= threshold) ? 1 : 0;
        }
    } else if (strcmp(magic, "P6") == 0) {
        /* P6: Binary PPM (Color RGB raw bytes) */
        for (int i = 0; i < num_pixels; ++i) {
            int r, g, b;
            if (maxval > 255) {
                /* 16-bit per channel (2 bytes per color component) */
                int r_hi = fgetc(f), r_lo = fgetc(f);
                int g_hi = fgetc(f), g_lo = fgetc(f);
                int b_hi = fgetc(f), b_lo = fgetc(f);
                r = (r_hi << 8) | r_lo;
                g = (g_hi << 8) | g_lo;
                b = (b_hi << 8) | b_lo;
            } else {
                /* Standard 8-bit per channel (1 byte per color component) */
                r = fgetc(f);
                g = fgetc(f);
                b = fgetc(f);
            }
            if (r == EOF || g == EOF || b == EOF) break;
            
            double luminance = 0.299 * r + 0.587 * g + 0.114 * b;
            mask[i] = (luminance <= threshold) ? 1 : 0;
        }
    } else {
        fprintf(stderr, "Error: Unsupported Netpbm format %s\n", magic);
        free(mask);
        mask = NULL;
    }

    fclose(f);
    return mask;
}

/*
 * Saves a label array as a binary Netpbm color pixmap (P6) file.
 */
void save_labels_ppm(const char* filename, const int* labels, int w, int h)
{
    FILE* file = fopen(filename, "wb"); // Note: "wb" for binary write
    if (!file) {
        fprintf(stderr, "Error: Could not create file %s\n", filename);
        return;
    }

    /* P6 format: Binary Netpbm color pixmap header */
    fprintf(file, "P6\n");
    fprintf(file, "# Connected Component Labeling Binary Color Visualization (P6)\n");
    fprintf(file, "%d %d\n", w, h);
    fprintf(file, "255\n"); // Max color value for RGB channels

    /* Allocate a buffer for one row of RGB bytes (w * 3 bytes) */
    unsigned char* row_buffer = (unsigned char*)malloc(w * 3);
    if (!row_buffer) {
        fprintf(stderr, "Error: Memory allocation failed for P6 row buffer\n");
        fclose(file);
        return;
    }

    for (int r = 0; r < h; ++r) {
        for (int c = 0; c < w; ++c) {
            int idx = r * w + c;
            int lbl = labels[idx];

            unsigned char red, green, blue;
            if (lbl == 0) {
                /* Background = White */
                red = 255; green = 255; blue = 255;
            } else {
                /* Generate distinct pseudo-random colors based on the label ID */
                red   = (unsigned char)((lbl * 37)  % 230 + 25);
                green = (unsigned char)((lbl * 73)  % 230 + 25);
                blue  = (unsigned char)((lbl * 109) % 230 + 25);
            }

            int buf_idx = c * 3;
            row_buffer[buf_idx + 0] = red;
            row_buffer[buf_idx + 1] = green;
            row_buffer[buf_idx + 2] = blue;
        }
        /* Write the entire row of binary RGB bytes in one fast I/O call */
        fwrite(row_buffer, 3, w, file);
    }

    free(row_buffer);
    fclose(file);
    printf("Saved labels as color map to P6 PPM: %s\n", filename);
}

/* 
 * Saves the label array as a CSV file (like a 2D matrix).
 */
void save_labels_csv(const char* filename, const int* labels, int w, int h)
{
    FILE* file = fopen(filename, "w");
    if (!file) {
        fprintf(stderr, "Error: Could not create file %s\n", filename);
        return;
    }

    for (int r = 0; r < h; ++r) {
        for (int c = 0; c < w; ++c) {
            int idx = r * w + c;
            fprintf(file, "%d", labels[idx]);
            if (c < w - 1) {
                fprintf(file, ",");
            }
        }
        fprintf(file, "\n");
    }

    fclose(file);
    printf("Saved labels as matrix to CSV: %s\n", filename);
}

/*
 * Generates an output filename by stripping the extension from the input filename 
 * and appending a custom suffix/extension.
 * 
 * Example: input="test_image1.pbm", suffix="_labels.csv" -> output="test_image1_labels.csv"
 */
void get_output_filename(const char* input_filename, const char* suffix, char* output_buf, size_t buf_size)
{
    // Safely copy the input filename into the output buffer
    snprintf(output_buf, buf_size, "%s", input_filename);

    // Find the last dot '.' to isolate and remove the extension
    char* dot = strrchr(output_buf, '.');
    if (dot) {
        *dot = '\0'; // Truncate at the dot
    }

    // Append the new suffix safely
    strncat(output_buf, suffix, buf_size - strlen(output_buf) - 1);
}
