// clahe_seq.c  (CPU sequential CLAHE reference)
#include <stdlib.h>
#include <math.h>
#include "clahe.h"

// Compute & Clip Histogram for a specific tile
static void compute_histogram(unsigned char* data,
                              int w, int h, int start_x, int start_y,
                              int tile_w, int tile_h,
                              int* lut) {
    int hist[256] = {0};
    int x, y, i, avg_inc, val;
    int excess = 0, cdf = 0, total_pixels = tile_w * tile_h;

    // Build Histogram
    for (y = start_y; y < start_y + tile_h; ++y) {
        for (x = start_x; x < start_x + tile_w; ++x) {
            if (x < w && y < h) {
                hist[data[y * w + x]]++;
            }
        }
    }

    // Clip Histogram
    for (i = 0; i < 256; ++i) {
        if (hist[i] > CLIP_LIMIT) {
            excess += (hist[i] - CLIP_LIMIT);
            hist[i] = CLIP_LIMIT;
        }
    }

    // Redistribute Excess (matches your original CPU reference: ignores remainder)
    avg_inc = excess / 256;
    for (i = 0; i < 256; ++i) {
        hist[i] += avg_inc;
    }

    // Compute CDF & LUT
    for (i = 0; i < 256; ++i) {
        cdf += hist[i];
        val = (int)((float)cdf * 255.0f / (float)total_pixels + 0.5f);
        if (val > 255) val = 255;
        lut[i] = val;
    }
}

// Sequential CLAHE (same signature main.c expects)
PGM_IMG apply_clahe(PGM_IMG img_in) {
    PGM_IMG img_out;
    int w = img_in.w;
    int h = img_in.h;

    img_out.w = w;
    img_out.h = h;
    img_out.img = (unsigned char*)malloc((size_t)w * (size_t)h);
    if (!img_out.img) exit(1);

    int grid_w = (w + TILE_SIZE - 1) / TILE_SIZE;
    int grid_h = (h + TILE_SIZE - 1) / TILE_SIZE;

    int* all_luts = (int*)malloc((size_t)grid_w * (size_t)grid_h * 256u * sizeof(int));
    if (!all_luts) exit(1);

    // Precompute LUT per tile
    for (int ty = 0; ty < grid_h; ++ty) {
        for (int tx = 0; tx < grid_w; ++tx) {
            int x_start = tx * TILE_SIZE;
            int y_start = ty * TILE_SIZE;

            int tile_w = (x_start + TILE_SIZE > w) ? (w - x_start) : TILE_SIZE;
            int tile_h = (y_start + TILE_SIZE > h) ? (h - y_start) : TILE_SIZE;

            int* lut_ptr = &all_luts[(ty * grid_w + tx) * 256];
            compute_histogram(img_in.img, w, h, x_start, y_start, tile_w, tile_h, lut_ptr);
        }
    }

    // Apply bilinear interpolation per pixel
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float ty_f = (float)y / (float)TILE_SIZE - 0.5f;
            float tx_f = (float)x / (float)TILE_SIZE - 0.5f;

            int y1 = (int)floorf(ty_f);
            int x1 = (int)floorf(tx_f);
            int y2 = y1 + 1;
            int x2 = x1 + 1;

            float yw = ty_f - (float)y1;
            float xw = tx_f - (float)x1;

            if (x1 < 0) x1 = 0;
            if (x2 >= grid_w) x2 = grid_w - 1;
            if (y1 < 0) y1 = 0;
            if (y2 >= grid_h) y2 = grid_h - 1;

            int v = img_in.img[y * w + x];

            int tl = all_luts[(y1 * grid_w + x1) * 256 + v];
            int tr = all_luts[(y1 * grid_w + x2) * 256 + v];
            int bl = all_luts[(y2 * grid_w + x1) * 256 + v];
            int br = all_luts[(y2 * grid_w + x2) * 256 + v];

            float top = tl * (1.0f - xw) + tr * xw;
            float bot = bl * (1.0f - xw) + br * xw;
            float outv = top * (1.0f - yw) + bot * yw;

            img_out.img[y * w + x] = (unsigned char)(outv + 0.5f);
        }
    }

    free(all_luts);
    return img_out;
}
