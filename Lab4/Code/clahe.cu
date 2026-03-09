#include <cuda_runtime.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "clahe.h"

#define min(a,b) ((a)<(b)?(a):(b))
#define max(a,b) ((a)>(b)?(a):(b))

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,          \
                cudaGetErrorString(_e));                                       \
        exit(EXIT_FAILURE);                                                    \
        }                                                                      \
    } while (0)


__global__ void compute_tile_luts_kernel(unsigned char* img, 
                                     int w, int h, 
                                     int* all_luts,
                                     int grid_w, int grid_h)
{
    const int tx = blockIdx.x;
    const int ty = blockIdx.y;
    if (tx >= grid_w || ty >= grid_h) return;

    const int x_start = tx * TILE_SIZE;
    const int y_start = ty * TILE_SIZE;

    const int tile_w = min(TILE_SIZE, w - x_start);
    const int tile_h = min(TILE_SIZE, h - y_start);
    const int total_pixels = tile_w * tile_h;

    // Shared memory for histogram
    __shared__ int s_hist[256];
    __shared__ int s_excess[256];
    __shared__ int s_cdf[256];

    const int tid = threadIdx.x;

    // Initialize per-warp histograms
    s_hist[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total_pixels; i += blockDim.x) {
        const int local_x = i % tile_w;
        const int local_y = i / tile_w;
        const int img_x = x_start + local_x;
        const int img_y = y_start + local_y;
        if (img_x < w && img_y < h) {
            const unsigned char pixel_val = img[img_y * w + img_x];
            atomicAdd(&s_hist[pixel_val], 1);
        }
    }
    __syncthreads();

    // Clip histogram
    int excess_bin = 0;
    int c = s_hist[tid];
    if (c > CLIP_LIMIT) {
        excess_bin = c - CLIP_LIMIT;
        s_hist[tid] = CLIP_LIMIT;
    }

    s_excess[tid] = excess_bin;
    __syncthreads();

    // Reduce s_excess to compute total excess
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_excess[tid] += s_excess[tid + stride];
        }
        __syncthreads();
    }

    // Redistribute excess evenly
    const int excess = s_excess[0];
    const int avg_inc = excess / 256; // excess / 256
    s_hist[tid] += avg_inc;
    s_cdf[tid] = s_hist[tid];
    __syncthreads();

    // Parallel prefix-sum to compute CDF
    for (int stride = 1; stride < 256; stride <<= 1) {
        int val = 0;
        if (tid >= stride) {
            val = s_cdf[tid - stride];
        }
        __syncthreads();

        s_cdf[tid] += val;
        __syncthreads();
    }

    int val = (int)((float)s_cdf[tid] * 255.0f / (float)(tile_w * tile_h) + 0.5f);
    val = min(val, 255);
    all_luts[(ty * grid_w + tx) * 256 + tid] = val;
}

__global__ void render_pixels_kernel(unsigned char *img_in, 
                                     unsigned char *img_out, 
                                     int w, int h, 
                                     int *all_luts,
                                     int grid_w, int grid_h)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    // Find relative position in the grid
    const float ty_f = (float)y / TILE_SIZE - 0.5f;
    const float tx_f = (float)x / TILE_SIZE - 0.5f;

    const float y1_f = floor(ty_f);;
    const float x1_f = floor(tx_f);

    int y1 = (int)y1_f;
    int x1 = (int)x1_f;
    int y2 = y1 + 1;
    int x2 = x1 + 1;

    // Weights for interpolation
    const float y_weight = ty_f - y1;
    const float x_weight = tx_f - x1;

    // Clamp tile indices to boundaries 
    x1 = max(x1, 0);
    x2 = min(x2, grid_w - 1);
    y1 = max(y1, 0);
    y2 = min(y2, grid_h - 1);

    // Original pixel intensity
    const int val = img_in[y * w + x];

    // Fetch mapped values from the 4 nearest tile LUTs
    const int tl = all_luts[(y1 * grid_w + x1) * 256 + val];
    const int tr = all_luts[(y1 * grid_w + x2) * 256 + val];
    const int bl = all_luts[(y2 * grid_w + x1) * 256 + val];
    const int br = all_luts[(y2 * grid_w + x2) * 256 + val];

    // Bilinear interpolation
    const float top = tl * (1.0f - x_weight) + tr * x_weight;
    const float bot = bl * (1.0f - x_weight) + br * x_weight;
    const float final_val = top * (1.0f - y_weight) + bot * y_weight;

    img_out[y * w + x] = (unsigned char)(final_val + 0.5f);
}

// Core CLAHE
PGM_IMG apply_clahe(PGM_IMG img_in) {
    PGM_IMG img_out;
    const int w = img_in.w;
    const int h = img_in.h;

    // Allocate output image
    img_out.w = w;
    img_out.h = h;
    img_out.img = (unsigned char *)malloc(w * h * sizeof(unsigned char));

    // Calculate grid dimensions
    const int grid_w = (w + TILE_SIZE - 1) / TILE_SIZE;
    const int grid_h = (h + TILE_SIZE - 1) / TILE_SIZE;

    unsigned char *d_img_in, *d_img_out;
    int *d_all_luts;

    const size_t img_size = w * h * sizeof(unsigned char);
    const size_t luts_size = grid_w * grid_h * 256 * sizeof(int);

    // Allocate memory
    CUDA_CHECK(cudaMalloc((void**)&d_img_in, img_size));
    CUDA_CHECK(cudaMalloc((void**)&d_img_out, img_size));
    CUDA_CHECK(cudaMalloc((void**)&d_all_luts, luts_size));

    // Copy input image to device
    CUDA_CHECK(cudaMemcpy(d_img_in, img_in.img, img_size, cudaMemcpyHostToDevice));

    // cuda_timer timer;

    // Launch kernel to compute tile LUTs
    const dim3 block_size(256);
    const dim3 grid_size(grid_w, grid_h);

    // timer.start();
    compute_tile_luts_kernel<<<grid_size, block_size>>>(d_img_in, w, h, d_all_luts, grid_w, grid_h);
    // float lut_time = timer.stop();
    // printf("LUT computation time: %.3f ms\n", lut_time);

    // Synchronize to ensure LUTs are computed
    CUDA_CHECK(cudaDeviceSynchronize());

    // Launch kernel to render pixels
    const dim3 render_block_size(16, 16);
    const dim3 render_grid_size((w + render_block_size.x - 1) / render_block_size.x,
                          (h + render_block_size.y - 1) / render_block_size.y);

    // timer.start();
    render_pixels_kernel<<<render_grid_size, render_block_size>>>(d_img_in, d_img_out, w, h, d_all_luts, grid_w, grid_h);
    // float render_time = timer.stop();
    // printf("Rendering time: %.3f ms\n", render_time);

    // Copy output image back to host
    CUDA_CHECK(cudaMemcpy(img_out.img, d_img_out, img_size, cudaMemcpyDeviceToHost));

    // Free device memory
    CUDA_CHECK(cudaFree(d_img_in));
    CUDA_CHECK(cudaFree(d_img_out));
    CUDA_CHECK(cudaFree(d_all_luts));

    return img_out;
}
