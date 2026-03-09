#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "timer.h"

#include <cuda_runtime.h>

#define SOFTENING 0.01f
#define NUM_STREAMS 4

__global__ void combinedKernel(float4* __restrict__ pos,
                               float4* __restrict__ vel,
                               float dt, int n, int sys, int sys_offset) {
    extern __shared__ float4 s_pos[];
    
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n * sys;
    if (gid >= total) return;

    int system_id = sys_offset + (gid / n);
    int local_i = gid % n;
    int base = system_id * n;
    int idx = base + local_i;

    // Load current body's position into registers
    float ix = pos[idx].x;
    float iy = pos[idx].y;
    float iz = pos[idx].z;

    float Fx = 0.0f, Fy = 0.0f, Fz = 0.0f;

    // Process bodies in tiles
    int tile_size = blockDim.x;
    int num_tiles = (n + tile_size - 1) / tile_size;
    
    for (int tile = 0; tile < num_tiles; tile++) {
        // Cooperatively load a tile of positions into shared memory
        int tile_start = tile * tile_size;
        int local_j = threadIdx.x;
        int j = tile_start + local_j;
        
        if (j < n) {
            s_pos[local_j] = pos[base + j];
        }
        
        __syncthreads();
        
        // Calculate forces from this tile with loop unrolling
        int tile_end = min(tile_size, n - tile_start);
        #pragma unroll 32
        for (int j = 0; j < tile_end; j++) {
            float dx = s_pos[j].x - ix;
            float dy = s_pos[j].y - iy;
            float dz = s_pos[j].z - iz;

            // Fast reciprocal square root instead of 1.0f / sqrtf()
            float invDist3 = rsqrtf(dx * dx + dy * dy + dz * dz + SOFTENING);
            invDist3 *= invDist3 * invDist3;

            // Fused multiply-add for better performance and precision
            Fx = fmaf(dx, invDist3, Fx);
            Fy = fmaf(dy, invDist3, Fy);
            Fz = fmaf(dz, invDist3, Fz);
        }
        
        __syncthreads();
    }

    // Update velocity with fmaf
    vel[idx].x = fmaf(Fx, dt, vel[idx].x);
    vel[idx].y = fmaf(Fy, dt, vel[idx].y);
    vel[idx].z = fmaf(Fz, dt, vel[idx].z);

    // Update position with fmaf
    pos[idx].x = fmaf(vel[idx].x, dt, ix);
    pos[idx].y = fmaf(vel[idx].y, dt, iy);
    pos[idx].z = fmaf(vel[idx].z, dt, iz);
}

int main(const int argc, const char *argv[]) {
    /* Default Configuration */
    int num_systems = 32;       	/* Number of independent galaxies */
    int bodies_per_system = 8192;	/* Number of bodies per galaxy */
    int nIters = 20;            	/* Simulation steps */ 
    
    const float dt = 0.01f;
    FILE *fp;
    int total_bodies, sys, iter;
    size_t bytes_f4;
    float *buf;
    double totalTime, interactions_per_system, total_interactions;

    /* Attempt to load dataset */
    fp = fopen("galaxy_data.bin", "rb");
    if (fp) {
	    fread(&num_systems, sizeof(int), 1, fp);
	    fread(&bodies_per_system, sizeof(int), 1, fp);
	    printf("Found dataset: %d systems of %d bodies.\n", num_systems,
	            bodies_per_system);
    } else
	    printf("No dataset found. Using random initialization.\n");

    /* Allocate memory as float4 arrays for positions and velocities */
    total_bodies = num_systems * bodies_per_system;
    bytes_f4 = (size_t)total_bodies * sizeof(float4);
    float4 *pos_data;
    float4 *vel_data;

    /* Unified Memory allocation */
    cudaMallocManaged((void **)&pos_data, bytes_f4);
    cudaMallocManaged((void **)&vel_data, bytes_f4);

    /* Initialize data */
    if (fp) {
        // Read position and velocity data from file
        for (int i = 0; i < total_bodies; i++) {
            float obj[6];
            fread(obj, sizeof(float), 6, fp);
            pos_data[i] = make_float4(obj[0], obj[1], obj[2], 0.0f);
            vel_data[i] = make_float4(obj[3], obj[4], obj[5], 0.0f);
        }
        fclose(fp);
    } else {
	    /* Random initialization if file missing */
	    buf = (float *) pos_data;
	    for (int i = 0; i < 3 * total_bodies; i++)
	        buf[i] = 2.0f * (rand() / (float) RAND_MAX) - 1.0f;
        
        buf = (float *) vel_data;
        for (int i = 0; i < 3 * total_bodies; i++)
            buf[i] = 2.0f * (rand() / (float) RAND_MAX) - 1.0f;
    }

    printf("Running parallel GPU simulation for %d systems...\n",
           num_systems);

    /* Prefetch data to GPU before computation */
    int device;
    cudaGetDevice(&device);
    cudaMemPrefetchAsync(pos_data, bytes_f4, device);
    cudaMemPrefetchAsync(vel_data, bytes_f4, device);
    cudaDeviceSynchronize();

    StartTimer();

    const int blockSize = 1024;  // Increased from 256 to 1024 for better occupancy
    const int gridSize = (total_bodies + blockSize - 1) / blockSize;
    const size_t sharedMemSize = blockSize * sizeof(float4);

    /* Create CUDA streams */
    cudaStream_t streams[NUM_STREAMS];
    int systems_per_stream = (num_systems + NUM_STREAMS - 1) / NUM_STREAMS;
    
    for (int s = 0; s < NUM_STREAMS; s++) {
        cudaStreamCreate(&streams[s]);
    }

    /* Time-steps */
    for (iter = 1; iter <= nIters; iter++) {
        /* Launch kernels on different streams for different system batches */
        for (int s = 0; s < NUM_STREAMS; s++) {
            int sys_offset = s * systems_per_stream;
            int sys_count = min(systems_per_stream, num_systems - sys_offset);
            
            if (sys_count > 0) {
                int batch_bodies = sys_count * bodies_per_system;
                int batch_gridSize = (batch_bodies + blockSize - 1) / blockSize;
                
                combinedKernel<<<batch_gridSize, blockSize, sharedMemSize, streams[s]>>>(
                    pos_data, vel_data, dt, bodies_per_system, sys_count, sys_offset
                );
            }
        }
    }
    
    /* Destroy streams */
    for (int s = 0; s < NUM_STREAMS; s++) {
        cudaStreamSynchronize(streams[s]);
        cudaStreamDestroy(streams[s]);
    }

    totalTime = GetTimer() / 1000.0;

    /* Metrics calculation */
    interactions_per_system = (double) bodies_per_system * bodies_per_system;
    total_interactions = interactions_per_system * num_systems * nIters;

    printf("Total Time: %.3f seconds\n", totalTime);
    printf("Average Throughput: %0.3f Billion Interactions / second\n",
           1e-9 * total_interactions / totalTime);

    /* Dump final state of System 0, Body 0 and 1 for verification comparison */
    printf("Final position of System 0, Body 0: %.4f, %.4f, %.4f\n",
           pos_data[0].x, pos_data[0].y, pos_data[0].z);
    printf("Final position of System 0, Body 1: %.4f, %.4f, %.4f\n",
           pos_data[1].x, pos_data[1].y, pos_data[1].z);

    cudaFree(pos_data);
    cudaFree(vel_data);
    return 0;
}
