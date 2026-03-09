#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "timer.h"

#include <cuda_runtime.h>

#define SOFTENING 0.01f

/* Update a single galaxy. Parameters:
    - position array
    - velocity array
    - time step
    - number of bodies
*/
__global__ void bodyForceKernel(float4* pos, float4* vel, float dt, int n, int sys) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * sys) return;

    int system_id = i / n;
    int local_i = i % n;
    int base = system_id * n;

    float Fx = 0.0f, Fy = 0.0f, Fz = 0.0f;

    for (int j = 0; j < n; j++) {
        float dx = pos[base + local_i].x - pos[base + j].x;
        float dy = pos[base + local_i].y - pos[base + j].y;
        float dz = pos[base + local_i].z - pos[base + j].z;
        float distSqr = dx * dx + dy * dy + dz * dz + SOFTENING;
        float invDist = 1.0f / sqrtf(distSqr);
        float invDist3 = invDist * invDist * invDist;

        Fx += dx * invDist3;
        Fy += dy * invDist3;
        Fz += dz * invDist3;
    }

    vel[base + local_i].x += dt * Fx;
    vel[base + local_i].y += dt * Fy;
    vel[base + local_i].z += dt * Fz;
}

/* Integrate positions.
    - position array
    - velocity array
    - time step
    - number of bodies
*/
__global__ void integrateKernel(float4* pos, float4* vel, float dt, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    pos[i].x += vel[i].x * dt;
    pos[i].y += vel[i].y * dt;
    pos[i].z += vel[i].z * dt;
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
    float4 *pos_data = (float4 *) malloc(bytes_f4);
    float4 *vel_data = (float4 *) malloc(bytes_f4);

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

    totalTime = 0.0;

    StartTimer();

    float4 *d_pos, *d_vel;
    cudaMalloc((void**)&d_pos, bytes_f4);
    cudaMalloc((void**)&d_vel, bytes_f4);
    cudaMemcpy(d_pos, pos_data, bytes_f4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_vel, vel_data, bytes_f4, cudaMemcpyHostToDevice);

    const int blockSize = 256;
    const int gridSize = (total_bodies + blockSize - 1) / blockSize;

    /* Time-steps */
    for (iter = 1; iter <= nIters; iter++) {
	    /* Galaxies */
        bodyForceKernel<<<gridSize, blockSize>>>(d_pos, d_vel, dt, bodies_per_system, num_systems);
        integrateKernel<<<gridSize, blockSize>>>(d_pos, d_vel, dt, total_bodies);
    }
    
    cudaMemcpy(pos_data, d_pos, bytes_f4, cudaMemcpyDeviceToHost);
    cudaMemcpy(vel_data, d_vel, bytes_f4, cudaMemcpyDeviceToHost);
    cudaFree(d_pos);
    cudaFree(d_vel);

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

    free(pos_data);
    free(vel_data);
    return 0;
}
