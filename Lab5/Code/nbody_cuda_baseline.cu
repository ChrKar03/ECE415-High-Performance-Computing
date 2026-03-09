#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "timer.h"

#include <cuda_runtime.h>

#define SOFTENING 0.01f

typedef struct {
    float x, y, z, vx, vy, vz;
} Body;

/* Update a single galaxy. Parameters:
    - array of bodies
    - time step
    - number of bodies
*/
__global__ void bodyForceKernel(Body * p, float dt, int n, int sys) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * sys) return;

    int system_id = i / n;
    int local_i = i % n;
    Body* bodies = &p[system_id * n];

    float Fx = 0.0f, Fy = 0.0f, Fz = 0.0f;

    for (int j = 0; j < n; j++) {
        float dx = bodies[local_i].x - bodies[j].x;
        float dy = bodies[local_i].y - bodies[j].y;
        float dz = bodies[local_i].z - bodies[j].z;
        float distSqr = dx * dx + dy * dy + dz * dz + SOFTENING;
        float invDist = 1.0f / sqrtf(distSqr);
        float invDist3 = invDist * invDist * invDist;

        Fx += dx * invDist3;
        Fy += dy * invDist3;
        Fz += dz * invDist3;
    }

    bodies[local_i].vx += dt * Fx;
    bodies[local_i].vy += dt * Fy;
    bodies[local_i].vz += dt * Fz;
}

/* Integrate positions.
    - array of bodies
    - time step
    - number of bodies
*/
__global__ void integrateKernel(Body * p, float dt, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    p[i].x += p[i].vx * dt;
    p[i].y += p[i].vy * dt;
    p[i].z += p[i].vz * dt;
}

int main(const int argc, const char *argv[]) {
    /* Default Configuration */
    int num_systems = 32;       	/* Number of independent galaxies */
    int bodies_per_system = 8192;	/* Number of bodies per galaxy */
    int nIters = 20;            	/* Simulation steps */ 
    
    const float dt = 0.01f;
    FILE *fp;
    int total_bodies, bytes, sys, iter;
    Body *data, *system_ptr;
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

    /* Allocate memory for ALL systems */
    total_bodies = num_systems * bodies_per_system;
    bytes = total_bodies * sizeof(Body);
    data = (Body *) malloc(bytes);

    /* Initialize data */
    if (fp) {
	    fread(data, sizeof(Body), total_bodies, fp);
	    fclose(fp);
    } else {
	/* Random initialization if file missing */
	    buf = (float *) data;
        // #pragma omp parallel for private(i) // Den kserw an tha mas paei akate akate.
	    for (int i = 0; i < 6 * total_bodies; i++)
	        buf[i] = 2.0f * (rand() / (float) RAND_MAX) - 1.0f;
    }

    printf("Running parallel GPU simulation for %d systems...\n",
           num_systems);

    totalTime = 0.0;

    StartTimer();

    Body *d_data;
    cudaMalloc((void**)&d_data, bytes);
    cudaMemcpy(d_data, data, bytes, cudaMemcpyHostToDevice);

    const int blockSize = 1024;
    const int gridSize = (total_bodies + blockSize - 1) / blockSize;

    /* Time-steps */
    for (iter = 1; iter <= nIters; iter++) {
	    /* Galaxies */
        bodyForceKernel<<<gridSize, blockSize>>>(d_data, dt, bodies_per_system, num_systems);
        integrateKernel<<<gridSize, blockSize>>>(d_data, dt, total_bodies);
    }
    
    cudaMemcpy(data, d_data, bytes, cudaMemcpyDeviceToHost);
    cudaFree(d_data);

    totalTime = GetTimer() / 1000.0;

    /* Metrics calculation */
    interactions_per_system = (double) bodies_per_system * bodies_per_system;
    total_interactions = interactions_per_system * num_systems * nIters;

    printf("Total Time: %.3f seconds\n", totalTime);
    printf("Average Throughput: %0.3f Billion Interactions / second\n",
           1e-9 * total_interactions / totalTime);

    /* Dump final state of System 0, Body 0 and 1 for verification comparison */
    printf("Final position of System 0, Body 0: %.4f, %.4f, %.4f\n",
           data[0].x, data[0].y, data[0].z);
    printf("Final position of System 0, Body 1: %.4f, %.4f, %.4f\n",
           data[1].x, data[1].y, data[1].z);

    free(data);
    return 0;
}