/*
* This sample implements a separable convolution 
* of a 2D image with an arbitrary filter.
*/

#include <stdio.h>
#include <stdlib.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include "cuda_utils.hpp"

unsigned int filter_radius;

#define FILTER_LENGTH 	(2 * filter_radius + 1)
#define ABS(val)  	((val)<0.0 ? (-(val)) : (val))
#define accuracy  	0.000005 

#define SAFE_MALLOC(ptr) \
	if (ptr == NULL) { \
		fprintf(stderr, "%s:%d: Host memory allocation failed\n", __FILE__, __LINE__); \
		exit(EXIT_FAILURE); \
	}

#ifdef USE_DOUBLE_PRECISION
	typedef double datatype_t;
#else
	typedef float datatype_t;
#endif

////////////////////////////////////////////////////////////////////////////////
// Reference row convolution filter
////////////////////////////////////////////////////////////////////////////////
void convolutionRowCPU(datatype_t *h_Dst, datatype_t *h_Src, datatype_t *h_Filter, 
					   int imageW, int imageH, int filterR) {
	int x, y, k;
					
	for (y = 0; y < imageH; y++) {
		for (x = 0; x < imageW; x++) {
			datatype_t sum = 0;

			for (k = -filterR; k <= filterR; k++) {
				int d = x + k;

				if (d >= 0 && d < imageW)
					sum += h_Src[y * imageW + d] * h_Filter[filterR - k];

				h_Dst[y * imageW + x] = sum;
			}
		}
	}
}

////////////////////////////////////////////////////////////////////////////////
// Reference column convolution filter
////////////////////////////////////////////////////////////////////////////////
void convolutionColumnCPU(datatype_t *h_Dst, datatype_t *h_Src, datatype_t *h_Filter,
				          int imageW, int imageH, int filterR) {
	int x, y, k;

	for (y = 0; y < imageH; y++) {
		for (x = 0; x < imageW; x++) {
			datatype_t sum = 0;

			for (k = -filterR; k <= filterR; k++) {
				int d = y + k;

				if (d >= 0 && d < imageH)
					sum += h_Src[d * imageW + x] * h_Filter[filterR - k];
		
				h_Dst[y * imageW + x] = sum;
			}
		}
	}
}

////////////////////////////////////////////////////////////////////////////////
// GPU Stuff
////////////////////////////////////////////////////////////////////////////////

// Kernel for row convolution
__global__ void convolutionRowKernel(datatype_t *d_Dst, datatype_t *d_Src, datatype_t *d_Filter, 
									 int imageW, int imageH, int filterR) {

#ifndef USE_MULTI_BLOCK
	int x = threadIdx.x;
	int y = threadIdx.y;
#else
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;
#endif

	if (x >= imageW || y >= imageH)
		return;

	datatype_t sum = 0.0f;

	for (int k = -filterR; k <= filterR; k++) {
		int d = x + k; // neighbor in x
		
		if (d >= 0 && d < imageW)
			sum += d_Src[y * imageW + d] * d_Filter[filterR - k];
	}
	
	d_Dst[y * imageW + x] = sum;
}

// Kernel for column convolution
__global__ void convolutionColumnKernel(datatype_t *d_Dst, datatype_t *d_Src, datatype_t *d_Filter, 
										int imageW, int imageH, int filterR) {

#ifndef USE_MULTI_BLOCK
	int x = threadIdx.x;
	int y = threadIdx.y;
#else
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;
#endif

	if (x >= imageW || y >= imageH) return;

	datatype_t sum = 0.0f;

	for (int k = -filterR; k <= filterR; k++) {
		int d = y + k; // neighbor in y
		
		if (d >= 0 && d < imageH)
			sum += d_Src[d * imageW + x] * d_Filter[filterR - k];
	}
	
	d_Dst[y * imageW + x] = sum;
}

////////////////////////////////////////////////////////////////////////////////
// Wrapper for the GPU convolution
////////////////////////////////////////////////////////////////////////////////
void convolutionGPU(datatype_t *h_Dst, datatype_t *h_Src, datatype_t *h_Filter, 
					int imageW, int imageH, int filterR) {
	datatype_t *d_Dst, *d_Src, *d_Filter, *d_Buffer;
	
	cudaMalloc((void**)&d_Dst, imageW * imageH * sizeof(datatype_t));
	CUDA_CHECK_ERROR();

	cudaMalloc((void**)&d_Src, imageW * imageH * sizeof(datatype_t));
	CUDA_CHECK_ERROR();

	cudaMalloc((void**)&d_Filter, (2 * filterR + 1) * sizeof(datatype_t));
	CUDA_CHECK_ERROR();

	cudaMalloc((void**)&d_Buffer, imageW * imageH * sizeof(datatype_t));
	CUDA_CHECK_ERROR();

	cudaMemcpy(d_Src, h_Src, imageW * imageH * sizeof(datatype_t), cudaMemcpyHostToDevice);
	CUDA_CHECK_ERROR();

	cudaMemcpy(d_Filter, h_Filter, (2 * filterR + 1) * sizeof(datatype_t), cudaMemcpyHostToDevice);
	CUDA_CHECK_ERROR();

#ifndef USE_MULTI_BLOCK
	dim3 dim_block(imageW, imageH);
	dim3 dim_grid(1, 1);
#else
	dim3 dim_block(32, 32);
	dim3 dim_grid((imageW + dim_block.x - 1) / dim_block.x,
	              (imageH + dim_block.y - 1) / dim_block.y);
#endif

	convolutionRowKernel<<<dim_grid, dim_block>>>(d_Buffer, d_Src, d_Filter, imageW, imageH, filterR);
	CUDA_CHECK_ERROR();

	cudaDeviceSynchronize();
	CUDA_CHECK_ERROR();

	convolutionColumnKernel<<<dim_grid, dim_block>>>(d_Dst, d_Buffer, d_Filter, imageW, imageH, filterR);
	CUDA_CHECK_ERROR();

	cudaMemcpy(h_Dst, d_Dst, imageW * imageH * sizeof(datatype_t), cudaMemcpyDeviceToHost);
	CUDA_CHECK_ERROR();

	cudaFree(d_Dst);
	CUDA_CHECK_ERROR();
	cudaFree(d_Src);
	CUDA_CHECK_ERROR();
	cudaFree(d_Filter);
	CUDA_CHECK_ERROR();
	cudaFree(d_Buffer);
	CUDA_CHECK_ERROR();
}

#define PADDED_IMAGE_W (imageW + 2 * filterR)
#define PADDED_IMAGE_H (imageH + 2 * filterR)

__global__ void convolutionRowKernel_padded(datatype_t *d_Dst, datatype_t *d_Src, datatype_t *d_Filter,
									        int imageW, int imageH, int filterR) {

	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;

	x += filterR;
	y += filterR;

	if (x >= PADDED_IMAGE_W || y >= PADDED_IMAGE_W) return;

	datatype_t sum = 0.0f;

	for (int k = -filterR; k <= filterR; k++) {
		int d = x + k;	
		sum += d_Src[d + y * PADDED_IMAGE_W] * d_Filter[filterR - k];
	}

	d_Dst[y * PADDED_IMAGE_W + x] = sum;
}

__global__ void convolutionColumnKernel_padded(datatype_t *d_Dst, datatype_t *d_Src, datatype_t *d_Filter,
										       int imageW, int imageH, int filterR) {

	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;

	x += filterR;
	y += filterR;
	
	if (x >= PADDED_IMAGE_W || y >= PADDED_IMAGE_W) return;

	datatype_t sum = 0.0f;
	
	for (int k = -filterR; k <= filterR; k++) {
		int d = y + k;
		sum += d_Src[d * PADDED_IMAGE_W + x] * d_Filter[filterR - k];
	}

	d_Dst[y * PADDED_IMAGE_W + x] = sum;
}

void convolutionGPU_padded(datatype_t *h_Dst, datatype_t *h_Src, datatype_t *h_Filter,
					int imageW, int imageH, int filterR) {
	
	datatype_t *d_Dst, *d_Src, *d_Filter, *d_Buffer;

	cudaMalloc((void**)&d_Dst, PADDED_IMAGE_W * PADDED_IMAGE_H * sizeof(datatype_t));
	CUDA_CHECK_ERROR();

	cudaMalloc((void**)&d_Src, PADDED_IMAGE_W * PADDED_IMAGE_H * sizeof(datatype_t));
	CUDA_CHECK_ERROR();

	cudaMalloc((void**)&d_Filter, (2 * filterR + 1) * sizeof(datatype_t));
	CUDA_CHECK_ERROR();

	cudaMalloc((void**)&d_Buffer, PADDED_IMAGE_W * PADDED_IMAGE_H * sizeof(datatype_t));
	CUDA_CHECK_ERROR();

	cudaMemcpy(d_Src, h_Src, PADDED_IMAGE_W * PADDED_IMAGE_H * sizeof(datatype_t), cudaMemcpyHostToDevice);
	CUDA_CHECK_ERROR();

	cudaMemcpy(d_Filter, h_Filter, (2 * filterR + 1) * sizeof(datatype_t), cudaMemcpyHostToDevice);
	CUDA_CHECK_ERROR();

	dim3 dim_block(32, 32);
	dim3 dim_grid((PADDED_IMAGE_W + dim_block.x - 1) / dim_block.x,
	              (PADDED_IMAGE_H + dim_block.y - 1) / dim_block.y);

	convolutionRowKernel_padded<<<dim_grid, dim_block>>>(d_Buffer, d_Src, d_Filter, imageW, imageH, filterR);
	CUDA_CHECK_ERROR();

	cudaDeviceSynchronize();
	CUDA_CHECK_ERROR();

	convolutionColumnKernel_padded<<<dim_grid, dim_block>>>(d_Dst, d_Buffer, d_Filter, imageW, imageH, filterR);
	CUDA_CHECK_ERROR();

	cudaMemcpy(h_Dst, d_Dst, PADDED_IMAGE_W * PADDED_IMAGE_H * sizeof(datatype_t), cudaMemcpyDeviceToHost);
	CUDA_CHECK_ERROR();

	cudaFree(d_Dst);
	CUDA_CHECK_ERROR();
	cudaFree(d_Src);
	CUDA_CHECK_ERROR();
	cudaFree(d_Filter);
	CUDA_CHECK_ERROR();
	cudaFree(d_Buffer);
	CUDA_CHECK_ERROR();
}


////////////////////////////////////////////////////////////////////////////////
// Main program
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv) {    
	int imageW, imageH;
	printf("Enter filter radius : ");
	scanf("%d", &filter_radius);

	// Ta imageW, imageH ta dinei o xrhsths kai thewroume oti einai isa,
	// dhladh imageW = imageH = N, opou to N to dinei o xrhsths.
	// Gia aplothta thewroume tetragwnikes eikones.

	printf("Enter image size. Should be a power of two and greater than %d : ", FILTER_LENGTH);
	scanf("%d", &imageW);
	imageH = imageW;

	printf("Image Width x Height = %i x %i\n\n", imageW, imageH);
	printf("Allocating and initializing host arrays...\n");
	// Tha htan kalh idea na elegxete kai to apotelesma twn malloc...
	datatype_t *h_Filter    = (datatype_t *)malloc(FILTER_LENGTH * sizeof(datatype_t));
	SAFE_MALLOC(h_Filter);
	datatype_t *h_Input     = (datatype_t *)malloc(imageW * imageH * sizeof(datatype_t));
	SAFE_MALLOC(h_Input);
	datatype_t *h_Buffer    = (datatype_t *)malloc(imageW * imageH * sizeof(datatype_t));
	SAFE_MALLOC(h_Buffer);
	datatype_t *h_OutputCPU = (datatype_t *)malloc(imageW * imageH * sizeof(datatype_t));
	SAFE_MALLOC(h_OutputCPU);
	datatype_t *h_OutputGPU = (datatype_t *)malloc(imageW * imageH * sizeof(datatype_t));
	SAFE_MALLOC(h_OutputGPU);

#ifdef USE_PADDING
	datatype_t *h_InputPadded = (datatype_t *)malloc((imageW + 2 * filter_radius) * (imageH + 2 * filter_radius) * sizeof(datatype_t));
	SAFE_MALLOC(h_InputPadded);
	datatype_t *h_OutputPadded = (datatype_t *)malloc((imageW + 2 * filter_radius) * (imageH + 2 * filter_radius) * sizeof(datatype_t));
	SAFE_MALLOC(h_OutputPadded);
#endif
	// to 'h_Filter' apotelei to filtro me to opoio ginetai to convolution kai
	// arxikopoieitai tuxaia. To 'h_Input' einai h eikona panw sthn opoia ginetai
	// to convolution kai arxikopoieitai kai auth tuxaia.

	srand(200);

	for (int i = 0; i < FILTER_LENGTH; i++)
		h_Filter[i] = (datatype_t)(rand() % 16);

	for (int i = 0; i < imageW * imageH; i++)
		h_Input[i] = (datatype_t)rand() / ((datatype_t)RAND_MAX / 255) + (datatype_t)rand() / (datatype_t)RAND_MAX;

#ifdef USE_PADDING
	for (int y = 0; y < imageH + 2 * filter_radius; y++) {
		for (int x = 0; x < imageW + 2 * filter_radius; x++) {
			if (x < filter_radius || x >= (imageW + filter_radius) ||
				y < filter_radius || y >= (imageH + filter_radius)) {
				h_InputPadded[y * (imageW + 2 * filter_radius) + x] = 0;
			} else {
				h_InputPadded[y * (imageW + 2 * filter_radius) + x] =
					h_Input[(y - filter_radius) * imageW + (x - filter_radius)];
			}
		}
	}
#endif

	{ // Scope gia to timer epeidi mas ekane segfault dioti den ekleine swsta to cudaDeviceReset() parakatw.
		cuda_timer timer;
		
		// To parakatw einai to kommati pou ekteleitai sthn CPU kai me vash auto prepei na ginei h sugrish me thn GPU.
		printf("CPU computation...\n");

		timer.start();
		convolutionRowCPU(h_Buffer, h_Input, h_Filter, imageW, imageH, filter_radius); // convolution kata grammes
		convolutionColumnCPU(h_OutputCPU, h_Buffer, h_Filter, imageW, imageH, filter_radius); // convolution kata sthles
		timer.stop();

		printf("CPU Time: %f ms\n", timer.elapsed());

		// GPU computation
		printf("GPU computation...\n");

		timer.start();
#ifdef USE_PADDING
		convolutionGPU_padded(h_OutputPadded, h_InputPadded, h_Filter, imageW, imageH, filter_radius);
#else
		convolutionGPU(h_OutputGPU, h_Input, h_Filter, imageW, imageH, filter_radius);
#endif
		timer.stop();

		printf("GPU Time: %f ms\n", timer.elapsed());
	}

	// Kanete h sugrish anamesa se GPU kai CPU kai an estw kai kapoio apotelesma xeperna thn akriveia
	// pou exoume orisei, tote exoume sfalma kai mporoume endexomenws na termatisoume to programma mas  

	int mismatch = 0;
	double maxDiff = 0.0;

	for (int i = 0; i < imageW * imageH; i++) {
#ifdef USE_PADDING
		int offx = i % imageW + filter_radius;
		int offy = i / imageW + filter_radius;
		double diff = ABS(h_OutputCPU[i] - h_OutputPadded[offy * (imageW + 2 * filter_radius) + offx]);
#else
		double diff = ABS(h_OutputCPU[i] - h_OutputGPU[i]);
#endif
		if (diff > maxDiff)
			maxDiff = diff;

		if (diff > accuracy)
			mismatch++;
	}

	if (mismatch) {
		printf("Results do not match! Mismatched elements: %d\n", mismatch);
		printf("Max absolute difference: %f\n", maxDiff);
	} else
		printf("Results match within the accuracy of %e!\n", accuracy);

	// free all the allocated memory
	free(h_OutputCPU);
	free(h_Buffer);
	free(h_Input);
	free(h_Filter);
	free(h_OutputGPU);

#ifdef USE_PADDING
	free(h_InputPadded);
	free(h_OutputPadded);
#endif

	// Do a device reset just in case... Bgalte to sxolio otan ylopoihsete CUDA
	cudaDeviceReset();
	CUDA_CHECK_ERROR();

	return 0;
}
