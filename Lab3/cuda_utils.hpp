#ifndef __CUDA_UTILS_HPP__
#define __CUDA_UTILS_HPP__

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define CUDA_CHECK_ERROR() {                                 \
	cudaError_t e = cudaGetLastError();                      \
	if (e != cudaSuccess) {                                  \
		printf("CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
			cudaGetErrorString(e));                          \
		exit(EXIT_FAILURE);                                  \
	}                                                        \
}

class cuda_timer {
    public:
        cuda_timer() {
            cudaEventCreate(&mstart);
            CUDA_CHECK_ERROR();

            cudaEventCreate(&mstop);
            CUDA_CHECK_ERROR();
        }

        ~cuda_timer() {
            cudaEventDestroy(mstart);
            CUDA_CHECK_ERROR();

            cudaEventDestroy(mstop);
            CUDA_CHECK_ERROR();
        }

        inline void start() const {
            cudaEventRecord(mstart, 0);
            CUDA_CHECK_ERROR();
        }

        inline void stop() const {
            cudaEventRecord(mstop, 0);
            CUDA_CHECK_ERROR();
        }

        inline float elapsed() const {
            float ms;
            
            cudaEventSynchronize(mstop);
            CUDA_CHECK_ERROR();

            cudaEventElapsedTime(&ms, mstart, mstop);
            CUDA_CHECK_ERROR();
            
            return ms;
        }

    private:
        cudaEvent_t mstart, mstop;
};

#endif // __CUDA_UTILS_HPP__