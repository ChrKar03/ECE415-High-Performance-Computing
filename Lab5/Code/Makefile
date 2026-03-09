# Compilers
CC = gcc
NVCC = nvcc

# Compiler flags
CFLAGS = -O3 -Wall -march=native
OMPFLAGS = -fopenmp
LDFLAGS = -lm

# CUDA flags
NVCCFLAGS = -O4 -lineinfo
CUDA_FAST_MATH = -use_fast_math

# Executables
CPU_BASELINE = nbody_baseline
CPU_OMP = nbody_omp
CUDA_BASELINE = nbody_cuda_baseline
CUDA_STEP1 = nbody_cuda_step1_soa
CUDA_STEP2 = nbody_cuda_step2_unified
CUDA_STEP3 = nbody_cuda_step3_fusion
CUDA_STEP4 = nbody_cuda_step4_tiling
CUDA_STEP5 = nbody_cuda_step5_streams
CUDA_STEP6 = nbody_cuda_step6_fast_math
CUDA_STEP7 = nbody_cuda_step7_unroll

# All targets
ALL_TARGETS = $(CPU_BASELINE) $(CPU_OMP) $(CUDA_BASELINE) $(CUDA_STEP1) $(CUDA_STEP2) \
              $(CUDA_STEP3) $(CUDA_STEP4) $(CUDA_STEP5) $(CUDA_STEP6) $(CUDA_STEP7)

# Default target
all: $(ALL_TARGETS)

# CPU baseline version
$(CPU_BASELINE): nbody_baseline.c timer.h
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

# CPU OpenMP version
$(CPU_OMP): nbody_omp.c timer.h
	$(CC) $(CFLAGS) $(OMPFLAGS) -o $@ $< $(LDFLAGS)

# CUDA baseline version
$(CUDA_BASELINE): nbody_cuda_baseline.cu timer.h
	$(NVCC) $(NVCCFLAGS) -o $@ $<

# CUDA Step 1: Structure of Arrays (SoA)
$(CUDA_STEP1): nbody_cuda_step1_soa.cu timer.h
	$(NVCC) $(NVCCFLAGS) -o $@ $<

# CUDA Step 2: Unified Memory with Prefetching
$(CUDA_STEP2): nbody_cuda_step2_unified.cu timer.h
	$(NVCC) $(NVCCFLAGS) -o $@ $<

# CUDA Step 3: Kernel Fusion
$(CUDA_STEP3): nbody_cuda_step3_fusion.cu timer.h
	$(NVCC) $(NVCCFLAGS) -o $@ $<

# CUDA Step 4: Shared Memory & Tiling
$(CUDA_STEP4): nbody_cuda_step4_tiling.cu timer.h
	$(NVCC) $(NVCCFLAGS) -o $@ $<

# CUDA Step 5: CUDA Streams
$(CUDA_STEP5): nbody_cuda_step5_streams.cu timer.h
	$(NVCC) $(NVCCFLAGS) -o $@ $<

# CUDA Step 6: Fast Math Instructions (with -use_fast_math)
$(CUDA_STEP6): nbody_cuda_step6_fast_math.cu timer.h
	$(NVCC) $(NVCCFLAGS) $(CUDA_FAST_MATH) -o $@ $<

# CUDA Step 7: Loop Unrolling & Block Size Tuning (with -use_fast_math)
$(CUDA_STEP7): nbody_cuda_step7_unroll.cu timer.h
	$(NVCC) $(NVCCFLAGS) $(CUDA_FAST_MATH) -o $@ $<
	
# Target groups for easier building
cpu: $(CPU_BASELINE) $(CPU_OMP)

cuda: $(CUDA_BASELINE) $(CUDA_STEP1) $(CUDA_STEP2) $(CUDA_STEP3) $(CUDA_STEP4) \
      $(CUDA_STEP5) $(CUDA_STEP6) $(CUDA_STEP7)

# Clean target
clean:
	rm -f $(ALL_TARGETS)
	rm -f *.o

.PHONY: all cpu cuda clean help
