# High-Performance Computing (HPC) Labs

A collection of five HPC lab assignments covering CPU optimization techniques, parallel programming with OpenMP, and GPU acceleration with CUDA.

**Authors:**
- Christos Karagiannis (3544) — chrkaragiannis@uth.gr
- Ioannis Sideris (3418) — iosideris@uth.gr
- Athanasios Gerampinis (3466) — agerampinis@uth.gr

---

## Table of Contents

- [Lab 1 — Sobel Filter: CPU Optimization Techniques](#lab-1--sobel-filter-cpu-optimization-techniques)
- [Lab 2 — K-Means Clustering: OpenMP Parallelization](#lab-2--k-means-clustering-openmp-parallelization)
- [Lab 3 — 2D Convolution: CUDA GPU Acceleration](#lab-3--2d-convolution-cuda-gpu-acceleration)
- [Lab 4 — CLAHE: CPU vs GPU Image Enhancement](#lab-4--clahe-cpu-vs-gpu-image-enhancement)
- [Lab 5 — N-Body Simulation: Progressive CUDA Optimization](#lab-5--n-body-simulation-progressive-cuda-optimization)
- [Requirements](#requirements)

---

## Lab 1 — Sobel Filter: CPU Optimization Techniques

**Directory:** `Lab1/`

Applies a Sobel edge-detection filter to a 4096×4096 grayscale image. The baseline implementation is progressively optimized using classical compiler and code-level techniques, both with (`-ffast-math`) and without aggressive compiler flags.

### Optimization Variants

| Variant | Description |
|---|---|
| `sobel_orig` | Baseline implementation |
| `sobel_loop_interchange` | Swaps loop nesting order to improve cache locality |
| `sobel_loop_unrolling` | Unrolls inner loops to reduce branch overhead |
| `sobel_loop_fusion` | Merges separate loops into a single pass |
| `sobel_function_inlining` | Manually inlines the `convolution2D` call |
| `sobel_loop_invariant` | Hoists loop-invariant computations outside loops |
| `sobel_cse` | Eliminates redundant subexpression evaluations |
| `sobel_strength_elimination` | Replaces expensive operations with cheaper equivalents |
| `sobel_compiler_assist` | Adds pragmas and hints to guide the compiler |

Each variant is compiled twice: once with `-O0` and once with `-ffast-math`.

### Sample Results (execution time, mean ± std)

| Variant | Standard | Fast-math |
|---|---|---|
| `sobel_orig` | 1.571 s | 0.438 s |
| `sobel_loop_interchange` | 1.154 s | 0.102 s |
| `sobel_strength_elimination` | 0.224 s | 0.091 s |
| `sobel_compiler_assist` | 0.224 s | **0.032 s** |

### Build & Run

```bash
cd Lab1
make          # builds all variants (requires Intel icx compiler)
python3 run.py run   # runs all variants and plots results
python3 run.py       # re-plot from existing results
```

---

## Lab 2 — K-Means Clustering: OpenMP Parallelization

**Directory:** `Lab2/parallel-kmeans/`

Parallelizes the K-Means data-clustering algorithm using OpenMP. Includes both a sequential reference implementation and a parallel version supporting atomic and non-atomic update strategies.

### Key Files

| File | Description |
|---|---|
| `seq_kmeans.c` / `seq_main.c` | Sequential K-Means |
| `omp_kmeans.c` / `omp_main.c` | OpenMP parallel K-Means |
| `file_io.c`, `util.c`, `wtime.c` | I/O and utility helpers |
| `test_omp.sh` | Automated benchmark script |
| `plot_kmeans_omp_results.py` | Result visualization |

### Build & Run

```bash
cd Lab2/parallel-kmeans
make

# Sequential
./seq_main -o -b -n 4 -i Image_data/color17695.bin

# Parallel (OpenMP)
./omp_main -o -b -n 4 -p 8 -i Image_data/color17695.bin

# Run full benchmark suite
./test_omp.sh
./test_omp.sh -h   # show all options

# Plot results
python3 plot_kmeans_omp_results.py
```

### Command-line Options

```
-i filename      Input data file
-n num_clusters  Number of clusters K (K > 1)
-p nproc         Number of OpenMP threads
-t threshold     Convergence threshold (default: 0.001)
-b               Binary input format
-a               Use atomic OpenMP pragma
-o               Output timing results
-d               Enable debug mode
```

---

## Lab 3 — 2D Convolution: CUDA GPU Acceleration

**Directory:** `Lab3/`

Implements a separable 2D image convolution on the GPU. Explores different CUDA execution configurations and data types, verifying correctness against a CPU reference.

### Variants (compiled via Makefile flags)

| Executable | Configuration |
|---|---|
| `Convolution2D_single` | Single CUDA block |
| `Convolution2D_multi` | Multi-block grid (`-DUSE_MULTI_BLOCK`) |
| `Convolution2D_double` | Multi-block + double precision (`-DUSE_DOUBLE_PRECISION`) |
| `Convolution2D_padded` | Multi-block + double precision + padding (`-DUSE_PADDING`) |

### Build & Run

```bash
cd Lab3
make        # builds all variants and runs them (requires CUDA/nvcc)
```

Output from each variant is saved to `single.txt`, `multi.txt`, `multi_double.txt`, and `padded.txt`.

### Input Configuration

Edit `single_input.txt` or `multi_input.txt` to set image dimensions and filter radius. Both single and multi-GPU configurations are supported via `CUDA_VISIBLE_DEVICES`.

---

## Lab 4 — CLAHE: CPU vs GPU Image Enhancement

**Directory:** `Lab4/`

Implements **Contrast Limited Adaptive Histogram Equalization (CLAHE)** for PGM grayscale images. Compares a sequential CPU implementation against a CUDA GPU version.

### Algorithm Overview

1. Divide the image into 32×32 tiles (`TILE_SIZE = 32`)
2. Compute a histogram for each tile
3. Apply clip limiting (`CLIP_LIMIT = 2`) to reduce over-amplification
4. Redistribute clipped histogram values
5. Apply CDF-based equalization per tile with bilinear interpolation

### Key Files

| File | Description |
|---|---|
| `clahe.h` | Shared interface and configuration |
| `clahe_seq.c` | Sequential CPU implementation |
| `clahe.cu` | CUDA GPU implementation |
| `contrast-enhancement.c` | Histogram equalization utilities |
| `main.c` | Entry point: reads PGM, runs CLAHE, writes output |

### Build & Run

```bash
cd Lab4/Code
make        # builds both cpu and gpu targets
make cpu    # CPU only
make gpu    # GPU only (requires nvcc)

./clahe_cpu  <input.pgm> <output.pgm>
./clahe_gpu  <input.pgm> <output.pgm>
```

### Sample Images

Located in `Lab4/Images/`: `fort.pgm`, `planet_surface.pgm`, `ship.pgm`, `uth.pgm`, `x_ray.pgm`.

---

## Lab 5 — N-Body Simulation: Progressive CUDA Optimization

**Directory:** `Lab5/Code/`

Simulates gravitational N-Body interactions across multiple galaxy systems. Starting from a CPU baseline, the implementation is progressively optimized through seven CUDA steps, demonstrating a systematic GPU optimization workflow.

### Implementation Variants

| Executable | Description |
|---|---|
| `nbody_baseline` | CPU sequential baseline |
| `nbody_omp` | CPU with OpenMP parallelization |
| `nbody_cuda_baseline` | Naive CUDA port (AoS layout) |
| `nbody_cuda_step1_soa` | Step 1: Structure of Arrays (SoA) memory layout |
| `nbody_cuda_step2_unified` | Step 2: Unified Memory with prefetching |
| `nbody_cuda_step3_fusion` | Step 3: Kernel fusion |
| `nbody_cuda_step4_tiling` | Step 4: Shared memory & tiling |
| `nbody_cuda_step5_streams` | Step 5: CUDA Streams for overlap |
| `nbody_cuda_step6_fast_math` | Step 6: Fast math intrinsics (`-use_fast_math`) |
| `nbody_cuda_step7_unroll` | Step 7: Loop unrolling & block size tuning |

### Sample Benchmark Results (8K bodies, Tesla K80)

| Variant | Avg Time | Throughput |
|---|---|---|
| CUDA Baseline | ~1.58 s | ~27 GInteractions/s |
| Step 4: Tiling | faster | higher |
| Step 7: Unroll | fastest | highest |

### Build & Run

```bash
cd Lab5/Code

make          # build all targets
make cpu      # build CPU variants only
make cuda     # build CUDA variants only
make clean

# Generate input dataset
python3 generate_dataset.py

# Run a single variant
./nbody_cuda_step4_tiling

# Run full benchmark suite
./run_benchmarks.sh [num_runs] [input_file] [output_file]
# e.g.:
./run_benchmarks.sh 5 galaxy_data_8K.bin benchmark_results.txt

# Plot results
python3 plot_benchmarks.py
```

Benchmark outputs and plots are saved under `Lab5/Code/plots/`.

---

## Requirements

### CPU Labs (Lab 1, Lab 2)

- GCC or Intel `icx` compiler
- OpenMP (`-fopenmp`)
- Python 3 with `matplotlib`, `numpy`

### CUDA Labs (Lab 3, Lab 4, Lab 5)

- NVIDIA GPU with CUDA support
- CUDA Toolkit (`nvcc`)
- GCC

### Optional

- `imagemagick` (`convert`) — to render `.grey` output files as JPEG (Lab 1)
- `bc` — for benchmark statistics in shell scripts (Lab 5)

---

## License

See [LICENSE](LICENSE) for details.