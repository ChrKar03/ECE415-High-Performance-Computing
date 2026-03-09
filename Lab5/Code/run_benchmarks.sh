#!/bin/bash

# Benchmark script for N-Body simulation - runs all executables N times
# Usage: ./run_benchmarks.sh [num_runs] [input_file] [output_file]

# Default values
NUM_RUNS=${1:-5}
INPUT_FILE=${2:-"galaxy_data_16K.bin"}
OUTPUT_FILE=${3:-"benchmark_results.txt"}

# List of executables to benchmark
EXECUTABLES=(
    # "nbody_baseline"
    # "nbody_omp"
    "nbody_cuda_baseline"
    "nbody_cuda_step1_soa"
    "nbody_cuda_step2_unified"
    "nbody_cuda_step3_fusion"
    "nbody_cuda_step4_tiling"
    "nbody_cuda_step5_streams"
    "nbody_cuda_step6_fast_math"
    "nbody_cuda_step7_unroll"
)

# Descriptions for each executable
declare -A DESCRIPTIONS=(
    # ["nbody_baseline"]="CPU Baseline (Sequential)"
    # ["nbody_omp"]="CPU with OpenMP"
    ["nbody_cuda_baseline"]="CUDA Baseline"
    ["nbody_cuda_step1_soa"]="CUDA Step 1: SoA Memory Layout"
    ["nbody_cuda_step2_unified"]="CUDA Step 2: + Unified Memory"
    ["nbody_cuda_step3_fusion"]="CUDA Step 3: + Kernel Fusion"
    ["nbody_cuda_step4_tiling"]="CUDA Step 4: + Shared Memory & Tiling"
    ["nbody_cuda_step5_streams"]="CUDA Step 5: + CUDA Streams"
    ["nbody_cuda_step6_fast_math"]="CUDA Step 6: + Fast Math"
    ["nbody_cuda_step7_unroll"]="CUDA Step 7: + Loop Unrolling"
)

# Color codes for terminal output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Function to print colored messages
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Function to extract timing from output
extract_time() {
    local output="$1"
    echo "$output" | grep "Total Time:" | awk '{print $3}'
}

# Function to extract throughput from output
extract_throughput() {
    local output="$1"
    echo "$output" | grep "Average Throughput:" | awk '{print $3}'
}

# Initialize output file
print_info "Initializing benchmark with $NUM_RUNS runs per executable"
print_info "Output file: $OUTPUT_FILE"

cat > "$OUTPUT_FILE" << EOF
================================================================================
N-Body Simulation Benchmark Results
================================================================================
Date: $(date)
Number of runs per executable: $NUM_RUNS
System Information:
$(uname -a)

EOF

print_info "Copying input file $INPUT_FILE to galaxy_data.bin"
cp "$INPUT_FILE" galaxy_data.bin

# Check for CUDA
if command -v nvidia-smi &> /dev/null; then
    echo "GPU Information:" >> "$OUTPUT_FILE"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader >> "$OUTPUT_FILE"
    echo "" >> "$OUTPUT_FILE"
fi

echo "================================================================================

" >> "$OUTPUT_FILE"

# Track statistics
total_executables=${#EXECUTABLES[@]}
current_exe=0
successful_runs=0
failed_runs=0

# Run benchmarks
for exe in "${EXECUTABLES[@]}"; do
    current_exe=$((current_exe + 1))
    
    print_info "[$current_exe/$total_executables] Running: $exe - ${DESCRIPTIONS[$exe]}"
    
    if [ ! -f "./$exe" ]; then
        print_warning "Executable $exe not found, skipping..."
        echo "SKIPPED: $exe (executable not found)" >> "$OUTPUT_FILE"
        echo "" >> "$OUTPUT_FILE"
        failed_runs=$((failed_runs + 1))
        continue
    fi
    
    # Write header for this executable
    cat >> "$OUTPUT_FILE" << EOF
--------------------------------------------------------------------------------
Executable: $exe
Description: ${DESCRIPTIONS[$exe]}
--------------------------------------------------------------------------------

EOF
    
    # Arrays to store times and throughputs
    times=()
    throughputs=()
    
    # Run the executable N times
    for run in $(seq 1 $NUM_RUNS); do
        echo -ne "  Run $run/$NUM_RUNS... "
        
        # Run the executable and capture output
        output=$(./"$exe" 2>&1)
        exit_code=$?
        
        if [ $exit_code -eq 0 ]; then
            echo -e "${GREEN}✓${NC}"
            
            # Extract metrics
            time=$(extract_time "$output")
            throughput=$(extract_throughput "$output")
            
            times+=("$time")
            throughputs+=("$throughput")
            
            # Write to file
            echo "Run $run:" >> "$OUTPUT_FILE"
            echo "$output" >> "$OUTPUT_FILE"
            echo "" >> "$OUTPUT_FILE"
            
            successful_runs=$((successful_runs + 1))
        else
            echo -e "${RED}✗${NC}"
            echo "Run $run: FAILED (exit code: $exit_code)" >> "$OUTPUT_FILE"
            echo "$output" >> "$OUTPUT_FILE"
            echo "" >> "$OUTPUT_FILE"
            failed_runs=$((failed_runs + 1))
        fi
    done
    
    # Calculate and write statistics if we have successful runs
    if [ ${#times[@]} -gt 0 ]; then
        # Calculate average time
        sum=0
        for t in "${times[@]}"; do
            sum=$(echo "$sum + $t" | bc)
        done
        avg_time=$(echo "scale=3; $sum / ${#times[@]}" | bc)
        
        # Calculate average throughput
        sum=0
        for tp in "${throughputs[@]}"; do
            sum=$(echo "$sum + $tp" | bc)
        done
        avg_throughput=$(echo "scale=3; $sum / ${#throughputs[@]}" | bc)
        
        # Find min/max times
        min_time=$(printf '%s\n' "${times[@]}" | sort -n | head -1)
        max_time=$(printf '%s\n' "${times[@]}" | sort -n | tail -1)
        
        cat >> "$OUTPUT_FILE" << EOF
Summary Statistics:
  Successful runs: ${#times[@]}/$NUM_RUNS
  Average Time: $avg_time seconds
  Min Time: $min_time seconds
  Max Time: $max_time seconds
  Average Throughput: $avg_throughput Billion Interactions/second

EOF
        
        print_success "Completed: Average time = $avg_time s, Average throughput = $avg_throughput GInteractions/s"
    else
        echo "Summary: All runs failed" >> "$OUTPUT_FILE"
        echo "" >> "$OUTPUT_FILE"
        print_error "All runs failed for $exe"
    fi
    
    echo "" >> "$OUTPUT_FILE"
done

# Write final summary
cat >> "$OUTPUT_FILE" << EOF

================================================================================
Overall Summary
================================================================================
Total executables tested: $total_executables
Successful runs: $successful_runs
Failed runs: $failed_runs
Completion time: $(date)
================================================================================
EOF

print_success "Benchmark completed!"
print_info "Results saved to: $OUTPUT_FILE"
print_info "Summary: $successful_runs successful, $failed_runs failed"

# Display a quick comparison table if bc is available
if command -v bc &> /dev/null; then
    echo ""
    print_info "Quick comparison (average times):"
    echo "----------------------------------------"
    grep -A 1 "Average Time:" "$OUTPUT_FILE" | grep -B 1 "seconds" | grep -v "^--$" | paste - - | awk '{printf "%-35s %s\n", $2, $5 " " $6}'
fi
