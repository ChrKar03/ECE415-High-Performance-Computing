#!/usr/bin/env python3
"""
Benchmark Results Visualization Script
Parses benchmark_results.txt and creates performance comparison plots
"""

import re
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Configuration
RESULTS_FILE = "benchmark_results_8K.txt"
BODY_SIZE_FILES = {
    "4K": "benchmark_results_4K.txt",
    "8K": "benchmark_results_8K.txt",
    "12K": "benchmark_results_12K.txt",
    "16K": "benchmark_results_16K.txt",
}
CPU_BASELINE_FILE = "benchmark_results_8K_base.txt"
CPU_OMP_FILE = "benchmark_results_8K_omp.txt"
OUTPUT_DIR = "plots"

# Plot style configuration
plt.style.use('seaborn-v0_8-darkgrid')
COLORS = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c', '#e67e22', '#34495e']


class BenchmarkData:
    """Class to store benchmark data for each executable"""
    def __init__(self, name, description):
        self.name = name
        self.description = description
        self.avg_time = 0.0
        self.min_time = 0.0
        self.max_time = 0.0
        self.avg_throughput = 0.0
        self.successful_runs = 0
        self.total_runs = 0


def parse_benchmark_file(filename):
    """Parse the benchmark results file and extract data"""
    benchmarks = []
    
    with open(filename, 'r') as f:
        content = f.read()
    
    # Split by the 80-dash separator
    parts = content.split('--------------------------------------------------------------------------------')
    
    # The structure is: [header, exe1_header, exe1_data, exe2_header, exe2_data, ...]
    # We need to combine pairs: (exe_header, exe_data)
    for i in range(1, len(parts) - 1, 2):
        header_part = parts[i]
        data_part = parts[i + 1] if i + 1 < len(parts) else ""
        
        section = header_part + data_part
        
        if 'Executable:' not in section:
            continue
        
        # Extract executable name and description
        exe_match = re.search(r'Executable:\s+(\S+)', section)
        desc_match = re.search(r'Description:\s+(.+)', section)
        
        if not exe_match or not desc_match:
            continue
        
        benchmark = BenchmarkData(exe_match.group(1), desc_match.group(1))
        
        # Extract statistics from Summary Statistics section
        avg_time_match = re.search(r'Average Time:\s+([\d.]+)', section)
        min_time_match = re.search(r'Min Time:\s+([\d.]+)', section)
        max_time_match = re.search(r'Max Time:\s+([\d.]+)', section)
        avg_throughput_match = re.search(r'Average Throughput:\s+([\d.]+)', section)
        runs_match = re.search(r'Successful runs:\s+(\d+)/(\d+)', section)
        
        if avg_time_match:
            benchmark.avg_time = float(avg_time_match.group(1))
        if min_time_match:
            benchmark.min_time = float(min_time_match.group(1))
        if max_time_match:
            benchmark.max_time = float(max_time_match.group(1))
        if avg_throughput_match:
            benchmark.avg_throughput = float(avg_throughput_match.group(1))
        if runs_match:
            benchmark.successful_runs = int(runs_match.group(1))
            benchmark.total_runs = int(runs_match.group(2))
        
        benchmarks.append(benchmark)
    
    return benchmarks


def load_benchmark_files(files_by_body):
    """Load benchmark data for multiple body sizes; skips missing files"""
    data = {}
    for body_label, path in files_by_body.items():
        if not Path(path).exists():
            print(f"⚠️  Skipping {body_label}: {path} not found")
            continue
        benchmarks = parse_benchmark_file(path)
        if benchmarks:
            data[body_label] = benchmarks
        else:
            print(f"⚠️  Skipping {body_label}: no benchmark data found in {path}")
    return data


def _body_label_to_int(body_label):
    """Convert labels like '4K' to integers for sorting (4K -> 4000)."""
    match = re.match(r"(\d+)([kK]?)", body_label)
    if not match:
        return float('inf')
    value = int(match.group(1))
    if match.group(2):
        value *= 1000
    return value


def create_short_labels(benchmarks):
    """Create short labels for x-axis"""
    labels = []
    for b in benchmarks:
        if 'baseline' in b.name.lower():
            labels.append('Baseline')
        elif 'step1' in b.name:
            labels.append('Step 1\nSoA')
        elif 'step2' in b.name:
            labels.append('Step 2\nUnified')
        elif 'step3' in b.name:
            labels.append('Step 3\nFusion')
        elif 'step4' in b.name:
            labels.append('Step 4\nTiling')
        elif 'step5' in b.name:
            labels.append('Step 5\nStreams')
        elif 'step6' in b.name:
            labels.append('Step 6\nFast Math')
        elif 'step7' in b.name:
            labels.append('Step 7\nUnroll')
        elif 'final' in b.name.lower():
            labels.append('Final')
        else:
            labels.append(b.name)
    return labels


def plot_execution_times(benchmarks, output_dir):
    """Create bar plot of execution times"""
    fig, ax = plt.subplots(figsize=(14, 8))
    
    labels = create_short_labels(benchmarks)
    avg_times = [b.avg_time for b in benchmarks]
    min_times = [b.min_time for b in benchmarks]
    max_times = [b.max_time for b in benchmarks]
    
    x = np.arange(len(labels))
    width = 0.6
    
    # Create bars with error bars showing min/max
    bars = ax.bar(x, avg_times, width, label='Average Time',
                   color=COLORS[:len(labels)], alpha=0.8, edgecolor='black', linewidth=1.5)
    
    # Add error bars
    errors_lower = [avg - min_t for avg, min_t in zip(avg_times, min_times)]
    errors_upper = [max_t - avg for avg, max_t in zip(avg_times, max_times)]
    ax.errorbar(x, avg_times, yerr=[errors_lower, errors_upper], 
                fmt='none', ecolor='black', capsize=5, capthick=2)
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, avg_times)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.3f}s',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_xlabel('Optimization Step', fontsize=14, fontweight='bold')
    ax.set_ylabel('Execution Time (seconds)', fontsize=14, fontweight='bold')
    ax.set_title('N-Body Simulation: Execution Time Comparison\n(Lower is Better)', 
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_axisbelow(True)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/execution_times.png', dpi=300, bbox_inches='tight')
    print(f"✓ Created: {output_dir}/execution_times.png")
    plt.close()


def plot_throughput(benchmarks, output_dir):
    """Create bar plot of throughput"""
    fig, ax = plt.subplots(figsize=(14, 8))
    
    labels = create_short_labels(benchmarks)
    throughputs = [b.avg_throughput for b in benchmarks]
    
    x = np.arange(len(labels))
    width = 0.6
    
    bars = ax.bar(x, throughputs, width, 
                   color=COLORS[:len(labels)], alpha=0.8, edgecolor='black', linewidth=1.5)
    
    # Add value labels on bars
    for bar, val in zip(bars, throughputs):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_xlabel('Optimization Step', fontsize=14, fontweight='bold')
    ax.set_ylabel('Throughput (Billion Interactions/second)', fontsize=14, fontweight='bold')
    ax.set_title('N-Body Simulation: Throughput Comparison\n(Higher is Better)', 
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_axisbelow(True)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/throughput.png', dpi=300, bbox_inches='tight')
    print(f"✓ Created: {output_dir}/throughput.png")
    plt.close()


def plot_speedup(benchmarks, output_dir):
    """Create plot showing speedup relative to baseline"""
    if not benchmarks:
        return
    
    baseline_time = benchmarks[0].avg_time
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    labels = create_short_labels(benchmarks)
    speedups = [baseline_time / b.avg_time for b in benchmarks]
    
    x = np.arange(len(labels))
    width = 0.6
    
    # Color bars based on speedup
    colors = [COLORS[i] if i == 0 else '#2ecc71' for i in range(len(labels))]
    bars = ax.bar(x, speedups, width, color=colors, alpha=0.8, 
                   edgecolor='black', linewidth=1.5)
    
    # Add value labels
    for bar, val in zip(bars, speedups):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.2f}x',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Add baseline reference line
    ax.axhline(y=1.0, color='red', linestyle='--', linewidth=2, label='Baseline (1.0x)')
    
    ax.set_xlabel('Optimization Step', fontsize=14, fontweight='bold')
    ax.set_ylabel('Speedup (relative to baseline)', fontsize=14, fontweight='bold')
    ax.set_title('N-Body Simulation: Speedup Comparison\n(Relative to Baseline)', 
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_axisbelow(True)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/speedup.png', dpi=300, bbox_inches='tight')
    print(f"✓ Created: {output_dir}/speedup.png")
    plt.close()


def plot_throughput_improvement(benchmarks, output_dir):
    """Create plot showing throughput improvement relative to baseline"""
    if not benchmarks:
        return
    
    baseline_throughput = benchmarks[0].avg_throughput
    if baseline_throughput <= 0:
        return
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    labels = create_short_labels(benchmarks)
    improvements = [b.avg_throughput / baseline_throughput for b in benchmarks]
    
    x = np.arange(len(labels))
    width = 0.6
    
    colors = [COLORS[i] if i == 0 else '#27ae60' for i in range(len(labels))]
    bars = ax.bar(x, improvements, width, color=colors, alpha=0.8,
                  edgecolor='black', linewidth=1.5)
    
    for bar, val in zip(bars, improvements):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.2f}x',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.axhline(y=1.0, color='red', linestyle='--', linewidth=2, label='Baseline (1.0x)')
    ax.set_xlabel('Optimization Step', fontsize=14, fontweight='bold')
    ax.set_ylabel('Throughput Improvement (relative to baseline)', fontsize=14, fontweight='bold')
    ax.set_title('N-Body Simulation: Throughput Improvement\n(Relative to Baseline)',
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_axisbelow(True)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/throughput_improvement.png', dpi=300, bbox_inches='tight')
    print(f"✓ Created: {output_dir}/throughput_improvement.png")
    plt.close()


def plot_execution_vs_bodies(benchmarks_by_body, output_dir):
    """Plot execution times across body sizes for each implementation"""
    if len(benchmarks_by_body) < 2:
        print("⚠️  Skipping execution_vs_bodies plot: need at least two body sizes")
        return
    
    # Sort body labels numerically (4K, 8K, 12K, ...)
    body_labels = sorted(benchmarks_by_body.keys(), key=_body_label_to_int)
    body_to_desc = {label: {b.description: b.avg_time for b in benches}
                    for label, benches in benchmarks_by_body.items()}
    all_descriptions = set()
    for desc_map in body_to_desc.values():
        all_descriptions.update(desc_map.keys())
    if not all_descriptions:
        print("⚠️  Skipping execution_vs_bodies plot: no data found")
        return
    
    fig, ax = plt.subplots(figsize=(14, 8))
    x = np.arange(len(body_labels))
    
    for idx, desc in enumerate(sorted(all_descriptions)):
        times = [body_to_desc.get(body, {}).get(desc, np.nan) for body in body_labels]
        ax.plot(x, times, marker='o', linewidth=2.5, markersize=8,
                label=desc, color=COLORS[idx % len(COLORS)], alpha=0.9)
    
    ax.set_xlabel('Bodies per System', fontsize=14, fontweight='bold')
    ax.set_ylabel('Average Execution Time (seconds)', fontsize=14, fontweight='bold')
    ax.set_title('N-Body Simulation: Execution Time vs Body Count',
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(body_labels, fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(title='Implementation', fontsize=10, title_fontsize=11, ncol=2)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/execution_vs_bodies.png', dpi=300, bbox_inches='tight')
    print(f"✓ Created: {output_dir}/execution_vs_bodies.png")
    plt.close()


def load_cpu_gpu_comparison_data():
    """Load CPU baseline, CPU OMP, GPU baseline, and GPU final for comparison."""
    comparison = {}
    
    # Load CPU baseline
    if Path(CPU_BASELINE_FILE).exists():
        cpu_base = parse_benchmark_file(CPU_BASELINE_FILE)
        if cpu_base:
            comparison['CPU Baseline'] = cpu_base[0]
    
    # Load CPU OMP
    if Path(CPU_OMP_FILE).exists():
        cpu_omp = parse_benchmark_file(CPU_OMP_FILE)
        if cpu_omp:
            comparison['CPU OpenMP'] = cpu_omp[0]
    
    # Load GPU benchmarks
    if Path(RESULTS_FILE).exists():
        gpu_benchmarks = parse_benchmark_file(RESULTS_FILE)
        if gpu_benchmarks:
            comparison['GPU Baseline'] = gpu_benchmarks[0]
            comparison['GPU Final'] = gpu_benchmarks[-1]
    
    return comparison


def plot_cpu_gpu_comparison(output_dir):
    """Create comparison plots for CPU baseline, CPU OMP, GPU baseline, and GPU final."""
    comparison = load_cpu_gpu_comparison_data()
    
    if len(comparison) < 2:
        print("⚠️  Skipping CPU-GPU comparison: insufficient data")
        return
    
    labels = list(comparison.keys())
    benchmarks = list(comparison.values())
    avg_times = [b.avg_time for b in benchmarks]
    throughputs = [b.avg_throughput for b in benchmarks]
    
    # Execution Time Comparison
    fig, ax = plt.subplots(figsize=(12, 7))
    x = np.arange(len(labels))
    width = 0.6
    
    bars = ax.bar(x, avg_times, width, color=['#e74c3c', '#f39c12', '#3498db', '#2ecc71'],
                  alpha=0.8, edgecolor='black', linewidth=1.5)
    
    for bar, val in zip(bars, avg_times):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.3f}s',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_ylabel('Execution Time (seconds)', fontsize=14, fontweight='bold')
    ax.set_title('CPU vs GPU: Execution Time Comparison\n(Lower is Better)',
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_axisbelow(True)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/cpu_gpu_execution_times.png', dpi=300, bbox_inches='tight')
    print(f"✓ Created: {output_dir}/cpu_gpu_execution_times.png")
    plt.close()
    
    # Throughput Comparison
    fig, ax = plt.subplots(figsize=(12, 7))
    bars = ax.bar(x, throughputs, width, color=['#e74c3c', '#f39c12', '#3498db', '#2ecc71'],
                  alpha=0.8, edgecolor='black', linewidth=1.5)
    
    for bar, val in zip(bars, throughputs):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.2f}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_ylabel('Throughput (Billion Interactions/second)', fontsize=14, fontweight='bold')
    ax.set_title('CPU vs GPU: Throughput Comparison\n(Higher is Better)',
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_axisbelow(True)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/cpu_gpu_throughput.png', dpi=300, bbox_inches='tight')
    print(f"✓ Created: {output_dir}/cpu_gpu_throughput.png")
    plt.close()
    
    # Speedup Comparison (relative to CPU baseline)
    if 'CPU Baseline' in comparison:
        baseline_time = comparison['CPU Baseline'].avg_time
        speedups = [baseline_time / b.avg_time for b in benchmarks]
        
        fig, ax = plt.subplots(figsize=(12, 7))
        bars = ax.bar(x, speedups, width, color=['#e74c3c', '#f39c12', '#3498db', '#2ecc71'],
                      alpha=0.8, edgecolor='black', linewidth=1.5)
        
        for bar, val in zip(bars, speedups):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.1f}x',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        ax.axhline(y=1.0, color='red', linestyle='--', linewidth=2, label='CPU Baseline (1.0x)')
        ax.set_ylabel('Speedup (relative to CPU Baseline)', fontsize=14, fontweight='bold')
        ax.set_title('CPU vs GPU: Speedup Comparison\n(Relative to CPU Baseline)',
                     fontsize=16, fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=12, fontweight='bold')
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_axisbelow(True)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/cpu_gpu_speedup.png', dpi=300, bbox_inches='tight')
        print(f"✓ Created: {output_dir}/cpu_gpu_speedup.png")
        plt.close()

    # Troughput Improvement Comparison (relative to CPU baseline)
    if 'CPU Baseline' in comparison:
        baseline_throughput = comparison['CPU Baseline'].avg_throughput
        improvements = [b.avg_throughput / baseline_throughput for b in benchmarks]
        
        fig, ax = plt.subplots(figsize=(12, 7))
        bars = ax.bar(x, improvements, width, color=['#e74c3c', '#f39c12', '#3498db', '#2ecc71'],
                      alpha=0.8, edgecolor='black', linewidth=1.5)
        
        for bar, val in zip(bars, improvements):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.1f}x',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        ax.axhline(y=1.0, color='red', linestyle='--', linewidth=2, label='CPU Baseline (1.0x)')
        ax.set_ylabel('Throughput Improvement (relative to CPU Baseline)', fontsize=14, fontweight='bold')
        ax.set_title('CPU vs GPU: Throughput Improvement\n(Relative to CPU Baseline)',
                     fontsize=16, fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=12, fontweight='bold')
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_axisbelow(True)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/cpu_gpu_throughput_improvement.png', dpi=300, bbox_inches='tight')
        print(f"✓ Created: {output_dir}/cpu_gpu_throughput_improvement.png")
        plt.close()


def create_summary_table(benchmarks, output_dir):
    """Create a summary table as an image"""
    fig, ax = plt.subplots(figsize=(16, len(benchmarks) * 0.8 + 2))
    ax.axis('tight')
    ax.axis('off')
    
    # Prepare table data
    headers = ['Optimization', 'Avg Time (s)', 'Min Time (s)', 'Max Time (s)', 
               'Throughput (GI/s)', 'Speedup', 'Throughput Impr.']
    
    baseline_time = benchmarks[0].avg_time if benchmarks else 1.0
    baseline_throughput = benchmarks[0].avg_throughput if benchmarks else 0.0
    
    table_data = []
    for b in benchmarks:
        speedup = baseline_time / b.avg_time if b.avg_time > 0 else 0
        throughput_impr = (b.avg_throughput / baseline_throughput) if baseline_throughput > 0 else 0
        row = [
            b.description,
            f'{b.avg_time:.3f}',
            f'{b.min_time:.3f}',
            f'{b.max_time:.3f}',
            f'{b.avg_throughput:.2f}',
            f'{speedup:.2f}x',
            f'{throughput_impr:.2f}x'
        ]
        table_data.append(row)
    
    table = ax.table(cellText=table_data, colLabels=headers,
                     cellLoc='center', loc='center',
                     colWidths=[0.30, 0.12, 0.12, 0.12, 0.12, 0.10, 0.12])
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2.5)
    
    # Style header
    for i in range(len(headers)):
        cell = table[(0, i)]
        cell.set_facecolor('#3498db')
        cell.set_text_props(weight='bold', color='white')
    
    # Style data rows
    for i in range(len(table_data)):
        for j in range(len(headers)):
            cell = table[(i+1, j)]
            if i % 2 == 0:
                cell.set_facecolor('#ecf0f1')
            else:
                cell.set_facecolor('#ffffff')
    
    plt.title('N-Body Simulation: Performance Summary', 
              fontsize=16, fontweight='bold', pad=20)
    
    plt.savefig(f'{output_dir}/summary_table.png', dpi=300, bbox_inches='tight')
    print(f"✓ Created: {output_dir}/summary_table.png")
    plt.close()


def main():
    """Main function to generate all plots"""
    print("=" * 70)
    print("N-Body Benchmark Results Visualization")
    print("=" * 70)
    
    # Check if results file exists
    if not Path(RESULTS_FILE).exists():
        print(f"❌ Error: {RESULTS_FILE} not found!")
        print(f"   Please run the benchmarks first using: ./run_benchmarks.sh")
        return
    
    # Create output directory
    Path(OUTPUT_DIR).mkdir(exist_ok=True)
    print(f"\n📁 Output directory: {OUTPUT_DIR}/")
    
    # Parse benchmark data
    print(f"\n📊 Parsing benchmark data from {RESULTS_FILE}...")
    benchmarks = parse_benchmark_file(RESULTS_FILE)
    
    if not benchmarks:
        print("❌ Error: No benchmark data found in the results file!")
        return
    
    print(f"   Found {len(benchmarks)} benchmark results")

    # Generate plots
    print(f"\n🎨 Generating plots...")
    plot_execution_times(benchmarks, OUTPUT_DIR)
    plot_throughput(benchmarks, OUTPUT_DIR)
    plot_speedup(benchmarks, OUTPUT_DIR)
    plot_throughput_improvement(benchmarks, OUTPUT_DIR)
    create_summary_table(benchmarks, OUTPUT_DIR)

    print(f"\n📊 Parsing multi-body benchmark data...")
    benchmarks_by_body = load_benchmark_files(BODY_SIZE_FILES)
    plot_execution_vs_bodies(benchmarks_by_body, OUTPUT_DIR)
    
    print(f"\n🔬 Generating CPU vs GPU comparison plots...")
    plot_cpu_gpu_comparison(OUTPUT_DIR)
    
    # Print summary
    print("\n" + "=" * 70)
    print("✓ All plots generated successfully!")
    print("=" * 70)
    print("\nGenerated files:")
    print(f"  • {OUTPUT_DIR}/execution_times.png")
    print(f"  • {OUTPUT_DIR}/throughput.png")
    print(f"  • {OUTPUT_DIR}/speedup.png")
    print(f"  • {OUTPUT_DIR}/throughput_improvement.png")
    print(f"  • {OUTPUT_DIR}/summary_table.png")
    print(f"  • {OUTPUT_DIR}/execution_vs_bodies.png")
    print(f"  • {OUTPUT_DIR}/cpu_gpu_execution_times.png")
    print(f"  • {OUTPUT_DIR}/cpu_gpu_throughput.png")
    print(f"  • {OUTPUT_DIR}/cpu_gpu_speedup.png")
    
    # Print performance summary
    if benchmarks:
        baseline = benchmarks[0]
        final = benchmarks[-1]
        total_speedup = baseline.avg_time / final.avg_time
        
        print("\n📈 Performance Summary:")
        print(f"  Baseline: {baseline.avg_time:.3f}s ({baseline.avg_throughput:.2f} GI/s)")
        print(f"  Final:    {final.avg_time:.3f}s ({final.avg_throughput:.2f} GI/s)")
        print(f"  Total Speedup: {total_speedup:.2f}x")
        print(f"  Throughput Improvement: {(final.avg_throughput/baseline.avg_throughput):.2f}x")
    
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
