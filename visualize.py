"""
Baseline Results Visualization Generator
DSL501 Machine Learning Project

Generates publication-quality visualizations for baseline benchmark results.
Each visualization is saved as a separate high-resolution PNG file.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 150
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['legend.fontsize'] = 9

# Output directory
OUTPUT_DIR = Path('results/visualizations')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load baseline results
print("="*70)
print("BASELINE RESULTS VISUALIZATION GENERATOR")
print("="*70)

try:
    df = pd.read_csv('results/smart_features/benchmark_results.csv')
    print(f"\n✓ Loaded baseline results: {len(df)} records")
    print(f"  Datasets: {df['dataset_name'].unique()}")
    print(f"  Methods: {df['method_name'].unique()}")
except FileNotFoundError:
    print("\n✗ Error: results/smart_features/benchmark_results.csv not found!")
    print("  Make sure you've run the baseline benchmarks first.")
    exit(1)


# ============================================================================
# VISUALIZATION 1: Lookup Time Comparison (Bar Chart)
# ============================================================================
def viz_lookup_comparison():
    """Compare average lookup times across methods and datasets."""
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Prepare data
    datasets = df['dataset_name'].unique()
    methods = df['method_name'].unique()
    
    x = np.arange(len(datasets))
    width = 0.25
    
    colors = ['#2ecc71', '#3498db', '#e74c3c']
    
    for i, method in enumerate(methods):
        method_data = df[df['method_name'] == method]
        times = [method_data[method_data['dataset_name'] == ds]['avg_lookup_time_us'].values[0] 
                 if ds in method_data['dataset_name'].values else 0
                 for ds in datasets]
        
        ax.bar(x + i*width, times, width, label=method, color=colors[i % len(colors)], 
               alpha=0.8, edgecolor='black', linewidth=0.5)
    
    ax.set_xlabel('Dataset', fontweight='bold')
    ax.set_ylabel('Average Lookup Time (μs)', fontweight='bold')
    ax.set_title('Lookup Performance Comparison Across Methods', 
                 fontweight='bold', pad=20)
    ax.set_xticks(x + width)
    ax.set_xticklabels(datasets, rotation=45, ha='right')
    ax.legend(loc='upper left', framealpha=0.9)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '01_lookup_time_comparison.png', bbox_inches='tight')
    print("  ✓ Saved: 01_lookup_time_comparison.png")
    plt.close()


# ============================================================================
# VISUALIZATION 2: Speedup Heatmap
# ============================================================================
def viz_speedup_heatmap():
    """Heatmap showing speedup relative to binary search."""
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Calculate speedup matrix
    datasets = df['dataset_name'].unique()
    methods = df['method_name'].unique()
    
    speedup_matrix = []
    
    for method in methods:
        method_speedups = []
        for dataset in datasets:
            # Get binary search baseline
            baseline = df[(df['dataset_name'] == dataset) & 
                         (df['method_name'] == 'Binary Search')]['avg_lookup_time_us']
            
            # Get method time
            method_time = df[(df['dataset_name'] == dataset) & 
                           (df['method_name'] == method)]['avg_lookup_time_us']
            
            if len(baseline) > 0 and len(method_time) > 0:
                speedup = baseline.values[0] / method_time.values[0]
                method_speedups.append(speedup)
            else:
                method_speedups.append(0)
        
        speedup_matrix.append(method_speedups)
    
    speedup_matrix = np.array(speedup_matrix)
    
    # Create heatmap
    sns.heatmap(speedup_matrix, annot=True, fmt='.2f', cmap='RdYlGn', 
                center=1.0, vmin=0, vmax=5,
                xticklabels=datasets, yticklabels=methods,
                cbar_kws={'label': 'Speedup (×)'}, ax=ax,
                linewidths=0.5, linecolor='gray')
    
    ax.set_title('Speedup Relative to Binary Search\n(Higher is Better)', 
                 fontweight='bold', pad=20)
    ax.set_xlabel('Dataset', fontweight='bold')
    ax.set_ylabel('Method', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '02_speedup_heatmap.png', bbox_inches='tight')
    print("  ✓ Saved: 02_speedup_heatmap.png")
    plt.close()


# ============================================================================
# VISUALIZATION 3: Build Time Analysis
# ============================================================================
def viz_build_time():
    """Compare index build times across methods."""
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Prepare data
    datasets = df['dataset_name'].unique()
    methods = [m for m in df['method_name'].unique() if m != 'Binary Search']
    
    x = np.arange(len(datasets))
    width = 0.35
    
    colors = ['#3498db', '#e74c3c']
    
    for i, method in enumerate(methods):
        method_data = df[df['method_name'] == method]
        times = [method_data[method_data['dataset_name'] == ds]['build_time_s'].values[0]
                 if ds in method_data['dataset_name'].values else 0
                 for ds in datasets]
        
        ax.bar(x + i*width, times, width, label=method, color=colors[i], 
               alpha=0.8, edgecolor='black', linewidth=0.5)
    
    ax.set_xlabel('Dataset', fontweight='bold')
    ax.set_ylabel('Build Time (seconds)', fontweight='bold')
    ax.set_title('Index Construction Time Comparison', 
                 fontweight='bold', pad=20)
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(datasets, rotation=45, ha='right')
    ax.legend(loc='upper left', framealpha=0.9)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '03_build_time_comparison.png', bbox_inches='tight')
    print("  ✓ Saved: 03_build_time_comparison.png")
    plt.close()


# ============================================================================
# VISUALIZATION 4: Success Rate Comparison
# ============================================================================
def viz_success_rate():
    """Compare lookup success rates across methods."""
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Prepare data
    datasets = df['dataset_name'].unique()
    methods = df['method_name'].unique()
    
    x = np.arange(len(datasets))
    width = 0.25
    
    colors = ['#2ecc71', '#3498db', '#e74c3c']
    
    for i, method in enumerate(methods):
        method_data = df[df['method_name'] == method]
        rates = [method_data[method_data['dataset_name'] == ds]['success_rate'].values[0]
                 if ds in method_data['dataset_name'].values else 0
                 for ds in datasets]
        
        ax.bar(x + i*width, rates, width, label=method, color=colors[i % len(colors)], 
               alpha=0.8, edgecolor='black', linewidth=0.5)
    
    ax.set_xlabel('Dataset', fontweight='bold')
    ax.set_ylabel('Success Rate (%)', fontweight='bold')
    ax.set_title('Lookup Success Rate Comparison', 
                 fontweight='bold', pad=20)
    ax.set_xticks(x + width)
    ax.set_xticklabels(datasets, rotation=45, ha='right')
    ax.set_ylim(0, 105)
    ax.axhline(y=100, color='red', linestyle='--', linewidth=1, alpha=0.5, 
               label='100% (Target)')
    ax.legend(loc='lower left', framealpha=0.9)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '04_success_rate_comparison.png', bbox_inches='tight')
    print("  ✓ Saved: 04_success_rate_comparison.png")
    plt.close()


# ============================================================================
# VISUALIZATION 5: Latency Distribution (Violin Plot)
# ============================================================================
def viz_latency_distribution():
    """Show distribution of lookup latencies using percentiles."""
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Prepare data for box plot (using percentiles as proxy)
    plot_data = []
    labels = []
    
    for dataset in df['dataset_name'].unique():
        for method in df['method_name'].unique():
            subset = df[(df['dataset_name'] == dataset) & 
                       (df['method_name'] == method)]
            
            if len(subset) > 0:
                row = subset.iloc[0]
                # Approximate distribution using percentiles
                values = [
                    row['avg_lookup_time_us'],
                    row['median_lookup_time_us'],
                    row['p95_lookup_time_us'],
                    row['p99_lookup_time_us']
                ]
                plot_data.append(values)
                labels.append(f"{dataset}\n{method}")
    
    # Create box plot
    bp = ax.boxplot(plot_data, labels=labels, patch_artist=True,
                    showfliers=False)
    
    # Color boxes by method
    colors = ['#2ecc71', '#3498db', '#e74c3c'] * (len(plot_data) // 3 + 1)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.set_ylabel('Lookup Time (μs)', fontweight='bold')
    ax.set_title('Lookup Latency Distribution (Percentiles)', 
                 fontweight='bold', pad=20)
    ax.tick_params(axis='x', rotation=45)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right', fontsize=8)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '05_latency_distribution.png', bbox_inches='tight')
    print("  ✓ Saved: 05_latency_distribution.png")
    plt.close()


# ============================================================================
# VISUALIZATION 6: Performance Summary Table (as image)
# ============================================================================
def viz_summary_table():
    """Create a summary table visualization."""
    
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('tight')
    ax.axis('off')
    
    # Prepare summary data
    summary_data = []
    
    for dataset in df['dataset_name'].unique():
        for method in df['method_name'].unique():
            subset = df[(df['dataset_name'] == dataset) & 
                       (df['method_name'] == method)]
            
            if len(subset) > 0:
                row = subset.iloc[0]
                
                # Calculate speedup vs binary search
                baseline = df[(df['dataset_name'] == dataset) & 
                            (df['method_name'] == 'Binary Search')]['avg_lookup_time_us']
                
                if len(baseline) > 0:
                    speedup = baseline.values[0] / row['avg_lookup_time_us']
                else:
                    speedup = 1.0
                
                summary_data.append([
                    dataset,
                    method,
                    f"{row['avg_lookup_time_us']:.2f}",
                    f"{row['median_lookup_time_us']:.2f}",
                    f"{row['p95_lookup_time_us']:.2f}",
                    f"{speedup:.2f}×",
                    f"{row['success_rate']:.1f}%"
                ])
    
    # Create table
    table = ax.table(cellText=summary_data,
                    colLabels=['Dataset', 'Method', 'Avg (μs)', 'Median (μs)', 
                              '95th %ile (μs)', 'Speedup', 'Success %'],
                    cellLoc='center',
                    loc='center',
                    colWidths=[0.15, 0.18, 0.12, 0.12, 0.13, 0.12, 0.12])
    
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)
    
    # Color header
    for i in range(7):
        table[(0, i)].set_facecolor('#3498db')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Color rows alternately
    for i in range(1, len(summary_data) + 1):
        for j in range(7):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#ecf0f1')
            else:
                table[(i, j)].set_facecolor('white')
    
    plt.title('Baseline Performance Summary', fontweight='bold', 
             fontsize=14, pad=20)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '06_summary_table.png', bbox_inches='tight')
    print("  ✓ Saved: 06_summary_table.png")
    plt.close()


# ============================================================================
# MAIN EXECUTION
# ============================================================================
if __name__ == "__main__":
    print("\nGenerating visualizations...")
    print("-" * 70)
    
    viz_lookup_comparison()
    viz_speedup_heatmap()
    viz_build_time()
    viz_success_rate()
    viz_latency_distribution()
    viz_summary_table()
    
    print("-" * 70)
    print(f"\n✓ All visualizations saved to: {OUTPUT_DIR}")
    print("\nGenerated files:")
    for img in sorted(OUTPUT_DIR.glob('*.png')):
        print(f"  • {img.name}")
    
    print("\n" + "="*70)
    print("VISUALIZATION COMPLETE!")
    print("="*70)
    print("\nNext steps:")
    print("  1. Review visualizations in results/visualizations/")
    print("  2. Include these in your report")
    print("  3. Run: python benchmark_adaptive_rmi.py for full comparison")