"""
Complete Pipeline Runner for Adaptive RMI Project
Run this to execute the entire workflow from scratch
"""

import numpy as np
import os
import sys

print("=" * 80)
print("ADAPTIVE RMI - COMPLETE PIPELINE")
print("=" * 80)

# Step 0: Verify environment
print("\n[Step 0] Verifying environment...")
required_files = [
    'models/meta_learner.pkl',
    'models/feature_scaler.pkl',
    'data/meta_learning_data.pkl'
]

missing = [f for f in required_files if not os.path.exists(f)]
if missing:
    print(f"⚠️  Missing files: {missing}")
    print("\nYou need to run these first:")
    if 'data/meta_learning_data.pkl' in missing:
        print("  1. python generate_ground_truth.py")
    if 'meta_learner.pkl' in missing:
        print("  2. python train_meta_learner.py")
    sys.exit(1)
else:
    print("✓ All required files present")

# Step 1: Generate test datasets (optional - use existing if available)
print("\n[Step 1] Preparing test datasets...")

datasets = {}

# Synthetic datasets
print("  Creating synthetic datasets...")
# Linear
keys = np.linspace(0, 1000000, 50000)
datasets['linear'] = (keys, np.arange(50000))

# Quadratic
x = np.linspace(0, 100, 50000)
keys = x ** 2
keys = (keys - keys.min()) / (keys.max() - keys.min()) * 1000000
datasets['quadratic'] = (keys, np.arange(50000))

# Clustered
all_keys = []
for i in range(4):
    center = i * 300000 + 100000
    cluster_keys = np.random.normal(center, 20000, 12500)
    all_keys.extend(cluster_keys)
keys = np.sort(np.array(all_keys))
datasets['clustered'] = (keys, np.arange(50000))

print(f"  ✓ Created {len(datasets)} synthetic datasets")

# Real datasets (if available)
from pathlib import Path
from benchmark_adaptive_rmi import load_binary_dataset
sosd_dir = Path('./sosd_data')
if sosd_dir.exists():
    for dataset_file in sosd_dir.glob('*_uint64'):
        print(f"\nFound SOSD dataset: {dataset_file.name}")
        data_list = load_binary_dataset(str(dataset_file), max_records=500000)
        keys = np.array([k for k, _ in data_list])
        positions = np.arange(len(keys))
        datasets[dataset_file.stem] = (keys, positions)

    print("\n✓ SOSD datasets loaded.")
else:
    print("\nNo SOSD datasets found in ./sosd_data")

# Step 2: Run comprehensive benchmark
print("\n[Step 2] Running comprehensive benchmark...")
print("  (This may take 5-15 minutes depending on dataset size)")

from benchmark_adaptive_rmi import run_full_benchmark

try:
    run_full_benchmark()
    print("\n✓ Benchmark complete!")
except Exception as e:
    print(f"\n✗ Benchmark failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Step 3: Validate results
print("\n[Step 3] Validating results...")
results_path = Path('results/final/benchmark_results.json')
if results_path.exists():
    import json
    with open(results_path, 'r') as f:
        results = json.load(f)
    
    print(f"  ✓ Found {len(results)} benchmark results")
    
    # Quick summary
    adaptive_results = [r for r in results if r['method_name'] == 'Adaptive RMI']
    if adaptive_results:
        avg_speedup = np.mean([
            r['avg_lookup_time_us'] 
            for r in results if r['method_name'] == 'Binary Search'
        ]) / np.mean([r['avg_lookup_time_us'] for r in adaptive_results])
        
        print(f"\n  📊 Quick Summary:")
        print(f"     Average speedup vs Binary Search: {avg_speedup:.2f}x")
        print(f"     Datasets tested: {len(set(r['dataset_name'] for r in results)) // 3}")
else:
    print("  ⚠️  Results file not found")

# Step 4: Generate visualizations (if you have a viz script)
print("\n[Step 4] Generating visualizations...")
print("  (Run separately: python generate_visualizations.py)")

print("\n" + "=" * 80)
print("✅ PIPELINE COMPLETE!")
print("=" * 80)
print("\nResults saved to:")
print("  - results/final/benchmark_results.csv")
print("  - results/final/benchmark_results.json")
print("\nNext steps:")
print("  1. Review results: cat results/final/benchmark_results.csv")
print("  2. Generate report: python generate_report.py")
print("  3. Create presentation: python generate_presentation.py")