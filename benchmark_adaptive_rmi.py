"""
Comprehensive Benchmarking for Adaptive RMI
Phase 3: Performance Evaluation

Compares Adaptive RMI against:
- Binary Search
- Standard RMI (fixed linear models)
- Standard RMI (fixed polynomial models)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
from typing import Dict, List, Tuple
from pathlib import Path
from typing import List, Tuple, Optional, Union, Iterator, Callable
from dataclasses import dataclass, asdict
import struct
import json
import os

import sys
sys.path.append('src')
from adaptive_rmi import AdaptiveRMI
from model_zoo import LinearModel, PolynomialModel

from scipy import stats

from adaptive_rmi import OptimizedAdaptiveRMI

@dataclass
class BenchmarkResult:
    """Results from a single benchmark run."""
    dataset_name: str
    method_name: str
    dataset_size: int
    
    # Build metrics
    build_time_s: float
    
    # Query performance
    avg_lookup_time_us: float
    median_lookup_time_us: float
    p95_lookup_time_us: float
    p99_lookup_time_us: float
    
    # Accuracy
    success_rate: float
    avg_error: float
    
    # Adaptive RMI specific
    model_distribution: Dict = None


class StandardRMI:
    """Standard RMI with fixed model type (for comparison)."""
    
    def __init__(self, model_type: str = 'linear', num_segments: int = 1000):
        self.model_type = model_type
        self.num_segments = num_segments
        self.top_model = None
        self.leaf_models = []
        self.keys = None
        self.build_time = 0.0
    
    def build(self, keys: np.ndarray, positions: np.ndarray):
        """Build standard RMI."""
        start_time = time.time()
        
        self.keys = keys
        n = len(keys)
        
        # Top model
        self.top_model = LinearModel()
        scaled_pos = positions * self.num_segments / n
        self.top_model.fit(keys, scaled_pos)
        
        # Partition and train leaf models
        segment_size = n // self.num_segments
        
        for i in range(self.num_segments):
            start_idx = i * segment_size
            end_idx = (i + 1) * segment_size if i < self.num_segments - 1 else n
            
            seg_keys = keys[start_idx:end_idx]
            seg_positions = positions[start_idx:end_idx]
            
            if len(seg_keys) > 0:
                if self.model_type == 'linear':
                    model = LinearModel()
                elif self.model_type == 'polynomial':
                    model = PolynomialModel(degree=2)
                else:
                    model = LinearModel()
                
                model.fit(seg_keys, seg_positions)
                self.leaf_models.append(model)
            else:
                model = LinearModel()
                model.fit(np.array([0.0]), np.array([0]))
                self.leaf_models.append(model)
        
        self.build_time = time.time() - start_time
    
    def lookup(self, key: float) -> Tuple[int, bool]:
        """Lookup with error bound of 100."""
        segment_pred = self.top_model.predict(key)
        segment_id = min(len(self.leaf_models) - 1, max(0, int(segment_pred)))
        
        predicted_pos = int(self.leaf_models[segment_id].predict(key))
        
        # Fixed error bound
        error_bound = 100
        lower = max(0, predicted_pos - error_bound)
        upper = min(len(self.keys) - 1, predicted_pos + error_bound)
        
        # Binary search
        left, right = lower, upper
        while left <= right:
            mid = (left + right) // 2
            if mid >= len(self.keys):
                right = mid - 1
                continue
            if self.keys[mid] == key:
                return mid, True
            elif self.keys[mid] < key:
                left = mid + 1
            else:
                right = mid - 1
        
        return predicted_pos, False


class BinarySearchIndex:
    """Traditional binary search for comparison."""
    
    def __init__(self):
        self.keys = None
        self.build_time = 0.0
    
    def build(self, keys: np.ndarray, positions: np.ndarray):
        """'Build' (just store keys)."""
        start_time = time.time()
        self.keys = keys
        self.build_time = time.time() - start_time
    
    def lookup(self, key: float) -> Tuple[int, bool]:
        """Standard binary search."""
        pos = np.searchsorted(self.keys, key)
        if pos < len(self.keys) and self.keys[pos] == key:
            return pos, True
        return pos, False


class BenchmarkSuite:
    """Complete benchmarking framework."""
    
    def __init__(self, output_dir: str = 'results/phase3'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.results: List[BenchmarkResult] = []
    
    def benchmark_method(self, method_name: str, index, keys: np.ndarray, 
                        dataset_name: str, num_queries: int = 1000) -> BenchmarkResult:
        """Benchmark a single method."""
        print(f"\n  Testing {method_name}...")
        
        # Generate test queries
        np.random.seed(42)
        query_indices = np.random.choice(len(keys), size=num_queries, replace=False)
        query_keys = keys[query_indices]
        
        # Measure lookup times
        lookup_times = []
        successes = 0
        errors = []
        
        for query_key in query_keys:
            start_time = time.perf_counter()
            pos, found = index.lookup(query_key)
            elapsed = (time.perf_counter() - start_time) * 1e6  # microseconds
            
            lookup_times.append(elapsed)
            if found:
                successes += 1
                actual_pos = np.searchsorted(keys, query_key)
                errors.append(abs(pos - actual_pos))
        
        # Model distribution (only for Adaptive RMI)
        model_dist = None
        if isinstance(index, AdaptiveRMI):
            model_dist = index.model_selection_counts
        
        return BenchmarkResult(
            dataset_name=dataset_name,
            method_name=method_name,
            dataset_size=len(keys),
            build_time_s=index.build_time,
            avg_lookup_time_us=np.mean(lookup_times),
            median_lookup_time_us=np.median(lookup_times),
            p95_lookup_time_us=np.percentile(lookup_times, 95),
            p99_lookup_time_us=np.percentile(lookup_times, 99),
            success_rate=successes / num_queries * 100,
            avg_error=np.mean(errors) if errors else 0.0,
            model_distribution=model_dist
        )
    
    def run_comprehensive_benchmark(self, datasets: Dict[str, Tuple[np.ndarray, np.ndarray]],
                                   num_segments: int = 1000):
        """Run benchmarks on all datasets."""
        
        print("="*70)
        print("COMPREHENSIVE BENCHMARK SUITE")
        print("="*70)
        
        for dataset_name, (keys, positions) in datasets.items():
            print(f"\n{'='*70}")
            print(f"Dataset: {dataset_name.upper()}")
            print(f"Size: {len(keys):,} keys")
            print(f"{'='*70}")
            
            # 1. Adaptive RMI
            print("\n[1/4] Adaptive RMI (Meta-Learning)...")
            # from adaptive_rmi import OptimizedAdaptiveRMI
            adaptive_rmi = OptimizedAdaptiveRMI()
            adaptive_rmi.build(keys, positions, num_segments)
            result = self.benchmark_method('Adaptive RMI', adaptive_rmi, keys, dataset_name)
            self.results.append(result)
            print(f"  ✓ Avg time: {result.avg_lookup_time_us:.2f} μs")
            
            # 2. Standard RMI (Linear)
            print("\n[2/4] Standard RMI (Linear)...")
            standard_linear = StandardRMI('linear', num_segments)
            standard_linear.build(keys, positions)
            result = self.benchmark_method('Standard RMI (Linear)', standard_linear, keys, dataset_name)
            self.results.append(result)
            print(f"  ✓ Avg time: {result.avg_lookup_time_us:.2f} μs")
            
            # 3. Standard RMI (Polynomial)
            print("\n[3/4] Standard RMI (Polynomial)...")
            standard_poly = StandardRMI('polynomial', num_segments)
            standard_poly.build(keys, positions)
            result = self.benchmark_method('Standard RMI (Polynomial)', standard_poly, keys, dataset_name)
            self.results.append(result)
            print(f"  ✓ Avg time: {result.avg_lookup_time_us:.2f} μs")
            
            # 4. Binary Search
            print("\n[4/4] Binary Search (Baseline)...")
            binary_search = BinarySearchIndex()
            binary_search.build(keys, positions)
            result = self.benchmark_method('Binary Search', binary_search, keys, dataset_name)
            self.results.append(result)
            print(f"  ✓ Avg time: {result.avg_lookup_time_us:.2f} μs")
        
        print(f"\n{'='*70}")
        print("BENCHMARK COMPLETE")
        print(f"{'='*70}")
    
    def save_results(self):
        """Save results to CSV and JSON."""
        # Convert to DataFrame
        df = pd.DataFrame([asdict(r) for r in self.results])
        
        # Save CSV
        csv_path = os.path.join(self.output_dir, 'benchmark_results.csv')
        df.to_csv(csv_path, index=False)
        print(f"\n✓ Saved results to {csv_path}")
        
        # Save JSON (with model distributions)
        json_path = os.path.join(self.output_dir, 'benchmark_results.json')
        with open(json_path, 'w') as f:
            json.dump([asdict(r) for r in self.results], f, indent=2)
        print(f"✓ Saved detailed results to {json_path}")
    
    def generate_comparison_table(self):
        """Generate comparison table."""
        df = pd.DataFrame([asdict(r) for r in self.results])
        
        print("\n" + "="*100)
        print("PERFORMANCE COMPARISON")
        print("="*100)
        print(f"{'Dataset':<15} {'Method':<30} {'Lookup (μs)':<15} {'Speedup':<10} {'Success %':<12}")
        print("-"*100)
        
        for dataset in df['dataset_name'].unique():
            dataset_df = df[df['dataset_name'] == dataset]
            baseline_time = dataset_df[dataset_df['method_name'] == 'Binary Search']['avg_lookup_time_us'].values[0]
            
            for _, row in dataset_df.iterrows():
                speedup = baseline_time / row['avg_lookup_time_us']
                print(f"{row['dataset_name']:<15} {row['method_name']:<30} "
                      f"{row['avg_lookup_time_us']:<15.2f} {speedup:<10.2f}x {row['success_rate']:<12.1f}")
        
        print("="*100)
    
    def generate_visualizations(self):
        """Generate comprehensive visualizations."""
        df = pd.DataFrame([asdict(r) for r in self.results])
        
        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. Speedup heatmap
        ax1 = fig.add_subplot(gs[0, :])
        pivot = df.pivot_table(values='avg_lookup_time_us', 
                               index='method_name', columns='dataset_name')
        baseline = df[df['method_name'] == 'Binary Search'].set_index('dataset_name')['avg_lookup_time_us']
        speedup = baseline / pivot
        
        sns.heatmap(speedup, annot=True, fmt='.2f', cmap='RdYlGn', center=1.0,
                    ax=ax1, cbar_kws={'label': 'Speedup vs Binary Search'})
        ax1.set_title('Speedup Comparison (Higher is Better)', fontsize=14, fontweight='bold')
        
        # 2. Lookup time comparison
        ax2 = fig.add_subplot(gs[1, 0])
        for dataset in df['dataset_name'].unique():
            subset = df[df['dataset_name'] == dataset]
            ax2.plot(subset['method_name'], subset['avg_lookup_time_us'], 
                    marker='o', label=dataset, linewidth=2)
        ax2.set_ylabel('Lookup Time (μs)')
        ax2.set_title('Lookup Performance by Method', fontweight='bold')
        ax2.legend()
        ax2.grid(alpha=0.3)
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # 3. Build time comparison
        ax3 = fig.add_subplot(gs[1, 1])
        for dataset in df['dataset_name'].unique():
            subset = df[df['dataset_name'] == dataset]
            ax3.bar(subset['method_name'], subset['build_time_s'], alpha=0.7, label=dataset)
        ax3.set_ylabel('Build Time (s)')
        ax3.set_title('Index Build Time', fontweight='bold')
        ax3.legend()
        ax3.grid(alpha=0.3, axis='y')
        plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # 4. Success rate
        ax4 = fig.add_subplot(gs[1, 2])
        pivot_success = df.pivot_table(values='success_rate', 
                                      index='method_name', columns='dataset_name')
        sns.heatmap(pivot_success, annot=True, fmt='.1f', cmap='Greens', 
                   ax=ax4, vmin=95, vmax=100)
        ax4.set_title('Success Rate (%)', fontweight='bold')
        
        # 5. Model distribution (Adaptive RMI only)
        ax5 = fig.add_subplot(gs[2, :])
        adaptive_results = [r for r in self.results if r.method_name == 'Adaptive RMI' and r.model_distribution]
        
        if adaptive_results:
            all_models = {}
            for result in adaptive_results:
                for model, count in result.model_distribution.items():
                    all_models[model] = all_models.get(model, 0) + count
            
            models = list(all_models.keys())
            counts = list(all_models.values())
            colors = sns.color_palette('Set2', len(models))
            
            ax5.barh(models, counts, color=colors, alpha=0.7, edgecolor='black')
            ax5.set_xlabel('Number of Segments')
            ax5.set_title('Adaptive RMI: Model Selection Distribution', fontweight='bold')
            ax5.grid(alpha=0.3, axis='x')
        
        plt.savefig(os.path.join(self.output_dir, 'benchmark_visualization.png'), 
                   dpi=150, bbox_inches='tight')
        print(f"✓ Saved visualization to {self.output_dir}/benchmark_visualization.png")
        
        plt.show()

def load_binary_dataset(filepath: str, max_records: Optional[int] = None) -> List[Tuple[int, int]]:
    """
    Load binary dataset in SOSD format:
    - First 8 bytes: number of items (uint64, little endian)
    - Remaining bytes: data items (uint64 or uint32, little endian)
    
    Returns: List of (key, position) tuples
    """
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"Dataset not found: {filepath}")
    
    # Determine data type from filename
    if 'uint32' in filepath.name:
        dtype = np.uint32
        item_size = 4
    elif 'uint64' in filepath.name or 'f64' in filepath.name:
        dtype = np.uint64
        item_size = 8
    else:
        # Default to uint64
        dtype = np.uint64
        item_size = 8
    
    print(f"Loading dataset: {filepath.name}")
    
    with open(filepath, 'rb') as f:
        # Read number of items
        num_items_bytes = f.read(8)
        num_items = struct.unpack('<Q', num_items_bytes)[0]
        
        if max_records:
            num_items = min(num_items, max_records)
        
        print(f"Total records in file: {num_items:,}")
        
        # Read data items
        print("Reading data...")
        data = np.fromfile(f, dtype=dtype, count=num_items)
    
    print(f"Loaded {len(data):,} records")
    
    # Sort and create (key, position) pairs
    print("Sorting data...")
    sorted_indices = np.argsort(data)
    sorted_data = data[sorted_indices]
    
    # Create position mapping
    result = [(int(key), int(pos)) for pos, key in enumerate(sorted_data)]
    
    print(f"✓ Dataset ready: {len(result):,} records")
    return result

def run_phase3_benchmark():
    """Run complete Phase 3 benchmark."""
    
    # Load test datasets (from your existing work)
    print("Loading test datasets...")
    
    datasets = {}
    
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
    
        # --- Load real SOSD datasets ---
    sosd_dir = Path("./sosd_data")

    if sosd_dir.exists():
        print("\nLoading SOSD datasets...\n")

        for file in sosd_dir.iterdir():
            if file.is_file() and (
                "uint64" in file.name or "uint32" in file.name or "f64" in file.name
            ):
                print(f"\nFound SOSD file: {file.name}")

                # Load dataset using the same loader from Phase 2
                data_list = load_binary_dataset(str(file), max_records=500000)  
                # <-- Change max_records as per RAM

                # Convert list[(key,pos)] → np arrays
                keys = np.array([k for k, _ in data_list], dtype=np.float64)
                positions = np.arange(len(keys), dtype=np.int64)

                dataset_name = file.stem
                datasets[dataset_name] = (keys, positions)

        print("\n✓ SOSD datasets loaded.")
    else:
        print("\nNo SOSD datasets found in ./sosd_data")

    # Run benchmark
    benchmark = BenchmarkSuite()
    benchmark.run_comprehensive_benchmark(datasets, num_segments=1000)
    
    # Save and visualize
    benchmark.save_results()
    benchmark.generate_comparison_table()
    benchmark.generate_visualizations()
    
    print("\n✓ Phase 3 benchmark complete!")

class ComprehensiveBenchmark:
    """Fixed benchmark with proper error handling."""
    
    def __init__(self, output_dir: str = 'results/final'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results = []
    
    def benchmark_dataset(self, dataset_name: str, keys: np.ndarray, 
                         positions: np.ndarray, num_segments: int = 1000):
        """Benchmark all methods on one dataset."""
        
        print(f"\n{'='*70}")
        print(f"BENCHMARKING: {dataset_name}")
        print(f"Size: {len(keys):,} keys")
        print(f"{'='*70}")
        
        # Generate test queries
        np.random.seed(42)
        test_indices = np.random.choice(len(keys), size=min(1000, len(keys)//10), replace=False)
        test_keys = keys[test_indices]
        
        # 1. Adaptive RMI
        print("\n[1/3] Adaptive RMI...")
        try:
            rmi = OptimizedAdaptiveRMI()
            rmi.build(keys, positions, num_segments)
            result = self._benchmark_method('Adaptive RMI', rmi, test_keys, keys, dataset_name, len(keys))
            result.model_distribution = rmi.model_selection_counts
            self.results.append(result)
        except Exception as e:
            print(f"  ✗ Failed: {e}")
        
        # 2. Standard RMI (Linear)
        print("\n[2/3] Standard RMI (Linear)...")
        try:
            std_rmi = self._build_standard_rmi(keys, positions, num_segments, 'linear')
            result = self._benchmark_method('Standard RMI (Linear)', std_rmi, test_keys, keys, dataset_name, len(keys))
            self.results.append(result)
        except Exception as e:
            print(f"  ✗ Failed: {e}")
        
        # 3. Binary Search
        print("\n[3/3] Binary Search...")
        try:
            result = self._benchmark_binary_search(test_keys, keys, dataset_name, len(keys))
            self.results.append(result)
        except Exception as e:
            print(f"  ✗ Failed: {e}")
    
    def _benchmark_method(self, name, index, test_keys, keys, dataset_name, dataset_size):
        """Benchmark one method."""
        times = []
        successes = 0
        errors = []
        
        for key in test_keys:
            start = time.perf_counter()
            pos, found = index.lookup(key)
            elapsed = (time.perf_counter() - start) * 1e6  # microseconds
            
            times.append(elapsed)
            if found:
                successes += 1
                actual = np.searchsorted(keys, key)
                errors.append(abs(pos - actual))
        
        return BenchmarkResult(
            dataset_name=dataset_name,
            method_name=name,
            dataset_size=dataset_size,
            build_time_s=index.build_time,
            avg_lookup_time_us=np.mean(times),
            median_lookup_time_us=np.median(times),
            p95_lookup_time_us=np.percentile(times, 95),
            p99_lookup_time_us=np.percentile(times, 99),
            success_rate=100 * successes / len(test_keys),
            avg_error=np.mean(errors) if errors else 0
        )
    
    def _build_standard_rmi(self, keys, positions, num_segments, model_type):
        """Build standard RMI for comparison."""
        class StandardRMI:
            def __init__(self):
                self.build_time = 0
            
            def build(self):
                start = time.time()
                self.top = LinearModel()
                self.top.fit(keys, positions * num_segments / len(keys))
                
                # Partition
                preds = self.top.predict_batch(keys).astype(int)
                preds = np.clip(preds, 0, num_segments - 1)
                
                self.leafs = []
                for i in range(num_segments):
                    mask = (preds == i)
                    if np.sum(mask) > 0:
                        model = LinearModel()
                        model.fit(keys[mask], positions[mask])
                        self.leafs.append((model, 100))  # Fixed error bound
                    else:
                        model = LinearModel()
                        model.fit(np.array([0.0]), np.array([0]))
                        self.leafs.append((model, 0))
                
                self.build_time = time.time() - start
            
            def lookup(self, key):
                seg = int(self.top.predict(key))
                seg = min(len(self.leafs) - 1, max(0, seg))
                model, err = self.leafs[seg]
                pred = int(model.predict(key))
                
                lower = max(0, pred - err)
                upper = min(len(keys) - 1, pred + err)
                pos = np.searchsorted(keys[lower:upper+1], key)
                actual = lower + pos
                
                return actual, (actual < len(keys) and keys[actual] == key)
        
        rmi = StandardRMI()
        rmi.build()
        return rmi
    
    def _benchmark_binary_search(self, test_keys, keys, dataset_name, dataset_size):
        """Benchmark binary search."""
        times = []
        for key in test_keys:
            start = time.perf_counter()
            pos = np.searchsorted(keys, key)
            elapsed = (time.perf_counter() - start) * 1e6
            times.append(elapsed)
        
        return BenchmarkResult(
            dataset_name=dataset_name,
            method_name='Binary Search',
            dataset_size=dataset_size,
            build_time_s=0,
            avg_lookup_time_us=np.mean(times),
            median_lookup_time_us=np.median(times),
            p95_lookup_time_us=np.percentile(times, 95),
            p99_lookup_time_us=np.percentile(times, 99),
            success_rate=100.0,
            avg_error=0
        )
    
    def save_results(self):
        import json
        from scipy import stats as scipy_stats
        
        # Group by dataset
        results_by_dataset = {}
        for result in self.results:
            dataset = result.dataset_name
            if dataset not in results_by_dataset:
                results_by_dataset[dataset] = []
            results_by_dataset[dataset].append(result)
        
        # Statistical tests
        for dataset, results in results_by_dataset.items():
            adaptive = next(r for r in results if r.method_name == 'Adaptive RMI')
            baseline = next(r for r in results if r.method_name == 'Binary Search')
            
            # Bootstrap confidence intervals (need per-query times)
            # For now, report speedup with variance
            speedup = baseline.avg_lookup_time_us / adaptive.avg_lookup_time_us
            
            print(f"\n{dataset}:")
            print(f"  Speedup: {speedup:.2f}x")
            print(f"  Adaptive: {adaptive.avg_lookup_time_us:.2f}μs "
                f"(95th: {adaptive.p95_lookup_time_us:.2f}μs)")
            print(f"  Baseline: {baseline.avg_lookup_time_us:.2f}μs "
                f"(95th: {baseline.p95_lookup_time_us:.2f}μs)")
    
    def statistical_analysis(self):
        """Add to ComprehensiveBenchmark class"""
        from scipy.stats import mannwhitneyu
        
        df = pd.DataFrame([asdict(r) for r in self.results])
        
        print("\n" + "="*70)
        print("STATISTICAL SIGNIFICANCE TESTS")
        print("="*70)
        
        for dataset in df['dataset_name'].unique():
            subset = df[df['dataset_name'] == dataset]
            
            adaptive = subset[subset['method_name'] == 'Adaptive RMI']['avg_lookup_time_us'].values
            baseline = subset[subset['method_name'] == 'Binary Search']['avg_lookup_time_us'].values
            
            if len(adaptive) > 0 and len(baseline) > 0:
                # Since we only have summary statistics, we'll note this limitation
                speedup = baseline[0] / adaptive[0]
                print(f"\n{dataset}:")
                print(f"  Speedup: {speedup:.2f}x")
                print(f"  Note: Run multiple trials for proper significance testing")



# RUN BENCHMARK
def run_full_benchmark():
    """Run on synthetic + real datasets."""
    benchmark = ComprehensiveBenchmark()
    
    datasets = {}
    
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
    
        # --- Load real SOSD datasets ---
    # Add to run_full_benchmark():

    # Load real SOSD datasets if available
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
    
    for name, data in datasets.items():
        if data:
            benchmark.benchmark_dataset(name, data[0], data[1])
    
    benchmark.save_results()
    benchmark.statistical_analysis()

if __name__ == "__main__":
    run_full_benchmark()
    
# if __name__ == "__main__":
#     run_phase3_benchmark()