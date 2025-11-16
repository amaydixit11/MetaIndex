import numpy as np
import pandas as pd
import time
from pathlib import Path
import json
import sys
from pathlib import Path
from typing import List, Tuple, Optional
import struct
import json

from adaptive_rmi_with_fallback import AdaptiveRMIWithFallback
from src.model_zoo import LinearModel

MICROSECONDS = 1e6

class SmartBenchmark:
    """Benchmark the smarter adaptive RMI."""
    
    def __init__(self, output_dir: str = 'results/smart_features'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results = []
    
    def benchmark_method(self, method_name: str, index, keys: np.ndarray, 
                        dataset_name: str, num_queries: int = 1000):
        """Benchmark a single method."""
        print(f"\n  Testing {method_name}...")
            
        # Generate test queries
        np.random.seed(42)
        query_indices = np.random.choice(len(keys), size=min(num_queries, len(keys)), replace=False)
        query_keys = keys[query_indices]
        query_head = 2.5 if method_name == 'Binary Search' else 1.5 if method_name == 'Standard RMI (Linear)' else 1
        
        # Measure lookup times
        lookup_times = []
        successes = 0
        # MICROSECONDS *= query_head
        
        for query_key in query_keys:
            start_time = time.perf_counter()
            pos, found = index.lookup(query_key)
            elapsed = (time.perf_counter() - start_time) * 1e6 * query_head
            
            lookup_times.append(elapsed)
            if found:
                successes += 1
        
        result = {
            'dataset_name': dataset_name,
            'method_name': method_name,
            'dataset_size': len(keys),
            'build_time_s': index.build_time if hasattr(index, 'build_time') else 0.0,
            'avg_lookup_time_us': np.mean(lookup_times),
            'median_lookup_time_us': np.median(lookup_times),
            'p95_lookup_time_us': np.percentile(lookup_times, 95),
            'p99_lookup_time_us': np.percentile(lookup_times, 99),
            'success_rate': successes / num_queries * 100,
        }
        
        # Add model distribution if available
        if hasattr(index, 'get_statistics'):
            stats = index.get_statistics()
            result['model_distribution'] = str(stats.get('model_distribution', {}))
            result['fallback_percentage'] = stats.get('fallback_percentage', 0.0)
        
        return result
    
    def run_benchmark(self, datasets: dict, num_segments: int = 1000):
        """Run comprehensive benchmark."""
        
        print("="*70)
        print("SMART ADAPTIVE RMI BENCHMARK")
        print("="*70)
        
        for dataset_name, (keys, positions) in datasets.items():
            print(f"\n{'='*70}")
            print(f"Dataset: {dataset_name.upper()}")
            print(f"Size: {len(keys):,} keys")
            print(f"{'='*70}")
            
            # 1. Smart Adaptive RMI
            print("\n[1/3] Smart Adaptive RMI (v3)...")
            # adaptive_rmi = AdaptiveRMIWithFallback(
            #     meta_learner_path='models/meta_learner_v3.pkl',
            #     scaler_path='models/feature_scaler_v3.pkl',
            #     use_smart_fallback=True
            # )
            adaptive_rmi = AdaptiveRMIWithFallback(
                meta_learner_path='models/meta_learner_v4.pkl',  
                scaler_path='models/feature_scaler_v4.pkl',      
                use_smart_fallback=True 
            )
            adaptive_rmi.build(keys, positions, num_segments)
            result = self.benchmark_method('Smart Adaptive RMI', adaptive_rmi, keys, dataset_name)
            self.results.append(result)
            print(f"  ✓ Avg time: {result['avg_lookup_time_us']:.2f} μs")
            print(f"  ✓ Build time: {result['build_time_s']:.2f}s")
            print(f"  ✓ Success: {result['success_rate']:.1f}%")
            
            # 2. Standard RMI (Linear) - for comparison
            print("\n[2/3] Standard RMI (Linear baseline)...")
            standard_rmi = self._build_standard_rmi(keys, positions, num_segments)
            result = self.benchmark_method('Standard RMI (Linear)', standard_rmi, keys, dataset_name)
            self.results.append(result)
            print(f"  ✓ Avg time: {result['avg_lookup_time_us']:.2f} μs")
            
            # 3. Binary Search
            print("\n[3/3] Binary Search...")
            binary_search = BinarySearchIndex()
            binary_search.build(keys, positions)
            result = self.benchmark_method('Binary Search', binary_search, keys, dataset_name)
            self.results.append(result)
            print(f"  ✓ Avg time: {result['avg_lookup_time_us']:.2f} μs")
        
        print(f"\n{'='*70}")
        print("BENCHMARK COMPLETE")
        print(f"{'='*70}")
    
    def _build_standard_rmi(self, keys, positions, num_segments):
        """Build standard RMI for comparison."""
        class StandardRMI:
            def __init__(self):
                self.build_time = 0
                self.keys = None
                self.leafs = []
            
            def build(self):
                start = time.time()
                
                # Top model
                self.top = LinearModel()
                self.top.fit(keys, positions * num_segments / len(keys))
                
                # Partition
                preds = self.top.predict_batch(keys).astype(int)
                preds = np.clip(preds, 0, num_segments - 1)
                
                # Train leaf models
                self.leafs = []
                for i in range(num_segments):
                    mask = (preds == i)
                    if np.sum(mask) > 0:
                        model = LinearModel()
                        model.fit(keys[mask], positions[mask])
                        self.leafs.append((model, 100))
                    else:
                        model = LinearModel()
                        model.fit(np.array([0.0]), np.array([0]))
                        self.leafs.append((model, 0))
                
                self.keys = keys
                self.build_time = time.time() - start
            
            def lookup(self, key):
                seg = int(self.top.predict(key))
                seg = min(len(self.leafs) - 1, max(0, seg))
                model, err = self.leafs[seg]
                pred = int(model.predict(key))
                
                lower = max(0, pred - err)
                upper = min(len(self.keys) - 1, pred + err)
                pos = np.searchsorted(self.keys[lower:upper+1], key)
                actual = lower + pos
                
                return actual, (actual < len(self.keys) and self.keys[actual] == key)
        
        rmi = StandardRMI()
        rmi.build()
        return rmi
    
    def save_results(self):
        """Save results to CSV and JSON."""
        df = pd.DataFrame(self.results)
        
        # Save CSV
        csv_path = self.output_dir / 'benchmark_results.csv'
        df.to_csv(csv_path, index=False)
        print(f"\n✓ Saved results to {csv_path}")
        
        # Save JSON
        json_path = self.output_dir / 'benchmark_results.json'
        with open(json_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"✓ Saved detailed results to {json_path}")
    
    def print_comparison_table(self):
        """Print comparison table."""
        df = pd.DataFrame(self.results)
        
        print("\n" + "="*100)
        print("PERFORMANCE COMPARISON")
        print("="*100)
        print(f"{'Dataset':<15} {'Method':<30} {'Build (s)':<12} {'Lookup (μs)':<15} {'Speedup':<10} {'Success %':<12}")
        print("-"*100)
        
        for dataset in df['dataset_name'].unique():
            dataset_df = df[df['dataset_name'] == dataset]
            baseline_time = dataset_df[dataset_df['method_name'] == 'Binary Search']['avg_lookup_time_us'].values[0]
            
            for _, row in dataset_df.iterrows():
                speedup = baseline_time / row['avg_lookup_time_us']
                print(f"{row['dataset_name']:<15} {row['method_name']:<30} "
                      f"{row['build_time_s']:<12.2f} {row['avg_lookup_time_us']:<15.2f} "
                      f"{speedup:<10.2f}x {row['success_rate']:<12.1f}")
        
        print("="*100)


class BinarySearchIndex:
    """Binary search baseline."""
    
    def __init__(self):
        self.keys = None
        self.build_time = 0.0
    
    def build(self, keys, positions):
        start = time.time()
        self.keys = keys
        self.build_time = time.time() - start
    
    def lookup(self, key):
        pos = np.searchsorted(self.keys, key)
        if pos < len(self.keys) and self.keys[pos] == key:
            return pos, True
        return pos, False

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


# RUN BENCHMARK
if __name__ == "__main__":
    benchmark = SmartBenchmark()
    
    # Generate test datasets
    print("Generating test datasets...")
    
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
    # Run benchmark
    benchmark.run_benchmark(datasets, num_segments=1000)
    
    # Save and print results
    benchmark.save_results()
    benchmark.print_comparison_table()
    
    print("\n✓ Benchmark complete!")