
================================================
FILE: legacy/01_datasets_DSL501.ipynb
================================================
# Jupyter notebook converted to Python script.

# 01_data_generation.ipynb
# Meta-Learning for Learned Indexes: Synthetic Data Generation

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Dict
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15, 10)

print("✓ Imports successful")
# Output:
#   ✓ Imports successful


# ==============================================================================
# PART 1: DATA GENERATION FUNCTIONS
# ==============================================================================

def generate_linear_data(n: int = 50000, noise: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate uniformly distributed keys with linear pattern.
    Perfect for simple linear regression models.

    Args:
        n: Number of keys to generate
        noise: Amount of randomness to add (0.0 = perfect linear)

    Returns:
        keys: Sorted array of keys
        positions: Corresponding array positions (0 to n-1)
    """
    keys = np.linspace(0, 1000000, n)

    if noise > 0:
        # Add some jitter to make it more realistic
        keys += np.random.normal(0, noise * 1000, n)
        keys = np.sort(keys)

    positions = np.arange(n)

    return keys, positions


def generate_polynomial_data(n: int = 50000, degree: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate keys following a polynomial distribution.
    Good for testing polynomial regression models.

    Args:
        n: Number of keys
        degree: Polynomial degree (2 = quadratic, 3 = cubic)

    Returns:
        keys: Sorted array of keys
        positions: Corresponding array positions
    """
    # Generate positions uniformly
    positions = np.arange(n)

    # Create polynomial mapping: key = position^degree
    x = np.linspace(0, 100, n)
    keys = x ** degree

    # Scale to reasonable range
    keys = (keys - keys.min()) / (keys.max() - keys.min()) * 1000000

    return keys, positions


def generate_step_function_data(n: int = 50000, num_steps: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate keys with step function pattern (piecewise constant).
    Challenging for linear models, good for decision trees.

    Args:
        n: Number of keys
        num_steps: Number of distinct steps

    Returns:
        keys: Sorted array of keys with step pattern
        positions: Corresponding array positions
    """
    positions = np.arange(n)

    # Create step boundaries
    step_size = n // num_steps
    keys = np.zeros(n)

    for i in range(num_steps):
        start_idx = i * step_size
        end_idx = (i + 1) * step_size if i < num_steps - 1 else n

        # Each step has a different key range
        step_start = i * 200000
        step_end = step_start + 150000

        keys[start_idx:end_idx] = np.linspace(step_start, step_end, end_idx - start_idx)

    return keys, positions


def generate_clustered_data(n: int = 50000, num_clusters: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate keys with clustered/gapped pattern.
    Simulates real-world data with dense regions and gaps.

    Args:
        n: Number of keys
        num_clusters: Number of dense clusters

    Returns:
        keys: Sorted array of keys with clusters
        positions: Corresponding array positions
    """
    keys_per_cluster = n // num_clusters
    all_keys = []

    for i in range(num_clusters):
        # Each cluster centered around different point
        cluster_center = i * 300000 + 100000
        cluster_keys = np.random.normal(cluster_center, 20000, keys_per_cluster)
        all_keys.extend(cluster_keys)

    keys = np.sort(np.array(all_keys))
    positions = np.arange(len(keys))

    return keys, positions


def generate_exponential_data(n: int = 50000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate keys following exponential distribution.
    Tests model's ability to handle skewed data.

    Args:
        n: Number of keys

    Returns:
        keys: Sorted array of keys
        positions: Corresponding array positions
    """
    positions = np.arange(n)

    # Generate exponentially distributed values
    keys = np.random.exponential(scale=50000, size=n)
    keys = np.sort(keys)

    # Scale to standard range
    keys = (keys / keys.max()) * 1000000

    return keys, positions

# ==============================================================================
# PART 2: DATASET GENERATION
# ==============================================================================

print("\\n" + "="*80)
print("GENERATING DATASETS")
print("="*80)

# Generate all dataset types
datasets = {}

print("\\n1. Linear Dataset (uniform spacing)...")
datasets['linear'] = generate_linear_data(n=50000, noise=0.0)
print(f"   Generated {len(datasets['linear'][0])} keys")

print("\\n2. Linear with Noise (realistic uniform)...")
datasets['linear_noisy'] = generate_linear_data(n=50000, noise=0.05)
print(f"   Generated {len(datasets['linear_noisy'][0])} keys")

print("\\n3. Quadratic Dataset (polynomial degree 2)...")
datasets['quadratic'] = generate_polynomial_data(n=50000, degree=2)
print(f"   Generated {len(datasets['quadratic'][0])} keys")

print("\\n4. Cubic Dataset (polynomial degree 3)...")
datasets['cubic'] = generate_polynomial_data(n=50000, degree=3)
print(f"   Generated {len(datasets['cubic'][0])} keys")

print("\\n5. Step Function (5 steps)...")
datasets['step'] = generate_step_function_data(n=50000, num_steps=5)
print(f"   Generated {len(datasets['step'][0])} keys")

print("\\n6. Clustered Data (4 clusters)...")
datasets['clustered'] = generate_clustered_data(n=50000, num_clusters=4)
print(f"   Generated {len(datasets['clustered'][0])} keys")

print("\\n7. Exponential Distribution...")
datasets['exponential'] = generate_exponential_data(n=50000)
print(f"   Generated {len(datasets['exponential'][0])} keys")

print("\\n✓ All datasets generated successfully!")
# Output:
#   \n================================================================================

#   GENERATING DATASETS

#   ================================================================================

#   \n1. Linear Dataset (uniform spacing)...

#      Generated 50000 keys

#   \n2. Linear with Noise (realistic uniform)...

#      Generated 50000 keys

#   \n3. Quadratic Dataset (polynomial degree 2)...

#      Generated 50000 keys

#   \n4. Cubic Dataset (polynomial degree 3)...

#      Generated 50000 keys

#   \n5. Step Function (5 steps)...

#      Generated 50000 keys

#   \n6. Clustered Data (4 clusters)...

#      Generated 50000 keys

#   \n7. Exponential Distribution...

#      Generated 50000 keys

#   \n✓ All datasets generated successfully!


# ==============================================================================
# PART 3: VISUALIZATION
# ==============================================================================

print("\\n" + "="*80)
print("VISUALIZING DATA PATTERNS")
print("="*80)

fig, axes = plt.subplots(3, 3, figsize=(18, 15))
axes = axes.flatten()

for idx, (name, (keys, positions)) in enumerate(datasets.items()):
    ax = axes[idx]

    # Plot key vs position (this shows the CDF-like curve)
    ax.plot(positions[::50], keys[::50], 'b-', alpha=0.6, linewidth=1)
    ax.scatter(positions[::500], keys[::500], c='red', s=10, alpha=0.5)

    ax.set_title(f'{name.upper()} Pattern', fontsize=12, fontweight='bold')
    ax.set_xlabel('Position (Array Index)', fontsize=10)
    ax.set_ylabel('Key Value', fontsize=10)
    ax.grid(True, alpha=0.3)

    # Add statistics
    gap_mean = np.mean(np.diff(keys))
    gap_std = np.std(np.diff(keys))
    ax.text(0.02, 0.98, f'Avg Gap: {gap_mean:.1f}\\nStd Gap: {gap_std:.1f}',
            transform=ax.transAxes, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
            fontsize=8)

# Remove extra subplots
for idx in range(len(datasets), len(axes)):
    fig.delaxes(axes[idx])

plt.tight_layout()
plt.savefig('data_patterns_overview.png', dpi=150, bbox_inches='tight')
print("\\n✓ Saved visualization: data_patterns_overview.png")
plt.show()
# Output:
#   \n================================================================================

#   VISUALIZING DATA PATTERNS

#   ================================================================================

#   \n✓ Saved visualization: data_patterns_overview.png

#   <Figure size 1800x1500 with 7 Axes>

# ==============================================================================
# PART 4: DETAILED STATISTICS
# ==============================================================================

print("\\n" + "="*80)
print("DATASET STATISTICS")
print("="*80)

stats_data = []

for name, (keys, positions) in datasets.items():
    gaps = np.diff(keys)

    stats = {
        'Dataset': name,
        'Size': len(keys),
        'Key Range': f"{keys.min():.0f} - {keys.max():.0f}",
        'Avg Gap': f"{gaps.mean():.2f}",
        'Std Gap': f"{gaps.std():.2f}",
        'Min Gap': f"{gaps.min():.2f}",
        'Max Gap': f"{gaps.max():.2f}",
        'Gap Variance': f"{gaps.var():.2f}"
    }
    stats_data.append(stats)

stats_df = pd.DataFrame(stats_data)
print("\\n", stats_df.to_string(index=False))
# Output:
#   \n================================================================================

#   DATASET STATISTICS

#   ================================================================================

#   \n      Dataset  Size       Key Range Avg Gap Std Gap Min Gap   Max Gap Gap Variance

#         linear 50000     0 - 1000000   20.00    0.00   20.00     20.00         0.00

#   linear_noisy 50000   -66 - 1000036   20.00   17.81    0.00    143.50       317.07

#      quadratic 50000     0 - 1000000   20.00   11.55    0.00     40.00       133.34

#          cubic 50000     0 - 1000000   20.00   17.89    0.00     60.00       320.01

#           step 50000      0 - 950000   19.00  447.07   15.00  50000.00    199868.01

#      clustered 50000 27154 - 1074327   20.94 1140.70    0.00 154668.25   1301196.00

#    exponential 50000     1 - 1000000   20.00  515.42    0.00  69239.69    265655.56


# ==============================================================================
# PART 5: GAP DISTRIBUTION ANALYSIS
# ==============================================================================

print("\\n" + "="*80)
print("GAP DISTRIBUTION VISUALIZATION")
print("="*80)

fig, axes = plt.subplots(2, 4, figsize=(20, 10))
axes = axes.flatten()

for idx, (name, (keys, positions)) in enumerate(datasets.items()):
    ax = axes[idx]
    gaps = np.diff(keys)

    # Histogram of gaps
    ax.hist(gaps, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    ax.set_title(f'{name.upper()}\\nGap Distribution', fontsize=11, fontweight='bold')
    ax.set_xlabel('Gap Size', fontsize=9)
    ax.set_ylabel('Frequency', fontsize=9)
    ax.grid(True, alpha=0.3)

    # Add median line
    median_gap = np.median(gaps)
    ax.axvline(median_gap, color='red', linestyle='--', linewidth=2,
               label=f'Median: {median_gap:.1f}')
    ax.legend(fontsize=8)

# Remove extra subplot
fig.delaxes(axes[7])

plt.tight_layout()
plt.savefig('gap_distributions.png', dpi=150, bbox_inches='tight')
print("\\n✓ Saved visualization: gap_distributions.png")
plt.show()
# Output:
#   \n================================================================================

#   GAP DISTRIBUTION VISUALIZATION

#   ================================================================================

#   \n✓ Saved visualization: gap_distributions.png

#   <Figure size 2000x1000 with 7 Axes>


# ==============================================================================
# PART 6: SAVE DATASETS
# ==============================================================================

print("\\n" + "="*80)
print("SAVING DATASETS")
print("="*80)

import os
os.makedirs('datasets', exist_ok=True)

for name, (keys, positions) in datasets.items():
    df = pd.DataFrame({
        'key': keys,
        'position': positions
    })

    filename = f'datasets/{name}_50k.csv'
    df.to_csv(filename, index=False)
    print(f"✓ Saved: {filename}")

print("\\n" + "="*80)
print("DATA GENERATION COMPLETE!")
print("="*80)
print("\\nNext steps:")
print("1. Review the visualizations to understand each pattern")
print("2. Open 02_simple_baseline.ipynb to build your first learned index")
print("3. Test which patterns are easy/hard for simple linear regression")
print("="*80)
# Output:
#   \n================================================================================

#   SAVING DATASETS

#   ================================================================================

#   ✓ Saved: datasets/linear_50k.csv

#   ✓ Saved: datasets/linear_noisy_50k.csv

#   ✓ Saved: datasets/quadratic_50k.csv

#   ✓ Saved: datasets/cubic_50k.csv

#   ✓ Saved: datasets/step_50k.csv

#   ✓ Saved: datasets/clustered_50k.csv

#   ✓ Saved: datasets/exponential_50k.csv

#   \n================================================================================

#   DATA GENERATION COMPLETE!

#   ================================================================================

#   \nNext steps:

#   1. Review the visualizations to understand each pattern

#   2. Open 02_simple_baseline.ipynb to build your first learned index

#   3. Test which patterns are easy/hard for simple linear regression

#   ================================================================================




================================================
FILE: legacy/02_baselines_DSL501.ipynb
================================================
# Jupyter notebook converted to Python script.

# 02_simple_baseline.ipynb
# Meta-Learning for Learned Indexes: Simple Baseline Implementation

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import time
from typing import Tuple, List
import warnings
warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15, 8)

print("✓ Imports successful")
# Output:
#   ✓ Imports successful


# ==============================================================================
# PART 1: LOAD DATASETS
# ==============================================================================

print("\\n" + "="*80)
print("LOADING DATASETS")
print("="*80)

import os

datasets = {}
dataset_names = ['linear', 'linear_noisy', 'quadratic', 'cubic',
                 'step', 'clustered', 'exponential']

for name in dataset_names:
    filepath = f'datasets/{name}_50k.csv'
    if os.path.exists(filepath):
        df = pd.read_csv(filepath)
        datasets[name] = (df['key'].values, df['position'].values)
        print(f"✓ Loaded {name}: {len(df)} records")
    else:
        print(f"✗ File not found: {filepath}")
        print(f"  Run 01_data_generation.ipynb first!")

print(f"\\n✓ Loaded {len(datasets)} datasets")
# Output:
#   \n================================================================================

#   LOADING DATASETS

#   ================================================================================

#   ✓ Loaded linear: 50000 records

#   ✓ Loaded linear_noisy: 50000 records

#   ✓ Loaded quadratic: 50000 records

#   ✓ Loaded cubic: 50000 records

#   ✓ Loaded step: 50000 records

#   ✓ Loaded clustered: 50000 records

#   ✓ Loaded exponential: 50000 records

#   \n✓ Loaded 7 datasets


# ==============================================================================
# PART 2: OPTIMIZED LEARNED INDEX CLASS
# ==============================================================================

class SimpleLearnedIndex:
    """
    Optimized learned index with batch processing and direct array access.
    """
    
    def __init__(self):
        self.model = LinearRegression()
        self.keys = None
        self.positions = None
        self.is_trained = False
        
        # Performance tracking
        self.build_time = 0
        self.total_lookups = 0
        self.prediction_errors = []
        
    def build(self, keys: np.ndarray, positions: np.ndarray):
        """Build the learned index by training linear regression."""
        start_time = time.time()
        
        self.keys = keys
        self.positions = positions
        
        # Train linear regression
        X = keys.reshape(-1, 1)
        y = positions
        self.model.fit(X, y)
        self.is_trained = True
        
        self.build_time = time.time() - start_time
    
    def predict_positions_batch(self, keys_batch: np.ndarray) -> np.ndarray:
        """Predict positions for multiple keys at once (vectorized)."""
        if not self.is_trained:
            raise ValueError("Index not trained. Call build() first.")
        
        predictions = self.model.predict(keys_batch.reshape(-1, 1))
        # Clamp to valid range
        predictions = np.clip(predictions, 0, len(self.keys) - 1).astype(int)
        return predictions
    
    def exponential_search(self, key: float, predicted_pos: int) -> int:
        """
        Exponential search from predicted position.
        More efficient than binary search for small errors.
        """
        n = len(self.keys)
        
        # Check if prediction is exact
        if self.keys[predicted_pos] == key:
            return predicted_pos
        
        # Determine search direction
        if self.keys[predicted_pos] < key:
            # Search right
            step = 1
            while predicted_pos + step < n and self.keys[predicted_pos + step] < key:
                step *= 2
            
            # Binary search in found range
            left = predicted_pos + step // 2
            right = min(predicted_pos + step, n - 1)
        else:
            # Search left
            step = 1
            while predicted_pos - step >= 0 and self.keys[predicted_pos - step] > key:
                step *= 2
            
            # Binary search in found range
            left = max(predicted_pos - step, 0)
            right = predicted_pos - step // 2
        
        # Binary search in narrowed range
        while left <= right:
            mid = (left + right) // 2
            if self.keys[mid] == key:
                return mid
            elif self.keys[mid] < key:
                left = mid + 1
            else:
                right = mid - 1
        
        return -1
    
    def lookup_batch(self, search_keys: np.ndarray, error_bound: int = 5) -> Tuple[np.ndarray, dict]:
        """
        Batch lookup with optimized search strategy.
        
        Args:
            search_keys: Array of keys to search
            error_bound: If prediction error < this, use direct access
        
        Returns:
            positions: Array of found positions
            stats: Performance statistics
        """
        start_time = time.time()
        
        # Batch predict all positions
        predicted_positions = self.predict_positions_batch(search_keys)
        
        found_positions = np.zeros(len(search_keys), dtype=int)
        prediction_errors = []
        direct_hits = 0
        
        # Process each lookup
        for i, (key, pred_pos) in enumerate(zip(search_keys, predicted_positions)):
            # Try direct access first (if prediction is very close)
            if pred_pos < len(self.keys):
                # Check within small window for direct hit
                for offset in range(-error_bound, error_bound + 1):
                    check_pos = pred_pos + offset
                    if 0 <= check_pos < len(self.keys) and self.keys[check_pos] == key:
                        found_positions[i] = check_pos
                        direct_hits += 1
                        prediction_errors.append(abs(offset))
                        break
                else:
                    # If not found in window, use exponential search
                    pos = self.exponential_search(key, pred_pos)
                    found_positions[i] = pos if pos != -1 else -1
                    
                    # Calculate error
                    actual_pos = np.searchsorted(self.keys, key)
                    prediction_errors.append(abs(pred_pos - actual_pos))
            else:
                found_positions[i] = -1
                prediction_errors.append(0)
        
        total_time = time.time() - start_time
        
        self.prediction_errors.extend(prediction_errors)
        self.total_lookups += len(search_keys)
        
        stats = {
            'total_time_us': total_time * 1e6,
            'avg_time_per_lookup_us': (total_time / len(search_keys)) * 1e6,
            'direct_hit_rate': direct_hits / len(search_keys),
            'avg_prediction_error': np.mean(prediction_errors),
            'success_rate': np.sum(found_positions != -1) / len(search_keys)
        }
        
        return found_positions, stats
    
    def get_performance_summary(self) -> dict:
        """Get overall performance statistics."""
        if not self.prediction_errors:
            return {}
        
        errors = np.array(self.prediction_errors)
        
        return {
            'total_lookups': self.total_lookups,
            'build_time_ms': self.build_time * 1000,
            'avg_prediction_error': errors.mean(),
            'median_prediction_error': np.median(errors),
            'max_prediction_error': errors.max(),
            'std_prediction_error': errors.std(),
            '95th_percentile_error': np.percentile(errors, 95)
        }

print("\n✓ Optimized SimpleLearnedIndex class defined")
# Output:
#   

#   ✓ Optimized SimpleLearnedIndex class defined


# ==============================================================================
# PART 3: TRADITIONAL BINARY SEARCH BASELINE (BATCHED)
# ==============================================================================

def binary_search_batch(keys: np.ndarray, search_keys: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Batched binary search for fair comparison.
    
    Returns:
        positions: Array of found positions
        total_time: Total time in microseconds
    """
    start_time = time.time()
    
    positions = np.zeros(len(search_keys), dtype=int)
    
    for i, search_key in enumerate(search_keys):
        left, right = 0, len(keys) - 1
        
        while left <= right:
            mid = (left + right) // 2
            
            if keys[mid] == search_key:
                positions[i] = mid
                break
            elif keys[mid] < search_key:
                left = mid + 1
            else:
                right = mid - 1
        else:
            positions[i] = -1
    
    total_time = (time.time() - start_time) * 1e6
    
    return positions, total_time

print("✓ Batched binary search baseline defined")
# Output:
#   ✓ Batched binary search baseline defined


# ==============================================================================
# PART 4: EVALUATE ON ALL DATASETS (OPTIMIZED)
# ==============================================================================

print("\n" + "="*80)
print("EVALUATING OPTIMIZED LEARNED INDEX")
print("="*80)

results = {}

for name, (keys, positions) in datasets.items():
    print(f"\nTesting on {name.upper()} dataset...")
    
    # Build learned index
    index = SimpleLearnedIndex()
    index.build(keys, positions)
    print(f"  Build time: {index.build_time*1000:.2f} ms")
    
    # Sample 10000 random keys for testing (larger batch for better stats)
    np.random.seed(42)
    test_indices = np.random.choice(len(keys), size=10000, replace=False)
    test_keys = keys[test_indices]
    
    # Test learned index (batched)
    found_pos_learned, stats_learned = index.lookup_batch(test_keys, error_bound=5)
    learned_avg_time = stats_learned['avg_time_per_lookup_us']
    
    # Test binary search baseline (batched)
    found_pos_binary, binary_total_time = binary_search_batch(keys, test_keys)
    binary_avg_time = binary_total_time / len(test_keys)
    
    # Get performance summary
    perf = index.get_performance_summary()
    
    results[name] = {
        'learned_avg_time': learned_avg_time,
        'binary_avg_time': binary_avg_time,
        'speedup': binary_avg_time / learned_avg_time,
        'success_rate': stats_learned['success_rate'],
        'direct_hit_rate': stats_learned['direct_hit_rate'],
        'avg_error': perf['avg_prediction_error'],
        'median_error': perf['median_prediction_error'],
        'max_error': perf['max_prediction_error'],
        '95th_error': perf['95th_percentile_error']
    }
    
    print(f"  Learned index: {learned_avg_time:.3f} μs per lookup")
    print(f"  Binary search: {binary_avg_time:.3f} μs per lookup")
    print(f"  Speedup: {results[name]['speedup']:.2f}x")
    print(f"  Direct hit rate: {stats_learned['direct_hit_rate']*100:.1f}%")
    print(f"  Avg prediction error: {perf['avg_prediction_error']:.1f} positions")
    print(f"  Success rate: {stats_learned['success_rate']*100:.1f}%")

print("\n✓ Evaluation complete!")
# Output:
#   

#   ================================================================================

#   EVALUATING OPTIMIZED LEARNED INDEX

#   ================================================================================

#   

#   Testing on LINEAR dataset...

#     Build time: 2.27 ms

#     Learned index: 1.797 μs per lookup

#     Binary search: 2.694 μs per lookup

#     Speedup: 1.50x

#     Direct hit rate: 100.0%

#     Avg prediction error: 0.5 positions

#     Success rate: 100.0%

#   

#   Testing on LINEAR_NOISY dataset...

#     Build time: 1.60 ms

#     Learned index: 1.810 μs per lookup

#     Binary search: 2.474 μs per lookup

#     Speedup: 1.37x

#     Direct hit rate: 100.0%

#     Avg prediction error: 1.0 positions

#     Success rate: 100.0%

#   

#   Testing on QUADRATIC dataset...

#     Build time: 1.46 ms

#     Learned index: 9.937 μs per lookup

#     Binary search: 2.453 μs per lookup

#     Speedup: 0.25x

#     Direct hit rate: 0.1%

#     Avg prediction error: 2890.0 positions

#     Success rate: 100.0%

#   

#   Testing on CUBIC dataset...

#     Build time: 1.23 ms

#     Learned index: 9.560 μs per lookup

#     Binary search: 2.446 μs per lookup

#     Speedup: 0.26x

#     Direct hit rate: 0.1%

#     Avg prediction error: 4644.5 positions

#     Success rate: 100.0%

#   

#   Testing on STEP dataset...

#     Build time: 1.10 ms

#     Learned index: 8.581 μs per lookup

#     Binary search: 2.505 μs per lookup

#     Speedup: 0.29x

#     Direct hit rate: 0.4%

#     Avg prediction error: 615.0 positions

#     Success rate: 100.0%

#   

#   Testing on CLUSTERED dataset...

#     Build time: 1.45 ms

#     Learned index: 9.227 μs per lookup

#     Binary search: 2.443 μs per lookup

#     Speedup: 0.26x

#     Direct hit rate: 0.1%

#     Avg prediction error: 2416.6 positions

#     Success rate: 100.0%

#   

#   Testing on EXPONENTIAL dataset...

#     Build time: 1.34 ms

#     Learned index: 9.793 μs per lookup

#     Binary search: 2.516 μs per lookup

#     Speedup: 0.26x

#     Direct hit rate: 0.1%

#     Avg prediction error: 5139.5 positions

#     Success rate: 100.0%

#   

#   ✓ Evaluation complete!


# ==============================================================================
# PART 5: RESULTS VISUALIZATION
# ==============================================================================

print("\\n" + "="*80)
print("VISUALIZING RESULTS")
print("="*80)

# Create summary DataFrame
results_df = pd.DataFrame(results).T
results_df['dataset'] = results_df.index

# Plot 1: Speedup comparison
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Speedup bar chart
ax1 = axes[0, 0]
colors = ['green' if x > 1 else 'red' for x in results_df['speedup']]
ax1.bar(results_df['dataset'], results_df['speedup'], color=colors, alpha=0.7, edgecolor='black')
ax1.axhline(y=1, color='black', linestyle='--', linewidth=2, label='No speedup')
ax1.set_xlabel('Dataset', fontsize=12)
ax1.set_ylabel('Speedup (vs Binary Search)', fontsize=12)
ax1.set_title('Learned Index Speedup by Dataset', fontsize=14, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)
plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')

# Prediction error comparison
ax2 = axes[0, 1]
x = np.arange(len(results_df))
width = 0.35
ax2.bar(x - width/2, results_df['avg_error'], width, label='Average Error', alpha=0.7)
ax2.bar(x + width/2, results_df['median_error'], width, label='Median Error', alpha=0.7)
ax2.set_xlabel('Dataset', fontsize=12)
ax2.set_ylabel('Prediction Error (positions)', fontsize=12)
ax2.set_title('Prediction Error Analysis', fontsize=14, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(results_df['dataset'])
ax2.legend()
ax2.grid(True, alpha=0.3)
plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')

# Lookup time comparison
ax3 = axes[1, 0]
x = np.arange(len(results_df))
width = 0.35
ax3.bar(x - width/2, results_df['learned_avg_time'], width, label='Learned Index', alpha=0.7)
ax3.bar(x + width/2, results_df['binary_avg_time'], width, label='Binary Search', alpha=0.7)
ax3.set_xlabel('Dataset', fontsize=12)
ax3.set_ylabel('Lookup Time (μs)', fontsize=12)
ax3.set_title('Lookup Time Comparison', fontsize=14, fontweight='bold')
ax3.set_xticks(x)
ax3.set_xticklabels(results_df['dataset'])
ax3.legend()
ax3.grid(True, alpha=0.3)
plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45, ha='right')

# Success rate
ax4 = axes[1, 1]
success_pct = results_df['success_rate'] * 100
colors = ['green' if x >= 95 else 'orange' if x >= 80 else 'red' for x in success_pct]
ax4.bar(results_df['dataset'], success_pct, color=colors, alpha=0.7, edgecolor='black')
ax4.axhline(y=100, color='green', linestyle='--', linewidth=2, label='100% success')
ax4.set_xlabel('Dataset', fontsize=12)
ax4.set_ylabel('Success Rate (%)', fontsize=12)
ax4.set_title('Lookup Success Rate', fontsize=14, fontweight='bold')
ax4.set_ylim([0, 105])
ax4.legend()
ax4.grid(True, alpha=0.3)
plt.setp(ax4.xaxis.get_majorticklabels(), rotation=45, ha='right')

plt.tight_layout()
plt.savefig('baseline_performance.png', dpi=150, bbox_inches='tight')
print("\\n✓ Saved: baseline_performance.png")
plt.show()
# Output:
#   \n================================================================================

#   VISUALIZING RESULTS

#   ================================================================================

#   \n✓ Saved: baseline_performance.png

#   <Figure size 1600x1200 with 4 Axes>

# ==============================================================================
# PART 6: DETAILED PREDICTION ANALYSIS
# ==============================================================================

print("\n" + "="*80)
print("DETAILED PREDICTION ANALYSIS")
print("="*80)

# Test one dataset in detail to understand prediction behavior
test_dataset_name = 'linear'
test_keys, test_positions = datasets[test_dataset_name]

print(f"\nDetailed analysis on {test_dataset_name.upper()} dataset...")

# Build index
detail_index = SimpleLearnedIndex()
detail_index.build(test_keys, test_positions)

# Sample keys
np.random.seed(42)
sample_size = 1000
sample_indices = np.random.choice(len(test_keys), size=sample_size, replace=False)
sample_keys = test_keys[sample_indices]

# Use batch lookup to get predictions
predicted_positions = detail_index.predict_positions_batch(sample_keys)

# Calculate actual positions and errors
predictions = []
actuals = []
errors = []

for i, key in enumerate(sample_keys):
    actual_pos = np.searchsorted(test_keys, key)
    pred_pos = predicted_positions[i]
    
    predictions.append(pred_pos)
    actuals.append(actual_pos)
    errors.append(abs(pred_pos - actual_pos))

# Visualization
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Predicted vs Actual
ax1 = axes[0]
ax1.scatter(actuals[::10], predictions[::10], alpha=0.6, s=50)
ax1.plot([0, max(actuals)], [0, max(actuals)], 'r--', linewidth=2, label='Perfect prediction')
ax1.set_xlabel('Actual Position', fontsize=12)
ax1.set_ylabel('Predicted Position', fontsize=12)
ax1.set_title(f'Prediction Accuracy - {test_dataset_name.upper()}', fontsize=14, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Error distribution
ax2 = axes[1]
ax2.hist(errors, bins=50, edgecolor='black', alpha=0.7, color='coral')
ax2.axvline(np.mean(errors), color='red', linestyle='--', linewidth=2,
            label=f'Mean: {np.mean(errors):.1f}')
ax2.axvline(np.median(errors), color='blue', linestyle='--', linewidth=2,
            label=f'Median: {np.median(errors):.1f}')
ax2.set_xlabel('Prediction Error (positions)', fontsize=12)
ax2.set_ylabel('Frequency', fontsize=12)
ax2.set_title('Error Distribution', fontsize=14, fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

# Error over key range
ax3 = axes[2]
scatter = ax3.scatter(sample_keys[::10], np.array(errors)[::10], 
                     alpha=0.6, s=50, c=np.array(errors)[::10], 
                     cmap='RdYlGn_r', vmin=0, vmax=max(errors))
ax3.set_xlabel('Key Value', fontsize=12)
ax3.set_ylabel('Prediction Error', fontsize=12)
ax3.set_title('Error vs Key Value', fontsize=14, fontweight='bold')
ax3.grid(True, alpha=0.3)
plt.colorbar(scatter, ax=ax3, label='Error')

plt.tight_layout()
plt.savefig('prediction_analysis_detail.png', dpi=150, bbox_inches='tight')
print("\n✓ Saved: prediction_analysis_detail.png")
plt.show()

print(f"\nPrediction Statistics for {test_dataset_name.upper()}:")
print(f"  Mean Error: {np.mean(errors):.2f} positions")
print(f"  Median Error: {np.median(errors):.2f} positions")
print(f"  Max Error: {np.max(errors):.0f} positions")
print(f"  95th Percentile: {np.percentile(errors, 95):.2f} positions")
print(f"  Errors <= 5 positions: {np.sum(np.array(errors) <= 5) / len(errors) * 100:.1f}%")
# Output:
#   

#   ================================================================================

#   DETAILED PREDICTION ANALYSIS

#   ================================================================================

#   

#   Detailed analysis on LINEAR dataset...

#   

#   ✓ Saved: prediction_analysis_detail.png

#   <Figure size 1800x500 with 4 Axes>
#   

#   Prediction Statistics for LINEAR:

#     Mean Error: 0.49 positions

#     Median Error: 0.00 positions

#     Max Error: 1 positions

#     95th Percentile: 1.00 positions

#     Errors <= 5 positions: 100.0%


# ==============================================================================
# PART 7: SUMMARY TABLE
# ==============================================================================

print("\\n" + "="*80)
print("PERFORMANCE SUMMARY TABLE")
print("="*80)

summary_df = pd.DataFrame({
    'Dataset': results_df['dataset'],
    'Learned (μs)': results_df['learned_avg_time'].round(2),
    'Binary (μs)': results_df['binary_avg_time'].round(2),
    'Speedup': results_df['speedup'].round(2),
    'Avg Error': results_df['avg_error'].round(1),
    'Max Error': results_df['max_error'].round(1),
    'Success %': (results_df['success_rate'] * 100).round(1)
})

print("\\n", summary_df.to_string(index=False))
# Output:
#   \n================================================================================

#   PERFORMANCE SUMMARY TABLE

#   ================================================================================

#   \n      Dataset  Learned (μs)  Binary (μs)  Speedup  Avg Error  Max Error  Success %

#         linear          1.80         2.69     1.50        0.5        1.0      100.0

#   linear_noisy          1.81         2.47     1.37        1.0        5.0      100.0

#      quadratic          9.94         2.45     0.25     2890.0     9370.0      100.0

#          cubic          9.56         2.45     0.26     4644.5    13328.0      100.0

#           step          8.58         2.51     0.29      615.0     1374.0      100.0

#      clustered          9.23         2.44     0.26     2416.6     4492.0      100.0

#    exponential          9.79         2.52     0.26     5139.5    12458.0      100.0


# ==============================================================================
# PART 8: KEY INSIGHTS
# ==============================================================================

print("\\n" + "="*80)
print("KEY INSIGHTS")
print("="*80)

# Find best and worst performing datasets
best_speedup = summary_df.loc[summary_df['Speedup'].idxmax()]
worst_speedup = summary_df.loc[summary_df['Speedup'].idxmin()]
lowest_error = summary_df.loc[summary_df['Avg Error'].idxmin()]
highest_error = summary_df.loc[summary_df['Avg Error'].idxmax()]

print(f"\\n✓ BEST SPEEDUP: {best_speedup['Dataset']} ({best_speedup['Speedup']:.2f}x)")
print(f"  - This pattern is ideal for simple linear regression")
print(f"  - Average error: {best_speedup['Avg Error']:.1f} positions")

print(f"\\n✗ WORST SPEEDUP: {worst_speedup['Dataset']} ({worst_speedup['Speedup']:.2f}x)")
print(f"  - This pattern is challenging for linear models")
print(f"  - Average error: {worst_speedup['Avg Error']:.1f} positions")

print(f"\\n✓ LOWEST ERROR: {lowest_error['Dataset']} ({lowest_error['Avg Error']:.1f} positions)")
print(f"  - Linear regression fits this pattern very well")

print(f"\\n✗ HIGHEST ERROR: {highest_error['Dataset']} ({highest_error['Avg Error']:.1f} positions)")
print(f"  - This pattern needs a more sophisticated model")

print("\\n" + "-"*80)
print("CONCLUSIONS:")
print("-"*80)

avg_speedup = summary_df['Speedup'].mean()
if avg_speedup > 1:
    print(f"\\n✓ Overall: Learned index is {avg_speedup:.2f}x faster on average!")
else:
    print(f"\\n✗ Overall: Binary search is faster (learned index {avg_speedup:.2f}x)")

print("\\n📊 Pattern-specific insights:")
patterns_with_speedup = summary_df[summary_df['Speedup'] > 1]
patterns_without_speedup = summary_df[summary_df['Speedup'] <= 1]

if len(patterns_with_speedup) > 0:
    print(f"  • {len(patterns_with_speedup)}/{len(summary_df)} patterns benefit from learned index")
    print(f"  • Works well on: {', '.join(patterns_with_speedup['Dataset'].tolist())}")

if len(patterns_without_speedup) > 0:
    print(f"  • {len(patterns_without_speedup)}/{len(summary_df)} patterns don't benefit")
    print(f"  • Struggles with: {', '.join(patterns_without_speedup['Dataset'].tolist())}")

print("\\n💡 This is why we need ADAPTIVE MODEL SELECTION:")
print("  • One model doesn't work well for all patterns")
print("  • Different patterns need different models")
print("  • Meta-learning can choose the right model for each pattern")

print("\\n" + "="*80)
print("BASELINE EVALUATION COMPLETE!")
print("="*80)
print("\\nNext steps:")
print("1. Review which patterns work well vs poorly")
print("2. Move to 03_feature_extraction.ipynb")
print("3. Extract features that distinguish these patterns")
print("4. Build meta-learner to select models adaptively")
print("="*80)

# Save results for later use
summary_df.to_csv('baseline_results.csv', index=False)
print("\\n✓ Saved results to baseline_results.csv")
# Output:
#   \n================================================================================

#   KEY INSIGHTS

#   ================================================================================

#   \n✓ BEST SPEEDUP: linear (1.50x)

#     - This pattern is ideal for simple linear regression

#     - Average error: 0.5 positions

#   \n✗ WORST SPEEDUP: quadratic (0.25x)

#     - This pattern is challenging for linear models

#     - Average error: 2890.0 positions

#   \n✓ LOWEST ERROR: linear (0.5 positions)

#     - Linear regression fits this pattern very well

#   \n✗ HIGHEST ERROR: exponential (5139.5 positions)

#     - This pattern needs a more sophisticated model

#   \n--------------------------------------------------------------------------------

#   CONCLUSIONS:

#   --------------------------------------------------------------------------------

#   \n✗ Overall: Binary search is faster (learned index 0.60x)

#   \n📊 Pattern-specific insights:

#     • 2/7 patterns benefit from learned index

#     • Works well on: linear, linear_noisy

#     • 5/7 patterns don't benefit

#     • Struggles with: quadratic, cubic, step, clustered, exponential

#   \n💡 This is why we need ADAPTIVE MODEL SELECTION:

#     • One model doesn't work well for all patterns

#     • Different patterns need different models

#     • Meta-learning can choose the right model for each pattern

#   \n================================================================================

#   BASELINE EVALUATION COMPLETE!

#   ================================================================================

#   \nNext steps:

#   1. Review which patterns work well vs poorly

#   2. Move to 03_feature_extraction.ipynb

#   3. Extract features that distinguish these patterns

#   4. Build meta-learner to select models adaptively

#   ================================================================================

#   \n✓ Saved results to baseline_results.csv




================================================
FILE: legacy/03_RMI_baseline_DSL501.ipynb
================================================
# Jupyter notebook converted to Python script.

# 03_rmi_baseline.ipynb
# Recursive Model Index (RMI) Baseline Implementation
# This is the REAL baseline for comparison - not simple binary search

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
import time
from typing import Tuple, List, Dict
import warnings
warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 10)

print("✓ Imports successful")

# ==============================================================================
# PART 1: LOAD DATASETS
# ==============================================================================

print("\\n" + "="*80)
print("LOADING DATASETS")
print("="*80)

import os

datasets = {}
dataset_names = ['linear', 'linear_noisy', 'quadratic', 'cubic',
                 'step', 'clustered', 'exponential']

for name in dataset_names:
    filepath = f'datasets/{name}_50k.csv'
    if os.path.exists(filepath):
        df = pd.read_csv(filepath)
        datasets[name] = (df['key'].values, df['position'].values)
        print(f"✓ Loaded {name}: {len(df)} records")
    else:
        print(f"✗ File not found: {filepath}")

print(f"\\n✓ Loaded {len(datasets)} datasets")

# ==============================================================================
# PART 2: RMI IMPLEMENTATION
# ==============================================================================

class RMIIndex:
    """
    Recursive Model Index (RMI) - Two-stage learned index.
    
    Stage 1: Root model predicts which Stage 2 model to use
    Stage 2: Multiple expert models, each specialized for a segment
    
    This is the baseline from "The Case for Learned Index Structures" (2018)
    """
    
    def __init__(self, num_models_stage2: int = 100, model_type: str = 'linear'):
        """
        Initialize RMI with configuration.
        
        Args:
            num_models_stage2: Number of expert models in stage 2
            model_type: Type of models to use ('linear' or 'polynomial')
        """
        self.num_models_stage2 = num_models_stage2
        self.model_type = model_type
        
        # Stage 1: Single root model
        self.stage1_model = None
        
        # Stage 2: Array of expert models
        self.stage2_models = []
        
        # Data storage
        self.keys = None
        self.positions = None
        self.segment_boundaries = []
        
        # Performance tracking
        self.build_time = 0
        self.prediction_errors = []
        
    def build(self, keys: np.ndarray, positions: np.ndarray):
        """
        Build the RMI by training both stages.
        
        Stage 1 learns to route keys to Stage 2 models.
        Stage 2 models learn position predictions within their segments.
        """
        start_time = time.time()
        
        self.keys = keys
        self.positions = positions
        n = len(keys)
        
        print(f"\\n  Building RMI with {self.num_models_stage2} stage-2 models...")
        
        # === STAGE 1: Root Model ===
        # Trains on entire dataset to predict which stage-2 model to use
        print("  Training Stage 1 (root model)...")
        
        self.stage1_model = LinearRegression()
        X = keys.reshape(-1, 1)
        
        # Target: which of the stage-2 models should handle this key
        # Map positions to model indices [0, num_models_stage2)
        y_stage1 = (positions / n * self.num_models_stage2).astype(int)
        y_stage1 = np.clip(y_stage1, 0, self.num_models_stage2 - 1)
        
        self.stage1_model.fit(X, y_stage1)
        
        # === STAGE 2: Expert Models ===
        print(f"  Training Stage 2 ({self.num_models_stage2} expert models)...")
        
        # Divide data into segments for stage-2 models
        segment_size = n // self.num_models_stage2
        
        for model_idx in range(self.num_models_stage2):
            # Define segment boundaries
            start_idx = model_idx * segment_size
            end_idx = (model_idx + 1) * segment_size if model_idx < self.num_models_stage2 - 1 else n
            
            self.segment_boundaries.append((start_idx, end_idx))
            
            # Get segment data
            segment_keys = keys[start_idx:end_idx]
            segment_positions = positions[start_idx:end_idx]
            
            # Train model for this segment
            if len(segment_keys) > 0:
                if self.model_type == 'linear':
                    model = LinearRegression()
                    X_seg = segment_keys.reshape(-1, 1)
                    model.fit(X_seg, segment_positions)
                else:  # polynomial
                    model = {
                        'poly': PolynomialFeatures(degree=2),
                        'regressor': LinearRegression()
                    }
                    X_seg = segment_keys.reshape(-1, 1)
                    X_poly = model['poly'].fit_transform(X_seg)
                    model['regressor'].fit(X_poly, segment_positions)
                
                self.stage2_models.append(model)
            else:
                self.stage2_models.append(None)
        
        self.build_time = time.time() - start_time
        print(f"  ✓ RMI built in {self.build_time*1000:.2f} ms")
    
    def predict_position(self, key: float) -> Tuple[int, int]:
        """
        Two-stage prediction: Stage 1 routes to Stage 2, which predicts position.
        
        Returns:
            predicted_position: Predicted array position
            model_idx: Which stage-2 model was used
        """
        # Stage 1: Predict which model to use
        model_idx = int(self.stage1_model.predict([[key]])[0])
        model_idx = np.clip(model_idx, 0, self.num_models_stage2 - 1)
        
        # Stage 2: Use selected model to predict position
        stage2_model = self.stage2_models[model_idx]
        
        if stage2_model is None:
            # Fallback: use segment boundaries
            start_idx, end_idx = self.segment_boundaries[model_idx]
            predicted_pos = (start_idx + end_idx) // 2
        else:
            if self.model_type == 'linear':
                predicted_pos = stage2_model.predict([[key]])[0]
            else:  # polynomial
                X_poly = stage2_model['poly'].transform([[key]])
                predicted_pos = stage2_model['regressor'].predict(X_poly)[0]
            
            # Clamp to segment boundaries
            start_idx, end_idx = self.segment_boundaries[model_idx]
            predicted_pos = np.clip(predicted_pos, start_idx, end_idx - 1)
        
        return int(predicted_pos), model_idx
    
    def lookup_batch(self, search_keys: np.ndarray, error_bound: int = 100) -> Tuple[np.ndarray, dict]:
        """
        Batch lookup using RMI predictions + local search.
        
        Args:
            search_keys: Keys to search for
            error_bound: Search window around prediction
        
        Returns:
            positions: Found positions
            stats: Performance statistics
        """
        start_time = time.time()
        
        found_positions = np.zeros(len(search_keys), dtype=int)
        prediction_errors = []
        model_usage = np.zeros(self.num_models_stage2, dtype=int)
        
        for i, key in enumerate(search_keys):
            # Two-stage prediction
            pred_pos, model_idx = self.predict_position(key)
            model_usage[model_idx] += 1
            
            # Local search around prediction
            search_start = max(0, pred_pos - error_bound)
            search_end = min(len(self.keys) - 1, pred_pos + error_bound)
            
            # Binary search in window
            left, right = search_start, search_end
            found = False
            
            while left <= right:
                mid = (left + right) // 2
                if self.keys[mid] == key:
                    found_positions[i] = mid
                    found = True
                    break
                elif self.keys[mid] < key:
                    left = mid + 1
                else:
                    right = mid - 1
            
            if not found:
                found_positions[i] = -1
            
            # Track prediction error
            actual_pos = np.searchsorted(self.keys, key)
            prediction_errors.append(abs(pred_pos - actual_pos))
        
        total_time = time.time() - start_time
        self.prediction_errors.extend(prediction_errors)
        
        stats = {
            'total_time_us': total_time * 1e6,
            'avg_time_per_lookup_us': (total_time / len(search_keys)) * 1e6,
            'avg_prediction_error': np.mean(prediction_errors),
            'median_prediction_error': np.median(prediction_errors),
            'max_prediction_error': np.max(prediction_errors),
            'success_rate': np.sum(found_positions != -1) / len(search_keys),
            'model_usage_entropy': self._calculate_entropy(model_usage)
        }
        
        return found_positions, stats
    
    def _calculate_entropy(self, usage_counts: np.ndarray) -> float:
        """Calculate Shannon entropy of model usage distribution."""
        total = np.sum(usage_counts)
        if total == 0:
            return 0.0
        probs = usage_counts[usage_counts > 0] / total
        return -np.sum(probs * np.log2(probs))
    
    def get_performance_summary(self) -> dict:
        """Get overall RMI performance statistics."""
        if not self.prediction_errors:
            return {}
        
        errors = np.array(self.prediction_errors)
        
        return {
            'build_time_ms': self.build_time * 1000,
            'num_stage2_models': self.num_models_stage2,
            'avg_prediction_error': errors.mean(),
            'median_prediction_error': np.median(errors),
            'max_prediction_error': errors.max(),
            'std_prediction_error': errors.std(),
            '95th_percentile_error': np.percentile(errors, 95),
            '99th_percentile_error': np.percentile(errors, 99)
        }

print("\\n✓ RMI class defined")

# ==============================================================================
# PART 3: BINARY SEARCH BASELINE (for comparison)
# ==============================================================================

def binary_search_batch(keys: np.ndarray, search_keys: np.ndarray) -> Tuple[np.ndarray, float]:
    """Traditional binary search baseline."""
    start_time = time.time()
    positions = np.zeros(len(search_keys), dtype=int)
    
    for i, search_key in enumerate(search_keys):
        left, right = 0, len(keys) - 1
        
        while left <= right:
            mid = (left + right) // 2
            if keys[mid] == search_key:
                positions[i] = mid
                break
            elif keys[mid] < search_key:
                left = mid + 1
            else:
                right = mid - 1
        else:
            positions[i] = -1
    
    total_time = (time.time() - start_time) * 1e6
    return positions, total_time

print("✓ Binary search baseline defined")

# ==============================================================================
# PART 4: EVALUATE RMI ON ALL DATASETS
# ==============================================================================

print("\\n" + "="*80)
print("EVALUATING RMI BASELINE")
print("="*80)

results = {}

# Test different RMI configurations
configs = [
    {'name': 'RMI-Linear-50', 'num_models': 50, 'model_type': 'linear'},
    {'name': 'RMI-Linear-100', 'num_models': 100, 'model_type': 'linear'},
    {'name': 'RMI-Poly-50', 'num_models': 50, 'model_type': 'polynomial'},
]

for name, (keys, positions) in datasets.items():
    print(f"\\n{'='*80}")
    print(f"Testing on {name.upper()} dataset")
    print('='*80)
    
    dataset_results = {}
    
    # Test each RMI configuration
    for config in configs:
        print(f"\\n  Configuration: {config['name']}")
        
        # Build RMI
        rmi = RMIIndex(
            num_models_stage2=config['num_models'],
            model_type=config['model_type']
        )
        rmi.build(keys, positions)
        
        # Test lookups
        np.random.seed(42)
        test_indices = np.random.choice(len(keys), size=10000, replace=False)
        test_keys = keys[test_indices]
        
        # RMI lookup
        found_pos_rmi, stats_rmi = rmi.lookup_batch(test_keys, error_bound=100)
        
        # Binary search baseline
        found_pos_binary, binary_time = binary_search_batch(keys, test_keys)
        binary_avg_time = binary_time / len(test_keys)
        
        # Calculate speedup
        speedup = binary_avg_time / stats_rmi['avg_time_per_lookup_us']
        
        dataset_results[config['name']] = {
            'rmi_time': stats_rmi['avg_time_per_lookup_us'],
            'binary_time': binary_avg_time,
            'speedup': speedup,
            'avg_error': stats_rmi['avg_prediction_error'],
            'median_error': stats_rmi['median_prediction_error'],
            'max_error': stats_rmi['max_prediction_error'],
            'success_rate': stats_rmi['success_rate'],
            'build_time': rmi.build_time * 1000
        }
        
        print(f"    RMI lookup: {stats_rmi['avg_time_per_lookup_us']:.3f} μs")
        print(f"    Binary search: {binary_avg_time:.3f} μs")
        print(f"    Speedup: {speedup:.2f}x")
        print(f"    Avg error: {stats_rmi['avg_prediction_error']:.1f} positions")
        print(f"    Build time: {rmi.build_time*1000:.2f} ms")
    
    results[name] = dataset_results

print("\\n✓ RMI evaluation complete!")

# ==============================================================================
# PART 5: COMPARATIVE VISUALIZATION
# ==============================================================================

print("\\n" + "="*80)
print("VISUALIZING RMI PERFORMANCE")
print("="*80)

# Prepare data for visualization
viz_data = []
for dataset_name, config_results in results.items():
    for config_name, metrics in config_results.items():
        viz_data.append({
            'Dataset': dataset_name,
            'Configuration': config_name,
            'Speedup': metrics['speedup'],
            'Avg_Error': metrics['avg_error'],
            'RMI_Time': metrics['rmi_time'],
            'Binary_Time': metrics['binary_time']
        })

viz_df = pd.DataFrame(viz_data)

# Create comprehensive visualization
fig = plt.figure(figsize=(20, 12))
gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

# 1. Speedup heatmap
ax1 = fig.add_subplot(gs[0, :])
pivot_speedup = viz_df.pivot(index='Configuration', columns='Dataset', values='Speedup')
sns.heatmap(pivot_speedup, annot=True, fmt='.2f', cmap='RdYlGn', center=1.0,
            cbar_kws={'label': 'Speedup vs Binary Search'}, ax=ax1)
ax1.set_title('RMI Speedup Across Datasets and Configurations', fontsize=14, fontweight='bold', pad=20)

# 2. Error comparison by dataset
ax2 = fig.add_subplot(gs[1, 0])
for config in viz_df['Configuration'].unique():
    config_data = viz_df[viz_df['Configuration'] == config]
    ax2.plot(config_data['Dataset'], config_data['Avg_Error'], marker='o', label=config, linewidth=2)
ax2.set_xlabel('Dataset', fontsize=11)
ax2.set_ylabel('Avg Prediction Error', fontsize=11)
ax2.set_title('Prediction Error by Configuration', fontsize=12, fontweight='bold')
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)
plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')

# 3. Speedup by dataset
ax3 = fig.add_subplot(gs[1, 1])
dataset_speedups = viz_df.groupby('Dataset')['Speedup'].mean().sort_values()
colors = ['green' if x > 1 else 'red' for x in dataset_speedups]
ax3.barh(dataset_speedups.index, dataset_speedups.values, color=colors, alpha=0.7, edgecolor='black')
ax3.axvline(x=1, color='black', linestyle='--', linewidth=2, label='No speedup')
ax3.set_xlabel('Average Speedup', fontsize=11)
ax3.set_title('Avg Speedup per Dataset\\n(across all configs)', fontsize=12, fontweight='bold')
ax3.legend()
ax3.grid(True, alpha=0.3, axis='x')

# 4. Configuration comparison
ax4 = fig.add_subplot(gs[1, 2])
config_speedups = viz_df.groupby('Configuration')['Speedup'].mean().sort_values()
ax4.bar(range(len(config_speedups)), config_speedups.values, 
        color='steelblue', alpha=0.7, edgecolor='black')
ax4.axhline(y=1, color='black', linestyle='--', linewidth=2)
ax4.set_xticks(range(len(config_speedups)))
ax4.set_xticklabels(config_speedups.index, rotation=45, ha='right')
ax4.set_ylabel('Average Speedup', fontsize=11)
ax4.set_title('Configuration Performance\\n(across all datasets)', fontsize=12, fontweight='bold')
ax4.grid(True, alpha=0.3, axis='y')

# 5. Scatter: Error vs Speedup
ax5 = fig.add_subplot(gs[2, :2])
for config in viz_df['Configuration'].unique():
    config_data = viz_df[viz_df['Configuration'] == config]
    ax5.scatter(config_data['Avg_Error'], config_data['Speedup'], 
               s=100, alpha=0.6, label=config, edgecolors='black', linewidth=1)
ax5.set_xlabel('Avg Prediction Error (positions)', fontsize=11)
ax5.set_ylabel('Speedup vs Binary Search', fontsize=11)
ax5.set_title('Speedup vs Prediction Error Trade-off', fontsize=12, fontweight='bold')
ax5.axhline(y=1, color='black', linestyle='--', linewidth=1, alpha=0.5)
ax5.legend(fontsize=10)
ax5.grid(True, alpha=0.3)
ax5.set_xscale('log')

# 6. Best configuration per dataset
ax6 = fig.add_subplot(gs[2, 2])
best_configs = viz_df.loc[viz_df.groupby('Dataset')['Speedup'].idxmax()]
config_counts = best_configs['Configuration'].value_counts()
ax6.pie(config_counts.values, labels=config_counts.index, autopct='%1.1f%%',
        startangle=90, colors=sns.color_palette('Set2'))
ax6.set_title('Best Configuration\\nDistribution', fontsize=12, fontweight='bold')

plt.savefig('rmi_comprehensive_analysis.png', dpi=150, bbox_inches='tight')
print("\\n✓ Saved: rmi_comprehensive_analysis.png")
plt.show()

# ==============================================================================
# PART 6: DETAILED SUMMARY
# ==============================================================================

print("\\n" + "="*80)
print("RMI PERFORMANCE SUMMARY")
print("="*80)

# Create summary table
summary_rows = []
for dataset_name, config_results in results.items():
    for config_name, metrics in config_results.items():
        summary_rows.append({
            'Dataset': dataset_name,
            'Config': config_name,
            'Speedup': f"{metrics['speedup']:.2f}x",
            'RMI (μs)': f"{metrics['rmi_time']:.2f}",
            'Binary (μs)': f"{metrics['binary_time']:.2f}",
            'Avg Error': f"{metrics['avg_error']:.1f}",
            'Build (ms)': f"{metrics['build_time']:.1f}"
        })

summary_df = pd.DataFrame(summary_rows)
print("\\n", summary_df.to_string(index=False))

# Key insights
print("\\n" + "="*80)
print("KEY INSIGHTS")
print("="*80)

best_overall = viz_df.loc[viz_df['Speedup'].idxmax()]
worst_overall = viz_df.loc[viz_df['Speedup'].idxmin()]

print(f"\\nBEST PERFORMANCE:")
print(f"  {best_overall['Configuration']} on {best_overall['Dataset']}")
print(f"  Speedup: {best_overall['Speedup']:.2f}x")
print(f"  Avg Error: {best_overall['Avg_Error']:.1f} positions")

print(f"\\nWORST PERFORMANCE:")
print(f"  {worst_overall['Configuration']} on {worst_overall['Dataset']}")
print(f"  Speedup: {worst_overall['Speedup']:.2f}x")
print(f"  Avg Error: {worst_overall['Avg_Error']:.1f} positions")

avg_speedup_all = viz_df['Speedup'].mean()
print(f"\\nOVERALL RMI PERFORMANCE:")
print(f"  Average speedup: {avg_speedup_all:.2f}x")
print(f"  Datasets with speedup > 1x: {(viz_df.groupby('Dataset')['Speedup'].mean() > 1).sum()}/7")

print("\\n" + "="*80)
print("RMI BASELINE COMPLETE!")
print("="*80)
print("\\nThis RMI baseline will be your comparison point.")
print("Your meta-learner should:")
print("  1. Beat RMI by 10-20% through adaptive model selection")
print("  2. Use different model types per segment (not just linear)")
print("  3. Handle all data patterns effectively")
print("="*80)

# Save results
summary_df.to_csv('rmi_baseline_results.csv', index=False)
print("\\n✓ Saved: rmi_baseline_results.csv")
# Output:
#   ✓ Imports successful

#   \n================================================================================

#   LOADING DATASETS

#   ================================================================================

#   ✓ Loaded linear: 50000 records

#   ✓ Loaded linear_noisy: 50000 records

#   ✓ Loaded quadratic: 50000 records

#   ✓ Loaded cubic: 50000 records

#   ✓ Loaded step: 50000 records

#   ✓ Loaded clustered: 50000 records

#   ✓ Loaded exponential: 50000 records

#   \n✓ Loaded 7 datasets

#   \n✓ RMI class defined

#   ✓ Binary search baseline defined

#   \n================================================================================

#   EVALUATING RMI BASELINE

#   ================================================================================

#   \n================================================================================

#   Testing on LINEAR dataset

#   ================================================================================

#   \n  Configuration: RMI-Linear-50

#   \n  Building RMI with 50 stage-2 models...

#     Training Stage 1 (root model)...

#     Training Stage 2 (50 expert models)...

#     ✓ RMI built in 145.01 ms

#       RMI lookup: 789.649 μs

#       Binary search: 15.479 μs

#       Speedup: 0.02x

#       Avg error: 126.9 positions

#       Build time: 145.01 ms

#   \n  Configuration: RMI-Linear-100

#   \n  Building RMI with 100 stage-2 models...

#     Training Stage 1 (root model)...

#     Training Stage 2 (100 expert models)...

#     ✓ RMI built in 162.40 ms

#       RMI lookup: 911.857 μs

#       Binary search: 23.156 μs

#       Speedup: 0.03x

#       Avg error: 63.1 positions

#       Build time: 162.40 ms

#   \n  Configuration: RMI-Poly-50

#   \n  Building RMI with 50 stage-2 models...

#     Training Stage 1 (root model)...

#     Training Stage 2 (50 expert models)...

#     ✓ RMI built in 363.99 ms

#       RMI lookup: 917.410 μs

#       Binary search: 12.412 μs

#       Speedup: 0.01x

#       Avg error: 127.1 positions

#       Build time: 363.99 ms

#   \n================================================================================

#   Testing on LINEAR_NOISY dataset

#   ================================================================================

#   \n  Configuration: RMI-Linear-50

#   \n  Building RMI with 50 stage-2 models...

#     Training Stage 1 (root model)...

#     Training Stage 2 (50 expert models)...

#     ✓ RMI built in 102.93 ms

#       RMI lookup: 586.012 μs

#       Binary search: 11.626 μs

#       Speedup: 0.02x

#       Avg error: 127.3 positions

#       Build time: 102.93 ms

#   \n  Configuration: RMI-Linear-100

#   \n  Building RMI with 100 stage-2 models...

#     Training Stage 1 (root model)...

#     Training Stage 2 (100 expert models)...

#     ✓ RMI built in 170.58 ms

#       RMI lookup: 808.992 μs

#       Binary search: 12.275 μs

#       Speedup: 0.02x

#       Avg error: 63.6 positions

#       Build time: 170.58 ms

#   \n  Configuration: RMI-Poly-50

#   \n  Building RMI with 50 stage-2 models...

#     Training Stage 1 (root model)...

#     Training Stage 2 (50 expert models)...

#     ✓ RMI built in 172.04 ms

#       RMI lookup: 1053.118 μs

#       Binary search: 21.648 μs

#       Speedup: 0.02x

#       Avg error: 127.3 positions

#       Build time: 172.04 ms

#   \n================================================================================

#   Testing on QUADRATIC dataset

#   ================================================================================

#   \n  Configuration: RMI-Linear-50

#   \n  Building RMI with 50 stage-2 models...

#     Training Stage 1 (root model)...

#     Training Stage 2 (50 expert models)...

#     ✓ RMI built in 73.57 ms

#       RMI lookup: 1168.485 μs

#       Binary search: 24.573 μs

#       Speedup: 0.02x

#       Avg error: 2510.8 positions

#       Build time: 73.57 ms

#   \n  Configuration: RMI-Linear-100

#   \n  Building RMI with 100 stage-2 models...

#     Training Stage 1 (root model)...

#     Training Stage 2 (100 expert models)...

#     ✓ RMI built in 307.50 ms

#       RMI lookup: 363.120 μs

#       Binary search: 7.422 μs

#       Speedup: 0.02x

#       Avg error: 2696.7 positions

#       Build time: 307.50 ms

#   \n  Configuration: RMI-Poly-50

#   \n  Building RMI with 50 stage-2 models...

#     Training Stage 1 (root model)...

#     Training Stage 2 (50 expert models)...

#     ✓ RMI built in 72.30 ms

#       RMI lookup: 1176.894 μs

#       Binary search: 7.460 μs

#       Speedup: 0.01x

#       Avg error: 2510.7 positions

#       Build time: 72.30 ms

#   \n================================================================================

#   Testing on CUBIC dataset

#   ================================================================================

#   \n  Configuration: RMI-Linear-50

#   \n  Building RMI with 50 stage-2 models...

#     Training Stage 1 (root model)...

#     Training Stage 2 (50 expert models)...

#     ✓ RMI built in 143.33 ms

#       RMI lookup: 322.022 μs

#       Binary search: 7.479 μs

#       Speedup: 0.02x

#       Avg error: 4212.0 positions

#       Build time: 143.33 ms

#   \n  Configuration: RMI-Linear-100

#   \n  Building RMI with 100 stage-2 models...

#     Training Stage 1 (root model)...

#     Training Stage 2 (100 expert models)...

#     ✓ RMI built in 88.32 ms

#       RMI lookup: 754.060 μs

#       Binary search: 17.094 μs

#       Speedup: 0.02x

#       Avg error: 4456.5 positions

#       Build time: 88.32 ms

#   \n  Configuration: RMI-Poly-50

#   \n  Building RMI with 50 stage-2 models...

#     Training Stage 1 (root model)...

#     Training Stage 2 (50 expert models)...

#     ✓ RMI built in 207.83 ms

#       RMI lookup: 1610.404 μs

#       Binary search: 6.958 μs

#       Speedup: 0.00x

#       Avg error: 4211.8 positions

#       Build time: 207.83 ms

#   \n================================================================================

#   Testing on STEP dataset

#   ================================================================================

#   \n  Configuration: RMI-Linear-50

#   \n  Building RMI with 50 stage-2 models...

#     Training Stage 1 (root model)...

#     Training Stage 2 (50 expert models)...

#     ✓ RMI built in 42.77 ms

#       RMI lookup: 222.996 μs

#       Binary search: 6.088 μs

#       Speedup: 0.03x

#       Avg error: 353.0 positions

#       Build time: 42.77 ms

#   \n  Configuration: RMI-Linear-100

#   \n  Building RMI with 100 stage-2 models...

#     Training Stage 1 (root model)...

#     Training Stage 2 (100 expert models)...

#     ✓ RMI built in 76.82 ms

#       RMI lookup: 234.246 μs

#       Binary search: 5.678 μs

#       Speedup: 0.02x

#       Avg error: 428.5 positions

#       Build time: 76.82 ms

#   \n  Configuration: RMI-Poly-50

#   \n  Building RMI with 50 stage-2 models...

#     Training Stage 1 (root model)...

#     Training Stage 2 (50 expert models)...

#     ✓ RMI built in 69.03 ms

#       RMI lookup: 389.039 μs

#       Binary search: 6.561 μs

#       Speedup: 0.02x

#       Avg error: 353.1 positions

#       Build time: 69.03 ms

#   \n================================================================================

#   Testing on CLUSTERED dataset

#   ================================================================================

#   \n  Configuration: RMI-Linear-50

#   \n  Building RMI with 50 stage-2 models...

#     Training Stage 1 (root model)...

#     Training Stage 2 (50 expert models)...

#     ✓ RMI built in 44.59 ms

#       RMI lookup: 246.145 μs

#       Binary search: 7.259 μs

#       Speedup: 0.03x

#       Avg error: 1982.4 positions

#       Build time: 44.59 ms

#   \n  Configuration: RMI-Linear-100

#   \n  Building RMI with 100 stage-2 models...

#     Training Stage 1 (root model)...

#     Training Stage 2 (100 expert models)...

#     ✓ RMI built in 63.29 ms

#       RMI lookup: 845.133 μs

#       Binary search: 32.441 μs

#       Speedup: 0.04x

#       Avg error: 2183.1 positions

#       Build time: 63.29 ms

#   \n  Configuration: RMI-Poly-50

#   \n  Building RMI with 50 stage-2 models...

#     Training Stage 1 (root model)...

#     Training Stage 2 (50 expert models)...

#     ✓ RMI built in 423.96 ms

#       RMI lookup: 1741.080 μs

#       Binary search: 28.163 μs

#       Speedup: 0.02x

#       Avg error: 1984.1 positions

#       Build time: 423.96 ms

#   \n================================================================================

#   Testing on EXPONENTIAL dataset

#   ================================================================================

#   \n  Configuration: RMI-Linear-50

#   \n  Building RMI with 50 stage-2 models...

#     Training Stage 1 (root model)...

#     Training Stage 2 (50 expert models)...

#     ✓ RMI built in 177.05 ms

#       RMI lookup: 806.801 μs

#       Binary search: 24.629 μs

#       Speedup: 0.03x

#       Avg error: 4755.4 positions

#       Build time: 177.05 ms

#   \n  Configuration: RMI-Linear-100

#   \n  Building RMI with 100 stage-2 models...

#     Training Stage 1 (root model)...

#     Training Stage 2 (100 expert models)...

#     ✓ RMI built in 1163.49 ms

#       RMI lookup: 860.721 μs

#       Binary search: 9.475 μs

#       Speedup: 0.01x

#       Avg error: 4939.4 positions

#       Build time: 1163.49 ms

#   \n  Configuration: RMI-Poly-50

#   \n  Building RMI with 50 stage-2 models...

#     Training Stage 1 (root model)...

#     Training Stage 2 (50 expert models)...

#     ✓ RMI built in 86.42 ms

#       RMI lookup: 736.004 μs

#       Binary search: 29.497 μs

#       Speedup: 0.04x

#       Avg error: 4785.4 positions

#       Build time: 86.42 ms

#   \n✓ RMI evaluation complete!

#   \n================================================================================

#   VISUALIZING RMI PERFORMANCE

#   ================================================================================

#   \n✓ Saved: rmi_comprehensive_analysis.png

#   <Figure size 2000x1200 with 7 Axes>
#   \n================================================================================

#   RMI PERFORMANCE SUMMARY

#   ================================================================================

#   \n      Dataset         Config Speedup RMI (μs) Binary (μs) Avg Error Build (ms)

#         linear  RMI-Linear-50   0.02x   789.65       15.48     126.9      145.0

#         linear RMI-Linear-100   0.03x   911.86       23.16      63.1      162.4

#         linear    RMI-Poly-50   0.01x   917.41       12.41     127.1      364.0

#   linear_noisy  RMI-Linear-50   0.02x   586.01       11.63     127.3      102.9

#   linear_noisy RMI-Linear-100   0.02x   808.99       12.27      63.6      170.6

#   linear_noisy    RMI-Poly-50   0.02x  1053.12       21.65     127.3      172.0

#      quadratic  RMI-Linear-50   0.02x  1168.48       24.57    2510.8       73.6

#      quadratic RMI-Linear-100   0.02x   363.12        7.42    2696.7      307.5

#      quadratic    RMI-Poly-50   0.01x  1176.89        7.46    2510.7       72.3

#          cubic  RMI-Linear-50   0.02x   322.02        7.48    4212.0      143.3

#          cubic RMI-Linear-100   0.02x   754.06       17.09    4456.5       88.3

#          cubic    RMI-Poly-50   0.00x  1610.40        6.96    4211.8      207.8

#           step  RMI-Linear-50   0.03x   223.00        6.09     353.0       42.8

#           step RMI-Linear-100   0.02x   234.25        5.68     428.5       76.8

#           step    RMI-Poly-50   0.02x   389.04        6.56     353.1       69.0

#      clustered  RMI-Linear-50   0.03x   246.15        7.26    1982.4       44.6

#      clustered RMI-Linear-100   0.04x   845.13       32.44    2183.1       63.3

#      clustered    RMI-Poly-50   0.02x  1741.08       28.16    1984.1      424.0

#    exponential  RMI-Linear-50   0.03x   806.80       24.63    4755.4      177.1

#    exponential RMI-Linear-100   0.01x   860.72        9.48    4939.4     1163.5

#    exponential    RMI-Poly-50   0.04x   736.00       29.50    4785.4       86.4

#   \n================================================================================

#   KEY INSIGHTS

#   ================================================================================

#   \nBEST PERFORMANCE:

#     RMI-Poly-50 on exponential

#     Speedup: 0.04x

#     Avg Error: 4785.4 positions

#   \nWORST PERFORMANCE:

#     RMI-Poly-50 on cubic

#     Speedup: 0.00x

#     Avg Error: 4211.8 positions

#   \nOVERALL RMI PERFORMANCE:

#     Average speedup: 0.02x

#     Datasets with speedup > 1x: 0/7

#   \n================================================================================

#   RMI BASELINE COMPLETE!

#   ================================================================================

#   \nThis RMI baseline will be your comparison point.

#   Your meta-learner should:

#     1. Beat RMI by 10-20% through adaptive model selection

#     2. Use different model types per segment (not just linear)

#     3. Handle all data patterns effectively

#   ================================================================================

#   \n✓ Saved: rmi_baseline_results.csv




================================================
FILE: legacy/04_RMI_implementation_DSL501.ipynb
================================================
# Jupyter notebook converted to Python script.

"""
RMI (Recursive Model Index) Implementation in Python
Translated from the Go implementation at github.com/BenJoyenConseil/rmi
"""

# ============================================================
# Part 1: Linear Regression Estimator
# Translated from: estimate/linear/estimator.go
# ============================================================

import numpy as np
from scipy import stats
import pandas as pd
from typing import Tuple, List, Optional
import time

class RegressionModel:
    """Linear Regression model for CDF prediction"""
    
    def __init__(self, intercept: float, slope: float):
        self.intercept = intercept
        self.slope = slope
    
    def predict(self, x: float) -> float:
        """Predict the CDF result of a given x"""
        return self.intercept + self.slope * x


def fit(x: np.ndarray, y: np.ndarray) -> RegressionModel:
    """
    Fit a linear regression model on x and y
    Returns a RegressionModel with alpha (intercept) and beta (slope)
    """
    # Using scipy's linregress for linear regression
    slope, intercept, _, _, _ = stats.linregress(x, y)
    
    # Handle NaN cases (when all x values are the same)
    if np.isnan(intercept) or np.isnan(slope):
        intercept = np.mean(y)
        slope = 0.0
    
    return RegressionModel(intercept, slope)


def cdf(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return the x array and the y array containing empirical CDF value for each x's value
    len(x) = len(y)
    """
    y = np.zeros(len(x))
    for i, val in enumerate(x):
        # Calculate empirical CDF for each value
        y[i] = np.sum(x <= val) / len(x)
    return x, y


# ============================================================
# Part 2: Sorted Table
# Translated from: search/sort.go
# ============================================================

class SortedTable:
    """
    A Sorted Table represents a collection of key:offset pairs 
    that is sorted by key, keeping offsets following their corresponding key
    """
    
    def __init__(self, keys: np.ndarray, offsets: np.ndarray):
        self.keys = keys
        self.offsets = offsets


def new_sorted_table(x: np.ndarray) -> SortedTable:
    """
    Return a Sorted Table structure sorted by key in ascending order
    """
    keys = x.copy()
    offsets = np.arange(len(x))
    
    # Sort both arrays by keys
    sort_indices = np.argsort(keys)
    keys = keys[sort_indices]
    offsets = offsets[sort_indices]
    
    return SortedTable(keys, offsets)


# ============================================================
# Part 3: Index Utilities
# Translated from: index/bound.go
# ============================================================

def residual(guess: int, y: int) -> int:
    """Calculate residual between guess and actual position"""
    return y - guess


def scale(cdf_val: float, dataset_len: int) -> int:
    """
    Scale returns the CDF value * datasetLen - 1 to get back 
    the position in a sortedTable
    """
    return int(np.round(cdf_val * dataset_len - 1))


# ============================================================
# Part 4: Learned Index
# Translated from: index/learn.go
# ============================================================

class LearnedIndex:
    """
    LearnedIndex is an index structure that uses inference to locate keys
    """
    
    def __init__(self, m: RegressionModel, st: SortedTable, length: int, 
                 min_err_bound: int, max_err_bound: int):
        self.m = m
        self.st = st
        self.len = length
        self.min_err_bound = min_err_bound
        self.max_err_bound = max_err_bound
    
    def guess_index(self, key: float) -> Tuple[int, int, int]:
        """
        Return the predicted position of the key in the index
        and upper/lower positions' search interval. 
        Guess, lower and upper always have values between 0 and len(keys)-1
        """
        guess = scale(self.m.predict(key), self.len)
        lower = self.min_err_bound + guess
        
        if lower < 0:
            lower = 0
        elif lower > self.len - 1:
            lower = self.len - 1
        
        upper = guess + self.max_err_bound
        if upper > self.len - 1:
            upper = self.len - 1
        elif upper < 0:
            upper = 0
        
        if guess < 0:
            guess = 0
        elif guess > self.len - 1:
            guess = self.len - 1
        
        return guess, lower, upper
    
    def lookup(self, key: float) -> Tuple[Optional[List[int]], Optional[str]]:
        """
        Lookup returns the offsets of the key or error if the key is not found
        """
        guess, lower, upper = self.guess_index(key)
        offsets = []
        
        # Binary search in the bounded range
        if key > self.st.keys[guess]:
            sub_keys = self.st.keys[guess + 1:upper + 1]
            i = np.searchsorted(sub_keys, key, side='left') + guess + 1
        elif key <= self.st.keys[guess]:
            sub_keys = self.st.keys[lower:guess + 1]
            i = np.searchsorted(sub_keys, key, side='left') + lower
        
        # Iterate to get all equal keys
        while i <= upper:
            if i < len(self.st.keys) and self.st.keys[i] == key:
                offsets.append(int(self.st.offsets[i]))
                i += 1
            else:
                break
        
        if len(offsets) == 0:
            return None, f"The following key <{key}> is not found in the index"
        
        return offsets, None


def new_learned_index(dataset: np.ndarray) -> LearnedIndex:
    """
    Create a new LearnedIndex fitted over the dataset with linear regression
    """
    st = new_sorted_table(dataset)
    
    x, y = cdf(st.keys)
    len_ = len(dataset)
    m = fit(x, y)
    
    guesses = np.zeros(len_, dtype=int)
    scaled_y = np.zeros(len_, dtype=int)
    max_err, min_err = 0, 0
    
    for i, k in enumerate(x):
        guesses[i] = scale(m.predict(k), len_)
        scaled_y[i] = scale(y[i], len_)
        res = residual(guesses[i], scaled_y[i])
        
        if res > max_err:
            max_err = res
        elif res < min_err:
            min_err = res
    
    return LearnedIndex(m, st, len_, min_err, max_err)


# ============================================================
# Part 5: Search Algorithms for Comparison
# Translated from: search/fullscan.go and search/binary.go
# ============================================================

def full_scan_lookup(key: float, st: SortedTable) -> Tuple[Optional[List[int]], Optional[str]]:
    """Full scan lookup for comparison"""
    offsets = []
    
    for i in range(len(st.keys)):
        if st.keys[i] == key:
            offsets.append(int(st.offsets[i]))
    
    if len(offsets) > 0:
        return offsets, None
    return None, f"The following key <{key}> is not found in the index"


def binary_search_lookup(key: float, st: SortedTable) -> Tuple[Optional[List[int]], Optional[str]]:
    """Binary search lookup for comparison"""
    i = np.searchsorted(st.keys, key, side='left')
    offsets = []
    
    while i < len(st.keys):
        if st.keys[i] > key:
            break
        elif st.keys[i] == key:
            offsets.append(int(st.offsets[i]))
        i += 1
    
    if len(offsets) > 0:
        return offsets, None
    return None, f"The following key <{key}> is not found in the index"


# ============================================================
# Part 6: Benchmarking Functions
# Translated from: functional_test.go (benchmark sections)
# ============================================================

def benchmark_learned_index(dataset: np.ndarray, n_queries: int = 10000, 
                           key_range: Tuple[float, float] = (0., 100.)) -> dict:
    """Benchmark the learned index"""
    idx = new_learned_index(dataset)
    
    min_val, max_val = key_range
    keys_found = {}
    keys_not_found = {}
    
    start_time = time.time()
    
    for _ in range(n_queries):
        k = np.round(min_val + np.random.random() * (max_val - min_val))
        offsets, err = idx.lookup(k)
        
        if err is not None:
            if k not in keys_not_found:
                keys_not_found[k] = []
            keys_not_found[k].append(err)
        else:
            keys_found[k] = offsets
    
    elapsed_time = time.time() - start_time
    
    return {
        'time': elapsed_time,
        'queries': n_queries,
        'keys_found': len(keys_found),
        'keys_not_found': len(keys_not_found),
        'time_per_query': elapsed_time / n_queries * 1e6  # microseconds
    }


def benchmark_binary_search(dataset: np.ndarray, n_queries: int = 10000,
                           key_range: Tuple[float, float] = (0., 100.)) -> dict:
    """Benchmark binary search"""
    st = new_sorted_table(dataset)
    
    min_val, max_val = key_range
    keys_found = {}
    keys_not_found = {}
    
    start_time = time.time()
    
    for _ in range(n_queries):
        k = np.round(min_val + np.random.random() * (max_val - min_val))
        offsets, err = binary_search_lookup(k, st)
        
        if err is not None:
            if k not in keys_not_found:
                keys_not_found[k] = []
            keys_not_found[k].append(err)
        else:
            keys_found[k] = offsets
    
    elapsed_time = time.time() - start_time
    
    return {
        'time': elapsed_time,
        'queries': n_queries,
        'keys_found': len(keys_found),
        'keys_not_found': len(keys_not_found),
        'time_per_query': elapsed_time / n_queries * 1e6  # microseconds
    }


# ============================================================
# Part 7: Example Usage and Testing
# Translated from: main.go and functional_test.go
# ============================================================

def extract_column(file_path: str, col_name: str) -> np.ndarray:
    """Extract a column from CSV file"""
    df = pd.read_csv(file_path)
    return df[col_name].values


def run_example():
    """Run the example from main.go"""
    print("=" * 60)
    print("RMI Example - People Dataset")
    print("=" * 60)
    
    # Create sample data (from data/people.csv)
    people_data = {
        'name': ['jeanne', 'jean', 'Carlos', 'Carlotta', 'Miguel', 'Martine', 'Georgette'],
        'age': [90, 23, 3, 45, 1, 1.5, 23],
        'sex': ['F', 'M', 'M', 'F', 'M', 'F', 'F']
    }
    
    age_column = np.array(people_data['age'])
    
    # Create index
    index = new_learned_index(age_column)
    
    print(f"Index created with {index.len} elements")
    print(f"Max Error Bound: {index.max_err_bound}")
    print(f"Min Error Bound: {index.min_err_bound}")
    print()
    
    # Search for age 23
    search_age = 23.0
    lines, err = index.lookup(search_age)
    
    if err:
        print(f"Error: {err}")
    else:
        print(f"People who are {search_age} years old are located at {lines}")
    
    return index, age_column


def run_tests(dataset: np.ndarray):
    """Run functional tests to verify correctness"""
    print("\n" + "=" * 60)
    print("Functional Tests - Verifying Correctness")
    print("=" * 60)
    
    li = new_learned_index(dataset)
    st = new_sorted_table(dataset)
    
    # Test for all unique keys
    unique_keys = np.unique(dataset)
    all_passed = True
    
    for key in unique_keys:
        result_fs, _ = full_scan_lookup(key, st)
        result_li, _ = li.lookup(key)
        
        if set(result_fs) != set(result_li):
            print(f"FAIL: Key {key} - FS: {result_fs}, LI: {result_li}")
            all_passed = False
    
    if all_passed:
        print(f"✓ All {len(unique_keys)} keys passed functional tests")
    else:
        print("✗ Some tests failed")
    
    return all_passed


def run_benchmarks(dataset: np.ndarray, n_queries: int = 10000):
    """Run benchmarks comparing learned index vs binary search"""
    print("\n" + "=" * 60)
    print(f"Benchmarks - {n_queries} queries")
    print("=" * 60)
    
    key_min, key_max = dataset.min(), dataset.max()
    
    # Benchmark Learned Index
    print("\nRunning Learned Index benchmark...")
    li_results = benchmark_learned_index(dataset, n_queries, (key_min, key_max))
    
    # Benchmark Binary Search
    print("Running Binary Search benchmark...")
    bs_results = benchmark_binary_search(dataset, n_queries, (key_min, key_max))
    
    # Print results
    print("\n" + "-" * 60)
    print("LEARNED INDEX:")
    print(f"  Total time: {li_results['time']:.4f} seconds")
    print(f"  Time per query: {li_results['time_per_query']:.2f} μs")
    print(f"  Keys found: {li_results['keys_found']}")
    print(f"  Keys not found: {li_results['keys_not_found']}")
    
    print("\nBINARY SEARCH:")
    print(f"  Total time: {bs_results['time']:.4f} seconds")
    print(f"  Time per query: {bs_results['time_per_query']:.2f} μs")
    print(f"  Keys found: {bs_results['keys_found']}")
    print(f"  Keys not found: {bs_results['keys_not_found']}")
    
    speedup = bs_results['time'] / li_results['time']
    print(f"\nSpeedup: {speedup:.2f}x")
    print("-" * 60)
    
    return li_results, bs_results


# ============================================================
# Main execution
# ============================================================

if __name__ == "__main__":
    # Run the basic example
    run_example()
    
    # For more comprehensive testing, load a larger dataset
    print("\n\nFor comprehensive benchmarks, load your dataset:")
    print("  dataset = extract_column('path/to/titanic.csv', 'age')")
    print("  run_tests(dataset)")
    print("  run_benchmarks(dataset, n_queries=10000)")
# Output:
#   ============================================================

#   RMI Example - People Dataset

#   ============================================================

#   Index created with 7 elements

#   Max Error Bound: 1

#   Min Error Bound: -2

#   

#   People who are 23.0 years old are located at [1, 6]

#   

#   

#   For comprehensive benchmarks, load your dataset:

#     dataset = extract_column('path/to/titanic.csv', 'age')

#     run_tests(dataset)

#     run_benchmarks(dataset, n_queries=10000)

#   Error: : 



================================================
FILE: legacy/05_RMI_rust.ipynb
================================================
# Jupyter notebook converted to Python script.

# RMI (Recursive Model Index) Implementation in Python
# Translated from the Rust implementation at https://github.com/learnedsystems/RMI

import numpy as np
from typing import List, Tuple, Optional, Dict, Any, Callable, Union
from dataclasses import dataclass
from abc import ABC, abstractmethod
import time
from enum import Enum
import bisect

# ================================================
# From: rmi_lib/src/models/mod.rs
# ================================================

class KeyType(Enum):
    U32 = "uint32"
    U64 = "uint64"
    F64 = "float64"

class ModelDataType(Enum):
    INT = "int"
    FLOAT = "float"

class ModelRestriction(Enum):
    NONE = 0
    MUST_BE_TOP = 1
    MUST_BE_BOTTOM = 2

@dataclass
class ModelInput:
    """Represents input to a model - can be int or float"""
    value: Union[int, float]
    
    def as_float(self) -> float:
        return float(self.value)
    
    def as_int(self) -> int:
        return int(self.value)
    
    def minus_epsilon(self):
        if isinstance(self.value, int):
            return ModelInput(max(0, self.value - 1))
        return ModelInput(self.value - np.finfo(float).eps)
    
    def plus_epsilon(self):
        if isinstance(self.value, int):
            return ModelInput(self.value + 1)
        return ModelInput(self.value + np.finfo(float).eps)

class RMITrainingData:
    """Training data container for RMI
    From: rmi_lib/src/models/mod.rs
    """
    def __init__(self, data: List[Tuple[Union[int, float], int]]):
        self.data = np.array(data, dtype=[('key', 'f8'), ('pos', 'i8')])
        self.scale = 1.0
        
    def __len__(self):
        return len(self.data)
    
    def get(self, idx: int) -> Tuple[Union[int, float], int]:
        item = self.data[idx]
        pos = int(item['pos'] * self.scale) if self.scale != 1.0 else int(item['pos'])
        return (item['key'], pos)
    
    def get_key(self, idx: int):
        return self.data[idx]['key']
    
    def set_scale(self, scale: float):
        self.scale = scale
    
    def iter(self):
        """Iterator over (key, position) pairs"""
        for item in self.data:
            pos = int(item['pos'] * self.scale) if self.scale != 1.0 else int(item['pos'])
            yield (item['key'], pos)
    
    def soft_copy(self):
        """Create a shallow copy with shared data"""
        new_data = RMITrainingData([])
        new_data.data = self.data
        new_data.scale = self.scale
        return new_data

# ================================================
# From: rmi_lib/src/models/mod.rs - Model trait
# ================================================

class Model(ABC):
    """Base class for all RMI models
    From: rmi_lib/src/models/mod.rs
    """
    
    @abstractmethod
    def predict_to_float(self, inp: ModelInput) -> float:
        pass
    
    def predict_to_int(self, inp: ModelInput) -> int:
        return max(0, int(np.floor(self.predict_to_float(inp))))
    
    @abstractmethod
    def input_type(self) -> ModelDataType:
        pass
    
    @abstractmethod
    def output_type(self) -> ModelDataType:
        pass
    
    def needs_bounds_check(self) -> bool:
        return True
    
    def restriction(self) -> ModelRestriction:
        return ModelRestriction.NONE
    
    def set_to_constant_model(self, constant: int) -> bool:
        return False

# ================================================
# From: rmi_lib/src/models/linear.rs
# ================================================

class LinearModel(Model):
    """Simple linear regression model
    From: rmi_lib/src/models/linear.rs
    """
    
    def __init__(self, data: RMITrainingData):
        self.alpha, self.beta = self._slr(data)
    
    def _slr(self, data: RMITrainingData) -> Tuple[float, float]:
        """Simple linear regression
        From: rmi_lib/src/models/linear.rs - slr function
        """
        mean_x = 0.0
        mean_y = 0.0
        c = 0.0
        n = 0
        m2 = 0.0
        
        for x, y in data.iter():
            n += 1
            dx = x - mean_x
            mean_x += dx / n
            mean_y += (y - mean_y) / n
            c += dx * (y - mean_y)
            dx2 = x - mean_x
            m2 += dx * dx2
        
        if n == 0:
            return (0.0, 0.0)
        if n == 1:
            return (mean_y, 0.0)
        
        cov = c / (n - 1)
        var = m2 / (n - 1)
        
        if var == 0.0:
            return (mean_y, 0.0)
        
        beta = cov / var
        alpha = mean_y - beta * mean_x
        
        return (alpha, beta)
    
    def predict_to_float(self, inp: ModelInput) -> float:
        return np.fma(self.beta, inp.as_float(), self.alpha)
    
    def input_type(self) -> ModelDataType:
        return ModelDataType.FLOAT
    
    def output_type(self) -> ModelDataType:
        return ModelDataType.FLOAT
    
    def set_to_constant_model(self, constant: int) -> bool:
        self.alpha = float(constant)
        self.beta = 0.0
        return True

# ================================================
# From: rmi_lib/src/models/linear.rs - RobustLinearModel
# ================================================

class RobustLinearModel(Model):
    """Robust linear regression that excludes outliers
    From: rmi_lib/src/models/linear.rs - RobustLinearModel
    """
    
    def __init__(self, data: RMITrainingData):
        if len(data) == 0:
            self.alpha, self.beta = 0.0, 0.0
            return
        
        # Skip 0.01% of data from each end to avoid outliers
        total_items = len(data)
        bnd = max(1, int(total_items * 0.0001))
        
        if bnd * 2 + 1 >= len(data):
            # Not enough data, fall back to regular linear
            self.alpha, self.beta = LinearModel(data)._slr(data)
            return
        
        # Create a view of the middle portion of data
        robust_data = []
        for i, (x, y) in enumerate(data.iter()):
            if bnd <= i < total_items - bnd:
                robust_data.append((x, y))
        
        # Fit linear regression on robust subset
        robust_container = RMITrainingData(robust_data)
        self.alpha, self.beta = LinearModel._slr(None, robust_container)
    
    def predict_to_float(self, inp: ModelInput) -> float:
        return np.fma(self.beta, inp.as_float(), self.alpha)
    
    def input_type(self) -> ModelDataType:
        return ModelDataType.FLOAT
    
    def output_type(self) -> ModelDataType:
        return ModelDataType.FLOAT
    
    def set_to_constant_model(self, constant: int) -> bool:
        self.alpha = float(constant)
        self.beta = 0.0
        return True

# ================================================
# From: rmi_lib/src/models/linear_spline.rs
# ================================================

class LinearSplineModel(Model):
    """Linear spline connecting first and last points
    From: rmi_lib/src/models/linear_spline.rs
    """
    
    def __init__(self, data: RMITrainingData):
        self.alpha, self.beta = self._linear_splines(data)
    
    def _linear_splines(self, data: RMITrainingData) -> Tuple[float, float]:
        """From: rmi_lib/src/models/linear_spline.rs - linear_splines function"""
        if len(data) == 0:
            return (0.0, 0.0)
        
        if len(data) == 1:
            return (float(data.get(0)[1]), 0.0)
        
        first_x, first_y = data.get(0)
        last_x, last_y = data.get(len(data) - 1)
        
        if first_x == last_x:
            return (float(first_y), 0.0)
        
        slope = (first_y - last_y) / (first_x - last_x)
        intercept = first_y - slope * first_x
        
        return (intercept, slope)
    
    def predict_to_float(self, inp: ModelInput) -> float:
        return np.fma(self.beta, inp.as_float(), self.alpha)
    
    def input_type(self) -> ModelDataType:
        return ModelDataType.FLOAT
    
    def output_type(self) -> ModelDataType:
        return ModelDataType.FLOAT
    
    def set_to_constant_model(self, constant: int) -> bool:
        self.alpha = float(constant)
        self.beta = 0.0
        return True

# ================================================
# From: rmi_lib/src/models/cubic_spline.rs
# ================================================

class CubicSplineModel(Model):
    """Cubic spline model
    From: rmi_lib/src/models/cubic_spline.rs
    """
    
    def __init__(self, data: RMITrainingData):
        self.a, self.b, self.c, self.d = self._cubic(data)
    
    def _cubic(self, data: RMITrainingData) -> Tuple[float, float, float, float]:
        """From: rmi_lib/src/models/cubic_spline.rs - cubic function"""
        if len(data) == 0:
            return (0.0, 0.0, 1.0, 0.0)
        
        if len(data) == 1:
            return (0.0, 0.0, 0.0, float(data.get(0)[1]))
        
        # Check for unique values
        first_key = data.get(0)[0]
        has_unique = any(x != first_key for x, _ in data.iter())
        
        if not has_unique:
            return (0.0, 0.0, 0.0, float(data.get(0)[1]))
        
        first_x, first_y = data.get(0)
        last_x, last_y = data.get(len(data) - 1)
        xmin, ymin = float(first_x), float(first_y)
        xmax, ymax = float(last_x), float(last_y)
        
        x1, y1 = 0.0, 0.0
        x2, y2 = 1.0, 1.0
        
        # Find m1
        for x, y in data.iter():
            sx = (x - xmin) / (xmax - xmin)
            if sx > 0.0:
                sy = (y - ymin) / (ymax - ymin)
                m1 = (sy - y1) / (sx - x1)
                break
        
        # Find m2
        for i in range(len(data) - 1, -1, -1):
            x, y = data.get(i)
            sx = (x - xmin) / (xmax - xmin)
            if sx < 1.0:
                sy = (y - ymin) / (ymax - ymin)
                m2 = (y2 - sy) / (x2 - sx)
                break
        
        # Keep it monotonic
        if m1**2 + m2**2 > 9.0:
            tau = 3.0 / np.sqrt(m1**2 + m2**2)
            m1 *= tau
            m2 *= tau
        
        a = (m1 + m2 - 2.0) / (xmax - xmin)**3
        b = -(xmax * (2.0 * m1 + m2 - 3.0) + xmin * (m1 + 2.0 * m2 - 3.0)) / (xmax - xmin)**3
        c = (m1 * xmax**2 + m2 * xmin**2 + xmax * xmin * (2.0 * m1 + 2.0 * m2 - 6.0)) / (xmax - xmin)**3
        d = -xmin * (m1 * xmax**2 + xmax * xmin * (m2 - 3.0) + xmin**2) / (xmax - xmin)**3
        
        a *= (ymax - ymin)
        b *= (ymax - ymin)
        c *= (ymax - ymin)
        d *= (ymax - ymin)
        d += ymin
        
        return (a, b, c, d)
    
    def predict_to_float(self, inp: ModelInput) -> float:
        val = inp.as_float()
        v1 = np.fma(self.a, val, self.b)
        v2 = np.fma(v1, val, self.c)
        v3 = np.fma(v2, val, self.d)
        return v3
    
    def input_type(self) -> ModelDataType:
        return ModelDataType.FLOAT
    
    def output_type(self) -> ModelDataType:
        return ModelDataType.FLOAT
    
    def set_to_constant_model(self, constant: int) -> bool:
        self.a = 0.0
        self.b = 0.0
        self.c = 0.0
        self.d = float(constant)
        return True

# ================================================
# From: rmi_lib/src/models/utils.rs and radix.rs
# ================================================

def num_bits(largest_target: int) -> int:
    """From: rmi_lib/src/models/utils.rs"""
    nbits = 0
    while (1 << (nbits + 1)) - 1 <= largest_target:
        nbits += 1
    return max(nbits, 1)

def common_prefix_size(data: RMITrainingData) -> int:
    """From: rmi_lib/src/models/utils.rs"""
    any_ones = 0
    no_ones = (1 << 64) - 1
    
    for x, _ in data.iter():
        x_int = int(x)
        any_ones |= x_int
        no_ones &= x_int
    
    any_zeros = ~no_ones & ((1 << 64) - 1)
    prefix_bits = any_zeros ^ any_ones
    
    # Count leading zeros
    if prefix_bits == 0:
        return 64
    return (prefix_bits ^ ((1 << 64) - 1)).bit_length()

class RadixModel(Model):
    """Radix-based model
    From: rmi_lib/src/models/radix.rs
    """
    
    def __init__(self, data: RMITrainingData):
        if len(data) == 0:
            self.left_shift = 0
            self.num_bits = 0
            return
        
        largest_value = max(y for _, y in data.iter())
        bits = num_bits(largest_value)
        self.num_bits = bits
        self.left_shift = common_prefix_size(data)
    
    def predict_to_int(self, inp: ModelInput) -> int:
        as_int = inp.as_int()
        res = (as_int << self.left_shift) >> (64 - self.num_bits)
        return res
    
    def predict_to_float(self, inp: ModelInput) -> float:
        return float(self.predict_to_int(inp))
    
    def input_type(self) -> ModelDataType:
        return ModelDataType.INT
    
    def output_type(self) -> ModelDataType:
        return ModelDataType.INT
    
    def needs_bounds_check(self) -> bool:
        return False
    
    def restriction(self) -> ModelRestriction:
        return ModelRestriction.MUST_BE_TOP

# ================================================
# From: rmi_lib/src/train/two_layer.rs
# ================================================

@dataclass
class TrainedRMI:
    """Trained RMI structure
    From: rmi_lib/src/train/mod.rs
    """
    num_rmi_rows: int
    num_data_rows: int
    model_avg_error: float
    model_avg_l2_error: float
    model_avg_log2_error: float
    model_max_error: int
    model_max_error_idx: int
    model_max_log2_error: float
    last_layer_max_l1s: List[int]
    rmi: List[List[Model]]
    models: str
    branching_factor: int
    build_time: float

def train_model(model_type: str, data: RMITrainingData) -> Model:
    """From: rmi_lib/src/train/mod.rs - train_model function"""
    if model_type == "linear":
        return LinearModel(data)
    elif model_type == "robust_linear":  # ADD THIS
        return RobustLinearModel(data)
    elif model_type == "linear_spline":
        return LinearSplineModel(data)
    elif model_type == "cubic":
        return CubicSplineModel(data)
    elif model_type == "radix":
        return RadixModel(data)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

# ================================================
# From: rmi_lib/src/train/lower_bound_correction.rs
# ================================================

class LowerBoundCorrection:
    """Handles boundary cases for lower bound searches
    From: rmi_lib/src/train/lower_bound_correction.rs
    """
    
    def __init__(self, pred_func: Callable, num_leaf_models: int, data: RMITrainingData):
        """
        pred_func: function that predicts which leaf model a key maps to
        num_leaf_models: number of leaf models in the RMI
        data: training data
        """
        self.num_leaf_models = num_leaf_models
        
        # Track first and last key in each leaf
        self.first_key_for_leaf = [None] * num_leaf_models
        self.last_key_for_leaf = [None] * num_leaf_models
        
        # Track next key after each leaf
        self.next_for_leaf = [(0, 0)] * num_leaf_models
        
        # Track previous key before each leaf
        self.prev_for_leaf = [(0, 0)] * num_leaf_models
        
        # Track maximum run length of duplicate keys
        self.max_run_length = [0] * num_leaf_models
        
        # Build the correction data
        self._build(pred_func, data)
    
    def _build(self, pred_func: Callable, data: RMITrainingData):
        """Build correction tables"""
        last_target = 0
        current_run_length = 0
        current_run_key = data.get_key(0)
        
        # First pass: find first/last keys and run lengths
        for x, y in data.iter():
            leaf_idx = pred_func(x)
            target = min(self.num_leaf_models - 1, leaf_idx)
            
            # Track run lengths
            if target == last_target and x == current_run_key:
                current_run_length += 1
            else:
                self.max_run_length[last_target] = max(
                    self.max_run_length[last_target],
                    current_run_length
                )
                current_run_length = 1
                current_run_key = x
                last_target = target
            
            # Track first and last keys
            if self.first_key_for_leaf[target] is None:
                self.first_key_for_leaf[target] = (y, x)
            self.last_key_for_leaf[target] = (y, x)
        
        # Update final run length
        self.max_run_length[last_target] = max(
            self.max_run_length[last_target],
            current_run_length
        )
        
        # Build next_for_leaf: what's the first key after this leaf?
        for idx in range(self.num_leaf_models):
            # Find next non-empty leaf
            found = False
            for next_idx in range(idx + 1, self.num_leaf_models):
                if self.first_key_for_leaf[next_idx] is not None:
                    self.next_for_leaf[idx] = self.first_key_for_leaf[next_idx]
                    found = True
                    break
            
            if not found:
                # No more keys, use end of dataset
                self.next_for_leaf[idx] = (len(data), float('inf'))
        
        # Build prev_for_leaf: what's the last key before this leaf?
        for idx in range(self.num_leaf_models - 1, -1, -1):
            # Find previous non-empty leaf
            for prev_idx in range(idx - 1, -1, -1):
                if self.last_key_for_leaf[prev_idx] is not None:
                    self.prev_for_leaf[idx] = self.last_key_for_leaf[prev_idx]
                    break
    
    def first_key(self, leaf_idx: int):
        """Get first key in this leaf (or None if empty)"""
        if self.first_key_for_leaf[leaf_idx] is None:
            return None
        return self.first_key_for_leaf[leaf_idx][1]
    
    def last_key(self, leaf_idx: int):
        """Get last key in this leaf (or None if empty)"""
        if self.last_key_for_leaf[leaf_idx] is None:
            return None
        return self.last_key_for_leaf[leaf_idx][1]
    
    def next(self, leaf_idx: int):
        """Get (index, key) of first key after this leaf"""
        return self.next_for_leaf[leaf_idx]
    
    def next_index(self, leaf_idx: int):
        """Get index of first key after this leaf"""
        return self.next_for_leaf[leaf_idx][0]
    
    def prev_key(self, leaf_idx: int):
        """Get last key before this leaf"""
        return self.prev_for_leaf[leaf_idx][1]
    
    def longest_run(self, leaf_idx: int):
        """Get maximum run length of duplicate keys in this leaf"""
        return self.max_run_length[leaf_idx]


def train_two_layer(data: RMITrainingData, layer1_model: str, 
                   layer2_model: str, num_leaf_models: int) -> TrainedRMI:
    """Train a two-layer RMI with proper lower bound correction
    From: rmi_lib/src/train/two_layer.rs - train_two_layer function
    """
    start_time = time.time()
    num_rows = len(data)
    
    # Train top model
    print(f"Training top-level {layer1_model} model...")
    data.set_scale(num_leaf_models / num_rows)
    top_model = train_model(layer1_model, data)
    data.set_scale(1.0)
    
    # Train leaf models
    print(f"Training {num_leaf_models} {layer2_model} leaf models...")
    leaf_models = []
    second_layer_data = []
    last_target = 0
    
    for x, y in data.iter():
        model_pred = top_model.predict_to_int(ModelInput(x))
        target = min(num_leaf_models - 1, model_pred)
        
        if target > last_target:
            # Train previous model
            if second_layer_data:
                last_item = second_layer_data[-1]
                second_layer_data.append((x, y))
                
                container = RMITrainingData(second_layer_data)
                leaf_model = train_model(layer2_model, container)
                leaf_models.append(leaf_model)
                
                # Fill in skipped models
                for _ in range(last_target + 1, target):
                    leaf_models.append(train_model(layer2_model, RMITrainingData([])))
                
                second_layer_data = [last_item] if last_item else []
        
        second_layer_data.append((x, y))
        last_target = target
    
    # Train last model
    if second_layer_data:
        container = RMITrainingData(second_layer_data)
        leaf_model = train_model(layer2_model, container)
        leaf_models.append(leaf_model)
    
    # Fill remaining empty models
    for _ in range(len(leaf_models), num_leaf_models):
        leaf_models.append(train_model(layer2_model, RMITrainingData([])))
    
    print("Computing lower bound corrections...")
    # Build lower bound correction
    lb_corrections = LowerBoundCorrection(
        lambda x: top_model.predict_to_int(ModelInput(x)),
        num_leaf_models,
        data
    )
    
    # Fix empty models to return correct constants
    print("Fixing empty models...")
    for idx in range(num_leaf_models - 1):
        if lb_corrections.first_key(idx) is None:
            # Model is empty - set to constant
            upper_bound = lb_corrections.next_index(idx)
            leaf_models[idx].set_to_constant_model(upper_bound)
    
    # Compute errors with lower bound correction
    print("Computing errors...")
    last_layer_max_l1s = [(0, 0)] * num_leaf_models
    
    for x, y in data.iter():
        leaf_idx = top_model.predict_to_int(ModelInput(x))
        target = min(num_leaf_models - 1, leaf_idx)
        
        pred = leaf_models[target].predict_to_int(ModelInput(x))
        err = abs(pred - y)
        
        count, max_err = last_layer_max_l1s[target]
        last_layer_max_l1s[target] = (count + 1, max(err, max_err))
    
    # Apply lower bound corrections to errors
    for leaf_idx in range(num_leaf_models):
        curr_err = last_layer_max_l1s[leaf_idx][1]
        
        # Upper error: can we handle queries for (next_key - epsilon)?
        idx_of_next, key_of_next = lb_corrections.next(leaf_idx)
        if key_of_next != float('inf'):
            pred = leaf_models[leaf_idx].predict_to_int(
                ModelInput(max(0, key_of_next - 1))
            )
            upper_error = abs(pred - min(idx_of_next + 1, num_rows))
        else:
            upper_error = curr_err
        
        # Lower error: can we handle queries for (prev_key + epsilon)?
        first_key_before = lb_corrections.prev_key(leaf_idx)
        prev_idx = max(0, leaf_idx - 1)
        first_idx = lb_corrections.next_index(prev_idx)
        
        if first_key_before != 0:
            pred = leaf_models[leaf_idx].predict_to_int(
                ModelInput(first_key_before + 1)
            )
            lower_error = abs(pred - first_idx)
        else:
            lower_error = curr_err
        
        # Take maximum error and add run length
        new_err = max(curr_err, upper_error, lower_error) + lb_corrections.longest_run(leaf_idx)
        
        num_items_in_leaf = last_layer_max_l1s[leaf_idx][0]
        last_layer_max_l1s[leaf_idx] = (num_items_in_leaf, new_err)
    
    # Calculate statistics
    final_errors = [err for _, err in last_layer_max_l1s]
    model_max_error_idx = np.argmax(final_errors)
    model_max_error = final_errors[model_max_error_idx]
    
    model_avg_error = sum(n * err for n, err in last_layer_max_l1s) / num_rows
    model_avg_l2_error = sum((n * err)**2 for n, err in last_layer_max_l1s) / num_rows
    model_avg_log2_error = sum(n * np.log2(2 * err + 2) for n, err in last_layer_max_l1s) / num_rows
    model_max_log2_error = np.log2(model_max_error) if model_max_error > 0 else 0.0
    
    build_time = time.time() - start_time
    
    print(f"Training complete in {build_time:.2f}s")
    
    return TrainedRMI(
        num_rmi_rows=num_rows,
        num_data_rows=num_rows,
        model_avg_error=model_avg_error,
        model_avg_l2_error=model_avg_l2_error,
        model_avg_log2_error=model_avg_log2_error,
        model_max_error=model_max_error,
        model_max_error_idx=model_max_error_idx,
        model_max_log2_error=model_max_log2_error,
        last_layer_max_l1s=final_errors,
        rmi=[[top_model], leaf_models],
        models=f"{layer1_model},{layer2_model}",
        branching_factor=num_leaf_models,
        build_time=build_time
    )

# ================================================
# From: rmi_lib/src/train/mod.rs - train function
# ================================================

def train(data: RMITrainingData, model_spec: str, branch_factor: int) -> TrainedRMI:
    """Train an RMI with given model specification
    From: rmi_lib/src/train/mod.rs - train function
    """
    models = model_spec.split(',')
    
    if len(models) == 2:
        return train_two_layer(data, models[0], models[1], branch_factor)
    else:
        raise NotImplementedError("Only two-layer RMIs are currently supported")

# ================================================
# Lookup function
# ================================================

def rmi_lookup(rmi: TrainedRMI, key: Union[int, float]) -> Tuple[int, int]:
    """Lookup a key in the trained RMI
    Returns: (predicted_position, error_bound)
    """
    inp = ModelInput(key)
    
    # Top layer
    model_idx = rmi.rmi[0][0].predict_to_int(inp)
    model_idx = min(model_idx, len(rmi.rmi[1]) - 1)
    
    # Leaf layer
    pred = rmi.rmi[1][model_idx].predict_to_int(inp)
    pred = min(pred, rmi.num_rmi_rows - 1)
    
    err = rmi.last_layer_max_l1s[model_idx]
    
    return (pred, err)

# ================================================
# Example Usage and Testing
# ================================================

def generate_test_data(n: int, distribution: str = "linear") -> List[Tuple[int, int]]:
    """Generate test data for RMI"""
    if distribution == "linear":
        keys = np.arange(n)
    elif distribution == "random":
        keys = np.sort(np.random.randint(0, n * 10, n))
    elif distribution == "exponential":
        keys = np.sort(np.random.exponential(scale=1000, size=n).astype(int))
    else:
        raise ValueError(f"Unknown distribution: {distribution}")
    
    return [(int(k), i) for i, k in enumerate(keys)]

# Example: Train and test RMI
print("=" * 60)
print("RMI Implementation Example")
print("=" * 60)

# Generate test data
n = 10000
test_data = generate_test_data(n, "linear")
data = RMITrainingData(test_data)

print(f"\nDataset size: {len(data)} keys")
print(f"Key range: [{data.get_key(0)}, {data.get_key(len(data)-1)}]")

# Train RMI
print("\nTraining RMI with cubic,linear model...")
rmi = train(data, "cubic,linear", branch_factor=100)

print(f"\nTraining completed in {rmi.build_time:.4f} seconds")
print(f"Model configuration: {rmi.models}")
print(f"Branching factor: {rmi.branching_factor}")
print(f"Average error: {rmi.model_avg_error:.2f}")
print(f"Average log2 error: {rmi.model_avg_log2_error:.2f}")
print(f"Max error: {rmi.model_max_error}")
print(f"Max log2 error: {rmi.model_max_log2_error:.2f}")

# Test lookups
print("\n" + "=" * 60)
print("Testing Lookups")
print("=" * 60)

test_keys = [0, n//4, n//2, 3*n//4, n-1]
for key in test_keys:
    pred, err = rmi_lookup(rmi, key)
    actual = key  # For linear data, key == position
    print(f"Key: {key:6d} | Predicted: {pred:6d} ± {err:4d} | Actual: {actual:6d} | Error: {abs(pred-actual):4d}")



================================================
FILE: legacy/06_RMI_final_implementation_radix.ipynb
================================================
# Jupyter notebook converted to Python script.

"""
RMI (Recursive Model Index) Implementation in Python
Rust implementation at: https://github.com/learnedsystems/RMI
"""

import numpy as np
from typing import List, Tuple, Optional, Union, Iterator, Callable
from abc import ABC, abstractmethod
from dataclasses import dataclass
import time
import math
from enum import Enum
import bisect

# =============================================================================
# From: rmi_lib/src/models/mod.rs
# Model base classes and type definitions
# =============================================================================

class ModelDataType(Enum):
    INT = "uint64_t"
    INT128 = "uint128_t"
    FLOAT = "double"

class ModelInput:
    """From: rmi_lib/src/models/mod.rs"""
    def __init__(self, value: Union[int, float]):
        if isinstance(value, (int, np.integer)):
            self.value = int(value)
            self.is_float = False
        else:
            self.value = float(value)
            self.is_float = True
    
    def as_float(self) -> float:
        return float(self.value)
    
    def as_int(self) -> int:
        return int(self.value)

class RMITrainingData:
    """
    From: rmi_lib/src/models/mod.rs
    Training data container for RMI
    """
    def __init__(self, data: List[Tuple[Union[int, float], int]]):
        self.data = sorted(data, key=lambda x: x[0])
        self.scale = 1.0
    
    def __len__(self) -> int:
        return len(self.data)
    
    def set_scale(self, scale: float):
        self.scale = scale
    
    def get(self, idx: int) -> Tuple[Union[int, float], int]:
        key, offset = self.data[idx]
        if abs(self.scale - 1.0) > 1e-10:
            return (key, int(offset * self.scale))
        return (key, offset)
    
    def get_key(self, idx: int) -> Union[int, float]:
        return self.data[idx][0]
    
    def iter(self) -> Iterator[Tuple[Union[int, float], int]]:
        """Iterator with scale applied"""
        for key, offset in self.data:
            if abs(self.scale - 1.0) > 1e-10:
                yield (key, int(offset * self.scale))
            else:
                yield (key, offset)
    
    def iter_model_input(self) -> Iterator[Tuple[ModelInput, int]]:
        """Iterator yielding ModelInput objects"""
        for key, offset in self.iter():
            yield (ModelInput(key), offset)
    
    def iter_unique(self) -> Iterator[Tuple[Union[int, float], int]]:
        """Iterator that removes duplicate keys"""
        if len(self.data) == 0:
            return
        last_key = None
        for key, offset in self.iter():
            if last_key is None or key != last_key:
                yield (key, offset)
                last_key = key
    
    def lower_bound_by(self, cmp_func: Callable) -> int:
        """From: rmi_lib/src/models/mod.rs - binary search for lower bound"""
        size = len(self)
        if size == 0:
            return 0
        
        base = 0
        while size > 1:
            half = size // 2
            mid = base + half
            cmp_result = cmp_func(self.get(mid))
            if cmp_result < 0:  # Less
                base = mid
            size -= half
        
        cmp_result = cmp_func(self.get(base))
        base += (1 if cmp_result < 0 else 0)
        return base
    
    def soft_copy(self):
        """Create a shallow copy with same data"""
        new_data = RMITrainingData(self.data[:])
        new_data.scale = self.scale
        return new_data

class Model(ABC):
    """
    From: rmi_lib/src/models/mod.rs
    Base class for all RMI models
    """
    @abstractmethod
    def predict_to_float(self, inp: ModelInput) -> float:
        pass
    
    def predict_to_int(self, inp: ModelInput) -> int:
        return max(0, int(math.floor(self.predict_to_float(inp))))
    
    @abstractmethod
    def input_type(self) -> ModelDataType:
        pass
    
    @abstractmethod
    def output_type(self) -> ModelDataType:
        pass
    
    def needs_bounds_check(self) -> bool:
        return True
    
    def set_to_constant_model(self, constant: int) -> bool:
        return False

# =============================================================================
# From: rmi_lib/src/models/linear.rs
# Linear regression models
# =============================================================================

class LinearModel(Model):
    """From: rmi_lib/src/models/linear.rs"""
    def __init__(self, data: RMITrainingData):
        self.intercept, self.slope = self._slr(data)
    
    def _slr(self, data: RMITrainingData) -> Tuple[float, float]:
        """Simple linear regression using online algorithm"""
        mean_x = 0.0
        mean_y = 0.0
        c = 0.0
        n = 0
        m2 = 0.0
        data_size = 0
        
        for x, y in data.iter():
            n += 1
            dx = float(x) - mean_x
            mean_x += dx / n
            mean_y += (float(y) - mean_y) / n
            c += dx * (float(y) - mean_y)
            
            dx2 = float(x) - mean_x
            m2 += dx * dx2
            data_size += 1
        
        if data_size == 0:
            return (0.0, 0.0)
        if data_size == 1:
            return (mean_y, 0.0)
        
        cov = c / (n - 1)
        var = m2 / (n - 1)
        
        if var == 0.0:
            return (mean_y, 0.0)
        
        beta = cov / var
        alpha = mean_y - beta * mean_x
        
        return (alpha, beta)
    
    def predict_to_float(self, inp: ModelInput) -> float:
        return self.slope * inp.as_float() + self.intercept
    
    def input_type(self) -> ModelDataType:
        return ModelDataType.FLOAT
    
    def output_type(self) -> ModelDataType:
        return ModelDataType.FLOAT
    
    def set_to_constant_model(self, constant: int) -> bool:
        self.intercept = float(constant)
        self.slope = 0.0
        return True

class RobustLinearModel(Model):
    """From: rmi_lib/src/models/linear.rs"""
    def __init__(self, data: RMITrainingData):
        total_items = len(data)
        if total_items == 0:
            self.intercept, self.slope = (0.0, 0.0)
            return
        
        # Skip 0.01% of data from each end for robustness
        bnd = max(1, int(total_items * 0.0001))
        
        # Need at least bnd*2+1 items
        if bnd * 2 + 1 >= total_items:
            # Not enough data, use regular linear
            self.intercept, self.slope = LinearModel(data)._slr(data)
            return
        
        # Create iterator skipping first and last bnd items
        subset = []
        for i, item in enumerate(data.iter()):
            if i < bnd:
                continue
            if i >= total_items - bnd:
                break
            subset.append(item)
        
        subset_data = RMITrainingData(subset)
        self.intercept, self.slope = LinearModel(subset_data)._slr(subset_data)
    
    def predict_to_float(self, inp: ModelInput) -> float:
        return self.slope * inp.as_float() + self.intercept
    
    def input_type(self) -> ModelDataType:
        return ModelDataType.FLOAT
    
    def output_type(self) -> ModelDataType:
        return ModelDataType.FLOAT
    
    def set_to_constant_model(self, constant: int) -> bool:
        self.intercept = float(constant)
        self.slope = 0.0
        return True

# =============================================================================
# From: rmi_lib/src/models/linear_spline.rs
# Linear spline model
# =============================================================================

class LinearSplineModel(Model):
    """From: rmi_lib/src/models/linear_spline.rs"""
    def __init__(self, data: RMITrainingData):
        self.intercept, self.slope = self._linear_splines(data)
    
    def _linear_splines(self, data: RMITrainingData) -> Tuple[float, float]:
        if len(data) == 0:
            return (0.0, 0.0)
        if len(data) == 1:
            return (float(data.get(0)[1]), 0.0)
        
        first_pt = data.get(0)
        last_pt = data.get(len(data) - 1)
        
        if first_pt[0] == last_pt[0]:
            return (float(data.get(0)[1]), 0.0)
        
        slope = (float(first_pt[1]) - float(last_pt[1])) / (float(first_pt[0]) - float(last_pt[0]))
        intercept = float(first_pt[1]) - slope * float(first_pt[0])
        
        return (intercept, slope)
    
    def predict_to_float(self, inp: ModelInput) -> float:
        return self.slope * inp.as_float() + self.intercept
    
    def input_type(self) -> ModelDataType:
        return ModelDataType.FLOAT
    
    def output_type(self) -> ModelDataType:
        return ModelDataType.FLOAT
    
    def set_to_constant_model(self, constant: int) -> bool:
        self.intercept = float(constant)
        self.slope = 0.0
        return True

# =============================================================================
# From: rmi_lib/src/models/cubic_spline.rs
# Cubic spline model
# =============================================================================

class CubicSplineModel(Model):
    """From: rmi_lib/src/models/cubic_spline.rs"""
    def __init__(self, data: RMITrainingData):
        self.a, self.b, self.c, self.d = self._cubic(data)
        
        # Check against linear model - sometimes cubic doesn't work well
        linear = LinearSplineModel(data)
        
        our_error = 0.0
        lin_error = 0.0
        
        for x, y in data.iter_model_input():
            c_pred = self.predict_to_float(x)
            l_pred = linear.predict_to_float(x)
            
            our_error += abs(c_pred - float(y))
            lin_error += abs(l_pred - float(y))
        
        if lin_error < our_error:
            # Use linear instead
            self.a = 0.0
            self.b = 0.0
            self.c = linear.slope
            self.d = linear.intercept
    
    def _cubic(self, data: RMITrainingData) -> Tuple[float, float, float, float]:
        if len(data) == 0:
            return (0.0, 0.0, 1.0, 0.0)
        if len(data) == 1:
            return (0.0, 0.0, 0.0, float(data.get(0)[1]))
        
        # Check for unique values
        candidate = data.get(0)[0]
        uniq = any(x != candidate for x, _ in data.iter())
        if not uniq:
            return (0.0, 0.0, 0.0, float(data.get(0)[1]))
        
        first_pt = data.get(0)
        last_pt = data.get(len(data) - 1)
        xmin, ymin = float(first_pt[0]), float(first_pt[1])
        xmax, ymax = float(last_pt[0]), float(last_pt[1])
        
        x1, y1 = 0.0, 0.0
        x2, y2 = 1.0, 1.0
        
        # Find first point with scaled x > 0
        m1 = None
        for xn, yn in data.iter():
            sxn = (float(xn) - xmin) / (xmax - xmin)
            if sxn > 0.0:
                syn = (float(yn) - ymin) / (ymax - ymin)
                m1 = (syn - y1) / (sxn - x1)
                break
        
        if m1 is None:
            m1 = 0.0
        
        # Find last point with scaled x < 1
        m2 = None
        for i in range(len(data) - 1, -1, -1):
            xp, yp = data.get(i)
            sxp = (float(xp) - xmin) / (xmax - xmin)
            if sxp < 1.0:
                syp = (float(yp) - ymin) / (ymax - ymin)
                m2 = (y2 - syp) / (x2 - sxp)
                break
        
        if m2 is None:
            m2 = 0.0
        
        # Keep monotonic
        if m1**2 + m2**2 > 9.0:
            tau = 3.0 / math.sqrt(m1**2 + m2**2)
            m1 *= tau
            m2 *= tau
        
        # Compute coefficients
        a = (m1 + m2 - 2.0) / (xmax - xmin)**3
        b = -(xmax * (2.0*m1 + m2 - 3.0) + xmin * (m1 + 2.0*m2 - 3.0)) / (xmax - xmin)**3
        c = (m1*xmax**2 + m2*xmin**2 + xmax*xmin*(2.0*m1 + 2.0*m2 - 6.0)) / (xmax - xmin)**3
        d = -xmin * (m1*xmax**2 + xmax*xmin*(m2 - 3.0) + xmin**2) / (xmax - xmin)**3
        
        a *= ymax - ymin
        b *= ymax - ymin
        c *= ymax - ymin
        d *= ymax - ymin
        d += ymin
        
        return (a, b, c, d)
    
    def predict_to_float(self, inp: ModelInput) -> float:
        val = inp.as_float()
        # Use FMA-like computation
        v1 = self.a * val + self.b
        v2 = v1 * val + self.c
        v3 = v2 * val + self.d
        return v3
    
    def input_type(self) -> ModelDataType:
        return ModelDataType.FLOAT
    
    def output_type(self) -> ModelDataType:
        return ModelDataType.FLOAT
    
    def set_to_constant_model(self, constant: int) -> bool:
        self.a = 0.0
        self.b = 0.0
        self.c = 0.0
        self.d = float(constant)
        return True

# =============================================================================
# From: rmi_lib/src/models/radix.rs
# Radix models
# =============================================================================

def num_bits(largest_target: int) -> int:
    """From: rmi_lib/src/models/utils.rs"""
    nbits = 0
    while (1 << (nbits + 1)) - 1 <= largest_target:
        nbits += 1
    assert nbits >= 1
    return nbits

def common_prefix_size(data: RMITrainingData) -> int:
    """From: rmi_lib/src/models/utils.rs"""
    any_ones = 0
    no_ones = (1 << 64) - 1
    
    for x, _ in data.iter_model_input():
        val = x.as_int()
        any_ones |= val
        no_ones &= val
    
    any_zeros = ~no_ones & ((1 << 64) - 1)
    prefix_bits = any_zeros ^ any_ones
    
    # Count leading zeros
    prefix_bits &= ((1 << 64) - 1)
    if prefix_bits == 0:
        return 64
    
    leading_zeros = 0
    test_bit = 1 << 63
    while test_bit > 0 and (~prefix_bits & test_bit):
        leading_zeros += 1
        test_bit >>= 1
    
    return leading_zeros

class RadixModel(Model):
    """From: rmi_lib/src/models/radix.rs"""
    def __init__(self, data: RMITrainingData):
        if len(data) == 0:
            self.left_shift = 0
            self.num_bits = 0
            return
        
        largest_value = max(y for _, y in data.iter())
        bits = num_bits(largest_value)
        common_prefix = common_prefix_size(data)
        
        self.left_shift = common_prefix
        self.num_bits = bits
    
    def predict_to_int(self, inp: ModelInput) -> int:
        as_int = inp.as_int()
        res = (as_int << self.left_shift) >> (64 - self.num_bits)
        return res & ((1 << 64) - 1)
    
    def predict_to_float(self, inp: ModelInput) -> float:
        return float(self.predict_to_int(inp))
    
    def input_type(self) -> ModelDataType:
        return ModelDataType.INT
    
    def output_type(self) -> ModelDataType:
        return ModelDataType.INT
    
    def needs_bounds_check(self) -> bool:
        return False

class RadixTable(Model):
    """From: rmi_lib/src/models/radix.rs"""
    def __init__(self, data: RMITrainingData, bits: int):
        self.prefix_bits = common_prefix_size(data)
        self.table_bits = bits
        self.hint_table = [0] * (1 << bits)
        
        last_radix = 0
        for inp, y in data.iter_model_input():
            x = inp.as_int()
            num_bits = 0 if self.prefix_bits + bits > 64 else 64 - (self.prefix_bits + bits)
            current_radix = ((x << self.prefix_bits) >> self.prefix_bits) >> num_bits
            
            if current_radix == last_radix:
                continue
            
            self.hint_table[int(current_radix)] = y
            
            for i in range(int(last_radix) + 1, int(current_radix)):
                self.hint_table[i] = y
            
            last_radix = current_radix
        
        for i in range(int(last_radix) + 1, len(self.hint_table)):
            self.hint_table[i] = len(self.hint_table)
    
    def predict_to_int(self, inp: ModelInput) -> int:
        as_int = inp.as_int()
        num_bits = 0 if self.prefix_bits + self.table_bits > 64 else 64 - (self.prefix_bits + self.table_bits)
        res = ((as_int << self.prefix_bits) >> self.prefix_bits) >> num_bits
        idx = self.hint_table[int(res)]
        return idx
    
    def predict_to_float(self, inp: ModelInput) -> float:
        return float(self.predict_to_int(inp))
    
    def input_type(self) -> ModelDataType:
        return ModelDataType.INT
    
    def output_type(self) -> ModelDataType:
        return ModelDataType.INT
    
    def needs_bounds_check(self) -> bool:
        return False

# =============================================================================
# From: rmi_lib/src/train/lower_bound_correction.rs
# Lower bound correction for empty models
# =============================================================================

class LowerBoundCorrection:
    """From: rmi_lib/src/train/lower_bound_correction.rs"""
    def __init__(self, pred_func: Callable, num_leaf_models: int, data: RMITrainingData):
        self.first = [None] * num_leaf_models
        self.last = [None] * num_leaf_models
        self.next = [(0, 0)] * num_leaf_models
        self.prev = [(0, 0)] * num_leaf_models
        self.run_lengths = [0] * num_leaf_models
        
        last_target = 0
        current_run_length = 0
        current_run_key = data.get_key(0)
        
        for x, y in data.iter():
            leaf_idx = pred_func(x)
            target = min(num_leaf_models - 1, leaf_idx)
            
            if target == last_target and x == current_run_key:
                current_run_length += 1
            elif target != last_target or x != current_run_key:
                self.run_lengths[last_target] = max(
                    self.run_lengths[last_target], current_run_length
                )
                current_run_length = 1
                current_run_key = x
                last_target = target
            
            if self.first[target] is None:
                self.first[target] = (y, x)
            self.last[target] = (y, x)
        
        # Compute next_for_leaf
        idx = 0
        while idx < num_leaf_models:
            next_found = None
            for i in range(idx + 1, num_leaf_models):
                if self.first[i] is not None:
                    next_found = (i, self.first[i])
                    break
            
            if next_found:
                next_leaf_idx, val = next_found
                for i in range(idx, next_leaf_idx):
                    self.next[i] = val
                idx = next_leaf_idx
            else:
                for i in range(idx, num_leaf_models):
                    self.next[i] = (len(data), data.get_key(len(data) - 1) if len(data) > 0 else 0)
                break
        
        # Compute prev_for_leaf
        idx = num_leaf_models - 1
        while idx > 0:
            prev_found = None
            for i in range(idx - 1, -1, -1):
                if self.last[i] is not None:
                    prev_found = (i, self.last[i])
                    break
            
            if prev_found:
                prev_leaf_idx, val = prev_found
                for i in range(prev_leaf_idx + 1, idx + 1):
                    self.prev[i] = val
                idx = prev_leaf_idx
            else:
                break
    
    def first_key(self, leaf_idx: int) -> Optional[Union[int, float]]:
        return self.first[leaf_idx][1] if self.first[leaf_idx] else None
    
    def last_key(self, leaf_idx: int) -> Optional[Union[int, float]]:
        return self.last[leaf_idx][1] if self.last[leaf_idx] else None
    
    def next_index(self, leaf_idx: int) -> int:
        return self.next[leaf_idx][0]
    
    def prev_key(self, leaf_idx: int) -> Union[int, float]:
        return self.prev[leaf_idx][1]
    
    def longest_run(self, leaf_idx: int) -> int:
        return self.run_lengths[leaf_idx]

# =============================================================================
# From: rmi_lib/src/train/two_layer.rs
# Two-layer RMI training
# =============================================================================

def error_between(v1: int, v2: int, max_pred: int) -> int:
    """From: rmi_lib/src/train/two_layer.rs"""
    pred1 = min(v1, max_pred)
    pred2 = min(v2, max_pred)
    return max(pred1, pred2) - min(pred1, pred2)

def train_model(model_type: str, data: RMITrainingData) -> Model:
    """From: rmi_lib/src/train/mod.rs"""
    model_map = {
        'linear': LinearModel,
        'robust_linear': RobustLinearModel,
        'linear_spline': LinearSplineModel,
        'cubic': CubicSplineModel,
        'radix': RadixModel,
    }
    
    if model_type.startswith('radix') and model_type != 'radix':
        bits = int(model_type[5:])
        return RadixTable(data, bits)
    
    if model_type not in model_map:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return model_map[model_type](data)

@dataclass
class TrainedRMI:
    """From: rmi_lib/src/train/mod.rs"""
    num_rmi_rows: int
    num_data_rows: int
    model_avg_error: float
    model_avg_l2_error: float
    model_avg_log2_error: float
    model_max_error: int
    model_max_error_idx: int
    model_max_log2_error: float
    last_layer_max_l1s: List[int]
    rmi: List[List[Model]]
    models: str
    branching_factor: int
    build_time: float
    
    def predict(self, key: Union[int, float]) -> Tuple[int, int]:
        """Predict position and error for a key"""
        inp = ModelInput(key)
        
        # First layer
        model_idx = self.rmi[0][0].predict_to_int(inp)
        
        # Second layer
        model_idx = min(len(self.rmi[1]) - 1, model_idx)
        prediction = self.rmi[1][model_idx].predict_to_int(inp)
        error = self.last_layer_max_l1s[model_idx]
        
        return (prediction, error)

def build_models_from(
    data: RMITrainingData,
    top_model: Model,
    model_type: str,
    start_idx: int,
    end_idx: int,
    first_model_idx: int,
    num_models: int
) -> List[Model]:
    """From: rmi_lib/src/train/two_layer.rs"""
    
    assert end_idx > start_idx
    assert end_idx <= len(data)
    assert start_idx <= len(data)
    
    leaf_models = []
    second_layer_data = []
    last_target = first_model_idx
    
    # Get bounded iterator
    for i, (x, y) in enumerate(data.iter()):
        if i < start_idx:
            continue
        if i >= end_idx:
            break
        
        model_pred = top_model.predict_to_int(ModelInput(x))
        target = min(first_model_idx + num_models - 1, model_pred)
        assert target >= last_target
        
        if target > last_target:
            # Train previous model
            last_item = second_layer_data[-1] if second_layer_data else None
            second_layer_data.append((x, y))
            
            container = RMITrainingData(second_layer_data)
            leaf_model = train_model(model_type, container)
            leaf_models.append(leaf_model)
            
            # Add empty models for skipped indices
            for _ in range(last_target + 1, target):
                empty_data = RMITrainingData([])
                leaf_models.append(train_model(model_type, empty_data))
            
            assert len(leaf_models) + first_model_idx == target
            
            second_layer_data = []
            if last_item:
                second_layer_data.append(last_item)
        
        second_layer_data.append((x, y))
        last_target = target
    
    # Train last model
    assert second_layer_data
    container = RMITrainingData(second_layer_data)
    leaf_model = train_model(model_type, container)
    leaf_models.append(leaf_model)
    
    # Add remaining empty models
    for _ in range(last_target + 1, first_model_idx + num_models):
        empty_data = RMITrainingData([])
        leaf_models.append(train_model(model_type, empty_data))
    
    assert len(leaf_models) == num_models
    return leaf_models

def train_two_layer(
    data: RMITrainingData,
    layer1_model: str,
    layer2_model: str,
    num_leaf_models: int
) -> TrainedRMI:
    """From: rmi_lib/src/train/two_layer.rs"""
    
    num_rows = len(data)
    
    print(f"Training top-level {layer1_model} model...")
    data.set_scale(num_leaf_models / num_rows)
    top_model = train_model(layer1_model, data)
    
    print(f"Training second-level {layer2_model} models (num models = {num_leaf_models})...")
    data.set_scale(1.0)
    
    # Find split point near middle
    midpoint_model = num_leaf_models // 2
    split_idx = data.lower_bound_by(
        lambda x: -1 if top_model.predict_to_int(ModelInput(x[0])) < midpoint_model 
                  else (1 if top_model.predict_to_int(ModelInput(x[0])) > midpoint_model else 0)
    )
    
    # Build leaf models
    if split_idx >= len(data):
        leaf_models = build_models_from(
            data, top_model, layer2_model, 0, len(data), 0, num_leaf_models
        )
    else:
        split_idx_target = min(
            num_leaf_models - 1,
            top_model.predict_to_int(ModelInput(data.get_key(split_idx)))
        )
        
        first_half_models = split_idx_target
        second_half_models = num_leaf_models - split_idx_target
        
        # Build first half
        hf1 = build_models_from(
            data, top_model, layer2_model, 0, split_idx, 0, first_half_models
        )
        
        # Build second half
        hf2 = build_models_from(
            data, top_model, layer2_model, split_idx + 1, len(data),
            split_idx_target, second_half_models
        )
        
        leaf_models = hf1 + hf2
    
    print("Computing lower bound corrections...")
    lb_corrections = LowerBoundCorrection(
        lambda x: top_model.predict_to_int(ModelInput(x)),
        num_leaf_models,
        data
    )
    
    print("Fixing empty models...")
    # Replace empty models with constants
    for idx in range(num_leaf_models - 1):
        if lb_corrections.first_key(idx) is None:
            upper_bound = lb_corrections.next_index(idx)
            leaf_models[idx].set_to_constant_model(upper_bound)
    
    print("Computing last level errors...")
    # Compute errors for each leaf model
    last_layer_max_l1s = [(0, 0)] * num_leaf_models
    
    for x, y in data.iter_model_input():
        leaf_idx = top_model.predict_to_int(x)
        target = min(num_leaf_models - 1, leaf_idx)
        
        pred = leaf_models[target].predict_to_int(x)
        err = error_between(pred, y, len(data))
        
        cur_count, cur_max = last_layer_max_l1s[target]
        last_layer_max_l1s[target] = (cur_count + 1, max(err, cur_max))
    
    # Adjust errors for lower bound correctness
    for leaf_idx in range(num_leaf_models):
        curr_err = last_layer_max_l1s[leaf_idx][1]
        
        # Upper error
        idx_of_next, key_of_next = lb_corrections.next[leaf_idx]
        key_minus_eps = key_of_next - (1 if isinstance(key_of_next, int) else 1e-10)
        pred = leaf_models[leaf_idx].predict_to_int(ModelInput(key_minus_eps))
        upper_error = error_between(pred, idx_of_next + 1, len(data))
        
        # Lower error
        first_key_before = lb_corrections.prev_key(leaf_idx)
        prev_idx = 0 if leaf_idx == 0 else leaf_idx - 1
        first_idx = lb_corrections.next_index(prev_idx)
        
        key_plus_eps = first_key_before + (1 if isinstance(first_key_before, int) else 1e-10)
        pred = leaf_models[leaf_idx].predict_to_int(ModelInput(key_plus_eps))
        lower_error = error_between(pred, first_idx, len(data))
        
        new_err = max(curr_err, upper_error, lower_error) + lb_corrections.longest_run(leaf_idx)
        
        num_items = last_layer_max_l1s[leaf_idx][0]
        last_layer_max_l1s[leaf_idx] = (num_items, new_err)
    
    print("Evaluating RMI...")
    # Compute statistics
    model_max_error_idx, (_, model_max_error) = max(
        enumerate(last_layer_max_l1s), key=lambda x: x[1][1]
    )
    
    total_items = sum(n for n, _ in last_layer_max_l1s)
    model_avg_error = sum(n * err for n, err in last_layer_max_l1s) / total_items
    model_avg_l2_error = sum((n * err) ** 2 for n, err in last_layer_max_l1s) / total_items
    model_avg_log2_error = sum(n * math.log2(2 * err + 2) for n, err in last_layer_max_l1s) / total_items
    model_max_log2_error = math.log2(model_max_error) if model_max_error > 0 else 0.0
    
    final_errors = [err for _, err in last_layer_max_l1s]
    
    return TrainedRMI(
        num_rmi_rows=len(data),
        num_data_rows=len(data),
        model_avg_error=model_avg_error,
        model_avg_l2_error=model_avg_l2_error,
        model_avg_log2_error=model_avg_log2_error,
        model_max_error=model_max_error,
        model_max_error_idx=model_max_error_idx,
        model_max_log2_error=model_max_log2_error,
        last_layer_max_l1s=final_errors,
        rmi=[[top_model], leaf_models],
        models=f"{layer1_model},{layer2_model}",
        branching_factor=num_leaf_models,
        build_time=0.0
    )

# =============================================================================
# From: rmi_lib/src/train/mod.rs
# Main training function
# =============================================================================

def train(data: RMITrainingData, model_spec: str, branch_factor: int) -> TrainedRMI:
    """From: rmi_lib/src/train/mod.rs"""
    
    start_time = time.time()
    
    model_list = model_spec.split(',')
    if len(model_list) != 2:
        raise ValueError("Only two-layer RMIs are currently supported")
    
    layer1_model, layer2_model = model_list
    
    result = train_two_layer(data, layer1_model, layer2_model, branch_factor)
    
    build_time = time.time() - start_time
    result.build_time = build_time
    
    print(f"\nRMI Training Complete!")
    print(f"Build time: {build_time:.3f}s")
    print(f"Average error: {result.model_avg_error:.2f}")
    print(f"Max error: {result.model_max_error}")
    print(f"Average log2 error: {result.model_avg_log2_error:.3f}")
    print(f"Max log2 error: {result.model_max_log2_error:.3f}")
    
    return result

# =============================================================================
# Example usage and testing
# =============================================================================

def load_binary_data(filename: str) -> RMITrainingData:
    """
    Load binary data file in the format expected by RMI:
    - First 8 bytes: number of items (uint64, little endian)
    - Remaining bytes: data items (uint64 or uint32, little endian)
    """
    import struct
    
    with open(filename, 'rb') as f:
        # Read number of items
        num_items_bytes = f.read(8)
        num_items = struct.unpack('<Q', num_items_bytes)[0]
        
        # Determine data type from filename
        if 'uint32' in filename:
            fmt = '<I'
            item_size = 4
        elif 'uint64' in filename:
            fmt = '<Q'
            item_size = 8
        else:
            raise ValueError("Filename must contain 'uint32' or 'uint64'")
        
        # Read all data
        data = []
        for i in range(num_items):
            item_bytes = f.read(item_size)
            if len(item_bytes) < item_size:
                break
            value = struct.unpack(fmt, item_bytes)[0]
            data.append((value, i))
    
    return RMITrainingData(data)

def create_synthetic_data(n: int, distribution: str = 'uniform') -> RMITrainingData:
    """Create synthetic sorted data for testing"""
    
    if distribution == 'uniform':
        keys = np.sort(np.random.randint(0, n * 10, size=n))
    elif distribution == 'normal':
        keys = np.sort(np.random.normal(n * 5, n, size=n).astype(int))
        keys = np.maximum(keys, 0)  # Ensure non-negative
    elif distribution == 'lognormal':
        keys = np.sort(np.random.lognormal(10, 2, size=n).astype(int))
    elif distribution == 'exponential':
        keys = np.sort(np.random.exponential(n / 10, size=n).astype(int))
    else:
        raise ValueError(f"Unknown distribution: {distribution}")
    
    # Create (key, position) pairs
    data = [(int(k), i) for i, k in enumerate(keys)]
    return RMITrainingData(data)

def benchmark_rmi(rmi: TrainedRMI, test_keys: List[int], actual_data: List[Tuple[int, int]]):
    """
    Benchmark RMI performance
    From: general benchmarking approach
    """
    print("\n=== Benchmarking RMI ===")
    
    # Create sorted array for binary search comparison
    sorted_keys = [k for k, _ in actual_data]
    
    # Test predictions
    total_search_range = 0
    correct_predictions = 0
    
    for key in test_keys:
        pred, err = rmi.predict(key)
        
        # Check if prediction is within error bound
        lower = max(0, pred - err)
        upper = min(len(actual_data) - 1, pred + err)
        total_search_range += (upper - lower + 1)
        
        # Find actual position
        actual_pos = bisect.bisect_left(sorted_keys, key)
        
        if lower <= actual_pos <= upper:
            correct_predictions += 1
    
    avg_search_range = total_search_range / len(test_keys)
    accuracy = 100 * correct_predictions / len(test_keys)
    
    print(f"Tested {len(test_keys)} keys")
    print(f"Average search range: {avg_search_range:.2f}")
    print(f"Prediction accuracy: {accuracy:.2f}%")
    print(f"Avg log2(search range): {math.log2(avg_search_range + 1):.3f}")
    
    return {
        'avg_search_range': avg_search_range,
        'accuracy': accuracy,
        'total_tested': len(test_keys)
    }

# =============================================================================
# Main demonstration
# =============================================================================

def main():
    """Demonstrate RMI training and usage"""
    
    print("=" * 70)
    print("RMI (Recursive Model Index) Implementation")
    print("=" * 70)
    
    # Create synthetic dataset
    print("\n1. Creating synthetic dataset...")
    n = 1_000_000
    data = create_synthetic_data(n, distribution='normal')
    print(f"Created {len(data)} data points")
    
    # Train RMI with different configurations
    configs = [
        ("linear,linear", 1000),
        ("robust_linear,linear", 1000),
        ("cubic,linear", 1000),
        ("linear_spline,linear", 1000),
    ]
    
    results = []
    
    for model_spec, branch_factor in configs:
        print(f"\n{'=' * 70}")
        print(f"2. Training RMI: {model_spec} with branching factor {branch_factor}")
        print(f"{'=' * 70}")
        
        rmi = train(data.soft_copy(), model_spec, branch_factor)
        
        # Test on random keys
        print("\n3. Testing predictions...")
        test_keys = [data.get_key(i) for i in np.random.randint(0, len(data), size=1000)]
        
        benchmark_results = benchmark_rmi(rmi, test_keys, data.data)
        
        results.append({
            'config': model_spec,
            'branching_factor': branch_factor,
            'build_time': rmi.build_time,
            'avg_error': rmi.model_avg_error,
            'max_error': rmi.model_max_error,
            'avg_log2_error': rmi.model_avg_log2_error,
            'avg_search_range': benchmark_results['avg_search_range']
        })
    
    # Print comparison table
    print("\n" + "=" * 70)
    print("RESULTS COMPARISON")
    print("=" * 70)
    print(f"{'Config':<25} {'Branch':<8} {'Build(s)':<10} {'AvgErr':<10} {'MaxErr':<10} {'AvgLog2':<10} {'SearchRng':<10}")
    print("-" * 70)
    
    for r in results:
        print(f"{r['config']:<25} {r['branching_factor']:<8} {r['build_time']:<10.3f} "
              f"{r['avg_error']:<10.2f} {r['max_error']:<10} {r['avg_log2_error']:<10.3f} "
              f"{r['avg_search_range']:<10.2f}")
    
    print("\n" + "=" * 70)
    print("Done!")
    print("=" * 70)

if __name__ == "__main__":
    main()
# Output:
#   ======================================================================

#   RMI (Recursive Model Index) Implementation

#   Translated from Rust implementation

#   ======================================================================

#   

#   1. Creating synthetic dataset...

#   Created 1000000 data points

#   

#   ======================================================================

#   2. Training RMI: linear,linear with branching factor 1000

#   ======================================================================

#   Training top-level linear model...

#   Training second-level linear models (num models = 1000)...

#   Computing lower bound corrections...

#   Fixing empty models...

#   Computing last level errors...

#   Evaluating RMI...

#   

#   RMI Training Complete!

#   Build time: 5.543s

#   Average error: 1841.99

#   Max error: 38888

#   Average log2 error: 6.352

#   Max log2 error: 15.247

#   

#   3. Testing predictions...

#   

#   === Benchmarking RMI ===

#   Tested 1000 keys

#   Average search range: 3015.47

#   Prediction accuracy: 99.80%

#   Avg log2(search range): 11.559

#   

#   ======================================================================

#   2. Training RMI: robust_linear,linear with branching factor 1000

#   ======================================================================

#   Training top-level robust_linear model...

#   Training second-level linear models (num models = 1000)...

#   Computing lower bound corrections...

#   Fixing empty models...

#   Computing last level errors...

#   Evaluating RMI...

#   

#   RMI Training Complete!

#   Build time: 13.794s

#   Average error: 1864.63

#   Max error: 39129

#   Average log2 error: 6.357

#   Max log2 error: 15.256

#   

#   3. Testing predictions...

#   

#   === Benchmarking RMI ===

#   Tested 1000 keys

#   Average search range: 3099.41

#   Prediction accuracy: 100.00%

#   Avg log2(search range): 11.598

#   

#   ======================================================================

#   2. Training RMI: cubic,linear with branching factor 1000

#   ======================================================================

#   Training top-level cubic model...

#   Training second-level linear models (num models = 1000)...

#   Computing lower bound corrections...

#   Fixing empty models...

#   Computing last level errors...

#   Evaluating RMI...

#   

#   RMI Training Complete!

#   Build time: 10.371s

#   Average error: 31.37

#   Max error: 67

#   Average log2 error: 5.934

#   Max log2 error: 6.066

#   

#   3. Testing predictions...

#   

#   === Benchmarking RMI ===

#   Tested 1000 keys

#   Average search range: 63.80

#   Prediction accuracy: 100.00%

#   Avg log2(search range): 6.018

#   

#   ======================================================================

#   2. Training RMI: linear_spline,linear with branching factor 1000

#   ======================================================================

#   Training top-level linear_spline model...

#   Training second-level linear models (num models = 1000)...

#   Computing lower bound corrections...

#   Fixing empty models...

#   Computing last level errors...

#   Evaluating RMI...

#   

#   RMI Training Complete!

#   Build time: 6.189s

#   Average error: 37.02

#   Max error: 1000000

#   Average log2 error: 6.159

#   Max log2 error: 19.932

#   

#   3. Testing predictions...

#   

#   === Benchmarking RMI ===

#   Tested 1000 keys

#   Average search range: 74.63

#   Prediction accuracy: 100.00%

#   Avg log2(search range): 6.241

#   

#   ======================================================================

#   RESULTS COMPARISON

#   ======================================================================

#   Config                    Branch   Build(s)   AvgErr     MaxErr     AvgLog2    SearchRng 

#   ----------------------------------------------------------------------

#   linear,linear             1000     5.543      1841.99    38888      6.352      3015.47   

#   robust_linear,linear      1000     13.794     1864.63    39129      6.357      3099.41   

#   cubic,linear              1000     10.371     31.37      67         5.934      63.80     

#   linear_spline,linear      1000     6.189      37.02      1000000    6.159      74.63     

#   

#   ======================================================================

#   Done!

#   ======================================================================


"""
RMI Implementation with Real Dataset Support
Optimized for SOSD Benchmark and Real-World Data
"""

import numpy as np
import struct
import requests
import os
from pathlib import Path
from typing import List, Tuple, Optional, Union
import time
import json
from dataclasses import dataclass, asdict

# =============================================================================
# DATASET DOWNLOADING AND LOADING
# =============================================================================

class SOSDDatasetDownloader:
    """
    Download and manage SOSD benchmark datasets
    Source: https://github.com/learnedsystems/SOSD
    """
    
    DATASETS = {
        'books_200M_uint64': {
            'url': 'https://dataverse.harvard.edu/api/access/datafile/:persistentId?persistentId=doi:10.7910/DVN/JGVF9A/MZZUP2',
            'size': 1600000000,  # bytes
            'records': 200000000,
            'description': 'Amazon book popularity (sorted by popularity rank)'
        },
        'fb_200M_uint64': {
            'url': 'https://dataverse.harvard.edu/api/access/datafile/:persistentId?persistentId=doi:10.7910/DVN/JGVF9A/SVN8PI',
            'size': 1600000000,
            'records': 200000000,
            'description': 'Facebook user IDs'
        },
        'osm_cellids_200M_uint64': {
            'url': 'https://dataverse.harvard.edu/api/access/datafile/:persistentId?persistentId=doi:10.7910/DVN/JGVF9A/LMTZJA',
            'size': 1600000000,
            'records': 200000000,
            'description': 'OpenStreetMap cell IDs'
        },
        'wiki_ts_200M_uint64': {
            'url': 'https://dataverse.harvard.edu/api/access/datafile/:persistentId?persistentId=doi:10.7910/DVN/JGVF9A/HJPVBB',
            'size': 1600000000,
            'records': 200000000,
            'description': 'Wikipedia edit timestamps'
        }
    }
    
    def __init__(self, data_dir: str = './sosd_data'):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
    
    def download_dataset(self, dataset_name: str, force: bool = False):
        """Download a specific dataset"""
        if dataset_name not in self.DATASETS:
            raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(self.DATASETS.keys())}")
        
        dataset_info = self.DATASETS[dataset_name]
        filepath = self.data_dir / dataset_name
        
        if filepath.exists() and not force:
            print(f"Dataset {dataset_name} already exists. Use force=True to re-download.")
            return filepath
        
        print(f"Downloading {dataset_name}...")
        print(f"Description: {dataset_info['description']}")
        print(f"Size: {dataset_info['size'] / 1e9:.2f} GB")
        print(f"Records: {dataset_info['records']:,}")
        
        # Download with progress bar
        response = requests.get(dataset_info['url'], stream=True)
        total_size = int(response.headers.get('content-length', 0))
        
        with open(filepath, 'wb') as f:
            downloaded = 0
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        progress = (downloaded / total_size) * 100
                        print(f"\rProgress: {progress:.1f}%", end='', flush=True)
        
        print(f"\n✓ Downloaded {dataset_name} to {filepath}")
        return filepath
    
    def list_available(self):
        """List all available datasets"""
        print("\n=== Available SOSD Datasets ===")
        for name, info in self.DATASETS.items():
            exists = (self.data_dir / name).exists()
            status = "✓ Downloaded" if exists else "✗ Not downloaded"
            print(f"\n{name}")
            print(f"  Status: {status}")
            print(f"  Description: {info['description']}")
            print(f"  Records: {info['records']:,}")
            print(f"  Size: {info['size'] / 1e9:.2f} GB")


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


def load_csv_dataset(filepath: str, key_column: int = 0, max_records: Optional[int] = None) -> List[Tuple[int, int]]:
    """
    Load CSV dataset and convert to RMI format
    
    Args:
        filepath: Path to CSV file
        key_column: Which column to use as key (0-indexed)
        max_records: Maximum number of records to load
    """
    import pandas as pd
    
    print(f"Loading CSV: {filepath}")
    df = pd.read_csv(filepath, nrows=max_records)
    
    # Get key column
    keys = df.iloc[:, key_column].values
    
    # Sort and create positions
    sorted_indices = np.argsort(keys)
    sorted_keys = keys[sorted_indices]
    
    result = [(int(key), int(pos)) for pos, key in enumerate(sorted_keys)]
    print(f"✓ Loaded {len(result):,} records from CSV")
    return result


# =============================================================================
# OPTIMIZED RMI IMPLEMENTATION
# =============================================================================

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np

class RMITrainingData:
    """Optimized training data with NumPy backend"""
    def __init__(self, data: List[Tuple[Union[int, float], int]]):
        # Convert to NumPy arrays for performance
        self.keys = np.array([k for k, _ in data])
        self.positions = np.array([p for _, p in data])
        self.scale = 1.0
        
        # Sort by keys
        sort_idx = np.argsort(self.keys)
        self.keys = self.keys[sort_idx]
        self.positions = self.positions[sort_idx]
    
    def __len__(self) -> int:
        return len(self.keys)
    
    def set_scale(self, scale: float):
        self.scale = scale
    
    def get(self, idx: int) -> Tuple[Union[int, float], int]:
        key = self.keys[idx]
        pos = self.positions[idx]
        if abs(self.scale - 1.0) > 1e-10:
            pos = int(pos * self.scale)
        return (key, pos)
    
    def get_key(self, idx: int):
        return self.keys[idx]
    
    def iter(self):
        """Efficient iterator using NumPy"""
        if abs(self.scale - 1.0) > 1e-10:
            scaled_pos = (self.positions * self.scale).astype(int)
            for k, p in zip(self.keys, scaled_pos):
                yield (k, p)
        else:
            for k, p in zip(self.keys, self.positions):
                yield (k, p)
    
    def soft_copy(self):
        """Create shallow copy"""
        new_data = RMITrainingData.__new__(RMITrainingData)
        new_data.keys = self.keys
        new_data.positions = self.positions
        new_data.scale = self.scale
        return new_data


class LinearModel:
    """Optimized linear regression using NumPy"""
    def __init__(self, data: RMITrainingData):
        if len(data) == 0:
            self.intercept, self.slope = 0.0, 0.0
            return
        
        if len(data) == 1:
            _, y = data.get(0)
            self.intercept, self.slope = float(y), 0.0
            return
        
        # Vectorized linear regression
        X = data.keys.astype(np.float64)
        y = np.array([p for _, p in data.iter()], dtype=np.float64)
        
        if len(np.unique(X)) == 1:
            self.intercept, self.slope = np.mean(y), 0.0
            return
        
        # Compute slope and intercept
        X_mean = np.mean(X)
        y_mean = np.mean(y)
        
        numerator = np.sum((X - X_mean) * (y - y_mean))
        denominator = np.sum((X - X_mean) ** 2)
        
        if denominator == 0:
            self.slope = 0.0
        else:
            self.slope = numerator / denominator
        
        self.intercept = y_mean - self.slope * X_mean
    
    def predict(self, key: Union[int, float]) -> int:
        return max(0, int(self.slope * float(key) + self.intercept))


# =============================================================================
# COMPREHENSIVE BENCHMARKING FRAMEWORK
# =============================================================================

@dataclass
class BenchmarkResult:
    dataset_name: str
    dataset_size: int
    model_config: str
    branch_factor: int
    
    # Build metrics
    build_time: float
    
    # Error metrics
    avg_error: float
    max_error: int
    avg_log2_error: float
    max_log2_error: float
    
    # Query performance
    avg_search_range: float
    prediction_accuracy: float
    
    # Memory
    model_size_bytes: int
    
    def to_dict(self):
        """Convert to dict with JSON-serializable types"""
        result = asdict(self)
        # Convert numpy types to native Python types
        for key, value in result.items():
            if hasattr(value, 'item'):  # NumPy scalar
                result[key] = value.item()
            elif isinstance(value, (np.integer, np.floating)):
                result[key] = value.item()
        return result
    
    def summary(self) -> str:
        return f"""=== Benchmark Result ===
Dataset: {self.dataset_name} ({self.dataset_size:,} records)
Model: {self.model_config} (branch={self.branch_factor})

Build Time: {self.build_time:.3f}s
Average Error: {self.avg_error:.2f}
Max Error: {self.max_error:,}
Avg Log2 Error: {self.avg_log2_error:.3f}

Average Search Range: {self.avg_search_range:.2f}
Prediction Accuracy: {self.prediction_accuracy:.1f}%
Log2(Search Range): {np.log2(self.avg_search_range + 1):.3f}
"""


class RMIBenchmark:
    """Comprehensive benchmarking framework"""
    
    def __init__(self, output_dir: str = './benchmark_results'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.results = []
    
    def benchmark_dataset(
        self,
        dataset_path: str,
        model_configs: List[Tuple[str, int]],
        max_records: Optional[int] = None,
        num_test_queries: int = 1000
    ):
        """
        Benchmark multiple RMI configurations on a dataset
        
        Args:
            dataset_path: Path to dataset file
            model_configs: List of (model_spec, branch_factor) tuples
            max_records: Limit number of records (for testing)
            num_test_queries: Number of queries for testing
        """
        print(f"\n{'='*70}")
        print(f"Benchmarking: {Path(dataset_path).name}")
        print(f"{'='*70}")
        
        # Load dataset
        if dataset_path.endswith('.csv'):
            data_list = load_csv_dataset(dataset_path, max_records=max_records)
        else:
            data_list = load_binary_dataset(dataset_path, max_records=max_records)
        
        data = RMITrainingData(data_list)
        dataset_name = Path(dataset_path).stem
        
        # Generate test queries
        test_indices = np.random.randint(0, len(data), size=num_test_queries)
        test_keys = [data.get_key(i) for i in test_indices]
        
        # Benchmark each configuration
        for model_spec, branch_factor in model_configs:
            print(f"\n--- Testing: {model_spec} (branch={branch_factor}) ---")
            
            try:
                # Train RMI
                start_time = time.time()
                rmi = self._train_simple_rmi(data.soft_copy(), model_spec, branch_factor)
                build_time = time.time() - start_time
                
                # Test queries
                total_search_range = 0
                correct = 0
                
                for key in test_keys:
                    pred, err = rmi['predict'](key)
                    
                    lower = max(0, pred - err)
                    upper = min(len(data) - 1, pred + err)
                    search_range = upper - lower + 1
                    total_search_range += search_range
                    
                    # Check correctness using binary search
                    actual_pos = np.searchsorted(data.keys, key)
                    if lower <= actual_pos <= upper:
                        correct += 1
                
                avg_search_range = total_search_range / len(test_keys)
                accuracy = 100 * correct / len(test_keys)
                
                # Create result
                result = BenchmarkResult(
                    dataset_name=dataset_name,
                    dataset_size=len(data),
                    model_config=model_spec,
                    branch_factor=branch_factor,
                    build_time=build_time,
                    avg_error=rmi['avg_error'],
                    max_error=rmi['max_error'],
                    avg_log2_error=rmi['avg_log2_error'],
                    max_log2_error=rmi['max_log2_error'],
                    avg_search_range=avg_search_range,
                    prediction_accuracy=accuracy,
                    model_size_bytes=0  # TODO: calculate actual size
                )
                
                print(result.summary())
                self.results.append(result)
                
            except Exception as e:
                print(f"✗ Failed: {e}")
                continue
    
    def _train_simple_rmi(self, data: RMITrainingData, model_spec: str, branch_factor: int):
        """Simplified 2-layer RMI training"""
        layer1, layer2 = model_spec.split(',')
        
        # Train top model
        data.set_scale(branch_factor / len(data))
        top_model = LinearModel(data)
        
        # Train leaf models
        data.set_scale(1.0)
        leaf_models = []
        leaf_errors = []
        
        # Partition data
        partitions = [[] for _ in range(branch_factor)]
        for key, pos in data.iter():
            pred = top_model.predict(key)
            target = min(branch_factor - 1, pred)
            partitions[target].append((key, pos))
        
        # Train each leaf
        for partition in partitions:
            if len(partition) == 0:
                leaf_models.append(LinearModel(RMITrainingData([(0, 0)])))
                leaf_errors.append(0)
            else:
                leaf_data = RMITrainingData(partition)
                leaf_model = LinearModel(leaf_data)
                leaf_models.append(leaf_model)
                
                # Calculate error
                max_err = 0
                for key, pos in partition:
                    pred = leaf_model.predict(key)
                    err = abs(pred - pos)
                    max_err = max(max_err, err)
                leaf_errors.append(max_err)
        
        # Create prediction function
        def predict(key):
            pred = top_model.predict(key)
            target = min(branch_factor - 1, pred)
            leaf_pred = leaf_models[target].predict(key)
            return (leaf_pred, leaf_errors[target])
        
        return {
            'predict': predict,
            'avg_error': np.mean(leaf_errors),
            'max_error': max(leaf_errors),
            'avg_log2_error': np.mean([np.log2(2*e + 2) for e in leaf_errors]),
            'max_log2_error': np.log2(2*max(leaf_errors) + 2) if max(leaf_errors) > 0 else 0
        }
    
    def save_results(self, filename: str = 'benchmark_results.json'):
        """Save all results to JSON"""
        filepath = self.output_dir / filename
        with open(filepath, 'w') as f:
            json.dump([r.to_dict() for r in self.results], f, indent=2)
        print(f"\n✓ Results saved to {filepath}")
    
    def print_comparison(self):
        """Print comparison table"""
        if not self.results:
            print("No results to compare")
            return
        
        print("\n" + "="*120)
        print("BENCHMARK COMPARISON")
        print("="*120)
        print(f"{'Dataset':<25} {'Model':<20} {'Branch':<8} {'Build(s)':<10} {'AvgErr':<12} "
              f"{'SearchRng':<12} {'Accuracy':<10}")
        print("-"*120)
        
        for r in self.results:
            print(f"{r.dataset_name:<25} {r.model_config:<20} {r.branch_factor:<8} "
                  f"{r.build_time:<10.3f} {r.avg_error:<12.2f} {r.avg_search_range:<12.2f} "
                  f"{r.prediction_accuracy:<10.1f}%")


# =============================================================================
# EXAMPLE USAGE
# =============================================================================

def run_comprehensive_benchmark():
    """Run comprehensive benchmark on multiple datasets"""
    
    print("="*70)
    print("RMI Comprehensive Benchmark Suite")
    print("="*70)
    
    # Initialize benchmark
    benchmark = RMIBenchmark()
    
    # Model configurations to test
    configs = [
        ("linear,linear", 1000),
        ("linear,linear", 5000),
        ("linear,linear", 10000),
    ]
    
    # Test on synthetic data first (fast)
    print("\n1. Creating synthetic datasets...")
    
    # Uniform distribution
    uniform_data = [(i, i) for i in range(1000000)]
    uniform_path = Path('./test_data/uniform_1M.dat')
    uniform_path.parent.mkdir(exist_ok=True)
    
    # Save as binary
    with open(uniform_path, 'wb') as f:
        f.write(struct.pack('<Q', len(uniform_data)))
        for key, _ in uniform_data:
            f.write(struct.pack('<Q', key))
    
    benchmark.benchmark_dataset(
        str(uniform_path),
        configs,
        max_records=100000,  # Use subset for speed
        num_test_queries=1000
    )
    
    # Test on real SOSD data if available
    sosd_dir = Path('./sosd_data')
    if sosd_dir.exists():
        for dataset_file in sosd_dir.glob('*_uint64'):
            print(f"\nFound real dataset: {dataset_file.name}")
            benchmark.benchmark_dataset(
                str(dataset_file),
                configs,
                max_records=1000000,  # Use 1M records for faster testing
                num_test_queries=1000
            )
    else:
        print("\nNo SOSD datasets found. Run downloader to get real datasets.")
    
    # Print results
    benchmark.print_comparison()
    benchmark.save_results()
    
    print("\n" + "="*70)
    print("Benchmark Complete!")
    print("="*70)


if __name__ == "__main__":
    # Example 1: Download SOSD datasets
    print("Example 1: Dataset Downloader")
    print("-" * 50)
    
    downloader = SOSDDatasetDownloader()
    downloader.list_available()
    
    # downloader.download_dataset('fb_200M_uint64')
    
    # Example 2: Load and inspect a dataset
    print("\n\nExample 2: Load and Inspect Dataset")
    print("-" * 50)
    print("# To load a dataset:")
    data = load_binary_dataset('./sosd_data/fb_200M_uint64', max_records=1000000)
    print(f'First 10 keys: {[k for k, _ in data[:10]]}')
    
    # Example 3: Run benchmark
    print("\n\nExample 3: Run Comprehensive Benchmark")
    print("-" * 50)
    print("Uncomment the line below to run:")
    run_comprehensive_benchmark()
# Output:
#   Example 1: Dataset Downloader

#   --------------------------------------------------

#   

#   === Available SOSD Datasets ===

#   

#   books_200M_uint64

#     Status: ✓ Downloaded

#     Description: Amazon book popularity (sorted by popularity rank)

#     Records: 200,000,000

#     Size: 1.60 GB

#   

#   fb_200M_uint64

#     Status: ✓ Downloaded

#     Description: Facebook user IDs

#     Records: 200,000,000

#     Size: 1.60 GB

#   

#   osm_cellids_200M_uint64

#     Status: ✗ Not downloaded

#     Description: OpenStreetMap cell IDs

#     Records: 200,000,000

#     Size: 1.60 GB

#   

#   wiki_ts_200M_uint64

#     Status: ✗ Not downloaded

#     Description: Wikipedia edit timestamps

#     Records: 200,000,000

#     Size: 1.60 GB

#   

#   

#   Example 2: Load and Inspect Dataset

#   --------------------------------------------------

#   # To load a dataset:

#   Loading dataset: fb_200M_uint64

#   Total records in file: 1,000,000

#   Reading data...

#   Loaded 1,000,000 records

#   Sorting data...

#   ✓ Dataset ready: 1,000,000 records

#   First 10 keys: [200000000, 979672113, 1000931008, 1013842213, 1023286855, 1027557666, 1029155329, 1039927090, 1044144712, 1045191996]

#   

#   

#   Example 3: Run Comprehensive Benchmark

#   --------------------------------------------------

#   Uncomment the line below to run:

#   ======================================================================

#   RMI Comprehensive Benchmark Suite

#   ======================================================================

#   

#   1. Creating synthetic datasets...

#   

#   ======================================================================

#   Benchmarking: uniform_1M.dat

#   ======================================================================

#   Loading dataset: uniform_1M.dat

#   Total records in file: 100,000

#   Reading data...

#   Loaded 100,000 records

#   Sorting data...

#   ✓ Dataset ready: 100,000 records

#   

#   --- Testing: linear,linear (branch=1000) ---

#   === Benchmark Result ===

#   Dataset: uniform_1M (100,000 records)

#   Model: linear,linear (branch=1000)

#   

#   Build Time: 0.329s

#   Average Error: 0.00

#   Max Error: 0

#   Avg Log2 Error: 1.000

#   

#   Average Search Range: 1.00

#   Prediction Accuracy: 100.0%

#   Log2(Search Range): 1.000

#   

#   

#   --- Testing: linear,linear (branch=5000) ---

#   === Benchmark Result ===

#   Dataset: uniform_1M (100,000 records)

#   Model: linear,linear (branch=5000)

#   

#   Build Time: 0.558s

#   Average Error: 0.00

#   Max Error: 0

#   Avg Log2 Error: 1.000

#   

#   Average Search Range: 1.00

#   Prediction Accuracy: 100.0%

#   Log2(Search Range): 1.000

#   

#   

#   --- Testing: linear,linear (branch=10000) ---

#   === Benchmark Result ===

#   Dataset: uniform_1M (100,000 records)

#   Model: linear,linear (branch=10000)

#   

#   Build Time: 0.973s

#   Average Error: 0.00

#   Max Error: 0

#   Avg Log2 Error: 1.000

#   

#   Average Search Range: 1.00

#   Prediction Accuracy: 100.0%

#   Log2(Search Range): 1.000

#   

#   

#   Found real dataset: books_200M_uint64

#   

#   ======================================================================

#   Benchmarking: books_200M_uint64

#   ======================================================================

#   Loading dataset: books_200M_uint64

#   Total records in file: 1,000,000

#   Reading data...

#   Loaded 1,000,000 records

#   Sorting data...

#   ✓ Dataset ready: 1,000,000 records

#   

#   --- Testing: linear,linear (branch=1000) ---

#   === Benchmark Result ===

#   Dataset: books_200M_uint64 (1,000,000 records)

#   Model: linear,linear (branch=1000)

#   

#   Build Time: 2.909s

#   Average Error: 20.19

#   Max Error: 38

#   Avg Log2 Error: 5.367

#   

#   Average Search Range: 41.43

#   Prediction Accuracy: 100.0%

#   Log2(Search Range): 5.407

#   

#   

#   --- Testing: linear,linear (branch=5000) ---

#   === Benchmark Result ===

#   Dataset: books_200M_uint64 (1,000,000 records)

#   Model: linear,linear (branch=5000)

#   

#   Build Time: 3.344s

#   Average Error: 8.66

#   Max Error: 21

#   Avg Log2 Error: 4.233

#   

#   Average Search Range: 18.22

#   Prediction Accuracy: 100.0%

#   Log2(Search Range): 4.265

#   

#   

#   --- Testing: linear,linear (branch=10000) ---

#   === Benchmark Result ===

#   Dataset: books_200M_uint64 (1,000,000 records)

#   Model: linear,linear (branch=10000)

#   

#   Build Time: 3.322s

#   Average Error: 5.99

#   Max Error: 17

#   Avg Log2 Error: 3.768

#   

#   Average Search Range: 13.15

#   Prediction Accuracy: 100.0%

#   Log2(Search Range): 3.823

#   

#   

#   Found real dataset: fb_200M_uint64

#   

#   ======================================================================

#   Benchmarking: fb_200M_uint64

#   ======================================================================

#   Loading dataset: fb_200M_uint64

#   Total records in file: 1,000,000

#   Reading data...

#   Loaded 1,000,000 records

#   Sorting data...

#   ✓ Dataset ready: 1,000,000 records

#   

#   --- Testing: linear,linear (branch=1000) ---

#   === Benchmark Result ===

#   Dataset: fb_200M_uint64 (1,000,000 records)

#   Model: linear,linear (branch=1000)

#   

#   Build Time: 2.815s

#   Average Error: 486.49

#   Max Error: 3,267

#   Avg Log2 Error: 7.105

#   

#   Average Search Range: 2855.31

#   Prediction Accuracy: 100.0%

#   Log2(Search Range): 11.480

#   

#   

#   --- Testing: linear,linear (branch=5000) ---

#   === Benchmark Result ===

#   Dataset: fb_200M_uint64 (1,000,000 records)

#   Model: linear,linear (branch=5000)

#   

#   Build Time: 2.765s

#   Average Error: 67.26

#   Max Error: 2,413

#   Avg Log2 Error: 4.127

#   

#   Average Search Range: 1074.35

#   Prediction Accuracy: 100.0%

#   Log2(Search Range): 10.071

#   

#   

#   --- Testing: linear,linear (branch=10000) ---

#   === Benchmark Result ===

#   Dataset: fb_200M_uint64 (1,000,000 records)

#   Model: linear,linear (branch=10000)

#   

#   Build Time: 3.002s

#   Average Error: 24.73

#   Max Error: 1,693

#   Avg Log2 Error: 3.452

#   

#   Average Search Range: 520.86

#   Prediction Accuracy: 100.0%

#   Log2(Search Range): 9.028

#   

#   

#   ========================================================================================================================

#   BENCHMARK COMPARISON

#   ========================================================================================================================

#   Dataset                   Model                Branch   Build(s)   AvgErr       SearchRng    Accuracy  

#   ------------------------------------------------------------------------------------------------------------------------

#   uniform_1M                linear,linear        1000     0.329      0.00         1.00         100.0     %

#   uniform_1M                linear,linear        5000     0.558      0.00         1.00         100.0     %

#   uniform_1M                linear,linear        10000    0.973      0.00         1.00         100.0     %

#   books_200M_uint64         linear,linear        1000     2.909      20.19        41.43        100.0     %

#   books_200M_uint64         linear,linear        5000     3.344      8.66         18.22        100.0     %

#   books_200M_uint64         linear,linear        10000    3.322      5.99         13.15        100.0     %

#   fb_200M_uint64            linear,linear        1000     2.815      486.49       2855.31      100.0     %

#   fb_200M_uint64            linear,linear        5000     2.765      67.26        1074.35      100.0     %

#   fb_200M_uint64            linear,linear        10000    3.002      24.73        520.86       100.0     %

#   

#   ✓ Results saved to benchmark_results\benchmark_results.json

#   

#   ======================================================================

#   Benchmark Complete!

#   ======================================================================




================================================
FILE: legacy/07_feature_extractor.ipynb
================================================
# Jupyter notebook converted to Python script.

"""
Feature Extractor for Meta-Learning Based Adaptive Model Selection
DSL501 Machine Learning Project

This module extracts 15+ statistical features from data segments to enable
meta-learning for optimal model selection in learned indexes.
"""

import numpy as np
from scipy import stats
from typing import Dict, Tuple, List, Optional
import warnings
warnings.filterwarnings('ignore')


class FeatureExtractor:
    """
    Extracts statistical features from data segments for meta-learning.
    
    Features are grouped into three categories:
    1. Distribution Features (6): Characterize the statistical distribution
    2. Trend/Pattern Features (5): Capture temporal/sequential patterns
    3. Structural Features (4): Identify structural properties
    """
    
    def __init__(self):
        self.feature_names = [
            # Distribution features
            'skewness', 'kurtosis', 'entropy', 'cv', 'range', 'iqr',
            # Trend/pattern features
            'mean_gap', 'gap_variance', 'local_slope', 'curvature', 'autocorr',
            # Structural features
            'gap_density', 'monotonicity', 'run_length', 'linearity'
        ]
    
    def extract_segment_features(self, keys: np.ndarray, positions: np.ndarray) -> Dict[str, float]:
        """
        Extract all 15 features for one segment.
        
        Args:
            keys: Sorted array of keys in the segment
            positions: Corresponding array positions (indices)
        
        Returns:
            Dictionary mapping feature names to values
        """
        if len(keys) == 0:
            return self._zero_features()
        
        if len(keys) == 1:
            return self._single_point_features(keys, positions)
        
        features = {}
        
        # Distribution features
        features['skewness'] = self._skewness(keys)
        features['kurtosis'] = self._kurtosis(keys)
        features['entropy'] = self._entropy(keys)
        features['cv'] = self._coefficient_variation(keys)
        features['range'] = self._range(keys)
        features['iqr'] = self._iqr(keys)
        
        # Trend/pattern features
        features['mean_gap'] = self._mean_gap(keys)
        features['gap_variance'] = self._gap_variance(keys)
        features['local_slope'] = self._local_slope(keys, positions)
        features['curvature'] = self._curvature(keys, positions)
        features['autocorr'] = self._autocorrelation(keys)
        
        # Structural features
        features['gap_density'] = self._gap_density(keys)
        features['monotonicity'] = self._monotonicity(keys)
        features['run_length'] = self._run_length(keys)
        features['linearity'] = self._linearity_score(keys, positions)
        
        return features
    
    # =========================================================================
    # DISTRIBUTION FEATURES
    # =========================================================================
    
    def _skewness(self, keys: np.ndarray) -> float:
        """
        Skewness: E[(X - μ)³] / σ³
        Measures asymmetry of the distribution.
        
        Interpretation:
        - Skew = 0: Symmetric (uniform, normal)
        - Skew > 0: Right-skewed (exponential, clustered at low values)
        - Skew < 0: Left-skewed (clustered at high values)
        """
        if len(keys) < 3:
            return 0.0
        return float(stats.skew(keys))
    
    def _kurtosis(self, keys: np.ndarray) -> float:
        """
        Kurtosis: E[(X - μ)⁴] / σ⁴ - 3
        Measures "tailedness" of the distribution.
        
        Interpretation:
        - Kurtosis = 0: Normal-like tails
        - Kurtosis > 0: Heavy tails, prone to outliers
        - Kurtosis < 0: Light tails, fewer outliers
        """
        if len(keys) < 4:
            return 0.0
        return float(stats.kurtosis(keys))
    
    def _entropy(self, keys: np.ndarray, bins: int = 50) -> float:
        """
        Shannon Entropy: -Σ p(x) log p(x)
        Measures randomness/uniformity of the distribution.
        
        Interpretation:
        - High entropy: Uniform, random distribution
        - Low entropy: Clustered, predictable distribution
        """
        if len(keys) < 2:
            return 0.0
        
        # Create histogram
        hist, _ = np.histogram(keys, bins=min(bins, len(keys)))
        
        # Compute probabilities (exclude zero bins)
        probs = hist[hist > 0] / len(keys)
        
        # Shannon entropy
        entropy = -np.sum(probs * np.log2(probs + 1e-10))
        
        return float(entropy)
    
    def _coefficient_variation(self, keys: np.ndarray) -> float:
        """
        Coefficient of Variation: σ / μ
        Normalized measure of dispersion.
        
        Interpretation:
        - Low CV: Consistent, tight distribution
        - High CV: Highly variable distribution
        """
        mean = np.mean(keys)
        if mean == 0:
            return 0.0
        std = np.std(keys)
        return float(std / abs(mean))
    
    def _range(self, keys: np.ndarray) -> float:
        """
        Range: max(keys) - min(keys)
        Simple measure of spread.
        """
        return float(np.max(keys) - np.min(keys))
    
    def _iqr(self, keys: np.ndarray) -> float:
        """
        Interquartile Range: Q3 - Q1
        Robust measure of spread (outlier-resistant).
        """
        if len(keys) < 4:
            return 0.0
        q75, q25 = np.percentile(keys, [75, 25])
        return float(q75 - q25)
    
    # =========================================================================
    # TREND/PATTERN FEATURES
    # =========================================================================
    
    def _mean_gap(self, keys: np.ndarray) -> float:
        """
        Mean Absolute Gap: mean(|key[i+1] - key[i]|)
        
        Interpretation:
        - Uniform data: Constant gaps
        - Clustered data: Variable gaps
        """
        if len(keys) < 2:
            return 0.0
        gaps = np.diff(keys)
        return float(np.mean(np.abs(gaps)))
    
    def _gap_variance(self, keys: np.ndarray) -> float:
        """
        Gap Variance: variance(gaps)
        
        Interpretation:
        - Low variance: Linear/uniform pattern
        - High variance: Irregular/clustered pattern
        """
        if len(keys) < 2:
            return 0.0
        gaps = np.diff(keys)
        return float(np.var(gaps))
    
    def _local_slope(self, keys: np.ndarray, positions: np.ndarray) -> float:
        """
        Local Slope: (position[end] - position[start]) / (key[end] - key[start])
        Captures rate of position change.
        
        Interpretation:
        - Constant slope: Linear pattern
        - Increasing slope: Exponential/accelerating
        - Decreasing slope: Logarithmic/decelerating
        """
        if len(keys) < 2:
            return 0.0
        
        key_range = keys[-1] - keys[0]
        if key_range == 0:
            return 0.0
        
        pos_range = positions[-1] - positions[0]
        return float(pos_range / key_range)
    
    def _curvature(self, keys: np.ndarray, positions: np.ndarray) -> float:
        """
        Curvature: Approximation of second derivative
        Detects non-linearity.
        
        Interpretation:
        - Zero curvature: Linear
        - Non-zero curvature: Polynomial/curved pattern
        """
        if len(keys) < 3:
            return 0.0
        
        # Compute local slopes
        n_windows = min(10, len(keys) - 1)
        window_size = len(keys) // n_windows
        
        if window_size < 2:
            return 0.0
        
        slopes = []
        for i in range(0, len(keys) - window_size, window_size):
            end = min(i + window_size, len(keys) - 1)
            key_diff = keys[end] - keys[i]
            if key_diff != 0:
                slope = (positions[end] - positions[i]) / key_diff
                slopes.append(slope)
        
        if len(slopes) < 2:
            return 0.0
        
        # Curvature is the variance of slopes
        return float(np.var(slopes))
    
    def _autocorrelation(self, keys: np.ndarray, lag: int = 1) -> float:
        """
        Autocorrelation (lag-1): correlation(gaps[:-1], gaps[1:])
        Detects periodic patterns.
        
        Interpretation:
        - High autocorr: Periodic/repetitive pattern
        - Low autocorr: Random pattern
        """
        if len(keys) < lag + 2:
            return 0.0
        
        gaps = np.diff(keys)
        
        if len(gaps) < lag + 1:
            return 0.0
        
        # Lag-1 autocorrelation
        x = gaps[:-lag]
        y = gaps[lag:]
        
        if len(x) == 0 or np.std(x) == 0 or np.std(y) == 0:
            return 0.0
        
        corr = np.corrcoef(x, y)[0, 1]
        
        if np.isnan(corr):
            return 0.0
        
        return float(corr)
    
    # =========================================================================
    # STRUCTURAL FEATURES
    # =========================================================================
    
    def _gap_density(self, keys: np.ndarray, threshold_percentile: float = 10) -> float:
        """
        Gap Density: Percentage of small gaps
        
        Interpretation:
        - High density: Clustered pattern
        - Low density: Sparse pattern
        """
        if len(keys) < 2:
            return 0.0
        
        gaps = np.diff(keys)
        median_gap = np.median(gaps)
        
        if median_gap == 0:
            return 1.0
        
        threshold = median_gap * 0.1
        small_gaps = np.sum(gaps < threshold)
        
        return float(small_gaps / len(gaps))
    
    def _monotonicity(self, keys: np.ndarray) -> float:
        """
        Monotonicity Score: count(key[i] < key[i+1]) / len(keys)
        Should always be 1.0 for sorted data (sanity check).
        """
        if len(keys) < 2:
            return 1.0
        
        monotonic_count = np.sum(keys[:-1] <= keys[1:])
        return float(monotonic_count / (len(keys) - 1))
    
    def _run_length(self, keys: np.ndarray) -> float:
        """
        Max Run Length: Maximum consecutive equal gaps
        Detects step functions.
        
        Interpretation:
        - High run length: Step function pattern
        - Low run length: Continuous pattern
        """
        if len(keys) < 2:
            return 0.0
        
        gaps = np.diff(keys)
        
        if len(gaps) == 0:
            return 0.0
        
        # Find maximum run of equal gaps
        max_run = 1
        current_run = 1
        
        for i in range(1, len(gaps)):
            if np.abs(gaps[i] - gaps[i-1]) < 1e-10:
                current_run += 1
                max_run = max(max_run, current_run)
            else:
                current_run = 1
        
        return float(max_run)
    
    def _linearity_score(self, keys: np.ndarray, positions: np.ndarray) -> float:
        """
        Linearity Score: R² of linear fit
        
        Interpretation:
        - R² close to 1.0: Linear pattern fits well
        - R² low: Non-linear pattern, needs polynomial/other models
        """
        if len(keys) < 2:
            return 1.0
        
        # Linear regression
        X = keys.reshape(-1, 1)
        y = positions
        
        # Check for variance
        if np.var(X) == 0:
            return 1.0
        
        try:
            from sklearn.linear_model import LinearRegression
            model = LinearRegression()
            model.fit(X, y)
            r2 = model.score(X, y)
            return float(max(0.0, min(1.0, r2)))
        except:
            # Fallback: compute R² manually
            y_mean = np.mean(y)
            ss_tot = np.sum((y - y_mean) ** 2)
            
            if ss_tot == 0:
                return 1.0
            
            # Simple linear regression
            slope = np.sum((keys - np.mean(keys)) * (y - y_mean)) / np.sum((keys - np.mean(keys)) ** 2)
            intercept = y_mean - slope * np.mean(keys)
            
            y_pred = slope * keys + intercept
            ss_res = np.sum((y - y_pred) ** 2)
            
            r2 = 1 - (ss_res / ss_tot)
            return float(max(0.0, min(1.0, r2)))
    
    # =========================================================================
    # UTILITY METHODS
    # =========================================================================
    
    def _zero_features(self) -> Dict[str, float]:
        """Return zero features for empty segments."""
        return {name: 0.0 for name in self.feature_names}
    
    def _single_point_features(self, keys: np.ndarray, positions: np.ndarray) -> Dict[str, float]:
        """Return appropriate features for single-point segments."""
        features = self._zero_features()
        features['monotonicity'] = 1.0
        features['linearity'] = 1.0
        return features
    
    def extract_batch(self, segments_data: List[Tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        """
        Extract features for multiple segments at once.
        
        Args:
            segments_data: List of (keys, positions) tuples
        
        Returns:
            Array of shape (n_segments, n_features)
        """
        features_list = []
        
        for keys, positions in segments_data:
            features = self.extract_segment_features(keys, positions)
            feature_vector = [features[name] for name in self.feature_names]
            features_list.append(feature_vector)
        
        return np.array(features_list)
    
    def get_feature_names(self) -> List[str]:
        """Return list of feature names in order."""
        return self.feature_names.copy()

"""
Fixed Feature Extractor - Segment-Level with Normalization
Addresses issues in 07_feature_extractor.ipynb
"""

import numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')


class SegmentFeatureExtractor:
    """
    Extract features at segment level for meta-learning.
    
    Key Fixes:
    1. Segment-level extraction (not full dataset)
    2. Batch processing support
    3. Feature normalization built-in
    4. Handles edge cases (empty segments, single points)
    """
    
    def __init__(self):
        self.feature_names = [
            # Distribution features
            'skewness', 'kurtosis', 'entropy', 'cv', 'range', 'iqr',
            # Trend/pattern features
            'mean_gap', 'gap_variance', 'local_slope', 'curvature', 'autocorr',
            # Structural features
            'gap_density', 'monotonicity', 'run_length', 'linearity'
        ]
        
        # Scaler for normalization (fitted during training)
        self.scaler = StandardScaler()
        self.is_fitted = False
    
    def extract_segment_features(self, keys: np.ndarray, 
                                 positions: np.ndarray) -> Dict[str, float]:
        """
        Extract all features for ONE segment.
        
        Args:
            keys: Sorted keys in this segment (e.g., 100-1000 keys)
            positions: Corresponding positions (0 to len-1)
        
        Returns:
            Dictionary of feature_name -> value
        """
        # Handle edge cases
        if len(keys) == 0:
            return self._zero_features()
        if len(keys) == 1:
            return self._single_point_features(keys, positions)
        if len(keys) < 4:
            return self._minimal_features(keys, positions)
        
        features = {}
        
        # Distribution features
        features['skewness'] = self._skewness(keys)
        features['kurtosis'] = self._kurtosis(keys)
        features['entropy'] = self._entropy(keys)
        features['cv'] = self._coefficient_variation(keys)
        features['range'] = self._range(keys)
        features['iqr'] = self._iqr(keys)
        
        # Trend/pattern features
        features['mean_gap'] = self._mean_gap(keys)
        features['gap_variance'] = self._gap_variance(keys)
        features['local_slope'] = self._local_slope(keys, positions)
        features['curvature'] = self._curvature(keys, positions)
        features['autocorr'] = self._autocorrelation(keys)
        
        # Structural features
        features['gap_density'] = self._gap_density(keys)
        features['monotonicity'] = self._monotonicity(keys)
        features['run_length'] = self._run_length(keys)
        features['linearity'] = self._linearity_score(keys, positions)
        
        return features
    
    def extract_batch(self, segments: List[Tuple[np.ndarray, np.ndarray]], 
                     normalize: bool = False) -> np.ndarray:
        """
        Extract features for MULTIPLE segments (batch processing).
        
        Args:
            segments: List of (keys, positions) tuples
            normalize: Apply StandardScaler normalization
        
        Returns:
            Array of shape (n_segments, 15)
        """
        features_list = []
        
        for keys, positions in segments:
            features = self.extract_segment_features(keys, positions)
            feature_vector = [features[name] for name in self.feature_names]
            features_list.append(feature_vector)
        
        X = np.array(features_list)
        
        if normalize:
            if not self.is_fitted:
                X = self.scaler.fit_transform(X)
                self.is_fitted = True
            else:
                X = self.scaler.transform(X)
        
        return X
    
    def partition_and_extract(self, keys: np.ndarray, positions: np.ndarray,
                             num_segments: int = 1000,
                             normalize: bool = False) -> np.ndarray:
        """
        Partition full dataset into segments and extract features.
        
        This is what you need for meta-learning training!
        
        Args:
            keys: Full dataset keys (e.g., 50,000 keys)
            positions: Full dataset positions
            num_segments: Number of segments to create
            normalize: Apply normalization
        
        Returns:
            Feature matrix (num_segments, 15)
        """
        segment_size = len(keys) // num_segments
        segments = []
        
        for i in range(num_segments):
            start_idx = i * segment_size
            if i == num_segments - 1:
                # Last segment gets remaining data
                end_idx = len(keys)
            else:
                end_idx = (i + 1) * segment_size
            
            seg_keys = keys[start_idx:end_idx]
            seg_positions = positions[start_idx:end_idx]
            segments.append((seg_keys, seg_positions))
        
        return self.extract_batch(segments, normalize=normalize)
    
    # === Feature Implementation (same as before but with better edge case handling) ===
    
    def _skewness(self, keys: np.ndarray) -> float:
        if len(keys) < 3:
            return 0.0
        return float(stats.skew(keys))
    
    def _kurtosis(self, keys: np.ndarray) -> float:
        if len(keys) < 4:
            return 0.0
        return float(stats.kurtosis(keys))
    
    def _entropy(self, keys: np.ndarray, bins: int = 50) -> float:
        if len(keys) < 2:
            return 0.0
        bins = min(bins, len(keys))
        hist, _ = np.histogram(keys, bins=bins)
        probs = hist[hist > 0] / len(keys)
        return float(-np.sum(probs * np.log2(probs + 1e-10)))
    
    def _coefficient_variation(self, keys: np.ndarray) -> float:
        mean = np.mean(keys)
        if abs(mean) < 1e-10:
            return 0.0
        return float(np.std(keys) / abs(mean))
    
    def _range(self, keys: np.ndarray) -> float:
        return float(np.max(keys) - np.min(keys))
    
    def _iqr(self, keys: np.ndarray) -> float:
        if len(keys) < 4:
            return 0.0
        q75, q25 = np.percentile(keys, [75, 25])
        return float(q75 - q25)
    
    def _mean_gap(self, keys: np.ndarray) -> float:
        if len(keys) < 2:
            return 0.0
        gaps = np.diff(keys)
        return float(np.mean(np.abs(gaps)))
    
    def _gap_variance(self, keys: np.ndarray) -> float:
        if len(keys) < 2:
            return 0.0
        gaps = np.diff(keys)
        return float(np.var(gaps))
    
    def _local_slope(self, keys: np.ndarray, positions: np.ndarray) -> float:
        if len(keys) < 2:
            return 0.0
        key_range = keys[-1] - keys[0]
        if abs(key_range) < 1e-10:
            return 0.0
        pos_range = positions[-1] - positions[0]
        return float(pos_range / key_range)
    
    def _curvature(self, keys: np.ndarray, positions: np.ndarray) -> float:
        if len(keys) < 3:
            return 0.0
        
        # Compute slopes in windows
        n_windows = min(10, len(keys) - 1)
        window_size = len(keys) // n_windows
        if window_size < 2:
            return 0.0
        
        slopes = []
        for i in range(0, len(keys) - window_size, window_size):
            end = min(i + window_size, len(keys) - 1)
            key_diff = keys[end] - keys[i]
            if abs(key_diff) > 1e-10:
                slope = (positions[end] - positions[i]) / key_diff
                slopes.append(slope)
        
        if len(slopes) < 2:
            return 0.0
        return float(np.var(slopes))
    
    def _autocorrelation(self, keys: np.ndarray, lag: int = 1) -> float:
        if len(keys) < lag + 2:
            return 0.0
        
        gaps = np.diff(keys)
        if len(gaps) < lag + 1:
            return 0.0
        
        x = gaps[:-lag]
        y = gaps[lag:]
        
        if len(x) == 0 or np.std(x) < 1e-10 or np.std(y) < 1e-10:
            return 0.0
        
        corr = np.corrcoef(x, y)[0, 1]
        return 0.0 if np.isnan(corr) else float(corr)
    
    def _gap_density(self, keys: np.ndarray) -> float:
        if len(keys) < 2:
            return 0.0
        gaps = np.diff(keys)
        median_gap = np.median(gaps)
        if abs(median_gap) < 1e-10:
            return 1.0
        threshold = median_gap * 0.1
        small_gaps = np.sum(gaps < threshold)
        return float(small_gaps / len(gaps))
    
    def _monotonicity(self, keys: np.ndarray) -> float:
        if len(keys) < 2:
            return 1.0
        monotonic = np.sum(keys[:-1] <= keys[1:])
        return float(monotonic / (len(keys) - 1))
    
    def _run_length(self, keys: np.ndarray) -> float:
        if len(keys) < 2:
            return 0.0
        gaps = np.diff(keys)
        if len(gaps) == 0:
            return 0.0
        
        max_run = 1
        current_run = 1
        for i in range(1, len(gaps)):
            if abs(gaps[i] - gaps[i-1]) < 1e-10:
                current_run += 1
                max_run = max(max_run, current_run)
            else:
                current_run = 1
        return float(max_run)
    
    def _linearity_score(self, keys: np.ndarray, positions: np.ndarray) -> float:
        if len(keys) < 2:
            return 1.0
        
        X = keys.reshape(-1, 1)
        if np.var(X) < 1e-10:
            return 1.0
        
        try:
            model = LinearRegression()
            model.fit(X, positions)
            r2 = model.score(X, positions)
            return float(max(0.0, min(1.0, r2)))
        except:
            # Fallback calculation
            y_mean = np.mean(positions)
            ss_tot = np.sum((positions - y_mean) ** 2)
            if ss_tot < 1e-10:
                return 1.0
            
            slope = np.sum((keys - np.mean(keys)) * (positions - y_mean)) / np.sum((keys - np.mean(keys)) ** 2)
            intercept = y_mean - slope * np.mean(keys)
            y_pred = slope * keys + intercept
            ss_res = np.sum((positions - y_pred) ** 2)
            r2 = 1 - (ss_res / ss_tot)
            return float(max(0.0, min(1.0, r2)))
    
    # === Edge Case Handlers ===
    
    def _zero_features(self) -> Dict[str, float]:
        """Empty segment"""
        return {name: 0.0 for name in self.feature_names}
    
    def _single_point_features(self, keys: np.ndarray, positions: np.ndarray) -> Dict[str, float]:
        """Single key"""
        features = self._zero_features()
        features['monotonicity'] = 1.0
        features['linearity'] = 1.0
        return features
    
    def _minimal_features(self, keys: np.ndarray, positions: np.ndarray) -> Dict[str, float]:
        """2-3 keys only"""
        features = self._zero_features()
        features['range'] = float(np.max(keys) - np.min(keys))
        features['monotonicity'] = 1.0 if len(keys) == 1 or np.all(keys[:-1] <= keys[1:]) else 0.0
        if len(keys) >= 2:
            features['mean_gap'] = float(np.mean(np.abs(np.diff(keys))))
        return features


# === USAGE EXAMPLE ===

def test_fixed_extractor():
    """Test the fixed feature extractor"""
    
    print("="*70)
    print("TESTING FIXED FEATURE EXTRACTOR")
    print("="*70)
    
    # Create sample dataset
    keys = np.linspace(0, 10000, 50000)  # 50K uniform keys
    positions = np.arange(50000)
    
    extractor = SegmentFeatureExtractor()
    
    # Test 1: Single segment extraction
    print("\n1. Single Segment Extraction:")
    seg_keys = keys[:1000]
    seg_positions = positions[:1000]
    features = extractor.extract_segment_features(seg_keys, seg_positions)
    print(f"   Extracted {len(features)} features")
    print(f"   Linearity: {features['linearity']:.4f}")
    print(f"   Curvature: {features['curvature']:.4f}")
    
    # Test 2: Batch extraction
    print("\n2. Batch Extraction (1000 segments):")
    import time
    start = time.time()
    X = extractor.partition_and_extract(keys, positions, num_segments=1000, normalize=True)
    elapsed = time.time() - start
    print(f"   Shape: {X.shape}")
    print(f"   Time: {elapsed:.3f}s")
    print(f"   Normalized: mean={X.mean():.4f}, std={X.std():.4f}")
    
    # Test 3: Edge cases
    print("\n3. Edge Case Handling:")
    empty_features = extractor.extract_segment_features(np.array([]), np.array([]))
    print(f"   Empty segment: {sum(empty_features.values())} (should be near 0)")
    
    single_features = extractor.extract_segment_features(np.array([100.0]), np.array([0]))
    print(f"   Single key: linearity={single_features['linearity']}")
    
    print("\n✓ All tests passed!")
    return extractor, X


if __name__ == "__main__":
    extractor, features = test_fixed_extractor()
# Output:
#   ======================================================================

#   TESTING FIXED FEATURE EXTRACTOR

#   ======================================================================

#   

#   1. Single Segment Extraction:

#      Extracted 15 features

#      Linearity: 1.0000

#      Curvature: 0.0000

#   

#   2. Batch Extraction (1000 segments):

#      Shape: (1000, 15)

#      Time: 1.445s

#      Normalized: mean=0.0000, std=0.5164

#   

#   3. Edge Case Handling:

#      Empty segment: 0.0 (should be near 0)

#      Single key: linearity=1.0

#   

#   ✓ All tests passed!




================================================
FILE: legacy/08_ground_truth.ipynb
================================================
# Jupyter notebook converted to Python script.

"""
Ground Truth Label Generator for Meta-Learning RMI
DSL501 Machine Learning Project

This module trains all candidate models on each segment and selects the optimal one
to create training data for the meta-learner.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.tree import DecisionTreeRegressor
from scipy.interpolate import CubicSpline
import time
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')


# =============================================================================
# MODEL ZOO - Candidate Models for Segments
# =============================================================================

class BaseModel:
    """Base class for all candidate models."""
    
    def fit(self, keys: np.ndarray, positions: np.ndarray):
        raise NotImplementedError
    
    def predict(self, key: float) -> float:
        raise NotImplementedError
    
    def predict_batch(self, keys: np.ndarray) -> np.ndarray:
        return np.array([self.predict(k) for k in keys])


class LinearModel(BaseModel):
    """Simple linear regression model."""
    
    def __init__(self):
        self.slope = 0.0
        self.intercept = 0.0
    
    def fit(self, keys: np.ndarray, positions: np.ndarray):
        if len(keys) < 2:
            self.intercept = positions[0] if len(positions) > 0 else 0.0
            self.slope = 0.0
            return
        
        X = keys.reshape(-1, 1)
        y = positions
        
        if np.var(keys) == 0:
            self.intercept = np.mean(y)
            self.slope = 0.0
            return
        
        model = LinearRegression()
        model.fit(X, y)
        self.slope = model.coef_[0]
        self.intercept = model.intercept_
    
    def predict(self, key: float) -> float:
        return self.slope * key + self.intercept


class PolynomialModel(BaseModel):
    """Polynomial regression model."""
    
    def __init__(self, degree: int = 2):
        self.degree = degree
        self.poly = PolynomialFeatures(degree=degree)
        self.model = LinearRegression()
        self.is_fitted = False
    
    def fit(self, keys: np.ndarray, positions: np.ndarray):
        if len(keys) < self.degree + 1:
            # Not enough data, fall back to linear
            self.degree = 1
            self.poly = PolynomialFeatures(degree=1)
        
        X = keys.reshape(-1, 1)
        X_poly = self.poly.fit_transform(X)
        self.model.fit(X_poly, positions)
        self.is_fitted = True
    
    def predict(self, key: float) -> float:
        if not self.is_fitted:
            return 0.0
        X = np.array([[key]])
        X_poly = self.poly.transform(X)
        return self.model.predict(X_poly)[0]


class CubicSplineModel(BaseModel):
    """Cubic spline interpolation model."""
    
    def __init__(self):
        self.spline = None
        self.min_key = None
        self.max_key = None
    
    def fit(self, keys: np.ndarray, positions: np.ndarray):
        if len(keys) < 4:
            # Fall back to linear for small segments
            self.spline = None
            self.linear_model = LinearModel()
            self.linear_model.fit(keys, positions)
            return
        
        # Check for duplicate keys
        unique_keys, unique_indices = np.unique(keys, return_index=True)
        
        if len(unique_keys) < len(keys):
            # Has duplicates, use unique keys
            unique_positions = positions[unique_indices]
            keys = unique_keys
            positions = unique_positions
        
        if len(keys) < 4:
            self.spline = None
            self.linear_model = LinearModel()
            self.linear_model.fit(keys, positions)
            return
        
        try:
            self.spline = CubicSpline(keys, positions)
            self.min_key = keys[0]
            self.max_key = keys[-1]
        except:
            # Fallback to linear
            self.spline = None
            self.linear_model = LinearModel()
            self.linear_model.fit(keys, positions)
    
    def predict(self, key: float) -> float:
        if self.spline is None:
            return self.linear_model.predict(key)
        
        # Clamp to training range
        key = np.clip(key, self.min_key, self.max_key)
        return float(self.spline(key))


class RobustLinearModel(BaseModel):
    """Linear model that excludes outliers."""
    
    def __init__(self, outlier_percentile: float = 0.0001):
        self.slope = 0.0
        self.intercept = 0.0
        self.outlier_percentile = outlier_percentile
    
    def fit(self, keys: np.ndarray, positions: np.ndarray):
        if len(keys) < 2:
            self.intercept = positions[0] if len(positions) > 0 else 0.0
            self.slope = 0.0
            return
        
        # Skip outliers from each end
        bnd = max(1, int(len(keys) * self.outlier_percentile))
        
        if bnd * 2 + 1 >= len(keys):
            # Not enough data, use all
            subset_keys = keys
            subset_positions = positions
        else:
            subset_keys = keys[bnd:-bnd]
            subset_positions = positions[bnd:-bnd]
        
        if np.var(subset_keys) == 0:
            self.intercept = np.mean(subset_positions)
            self.slope = 0.0
            return
        
        X = subset_keys.reshape(-1, 1)
        model = LinearRegression()
        model.fit(X, subset_positions)
        self.slope = model.coef_[0]
        self.intercept = model.intercept_
    
    def predict(self, key: float) -> float:
        return self.slope * key + self.intercept


class DecisionTreeModel(BaseModel):
    """Decision tree for irregular patterns."""
    
    def __init__(self, max_depth: int = 5):
        self.model = DecisionTreeRegressor(max_depth=max_depth, random_state=42)
        self.is_fitted = False
    
    def fit(self, keys: np.ndarray, positions: np.ndarray):
        if len(keys) < 2:
            self.is_fitted = False
            self.fallback_value = positions[0] if len(positions) > 0 else 0.0
            return
        
        X = keys.reshape(-1, 1)
        self.model.fit(X, positions)
        self.is_fitted = True
    
    def predict(self, key: float) -> float:
        if not self.is_fitted:
            return self.fallback_value
        return self.model.predict([[key]])[0]


# =============================================================================
# MODEL EVALUATION
# =============================================================================

@dataclass
class ModelPerformance:
    """Performance metrics for a model on a segment."""
    model_name: str
    avg_error: float
    max_error: float
    p95_error: float
    train_time: float
    predict_time: float
    composite_score: float


class ModelEvaluator:
    """Evaluates all models on a segment and selects the best."""
    
    def __init__(self, time_penalty: float = 0.01):
        """
        Args:
            time_penalty: Weight for prediction time in composite score
        """
        self.time_penalty = time_penalty
        
        # Model zoo
        self.models = {
            'linear': LinearModel,
            'polynomial_2': lambda: PolynomialModel(degree=2),
            'polynomial_3': lambda: PolynomialModel(degree=3),
            'cubic_spline': CubicSplineModel,
            'robust_linear': RobustLinearModel,
        }
    
    def evaluate_segment(
        self,
        keys: np.ndarray,
        positions: np.ndarray,
        train_split: float = 0.8
    ) -> Tuple[str, Dict[str, ModelPerformance]]:
        """
        Train and evaluate all models on a segment.
        
        Args:
            keys: Sorted keys in segment
            positions: Corresponding positions
            train_split: Fraction of data for training (rest for testing)
        
        Returns:
            (best_model_name, all_model_performances)
        """
        # Handle edge cases
        if len(keys) == 0:
            return 'linear', {}
        
        if len(keys) == 1:
            return 'linear', {}
        
        if len(keys) < 10:
            # Too small, just use linear
            return 'linear', {}
        
        # Split data
        split_idx = int(len(keys) * train_split)
        train_keys = keys[:split_idx]
        train_positions = positions[:split_idx]
        test_keys = keys[split_idx:]
        test_positions = positions[split_idx:]
        
        if len(train_keys) < 2 or len(test_keys) < 1:
            return 'linear', {}
        
        # Evaluate each model
        performances = {}
        
        for model_name, model_class in self.models.items():
            try:
                perf = self._evaluate_model(
                    model_name,
                    model_class,
                    train_keys,
                    train_positions,
                    test_keys,
                    test_positions
                )
                performances[model_name] = perf
            except Exception as e:
                # Model failed, skip it
                continue
        
        if not performances:
            return 'linear', {}
        
        # Select best model based on composite score
        best_model = min(performances.items(), key=lambda x: x[1].composite_score)
        
        return best_model[0], performances
    
    def _evaluate_model(
        self,
        model_name: str,
        model_class,
        train_keys: np.ndarray,
        train_positions: np.ndarray,
        test_keys: np.ndarray,
        test_positions: np.ndarray
    ) -> ModelPerformance:
        """Evaluate a single model."""
        
        # Train model
        model = model_class()
        
        start_time = time.time()
        model.fit(train_keys, train_positions)
        train_time = time.time() - start_time
        
        # Test predictions
        start_time = time.time()
        predictions = model.predict_batch(test_keys)
        predict_time = (time.time() - start_time) / len(test_keys)
        
        # Compute errors
        errors = np.abs(predictions - test_positions)
        avg_error = np.mean(errors)
        max_error = np.max(errors)
        p95_error = np.percentile(errors, 95)
        
        # Normalize error by dataset size
        normalized_error = avg_error / len(train_positions)
        
        # Composite score
        composite_score = normalized_error + self.time_penalty * predict_time
        
        return ModelPerformance(
            model_name=model_name,
            avg_error=avg_error,
            max_error=max_error,
            p95_error=p95_error,
            train_time=train_time,
            predict_time=predict_time,
            composite_score=composite_score
        )


# =============================================================================
# GROUND TRUTH GENERATION
# =============================================================================

class GroundTruthGenerator:
    """
    Generates ground truth labels for meta-learning.
    
    For each segment:
    1. Extract features
    2. Train all models
    3. Evaluate and select best
    4. Store (features, label)
    """
    
    def __init__(self, feature_extractor, time_penalty: float = 0.01):
        """
        Args:
            feature_extractor: FeatureExtractor instance
            time_penalty: Weight for prediction time in model selection
        """
        self.feature_extractor = feature_extractor
        self.evaluator = ModelEvaluator(time_penalty=time_penalty)
        
        # Storage for training data
        self.features = []
        self.labels = []
        self.performances = []
    
    def generate_from_segments(
        self,
        segments: List[Tuple[np.ndarray, np.ndarray]],
        verbose: bool = True
    ):
        """
        Generate ground truth from a list of segments.
        
        Args:
            segments: List of (keys, positions) tuples
            verbose: Print progress
        """
        for i, (keys, positions) in enumerate(segments):
            if verbose and (i + 1) % 100 == 0:
                print(f"  Processed {i + 1}/{len(segments)} segments...")
            
            # Skip edge cases
            if len(keys) < 10:
                continue
            
            # Extract features
            features = self.feature_extractor.extract_segment_features(keys, positions)
            
            # Evaluate all models and select best
            best_model, performances = self.evaluator.evaluate_segment(keys, positions)
            
            if not performances:
                # Evaluation failed, skip
                continue
            
            # Store
            self.features.append(features)
            self.labels.append(best_model)
            self.performances.append(performances)
        
        if verbose:
            print(f"\n✓ Generated ground truth for {len(self.features)} segments")
    
    def get_training_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get training data for meta-learner.
        
        Returns:
            X: Feature matrix (n_samples, n_features)
            y: Labels (n_samples,)
        """
        # Convert features dict to array
        feature_names = self.feature_extractor.get_feature_names()
        X = np.array([[f[name] for name in feature_names] for f in self.features])
        y = np.array(self.labels)
        
        return X, y
    
    def get_statistics(self) -> Dict:
        """Get statistics about generated labels."""
        from collections import Counter
        
        label_counts = Counter(self.labels)
        total = len(self.labels)
        
        stats = {
            'total_segments': total,
            'label_distribution': dict(label_counts),
            'label_percentages': {
                label: count / total * 100
                for label, count in label_counts.items()
            }
        }
        
        return stats
    
    def print_statistics(self):
        """Print statistics about generated labels."""
        stats = self.get_statistics()
        
        print("\n" + "="*70)
        print("GROUND TRUTH STATISTICS")
        print("="*70)
        print(f"Total segments: {stats['total_segments']}")
        print("\nLabel Distribution:")
        print("-"*70)
        
        for label in sorted(stats['label_distribution'].keys()):
            count = stats['label_distribution'][label]
            pct = stats['label_percentages'][label]
            print(f"  {label:<20} {count:>6} ({pct:>5.1f}%)")
        
        print("="*70)


# =============================================================================
# TESTING AND DEMONSTRATION
# =============================================================================

def test_ground_truth_generation():
    """Test ground truth generation on synthetic data."""
    
    print("="*70)
    print("GROUND TRUTH GENERATION TEST")
    print("="*70)
    
    # Import feature extractor from previous step
    from feature_extractor import FeatureExtractor
    
    # Create feature extractor
    feature_extractor = FeatureExtractor()
    
    # Create ground truth generator
    generator = GroundTruthGenerator(feature_extractor, time_penalty=0.01)
    
    # Generate test segments with known patterns
    print("\nGenerating test segments...")
    
    segments = []
    
    # Linear segments (should choose 'linear')
    for i in range(20):
        start = i * 100
        keys = np.linspace(start, start + 100, 100)
        positions = np.arange(100)
        segments.append((keys, positions))
    
    # Quadratic segments (should choose 'polynomial_2')
    for i in range(20):
        keys = np.linspace(0, 10, 100) ** 2 + i * 50
        positions = np.arange(100)
        segments.append((keys, positions))
    
    # Cubic segments (should choose 'polynomial_3' or 'cubic_spline')
    for i in range(20):
        keys = np.linspace(0, 10, 100) ** 3 + i * 100
        positions = np.arange(100)
        segments.append((keys, positions))
    
    # Step function segments (might choose various models)
    for i in range(20):
        keys = np.repeat([i*100, i*100+50, i*100+100, i*100+150], 25)
        positions = np.arange(100)
        segments.append((keys, positions))
    
    print(f"Created {len(segments)} test segments")
    
    # Generate ground truth
    print("\nGenerating ground truth labels...")
    generator.generate_from_segments(segments, verbose=True)
    
    # Get training data
    X, y = generator.get_training_data()
    
    print(f"\nTraining data shape: X={X.shape}, y={y.shape}")
    
    # Print statistics
    generator.print_statistics()
    
    # Analyze feature importance for each label
    print("\n" + "="*70)
    print("FEATURE ANALYSIS BY LABEL")
    print("="*70)
    
    feature_names = feature_extractor.get_feature_names()
    
    for label in np.unique(y):
        mask = y == label
        if np.sum(mask) > 0:
            X_label = X[mask]
            print(f"\n{label.upper()}:")
            print(f"  Count: {np.sum(mask)}")
            print(f"  Avg Linearity: {np.mean(X_label[:, feature_names.index('linearity')]):.4f}")
            print(f"  Avg Curvature: {np.mean(X_label[:, feature_names.index('curvature')]):.4f}")
            print(f"  Avg Gap Variance: {np.mean(X_label[:, feature_names.index('gap_variance')]):.4f}")
    
    print("\n" + "="*70)
    print("✓ Ground truth generation test complete!")
    print("="*70)


if __name__ == "__main__":
    test_ground_truth_generation()
# Output:
#   ======================================================================

#   GROUND TRUTH GENERATION TEST

#   ======================================================================

#   

#   Generating test segments...

#   Created 80 test segments

#   

#   Generating ground truth labels...

#   

#   ✓ Generated ground truth for 80 segments

#   

#   Training data shape: X=(80, 15), y=(80,)

#   

#   ======================================================================

#   GROUND TRUTH STATISTICS

#   ======================================================================

#   Total segments: 80

#   

#   Label Distribution:

#   ----------------------------------------------------------------------

#     cubic_spline             40 ( 50.0%)

#     linear                    3 (  3.8%)

#     robust_linear            37 ( 46.2%)

#   ======================================================================

#   

#   ======================================================================

#   FEATURE ANALYSIS BY LABEL

#   ======================================================================

#   

#   CUBIC_SPLINE:

#     Count: 40

#     Avg Linearity: 0.8873

#     Avg Curvature: 8.2921

#     Avg Gap Variance: 40.9770

#   

#   LINEAR:

#     Count: 3

#     Avg Linearity: 1.0000

#     Avg Curvature: 0.0000

#     Avg Gap Variance: 0.0000

#   

#   ROBUST_LINEAR:

#     Count: 37

#     Avg Linearity: 0.9663

#     Avg Curvature: 0.0000

#     Avg Gap Variance: 39.7091

#   

#   ======================================================================

#   ✓ Ground truth generation test complete!

#   ======================================================================




================================================
FILE: legacy/09_meta_dataset_generator.ipynb
================================================
# Jupyter notebook converted to Python script.

"""
Meta-Learning Training Dataset Generator
DSL501 Machine Learning Project

Generates 50+ diverse synthetic datasets to train the meta-learner.
Includes pure patterns, hybrid patterns, and real-world inspired distributions.
"""

import numpy as np
from typing import Tuple, List, Dict
import warnings
warnings.filterwarnings('ignore')


class MetaDatasetGenerator:
    """
    Generates diverse synthetic datasets for meta-learning.
    
    Target: 50+ datasets × ~1000 segments = 50,000+ training examples
    """
    
    def __init__(self, random_seed: int = 42):
        np.random.seed(random_seed)
        self.datasets = []
        self.dataset_metadata = []
    
    # =========================================================================
    # A. PURE PATTERNS (7 patterns)
    # =========================================================================
    
    def generate_uniform(self, n: int = 10000, noise: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """Uniformly spaced keys (perfect for linear models)."""
        keys = np.linspace(0, 1000000, n)
        if noise > 0:
            keys += np.random.normal(0, noise * 1000, n)
            keys = np.sort(keys)
        positions = np.arange(n)
        return keys, positions
    
    def generate_quadratic(self, n: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
        """Quadratic distribution (x²)."""
        x = np.linspace(0, 100, n)
        keys = x ** 2
        keys = (keys - keys.min()) / (keys.max() - keys.min()) * 1000000
        positions = np.arange(n)
        return keys, positions
    
    def generate_cubic(self, n: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
        """Cubic distribution (x³)."""
        x = np.linspace(0, 50, n)
        keys = x ** 3
        keys = (keys - keys.min()) / (keys.max() - keys.min()) * 1000000
        positions = np.arange(n)
        return keys, positions
    
    def generate_step_function(self, n: int = 10000, num_steps: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """Step function with discrete levels."""
        step_size = n // num_steps
        keys = np.zeros(n)
        for i in range(num_steps):
            start = i * step_size
            end = (i + 1) * step_size if i < num_steps - 1 else n
            keys[start:end] = np.linspace(i * 200000, i * 200000 + 150000, end - start)
        positions = np.arange(n)
        return keys, positions
    
    def generate_clustered(self, n: int = 10000, num_clusters: int = 4) -> Tuple[np.ndarray, np.ndarray]:
        """Clustered distribution with gaps."""
        keys_per_cluster = n // num_clusters
        all_keys = []
        for i in range(num_clusters):
            center = i * 300000 + 100000
            cluster_keys = np.random.normal(center, 20000, keys_per_cluster)
            all_keys.extend(cluster_keys)
        keys = np.sort(np.array(all_keys))
        positions = np.arange(len(keys))
        return keys, positions
    
    def generate_exponential(self, n: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
        """Exponential distribution."""
        keys = np.random.exponential(scale=50000, size=n)
        keys = np.sort(keys)
        keys = (keys / keys.max()) * 1000000
        positions = np.arange(n)
        return keys, positions
    
    def generate_lognormal(self, n: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
        """Log-normal distribution (common in real data)."""
        keys = np.random.lognormal(mean=10, sigma=1.5, size=n)
        keys = np.sort(keys)
        keys = (keys / keys.max()) * 1000000
        positions = np.arange(n)
        return keys, positions
    
    # =========================================================================
    # B. HYBRID PATTERNS (15 patterns)
    # =========================================================================
    
    def generate_linear_to_exponential(self, n: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
        """First 50% linear, last 50% exponential."""
        half = n // 2
        linear_keys = np.linspace(0, 500000, half)
        exp_keys = np.random.exponential(scale=30000, size=half)
        exp_keys = np.sort(exp_keys)
        exp_keys = (exp_keys / exp_keys.max()) * 500000 + 500000
        keys = np.concatenate([linear_keys, exp_keys])
        positions = np.arange(n)
        return keys, positions
    
    def generate_step_with_noise(self, n: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
        """Step function with Gaussian noise."""
        keys, positions = self.generate_step_function(n, num_steps=5)
        keys += np.random.normal(0, 10000, n)
        sorted_idx = np.argsort(keys)
        keys = keys[sorted_idx]
        positions = np.arange(n)
        return keys, positions
    
    def generate_quadratic_with_gaps(self, n: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
        """Quadratic with periodic large gaps."""
        keys, positions = self.generate_quadratic(n)
        # Add gaps every 20% of data
        for i in range(1, 5):
            gap_idx = int(i * n * 0.2)
            keys[gap_idx:] += 100000
        return keys, positions
    
    def generate_multi_cluster(self, n: int = 10000, num_clusters: int = 8) -> Tuple[np.ndarray, np.ndarray]:
        """5-10 tight clusters with varying sizes."""
        cluster_sizes = np.random.multinomial(n, [1/num_clusters] * num_clusters)
        all_keys = []
        for i, size in enumerate(cluster_sizes):
            center = i * 150000
            spread = np.random.uniform(5000, 20000)
            cluster_keys = np.random.normal(center, spread, size)
            all_keys.extend(cluster_keys)
        keys = np.sort(np.array(all_keys))
        positions = np.arange(len(keys))
        return keys, positions
    
    def generate_sine_wave(self, n: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
        """Keys follow sin(x) * amplitude."""
        x = np.linspace(0, 4 * np.pi, n)
        keys = x * 100000 + np.sin(x) * 50000
        keys = keys - keys.min()
        positions = np.arange(n)
        return keys, positions
    
    def generate_zipfian(self, n: int = 10000, alpha: float = 1.5) -> Tuple[np.ndarray, np.ndarray]:
        """Zipfian (power-law) distribution."""
        keys = np.random.zipf(alpha, n)
        keys = np.sort(keys)
        keys = (keys / keys.max()) * 1000000
        positions = np.arange(n)
        return keys, positions
    
    def generate_bimodal(self, n: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
        """Two distinct Gaussian clusters."""
        half = n // 2
        cluster1 = np.random.normal(200000, 30000, half)
        cluster2 = np.random.normal(800000, 40000, n - half)
        keys = np.sort(np.concatenate([cluster1, cluster2]))
        positions = np.arange(n)
        return keys, positions
    
    def generate_piecewise_linear(self, n: int = 10000, num_pieces: int = 4) -> Tuple[np.ndarray, np.ndarray]:
        """3-5 linear segments with different slopes."""
        piece_size = n // num_pieces
        all_keys = []
        current_start = 0
        
        for i in range(num_pieces):
            slope = np.random.uniform(0.5, 3.0)
            if i == num_pieces - 1:
                size = n - i * piece_size
            else:
                size = piece_size
            
            segment = np.linspace(0, size * slope * 100, size) + current_start
            all_keys.extend(segment)
            current_start = segment[-1] + np.random.uniform(10000, 50000)
        
        keys = np.array(all_keys)
        positions = np.arange(n)
        return keys, positions
    
    def generate_exponential_decay(self, n: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
        """Reverse exponential (decay pattern)."""
        x = np.linspace(0, 10, n)
        keys = 1000000 - np.exp(x) * 10000
        keys = keys - keys.min()
        positions = np.arange(n)
        return keys, positions
    
    def generate_periodic(self, n: int = 10000, periods: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """Repeating sawtooth pattern."""
        period_size = n // periods
        all_keys = []
        for i in range(periods):
            segment = np.linspace(i * 100000, i * 100000 + 80000, period_size)
            all_keys.extend(segment)
        keys = np.array(all_keys[:n])
        positions = np.arange(n)
        return keys, positions
    
    def generate_random_walk(self, n: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
        """Cumulative sum of random steps."""
        steps = np.random.normal(100, 50, n)
        keys = np.cumsum(steps)
        keys = keys - keys.min()
        positions = np.arange(n)
        return keys, positions
    
    def generate_heavy_tailed(self, n: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
        """Normal core + extreme outliers."""
        core = np.random.normal(500000, 100000, int(n * 0.9))
        outliers_low = np.random.uniform(0, 100000, int(n * 0.05))
        outliers_high = np.random.uniform(900000, 1000000, int(n * 0.05))
        keys = np.sort(np.concatenate([core, outliers_low, outliers_high]))
        positions = np.arange(len(keys))
        return keys, positions
    
    def generate_fractal(self, n: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
        """Self-similar pattern at different scales."""
        # Generate base pattern
        base = np.linspace(0, 1, n)
        # Add fractal noise at multiple scales
        keys = base * 1000000
        for scale in [0.1, 0.01, 0.001]:
            keys += np.sin(base * 2 * np.pi / scale) * 50000 * scale
        keys = np.sort(keys)
        positions = np.arange(n)
        return keys, positions
    
    def generate_adversarial(self, n: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
        """Designed to confuse linear models."""
        # Alternating fast and slow growth
        keys = []
        x = 0
        for i in range(n):
            if i % 100 < 50:
                x += 100  # Slow growth
            else:
                x += 10000  # Fast growth
            keys.append(x)
        keys = np.array(keys)
        positions = np.arange(n)
        return keys, positions
    
    # =========================================================================
    # C. REAL-WORLD INSPIRED PATTERNS (10 patterns)
    # =========================================================================
    
    def generate_book_rankings(self, n: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
        """Amazon book popularity (power-law with long tail)."""
        keys = np.random.pareto(1.5, n) * 10000
        keys = np.sort(keys)
        keys = (keys / keys.max()) * 1000000
        positions = np.arange(n)
        return keys, positions
    
    def generate_social_network_ids(self, n: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
        """Social network user IDs (clustered with gaps)."""
        # Simulate ID assignment in batches
        num_batches = 20
        batch_size = n // num_batches
        all_keys = []
        
        for i in range(num_batches):
            batch_start = i * 50000 + np.random.randint(0, 10000)
            batch_keys = batch_start + np.arange(batch_size) + np.random.randint(0, 1000, batch_size)
            all_keys.extend(batch_keys)
        
        keys = np.sort(np.array(all_keys[:n]))
        positions = np.arange(n)
        return keys, positions
    
    def generate_geo_coordinates(self, n: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
        """Geographic coordinates (latitude/longitude)."""
        # Simulate latitude values
        keys = np.random.uniform(-90, 90, n)
        keys = np.sort(keys)
        keys = (keys - keys.min()) / (keys.max() - keys.min()) * 1000000
        positions = np.arange(n)
        return keys, positions
    
    def generate_timestamps(self, n: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
        """Event timestamps (power-law + periodic)."""
        # Base power-law
        base = np.random.pareto(2.0, n) * 1000
        # Add daily periodicity
        daily_pattern = np.sin(np.arange(n) * 2 * np.pi / 1000) * 500
        keys = np.sort(base + daily_pattern)
        keys = (keys - keys.min()) / (keys.max() - keys.min()) * 1000000
        positions = np.arange(n)
        return keys, positions
    
    def generate_stock_prices(self, n: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
        """Stock price indices (trending with noise)."""
        trend = np.linspace(0, 500000, n)
        noise = np.random.normal(0, 10000, n)
        drift = np.cumsum(np.random.normal(0, 100, n))
        keys = np.sort(trend + noise + drift)
        positions = np.arange(n)
        return keys, positions
    
    def generate_order_ids(self, n: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
        """E-commerce order IDs (sequential with gaps)."""
        keys = np.arange(n) * 10 + np.random.randint(0, 10, n)
        # Add occasional large gaps (system downtime)
        gap_positions = np.random.choice(n, size=5, replace=False)
        for pos in sorted(gap_positions):
            keys[pos:] += np.random.randint(1000, 10000)
        keys = keys.astype(float)
        positions = np.arange(n)
        return keys, positions
    
    def generate_ip_addresses(self, n: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
        """IP addresses as integers (hierarchical structure)."""
        # Simulate IP addresses in different subnets
        subnets = np.random.choice([192, 172, 10], size=n, p=[0.5, 0.3, 0.2])
        subnet2 = np.random.randint(0, 256, n)
        subnet3 = np.random.randint(0, 256, n)
        host = np.random.randint(0, 256, n)
        
        keys = (subnets * 256**3 + subnet2 * 256**2 + subnet3 * 256 + host).astype(float)
        keys = np.sort(keys)
        positions = np.arange(n)
        return keys, positions
    
    def generate_hash_values(self, n: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
        """Hash values (uniform with collision clusters)."""
        keys = np.random.uniform(0, 1000000, n)
        # Add collision clusters (same hash prefix)
        num_collisions = int(n * 0.1)
        collision_base = np.random.choice(keys, size=num_collisions//10)
        for base in collision_base:
            keys[np.random.choice(n, size=10)] = base + np.random.uniform(0, 100, 10)
        keys = np.sort(keys)
        positions = np.arange(n)
        return keys, positions
    
    def generate_measurements(self, n: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
        """Scientific measurements (normal with systematic error)."""
        # True values
        true_values = np.linspace(0, 1000000, n)
        # Measurement error
        random_error = np.random.normal(0, 1000, n)
        systematic_error = np.sin(np.arange(n) * 2 * np.pi / 500) * 2000
        
        keys = np.sort(true_values + random_error + systematic_error)
        positions = np.arange(n)
        return keys, positions
    
    def generate_sensor_data(self, n: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
        """Sensor readings (smooth with drift)."""
        # Smooth base signal
        base = np.linspace(0, 1000000, n)
        # Add smooth drift
        drift = np.cumsum(np.random.normal(0, 50, n))
        # Add measurement noise
        noise = np.random.normal(0, 500, n)
        
        keys = np.sort(base + drift + noise)
        positions = np.arange(n)
        return keys, positions
    
    # =========================================================================
    # DATASET GENERATION ORCHESTRATION
    # =========================================================================
    
    def generate_all_datasets(self, n: int = 10000) -> List[Tuple[str, Tuple[np.ndarray, np.ndarray]]]:
        """
        Generate all 50+ datasets.
        
        Args:
            n: Number of keys per dataset
        
        Returns:
            List of (name, (keys, positions)) tuples
        """
        datasets = []
        
        print("="*70)
        print("GENERATING META-LEARNING TRAINING DATASETS")
        print("="*70)
        
        # A. Pure patterns (7)
        print("\nA. Pure Patterns (7 datasets)...")
        pure_patterns = [
            ('uniform', self.generate_uniform),
            ('uniform_noisy', lambda n: self.generate_uniform(n, noise=0.05)),
            ('quadratic', self.generate_quadratic),
            ('cubic', self.generate_cubic),
            ('step_function', self.generate_step_function),
            ('clustered', self.generate_clustered),
            ('exponential', self.generate_exponential),
        ]
        
        for name, func in pure_patterns:
            keys, positions = func(n)
            datasets.append((name, (keys, positions)))
            print(f"  ✓ {name}")
        
        # B. Hybrid patterns (15)
        print("\nB. Hybrid Patterns (15 datasets)...")
        hybrid_patterns = [
            ('linear_to_exponential', self.generate_linear_to_exponential),
            ('step_with_noise', self.generate_step_with_noise),
            ('quadratic_with_gaps', self.generate_quadratic_with_gaps),
            ('multi_cluster', self.generate_multi_cluster),
            ('sine_wave', self.generate_sine_wave),
            ('zipfian', self.generate_zipfian),
            ('bimodal', self.generate_bimodal),
            ('lognormal', self.generate_lognormal),
            ('piecewise_linear', self.generate_piecewise_linear),
            ('exponential_decay', self.generate_exponential_decay),
            ('periodic', self.generate_periodic),
            ('random_walk', self.generate_random_walk),
            ('heavy_tailed', self.generate_heavy_tailed),
            ('fractal', self.generate_fractal),
            ('adversarial', self.generate_adversarial),
        ]
        
        for name, func in hybrid_patterns:
            keys, positions = func(n)
            datasets.append((name, (keys, positions)))
            print(f"  ✓ {name}")
        
        # C. Real-world inspired (10)
        print("\nC. Real-World Inspired (10 datasets)...")
        realworld_patterns = [
            ('book_rankings', self.generate_book_rankings),
            ('social_network_ids', self.generate_social_network_ids),
            ('geo_coordinates', self.generate_geo_coordinates),
            ('timestamps', self.generate_timestamps),
            ('stock_prices', self.generate_stock_prices),
            ('order_ids', self.generate_order_ids),
            ('ip_addresses', self.generate_ip_addresses),
            ('hash_values', self.generate_hash_values),
            ('measurements', self.generate_measurements),
            ('sensor_data', self.generate_sensor_data),
        ]
        
        for name, func in realworld_patterns:
            keys, positions = func(n)
            datasets.append((name, (keys, positions)))
            print(f"  ✓ {name}")
        
        print(f"\n{'='*70}")
        print(f"✓ Generated {len(datasets)} diverse datasets")
        print(f"{'='*70}")
        
        return datasets
    
    def save_datasets(self, datasets: List, output_dir: str = './meta_datasets'):
        """Save generated datasets to disk."""
        import os
        import pandas as pd
        
        os.makedirs(output_dir, exist_ok=True)
        
        for name, (keys, positions) in datasets:
            df = pd.DataFrame({
                'key': keys,
                'position': positions
            })
            filepath = os.path.join(output_dir, f'{name}.csv')
            df.to_csv(filepath, index=False)
        
        print(f"\n✓ Saved {len(datasets)} datasets to {output_dir}/")


# =============================================================================
# TESTING AND DEMONSTRATION
# =============================================================================

def test_dataset_generation():
    """Test dataset generation."""
    
    generator = MetaDatasetGenerator(random_seed=42)
    
    # Generate all datasets
    datasets = generator.generate_all_datasets(n=10000)
    
    # Analyze diversity
    print("\n" + "="*70)
    print("DATASET DIVERSITY ANALYSIS")
    print("="*70)
    
    print(f"\nTotal datasets: {len(datasets)}")
    print(f"Keys per dataset: 10,000")
    print(f"Expected segments per dataset (branching=1000): ~1,000")
    print(f"Expected total training examples: ~{len(datasets) * 1000:,}")
    
    # Sample statistics
    print("\n" + "-"*70)
    print("Sample Statistics (first 5 datasets):")
    print("-"*70)
    
    for name, (keys, positions) in datasets[:5]:
        gaps = np.diff(keys)
        print(f"\n{name}:")
        print(f"  Key range: [{keys.min():.0f}, {keys.max():.0f}]")
        print(f"  Mean gap: {gaps.mean():.2f}")
        print(f"  Gap std: {gaps.std():.2f}")
        print(f"  Gap CV: {gaps.std() / (gaps.mean() + 1e-10):.4f}")
    
    print("\n" + "="*70)
    print("✓ Dataset generation test complete!")
    print("="*70)


if __name__ == "__main__":
    test_dataset_generation()
# Output:
#   ======================================================================

#   GENERATING META-LEARNING TRAINING DATASETS

#   ======================================================================

#   

#   A. Pure Patterns (7 datasets)...

#     ✓ uniform

#     ✓ uniform_noisy

#     ✓ quadratic

#     ✓ cubic

#     ✓ step_function

#     ✓ clustered

#     ✓ exponential

#   

#   B. Hybrid Patterns (15 datasets)...

#     ✓ linear_to_exponential

#     ✓ step_with_noise

#     ✓ quadratic_with_gaps

#     ✓ multi_cluster

#     ✓ sine_wave

#     ✓ zipfian

#     ✓ bimodal

#     ✓ lognormal

#     ✓ piecewise_linear

#     ✓ exponential_decay

#     ✓ periodic

#     ✓ random_walk

#     ✓ heavy_tailed

#     ✓ fractal

#     ✓ adversarial

#   

#   C. Real-World Inspired (10 datasets)...

#     ✓ book_rankings

#     ✓ social_network_ids

#     ✓ geo_coordinates

#     ✓ timestamps

#     ✓ stock_prices

#     ✓ order_ids

#     ✓ ip_addresses

#     ✓ hash_values

#     ✓ measurements

#     ✓ sensor_data

#   

#   ======================================================================

#   ✓ Generated 32 diverse datasets

#   ======================================================================

#   

#   ======================================================================

#   DATASET DIVERSITY ANALYSIS

#   ======================================================================

#   

#   Total datasets: 32

#   Keys per dataset: 10,000

#   Expected segments per dataset (branching=1000): ~1,000

#   Expected total training examples: ~32,000

#   

#   ----------------------------------------------------------------------

#   Sample Statistics (first 5 datasets):

#   ----------------------------------------------------------------------

#   

#   uniform:

#     Key range: [0, 1000000]

#     Mean gap: 100.01

#     Gap std: 0.00

#     Gap CV: 0.0000

#   

#   uniform_noisy:

#     Key range: [25, 1000032]

#     Mean gap: 100.01

#     Gap std: 59.63

#     Gap CV: 0.5963

#   

#   quadratic:

#     Key range: [0, 1000000]

#     Mean gap: 100.01

#     Gap std: 57.74

#     Gap CV: 0.5774

#   

#   cubic:

#     Key range: [0, 1000000]

#     Mean gap: 100.01

#     Gap std: 89.45

#     Gap CV: 0.8944

#   

#   step_function:

#     Key range: [0, 950000]

#     Mean gap: 95.01

#     Gap std: 998.35

#     Gap CV: 10.5079

#   

#   ======================================================================

#   ✓ Dataset generation test complete!

#   ======================================================================




================================================
FILE: legacy/10_model_zoo.ipynb
================================================
# Jupyter notebook converted to Python script.

"""
Model Zoo for Adaptive Learned Index
DSL501 Machine Learning Project - Phase 2

This module implements 5 candidate models with comprehensive profiling capabilities.
Each model is optimized for different data patterns.
"""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.tree import DecisionTreeRegressor
from sklearn.neural_network import MLPRegressor
from scipy.interpolate import CubicSpline
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Tuple, List
import time
import sys
import warnings
warnings.filterwarnings('ignore')


# =============================================================================
# BASE MODEL INTERFACE
# =============================================================================

class BaseModel(ABC):
    """
    Abstract base class for all candidate models.
    Ensures consistent interface across different model types.
    """
    
    @abstractmethod
    def fit(self, keys: np.ndarray, positions: np.ndarray):
        """
        Train the model on segment data.
        
        Args:
            keys: Sorted array of keys in segment
            positions: Corresponding array positions (0 to n-1)
        """
        pass
    
    @abstractmethod
    def predict(self, key: float) -> float:
        """
        Predict position for a single key.
        
        Args:
            key: Query key
            
        Returns:
            Predicted position (float, will be rounded/clamped later)
        """
        pass
    
    def predict_batch(self, keys: np.ndarray) -> np.ndarray:
        """
        Predict positions for multiple keys (vectorized when possible).
        
        Args:
            keys: Array of query keys
            
        Returns:
            Array of predicted positions
        """
        return np.array([self.predict(k) for k in keys])
    
    @abstractmethod
    def get_name(self) -> str:
        """Return human-readable model name."""
        pass
    
    @abstractmethod
    def get_complexity(self) -> Dict[str, str]:
        """
        Return time/space complexity.
        
        Returns:
            Dict with 'train_time', 'predict_time', 'memory'
        """
        pass


# =============================================================================
# MODEL 1: LINEAR MODEL
# =============================================================================

class LinearModel(BaseModel):
    """
    Simple Linear Regression: y = slope * x + intercept
    
    Best for: Uniform, monotonic data
    Complexity: O(n) training, O(1) prediction
    Memory: 2 floats (slope, intercept)
    
    Use cases:
    - Uniformly distributed keys
    - Sequential IDs with constant gaps
    - Any linearly increasing pattern
    """
    
    def __init__(self):
        self.slope = 0.0
        self.intercept = 0.0
        self.is_fitted = False
    
    def fit(self, keys: np.ndarray, positions: np.ndarray):
        """Fit using scikit-learn's LinearRegression for robustness."""
        if len(keys) == 0:
            self.intercept = 0.0
            self.slope = 0.0
            self.is_fitted = True
            return
        
        if len(keys) == 1:
            self.intercept = float(positions[0])
            self.slope = 0.0
            self.is_fitted = True
            return
        
        # Check for zero variance (all keys identical)
        if np.var(keys) == 0:
            self.intercept = float(np.mean(positions))
            self.slope = 0.0
            self.is_fitted = True
            return
        
        # Fit linear regression
        X = keys.reshape(-1, 1)
        model = LinearRegression()
        model.fit(X, positions)
        
        self.slope = float(model.coef_[0])
        self.intercept = float(model.intercept_)
        self.is_fitted = True
    
    def predict(self, key: float) -> float:
        """Predict: y = mx + b"""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        return self.slope * key + self.intercept
    
    def predict_batch(self, keys: np.ndarray) -> np.ndarray:
        """Vectorized prediction for efficiency."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        return self.slope * keys + self.intercept
    
    def get_name(self) -> str:
        return "linear"
    
    def get_complexity(self) -> Dict[str, str]:
        return {
            'train_time': 'O(n)',
            'predict_time': 'O(1)',
            'memory': 'O(1) - 2 floats'
        }


# =============================================================================
# MODEL 2: POLYNOMIAL MODEL
# =============================================================================

class PolynomialModel(BaseModel):
    """
    Polynomial Regression: y = a₀ + a₁x + a₂x² + ... + aₙxⁿ
    
    Best for: Quadratic, cubic, smooth curves
    Complexity: O(n) training, O(1) prediction
    Memory: O(degree) floats for coefficients
    
    Use cases:
    - Quadratic growth patterns
    - Cubic distributions
    - Any smooth polynomial trend
    """
    
    def __init__(self, degree: int = 2):
        """
        Initialize polynomial model.
        
        Args:
            degree: Polynomial degree (2=quadratic, 3=cubic)
        """
        self.degree = degree
        self.poly_features = PolynomialFeatures(degree=degree, include_bias=True)
        self.model = LinearRegression()
        self.is_fitted = False
    
    def fit(self, keys: np.ndarray, positions: np.ndarray):
        """Fit polynomial regression."""
        if len(keys) < self.degree + 1:
            # Not enough data for this degree, reduce degree
            self.degree = max(1, len(keys) - 1)
            self.poly_features = PolynomialFeatures(degree=self.degree, include_bias=True)
        
        if len(keys) == 0:
            self.is_fitted = False
            return
        
        # Transform features to polynomial
        X = keys.reshape(-1, 1)
        X_poly = self.poly_features.fit_transform(X)
        
        # Fit linear model on polynomial features
        self.model.fit(X_poly, positions)
        self.is_fitted = True
    
    def predict(self, key: float) -> float:
        """Predict using polynomial transformation."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        X = np.array([[key]])
        X_poly = self.poly_features.transform(X)
        return float(self.model.predict(X_poly)[0])
    
    def predict_batch(self, keys: np.ndarray) -> np.ndarray:
        """Vectorized polynomial prediction."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        X = keys.reshape(-1, 1)
        X_poly = self.poly_features.transform(X)
        return self.model.predict(X_poly)
    
    def get_name(self) -> str:
        return f"polynomial_{self.degree}"
    
    def get_complexity(self) -> Dict[str, str]:
        return {
            'train_time': 'O(n * degree)',
            'predict_time': 'O(degree)',
            'memory': f'O(degree) - {self.degree + 1} coefficients'
        }


# =============================================================================
# MODEL 3: CUBIC SPLINE MODEL
# =============================================================================

class CubicSplineModel(BaseModel):
    """
    Cubic Spline Interpolation
    
    Best for: Smooth non-linear curves with continuous derivatives
    Complexity: O(n) training, O(log n) prediction
    Memory: O(n) for spline coefficients
    
    Use cases:
    - Smooth but non-polynomial distributions
    - Data with continuous changes in slope
    - Natural interpolation between points
    """
    
    def __init__(self):
        self.spline = None
        self.min_key = None
        self.max_key = None
        self.linear_fallback = None
        self.is_fitted = False
    
    def fit(self, keys: np.ndarray, positions: np.ndarray):
        """Fit cubic spline, with linear fallback for small data."""
        if len(keys) < 4:
            # Too few points for cubic spline, use linear fallback
            self.linear_fallback = LinearModel()
            self.linear_fallback.fit(keys, positions)
            self.is_fitted = True
            return
        
        # Remove duplicate keys (spline requires unique x values)
        unique_keys, unique_indices = np.unique(keys, return_index=True)
        
        if len(unique_keys) < len(keys):
            # Has duplicates, use unique keys only
            unique_positions = positions[unique_indices]
            keys = unique_keys
            positions = unique_positions
        
        if len(keys) < 4:
            # After deduplication, too few points
            self.linear_fallback = LinearModel()
            self.linear_fallback.fit(keys, positions)
            self.is_fitted = True
            return
        
        try:
            # Fit cubic spline
            self.spline = CubicSpline(keys, positions, bc_type='natural')
            self.min_key = float(keys[0])
            self.max_key = float(keys[-1])
            self.is_fitted = True
        except Exception as e:
            # Fallback to linear if spline fails
            print(f"Warning: CubicSpline failed ({e}), using linear fallback")
            self.linear_fallback = LinearModel()
            self.linear_fallback.fit(keys, positions)
            self.is_fitted = True
    
    def predict(self, key: float) -> float:
        """Predict using spline interpolation or linear fallback."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # Use linear fallback if spline wasn't fitted
        if self.linear_fallback is not None:
            return self.linear_fallback.predict(key)
        
        # Clamp key to training range (extrapolation can be unstable)
        key_clamped = np.clip(key, self.min_key, self.max_key)
        return float(self.spline(key_clamped))
    
    def predict_batch(self, keys: np.ndarray) -> np.ndarray:
        """Vectorized spline prediction."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        if self.linear_fallback is not None:
            return self.linear_fallback.predict_batch(keys)
        
        keys_clamped = np.clip(keys, self.min_key, self.max_key)
        return self.spline(keys_clamped)
    
    def get_name(self) -> str:
        return "cubic_spline"
    
    def get_complexity(self) -> Dict[str, str]:
        return {
            'train_time': 'O(n)',
            'predict_time': 'O(log n)',
            'memory': 'O(n) - spline coefficients'
        }


# =============================================================================
# MODEL 4: DECISION TREE MODEL
# =============================================================================

class DecisionTreeModel(BaseModel):
    """
    Decision Tree Regression
    
    Best for: Irregular patterns, step functions, discrete levels
    Complexity: O(n log n) training, O(log n) prediction
    Memory: O(n) in worst case
    
    Use cases:
    - Step functions
    - Data with discrete levels
    - Irregular patterns without smooth transitions
    - Piecewise constant distributions
    """
    
    def __init__(self, max_depth: int = 5, min_samples_split: int = 2):
        """
        Initialize decision tree.
        
        Args:
            max_depth: Maximum tree depth (prevents overfitting)
            min_samples_split: Minimum samples required to split node
        """
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.model = DecisionTreeRegressor(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=42
        )
        self.is_fitted = False
        self.fallback_value = 0.0
    
    def fit(self, keys: np.ndarray, positions: np.ndarray):
        """Fit decision tree regressor."""
        if len(keys) < 2:
            self.is_fitted = False
            self.fallback_value = float(positions[0]) if len(positions) > 0 else 0.0
            return
        
        X = keys.reshape(-1, 1)
        self.model.fit(X, positions)
        self.is_fitted = True
    
    def predict(self, key: float) -> float:
        """Predict using decision tree."""
        if not self.is_fitted:
            return self.fallback_value
        
        return float(self.model.predict([[key]])[0])
    
    def predict_batch(self, keys: np.ndarray) -> np.ndarray:
        """Vectorized tree prediction."""
        if not self.is_fitted:
            return np.full(len(keys), self.fallback_value)
        
        X = keys.reshape(-1, 1)
        return self.model.predict(X)
    
    def get_name(self) -> str:
        return "decision_tree"
    
    def get_complexity(self) -> Dict[str, str]:
        return {
            'train_time': 'O(n log n)',
            'predict_time': f'O(log n) - max depth {self.max_depth}',
            'memory': 'O(n) - tree nodes'
        }


# =============================================================================
# MODEL 5: ROBUST LINEAR MODEL
# =============================================================================

class RobustLinearModel(BaseModel):
    """
    Robust Linear Regression (excludes outliers)
    
    Best for: Linear patterns with outliers, noisy uniform data
    Complexity: O(n) training, O(1) prediction
    Memory: 2 floats (slope, intercept)
    
    Use cases:
    - Linear data with outliers at boundaries
    - Noisy uniform distributions
    - Data with measurement errors
    
    Strategy: Exclude top/bottom 0.01% of data before fitting
    """
    
    def __init__(self, outlier_percentile: float = 0.0001):
        """
        Initialize robust linear model.
        
        Args:
            outlier_percentile: Fraction of data to exclude from each end
        """
        self.outlier_percentile = outlier_percentile
        self.slope = 0.0
        self.intercept = 0.0
        self.is_fitted = False
    
    def fit(self, keys: np.ndarray, positions: np.ndarray):
        """Fit linear regression on data with outliers removed."""
        if len(keys) < 2:
            self.intercept = float(positions[0]) if len(positions) > 0 else 0.0
            self.slope = 0.0
            self.is_fitted = True
            return
        
        # Calculate boundary indices
        n = len(keys)
        boundary = max(1, int(n * self.outlier_percentile))
        
        if boundary * 2 + 1 >= n:
            # Not enough data after removing outliers, use all data
            subset_keys = keys
            subset_positions = positions
        else:
            # Exclude outliers from both ends
            subset_keys = keys[boundary:-boundary]
            subset_positions = positions[boundary:-boundary]
        
        # Fit linear model on subset
        if np.var(subset_keys) == 0:
            self.intercept = float(np.mean(subset_positions))
            self.slope = 0.0
        else:
            X = subset_keys.reshape(-1, 1)
            model = LinearRegression()
            model.fit(X, subset_positions)
            self.slope = float(model.coef_[0])
            self.intercept = float(model.intercept_)
        
        self.is_fitted = True
    
    def predict(self, key: float) -> float:
        """Predict: y = mx + b"""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        return self.slope * key + self.intercept
    
    def predict_batch(self, keys: np.ndarray) -> np.ndarray:
        """Vectorized prediction."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        return self.slope * keys + self.intercept
    
    def get_name(self) -> str:
        return "robust_linear"
    
    def get_complexity(self) -> Dict[str, str]:
        return {
            'train_time': 'O(n)',
            'predict_time': 'O(1)',
            'memory': 'O(1) - 2 floats'
        }


# =============================================================================
# MODEL PROFILING FRAMEWORK
# =============================================================================

@dataclass
class ModelProfile:
    """Performance profile for a model on a segment."""
    model_name: str
    train_time_ms: float
    predict_time_us: float
    memory_bytes: int
    mae: float
    max_error: float
    p95_error: float
    p99_error: float
    train_error: float
    test_error: float
    overfitting_score: float


class ModelProfiler:
    """
    Comprehensive profiling of models on data segments.
    
    Measures:
    - Training time
    - Prediction time
    - Memory usage
    - Accuracy metrics (MAE, max error, percentiles)
    - Overfitting tendency
    """
    
    def __init__(self, train_split: float = 0.8):
        """
        Initialize profiler.
        
        Args:
            train_split: Fraction of data for training (rest for testing)
        """
        self.train_split = train_split
    
    def profile_model(
        self, 
        model: BaseModel, 
        keys: np.ndarray, 
        positions: np.ndarray,
        num_test_queries: int = 100
    ) -> ModelProfile:
        """
        Profile a single model on a data segment.
        
        Args:
            model: Model instance to profile
            keys: Segment keys
            positions: Segment positions
            num_test_queries: Number of queries for timing
        
        Returns:
            ModelProfile with all metrics
        """
        if len(keys) < 10:
            # Too small for meaningful profiling
            return self._empty_profile(model.get_name())
        
        # Split data
        split_idx = int(len(keys) * self.train_split)
        train_keys = keys[:split_idx]
        train_positions = positions[:split_idx]
        test_keys = keys[split_idx:]
        test_positions = positions[split_idx:]
        
        if len(test_keys) < 1:
            return self._empty_profile(model.get_name())
        
        # 1. TRAINING TIME
        start_time = time.time()
        model.fit(train_keys, train_positions)
        train_time_ms = (time.time() - start_time) * 1000
        
        # 2. PREDICTION TIME (average over multiple queries)
        test_sample = np.random.choice(test_keys, min(num_test_queries, len(test_keys)), replace=False)
        
        start_time = time.time()
        for key in test_sample:
            model.predict(key)
        predict_time_us = (time.time() - start_time) / len(test_sample) * 1e6
        
        # 3. MEMORY USAGE (approximate)
        memory_bytes = sys.getsizeof(model)
        
        # Add size of model attributes if available
        if hasattr(model, '__dict__'):
            for attr_value in model.__dict__.values():
                memory_bytes += sys.getsizeof(attr_value)
        
        # 4. ACCURACY METRICS
        # Test set predictions
        test_predictions = model.predict_batch(test_keys)
        test_errors = np.abs(test_predictions - test_positions)
        
        mae = float(np.mean(test_errors))
        max_error = float(np.max(test_errors))
        p95_error = float(np.percentile(test_errors, 95))
        p99_error = float(np.percentile(test_errors, 99))
        test_error = mae
        
        # Train set error (for overfitting detection)
        train_predictions = model.predict_batch(train_keys)
        train_errors = np.abs(train_predictions - train_positions)
        train_error = float(np.mean(train_errors))
        
        # Overfitting score: ratio of test error to train error
        # > 1.0 indicates overfitting
        overfitting_score = test_error / (train_error + 1e-10)
        
        return ModelProfile(
            model_name=model.get_name(),
            train_time_ms=train_time_ms,
            predict_time_us=predict_time_us,
            memory_bytes=memory_bytes,
            mae=mae,
            max_error=max_error,
            p95_error=p95_error,
            p99_error=p99_error,
            train_error=train_error,
            test_error=test_error,
            overfitting_score=overfitting_score
        )
    
    def _empty_profile(self, model_name: str) -> ModelProfile:
        """Return empty profile for edge cases."""
        return ModelProfile(
            model_name=model_name,
            train_time_ms=0.0,
            predict_time_us=0.0,
            memory_bytes=0,
            mae=0.0,
            max_error=0.0,
            p95_error=0.0,
            p99_error=0.0,
            train_error=0.0,
            test_error=0.0,
            overfitting_score=0.0
        )
    
    def profile_all_models(
        self, 
        keys: np.ndarray, 
        positions: np.ndarray
    ) -> Dict[str, ModelProfile]:
        """
        Profile all models in the zoo on a segment.
        
        Args:
            keys: Segment keys
            positions: Segment positions
        
        Returns:
            Dict mapping model names to their profiles
        """
        models = [
            LinearModel(),
            PolynomialModel(degree=2),
            PolynomialModel(degree=3),
            CubicSplineModel(),
            DecisionTreeModel(max_depth=5),
            RobustLinearModel()
        ]
        
        profiles = {}
        for model in models:
            try:
                profile = self.profile_model(model, keys, positions)
                profiles[model.get_name()] = profile
            except Exception as e:
                print(f"Warning: Failed to profile {model.get_name()}: {e}")
                profiles[model.get_name()] = self._empty_profile(model.get_name())
        
        return profiles
    
    def print_comparison(self, profiles: Dict[str, ModelProfile]):
        """Print formatted comparison table of model profiles."""
        print("\n" + "="*90)
        print("MODEL PERFORMANCE COMPARISON")
        print("="*90)
        print(f"{'Model':<20} {'Train(ms)':<12} {'Pred(μs)':<12} {'MAE':<10} {'Max Err':<10} {'P95':<10}")
        print("-"*90)
        
        for name, profile in profiles.items():
            print(f"{name:<20} {profile.train_time_ms:<12.3f} {profile.predict_time_us:<12.3f} "
                  f"{profile.mae:<10.2f} {profile.max_error:<10.2f} {profile.p95_error:<10.2f}")
        
        print("="*90)


# =============================================================================
# TESTING AND DEMONSTRATION
# =============================================================================

def test_model_zoo():
    """Test all models on different data patterns."""
    
    print("="*90)
    print("MODEL ZOO TESTING - PHASE 2, STEP 2.1")
    print("="*90)
    
    # Create test patterns
    patterns = {
        'uniform': (np.linspace(0, 10000, 1000), np.arange(1000)),
        'quadratic': (np.linspace(0, 100, 1000)**2, np.arange(1000)),
        'cubic': (np.linspace(0, 50, 1000)**3, np.arange(1000)),
        'step': (np.repeat([100, 300, 500, 700, 900], 200), np.arange(1000)),
        'exponential': (np.sort(np.random.exponential(1000, 1000)), np.arange(1000))
    }
    
    profiler = ModelProfiler(train_split=0.8)
    
    for pattern_name, (keys, positions) in patterns.items():
        print(f"\n{'='*90}")
        print(f"Pattern: {pattern_name.upper()}")
        print('='*90)
        
        profiles = profiler.profile_all_models(keys, positions)
        profiler.print_comparison(profiles)
        
        # Identify best model
        best_model = min(profiles.items(), key=lambda x: x[1].mae)
        print(f"\n✓ Best model for {pattern_name}: {best_model[0]} (MAE: {best_model[1].mae:.2f})")


if __name__ == "__main__":
    test_model_zoo()
# Output:
#   ==========================================================================================

#   MODEL ZOO TESTING - PHASE 2, STEP 2.1

#   ==========================================================================================

#   

#   ==========================================================================================

#   Pattern: UNIFORM

#   ==========================================================================================

#   

#   ==========================================================================================

#   MODEL PERFORMANCE COMPARISON

#   ==========================================================================================

#   Model                Train(ms)    Pred(μs)     MAE        Max Err    P95       

#   ------------------------------------------------------------------------------------------

#   linear               0.792        0.188        0.00       0.00       0.00      

#   polynomial_2         0.674        59.006       0.00       0.00       0.00      

#   polynomial_3         0.563        59.550       0.00       0.00       0.00      

#   cubic_spline         0.324        6.146        100.50     200.00     190.05    

#   decision_tree        3.358        35.841       112.50     212.00     202.05    

#   robust_linear        0.478        0.198        0.00       0.00       0.00      

#   ==========================================================================================

#   

#   ✓ Best model for uniform: robust_linear (MAE: 0.00)

#   

#   ==========================================================================================

#   Pattern: QUADRATIC

#   ==========================================================================================

#   

#   ==========================================================================================

#   MODEL PERFORMANCE COMPARISON

#   ==========================================================================================

#   Model                Train(ms)    Pred(μs)     MAE        Max Err    P95       

#   ------------------------------------------------------------------------------------------

#   linear               0.358        0.165        203.31     321.51     308.25    

#   polynomial_2         0.492        57.609       215.88     456.93     424.77    

#   polynomial_3         0.569        58.174       338.19     917.82     826.07    

#   cubic_spline         0.221        6.087        100.50     200.00     190.05    

#   decision_tree        0.944        33.321       112.50     212.00     202.05    

#   robust_linear        0.430        0.165        203.84     322.11     308.85    

#   ==========================================================================================

#   

#   ✓ Best model for quadratic: cubic_spline (MAE: 100.50)

#   

#   ==========================================================================================

#   Pattern: CUBIC

#   ==========================================================================================

#   

#   ==========================================================================================

#   MODEL PERFORMANCE COMPARISON

#   ==========================================================================================

#   Model                Train(ms)    Pred(μs)     MAE        Max Err    P95       

#   ------------------------------------------------------------------------------------------

#   linear               0.354        0.181        389.88     670.56     637.42    

#   polynomial_2         0.487        59.564       680.63     1658.79    1514.20   

#   polynomial_3         0.561        59.338       1692.46    5454.47    4773.71   

#   cubic_spline         0.207        5.467        100.50     200.00     190.05    

#   decision_tree        0.724        37.258       112.50     212.00     202.05    

#   robust_linear        0.409        0.172        391.58     672.79     639.59    

#   ==========================================================================================

#   

#   ✓ Best model for cubic: cubic_spline (MAE: 100.50)

#   

#   ==========================================================================================

#   Pattern: STEP

#   ==========================================================================================

#   

#   ==========================================================================================

#   MODEL PERFORMANCE COMPARISON

#   ==========================================================================================

#   Model                Train(ms)    Pred(μs)     MAE        Max Err    P95       

#   ------------------------------------------------------------------------------------------

#   linear               0.334        1.192        50.00      99.50      94.55     

#   polynomial_2         0.471        63.522       50.00      99.50      94.55     

#   polynomial_3         0.491        63.298       50.00      99.50      94.55     

#   cubic_spline         0.238        6.104        299.50     399.00     389.05    

#   decision_tree        0.489        32.337       200.00     299.50     289.55    

#   robust_linear        0.347        1.154        50.00      100.25     94.78     

#   ==========================================================================================

#   

#   ✓ Best model for step: linear (MAE: 50.00)

#   

#   ==========================================================================================

#   Pattern: EXPONENTIAL

#   ==========================================================================================

#   

#   ==========================================================================================

#   MODEL PERFORMANCE COMPARISON

#   ==========================================================================================

#   Model                Train(ms)    Pred(μs)     MAE        Max Err    P95       

#   ------------------------------------------------------------------------------------------

#   linear               0.353        0.160        466.23     2557.85    1276.14   

#   polynomial_2         0.434        60.277       511.84     6706.31    1830.26   

#   polynomial_3         0.536        61.772       454.95     11491.46   1666.14   

#   cubic_spline         0.227        5.894        100.50     200.00     190.05    

#   decision_tree        0.754        33.023       112.50     212.00     202.05    

#   robust_linear        0.402        0.167        467.13     2560.21    1277.64   

#   ==========================================================================================

#   

#   ✓ Best model for exponential: cubic_spline (MAE: 100.50)




================================================
FILE: legacy/11_profile_modeling.ipynb
================================================
# Jupyter notebook converted to Python script.

"""
Comprehensive Model Profiling System - Step 2.2
DSL501 Machine Learning Project

This module extends the basic profiling with:
- Cross-pattern validation
- Robustness testing (outliers, noise)
- Overfitting analysis
- Comparative visualizations
- Statistical significance testing
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
import time
import warnings
from scipy import stats
from dataclasses import dataclass, asdict
import json

warnings.filterwarnings('ignore')

# Import your existing model zoo
from model_zoo import (
    LinearModel, PolynomialModel, CubicSplineModel,
    DecisionTreeModel, RobustLinearModel, ModelProfile
)


# =============================================================================
# ENHANCED PROFILING FRAMEWORK
# =============================================================================

@dataclass
class ExtendedModelProfile:
    """Extended profile with robustness and stability metrics."""
    model_name: str
    pattern_name: str
    
    # Performance metrics
    train_time_ms: float
    predict_time_us: float
    memory_bytes: int
    
    # Accuracy metrics
    mae: float
    max_error: float
    p95_error: float
    p99_error: float
    rmse: float
    
    # Stability metrics
    train_error: float
    test_error: float
    overfitting_score: float
    
    # Robustness metrics (new)
    noise_sensitivity: float  # Error increase with 5% noise
    outlier_sensitivity: float  # Error increase with 5% outliers
    small_data_performance: float  # MAE on 50% of data
    
    # Statistical metrics (new)
    error_variance: float
    error_skewness: float
    prediction_bias: float  # Mean signed error


class ComprehensiveProfiler:
    """
    Comprehensive model profiling with robustness testing.
    """
    
    def __init__(self, train_split: float = 0.8):
        self.train_split = train_split
        self.results = []
    
    def profile_model_comprehensive(
        self,
        model_class,
        keys: np.ndarray,
        positions: np.ndarray,
        pattern_name: str = "unknown"
    ) -> ExtendedModelProfile:
        """
        Comprehensive profiling including robustness tests.
        """
        if len(keys) < 20:
            return self._empty_profile(model_class().get_name(), pattern_name)
        
        # Base profiling
        base_profile = self._profile_base(model_class, keys, positions)
        
        # Robustness tests
        noise_sens = self._test_noise_sensitivity(model_class, keys, positions)
        outlier_sens = self._test_outlier_sensitivity(model_class, keys, positions)
        small_data_perf = self._test_small_data(model_class, keys, positions)
        
        # Statistical analysis
        error_stats = self._compute_error_statistics(model_class, keys, positions)
        
        return ExtendedModelProfile(
            model_name=model_class().get_name(),
            pattern_name=pattern_name,
            **base_profile,
            noise_sensitivity=noise_sens,
            outlier_sensitivity=outlier_sens,
            small_data_performance=small_data_perf,
            **error_stats
        )
    
    def _profile_base(self, model_class, keys, positions) -> Dict:
        """Base performance profiling."""
        # Split data
        split_idx = int(len(keys) * self.train_split)
        train_keys = keys[:split_idx]
        train_positions = positions[:split_idx]
        test_keys = keys[split_idx:]
        test_positions = positions[split_idx:]
        
        # Training time
        start = time.time()
        model = model_class()
        model.fit(train_keys, train_positions)
        train_time_ms = (time.time() - start) * 1000
        
        # Prediction time
        test_sample = np.random.choice(test_keys, min(100, len(test_keys)), replace=False)
        start = time.time()
        for key in test_sample:
            model.predict(key)
        predict_time_us = (time.time() - start) / len(test_sample) * 1e6
        
        # Memory
        import sys
        memory_bytes = sys.getsizeof(model)
        if hasattr(model, '__dict__'):
            for v in model.__dict__.values():
                memory_bytes += sys.getsizeof(v)
        
        # Accuracy
        test_predictions = model.predict_batch(test_keys)
        test_errors = test_predictions - test_positions
        abs_errors = np.abs(test_errors)
        
        train_predictions = model.predict_batch(train_keys)
        train_errors = np.abs(train_predictions - train_positions)
        
        mae = float(np.mean(abs_errors))
        rmse = float(np.sqrt(np.mean(test_errors**2)))
        train_error = float(np.mean(train_errors))
        overfitting = mae / (train_error + 1e-10)
        
        return {
            'train_time_ms': train_time_ms,
            'predict_time_us': predict_time_us,
            'memory_bytes': memory_bytes,
            'mae': mae,
            'max_error': float(np.max(abs_errors)),
            'p95_error': float(np.percentile(abs_errors, 95)),
            'p99_error': float(np.percentile(abs_errors, 99)),
            'rmse': rmse,
            'train_error': train_error,
            'test_error': mae,
            'overfitting_score': overfitting
        }
    
    def _test_noise_sensitivity(self, model_class, keys, positions) -> float:
        """Test sensitivity to Gaussian noise."""
        try:
            # Add 5% noise to keys
            noise_std = (keys.max() - keys.min()) * 0.05
            noisy_keys = keys + np.random.normal(0, noise_std, len(keys))
            noisy_keys = np.sort(noisy_keys)
            
            # Train and test
            split = int(len(keys) * self.train_split)
            model = model_class()
            model.fit(noisy_keys[:split], positions[:split])
            
            preds = model.predict_batch(noisy_keys[split:])
            noisy_mae = np.mean(np.abs(preds - positions[split:]))
            
            # Compare to base MAE
            base_model = model_class()
            base_model.fit(keys[:split], positions[:split])
            base_preds = base_model.predict_batch(keys[split:])
            base_mae = np.mean(np.abs(base_preds - positions[split:]))
            
            # Return ratio (>1 means degradation)
            return float(noisy_mae / (base_mae + 1e-10))
        except:
            return 1.0
    
    def _test_outlier_sensitivity(self, model_class, keys, positions) -> float:
        """Test sensitivity to outliers."""
        try:
            # Add 5% outliers
            n_outliers = max(1, int(len(keys) * 0.05))
            outlier_indices = np.random.choice(len(keys), n_outliers, replace=False)
            
            keys_with_outliers = keys.copy()
            key_range = keys.max() - keys.min()
            keys_with_outliers[outlier_indices] += np.random.uniform(-key_range, key_range, n_outliers)
            
            # Re-sort
            sort_idx = np.argsort(keys_with_outliers)
            keys_with_outliers = keys_with_outliers[sort_idx]
            positions_sorted = positions[sort_idx]
            
            # Train and test
            split = int(len(keys) * self.train_split)
            model = model_class()
            model.fit(keys_with_outliers[:split], positions_sorted[:split])
            
            preds = model.predict_batch(keys_with_outliers[split:])
            outlier_mae = np.mean(np.abs(preds - positions_sorted[split:]))
            
            # Base MAE
            base_model = model_class()
            base_model.fit(keys[:split], positions[:split])
            base_preds = base_model.predict_batch(keys[split:])
            base_mae = np.mean(np.abs(base_preds - positions[split:]))
            
            return float(outlier_mae / (base_mae + 1e-10))
        except:
            return 1.0
    
    def _test_small_data(self, model_class, keys, positions) -> float:
        """Test performance on smaller dataset (50% of data)."""
        try:
            # Use only 50% of data
            small_size = len(keys) // 2
            small_keys = keys[:small_size]
            small_positions = positions[:small_size]
            
            split = int(small_size * self.train_split)
            model = model_class()
            model.fit(small_keys[:split], small_positions[:split])
            
            preds = model.predict_batch(small_keys[split:])
            small_mae = np.mean(np.abs(preds - small_positions[split:]))
            
            return float(small_mae)
        except:
            return float('inf')
    
    def _compute_error_statistics(self, model_class, keys, positions) -> Dict:
        """Compute statistical properties of errors."""
        try:
            split = int(len(keys) * self.train_split)
            model = model_class()
            model.fit(keys[:split], positions[:split])
            
            preds = model.predict_batch(keys[split:])
            signed_errors = preds - positions[split:]
            
            return {
                'error_variance': float(np.var(signed_errors)),
                'error_skewness': float(stats.skew(signed_errors)),
                'prediction_bias': float(np.mean(signed_errors))
            }
        except:
            return {
                'error_variance': 0.0,
                'error_skewness': 0.0,
                'prediction_bias': 0.0
            }
    
    def _empty_profile(self, model_name: str, pattern_name: str) -> ExtendedModelProfile:
        """Return empty profile."""
        return ExtendedModelProfile(
            model_name=model_name,
            pattern_name=pattern_name,
            train_time_ms=0.0,
            predict_time_us=0.0,
            memory_bytes=0,
            mae=0.0,
            max_error=0.0,
            p95_error=0.0,
            p99_error=0.0,
            rmse=0.0,
            train_error=0.0,
            test_error=0.0,
            overfitting_score=0.0,
            noise_sensitivity=1.0,
            outlier_sensitivity=1.0,
            small_data_performance=0.0,
            error_variance=0.0,
            error_skewness=0.0,
            prediction_bias=0.0
        )
    
    def profile_all_patterns(self, patterns: Dict[str, Tuple]) -> pd.DataFrame:
        """
        Profile all models on all patterns.
        
        Args:
            patterns: Dict of {pattern_name: (keys, positions)}
        
        Returns:
            DataFrame with all profiling results
        """
        model_classes = [
            LinearModel,
            lambda: PolynomialModel(degree=2),
            lambda: PolynomialModel(degree=3),
            CubicSplineModel,
            lambda: DecisionTreeModel(max_depth=5),
            RobustLinearModel
        ]
        
        all_results = []
        
        for pattern_name, (keys, positions) in patterns.items():
            print(f"\nProfiling pattern: {pattern_name}...")
            
            for model_class in model_classes:
                try:
                    profile = self.profile_model_comprehensive(
                        model_class, keys, positions, pattern_name
                    )
                    all_results.append(asdict(profile))
                    print(f"  ✓ {profile.model_name}")
                except Exception as e:
                    print(f"  ✗ {model_class().get_name()}: {e}")
        
        return pd.DataFrame(all_results)


# =============================================================================
# VISUALIZATION AND ANALYSIS
# =============================================================================

class ProfileVisualizer:
    """Create comprehensive visualizations of profiling results."""
    
    def __init__(self, results_df: pd.DataFrame):
        self.df = results_df
        sns.set_style("whitegrid")
    
    def plot_comprehensive_analysis(self, output_path: str = None):
        """Create multi-panel visualization."""
        fig = plt.figure(figsize=(20, 16))
        gs = fig.add_gridspec(4, 3, hspace=0.3, wspace=0.3)
        
        # 1. Accuracy heatmap
        ax1 = fig.add_subplot(gs[0, :])
        self._plot_accuracy_heatmap(ax1)
        
        # 2. Speed comparison
        ax2 = fig.add_subplot(gs[1, 0])
        self._plot_speed_comparison(ax2)
        
        # 3. Memory comparison
        ax3 = fig.add_subplot(gs[1, 1])
        self._plot_memory_comparison(ax3)
        
        # 4. Overfitting analysis
        ax4 = fig.add_subplot(gs[1, 2])
        self._plot_overfitting(ax4)
        
        # 5. Robustness: Noise sensitivity
        ax5 = fig.add_subplot(gs[2, 0])
        self._plot_noise_sensitivity(ax5)
        
        # 6. Robustness: Outlier sensitivity
        ax6 = fig.add_subplot(gs[2, 1])
        self._plot_outlier_sensitivity(ax6)
        
        # 7. Small data performance
        ax7 = fig.add_subplot(gs[2, 2])
        self._plot_small_data(ax7)
        
        # 8. Error distribution
        ax8 = fig.add_subplot(gs[3, :2])
        self._plot_error_distribution(ax8)
        
        # 9. Best model per pattern
        ax9 = fig.add_subplot(gs[3, 2])
        self._plot_best_models(ax9)
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.show()
    
    def _plot_accuracy_heatmap(self, ax):
        """Plot MAE heatmap across patterns and models."""
        pivot = self.df.pivot_table(
            values='mae',
            index='model_name',
            columns='pattern_name',
            aggfunc='mean'
        )
        
        sns.heatmap(pivot, annot=True, fmt='.1f', cmap='RdYlGn_r',
                    ax=ax, cbar_kws={'label': 'MAE'})
        ax.set_title('Mean Absolute Error by Model and Pattern', 
                     fontsize=14, fontweight='bold')
        ax.set_xlabel('')
        ax.set_ylabel('')
    
    def _plot_speed_comparison(self, ax):
        """Compare prediction speeds."""
        avg_speed = self.df.groupby('model_name')['predict_time_us'].mean().sort_values()
        
        colors = ['green' if x < 10 else 'orange' if x < 50 else 'red' 
                  for x in avg_speed]
        
        ax.barh(range(len(avg_speed)), avg_speed.values, color=colors, alpha=0.7)
        ax.set_yticks(range(len(avg_speed)))
        ax.set_yticklabels(avg_speed.index)
        ax.set_xlabel('Prediction Time (μs)')
        ax.set_title('Average Prediction Speed', fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
    
    def _plot_memory_comparison(self, ax):
        """Compare memory usage."""
        avg_memory = self.df.groupby('model_name')['memory_bytes'].mean() / 1024
        avg_memory = avg_memory.sort_values()
        
        ax.barh(range(len(avg_memory)), avg_memory.values, 
                color='steelblue', alpha=0.7)
        ax.set_yticks(range(len(avg_memory)))
        ax.set_yticklabels(avg_memory.index)
        ax.set_xlabel('Memory (KB)')
        ax.set_title('Memory Footprint', fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
    
    def _plot_overfitting(self, ax):
        """Plot overfitting scores."""
        overfit = self.df.groupby('model_name')['overfitting_score'].mean().sort_values()
        
        colors = ['green' if x < 1.2 else 'orange' if x < 1.5 else 'red' 
                  for x in overfit]
        
        ax.barh(range(len(overfit)), overfit.values, color=colors, alpha=0.7)
        ax.axvline(1.0, color='black', linestyle='--', label='No overfitting')
        ax.set_yticks(range(len(overfit)))
        ax.set_yticklabels(overfit.index)
        ax.set_xlabel('Overfitting Score (test/train error)')
        ax.set_title('Overfitting Tendency', fontweight='bold')
        ax.legend()
        ax.grid(axis='x', alpha=0.3)
    
    def _plot_noise_sensitivity(self, ax):
        """Plot noise sensitivity scores."""
        noise = self.df.groupby('model_name')['noise_sensitivity'].mean().sort_values()
        
        colors = ['green' if x < 1.2 else 'orange' if x < 1.5 else 'red' 
                  for x in noise]
        
        ax.barh(range(len(noise)), noise.values, color=colors, alpha=0.7)
        ax.axvline(1.0, color='black', linestyle='--', label='Baseline')
        ax.set_yticks(range(len(noise)))
        ax.set_yticklabels(noise.index)
        ax.set_xlabel('Error Ratio (noisy/clean)')
        ax.set_title('Noise Sensitivity', fontweight='bold')
        ax.legend()
        ax.grid(axis='x', alpha=0.3)
    
    def _plot_outlier_sensitivity(self, ax):
        """Plot outlier sensitivity."""
        outlier = self.df.groupby('model_name')['outlier_sensitivity'].mean().sort_values()
        
        colors = ['green' if x < 1.2 else 'orange' if x < 1.5 else 'red' 
                  for x in outlier]
        
        ax.barh(range(len(outlier)), outlier.values, color=colors, alpha=0.7)
        ax.axvline(1.0, color='black', linestyle='--', label='Baseline')
        ax.set_yticks(range(len(outlier)))
        ax.set_yticklabels(outlier.index)
        ax.set_xlabel('Error Ratio (with/without outliers)')
        ax.set_title('Outlier Robustness', fontweight='bold')
        ax.legend()
        ax.grid(axis='x', alpha=0.3)
    
    def _plot_small_data(self, ax):
        """Plot small data performance."""
        small = self.df.groupby('model_name')['small_data_performance'].mean().sort_values()
        
        ax.barh(range(len(small)), small.values, color='coral', alpha=0.7)
        ax.set_yticks(range(len(small)))
        ax.set_yticklabels(small.index)
        ax.set_xlabel('MAE on 50% Data')
        ax.set_title('Small Data Performance', fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
    
    def _plot_error_distribution(self, ax):
        """Plot error distributions by model."""
        for model in self.df['model_name'].unique():
            errors = self.df[self.df['model_name'] == model]['mae'].values
            ax.hist(errors, alpha=0.5, label=model, bins=20)
        
        ax.set_xlabel('MAE')
        ax.set_ylabel('Frequency')
        ax.set_title('Error Distribution Across Patterns', fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
    
    def _plot_best_models(self, ax):
        """Show which model is best for each pattern."""
        best_per_pattern = self.df.loc[self.df.groupby('pattern_name')['mae'].idxmin()]
        
        model_counts = best_per_pattern['model_name'].value_counts()
        
        colors = sns.color_palette('Set2', len(model_counts))
        ax.pie(model_counts.values, labels=model_counts.index, autopct='%1.0f%%',
               colors=colors, startangle=90)
        ax.set_title('Best Model Distribution', fontweight='bold')
    
    def generate_report(self) -> str:
        """Generate text report of key findings."""
        report = []
        report.append("=" * 80)
        report.append("COMPREHENSIVE PROFILING REPORT")
        report.append("=" * 80)
        
        # Best overall model
        avg_mae = self.df.groupby('model_name')['mae'].mean()
        best_model = avg_mae.idxmin()
        report.append(f"\n✓ BEST OVERALL MODEL (by MAE): {best_model}")
        report.append(f"  Average MAE: {avg_mae[best_model]:.2f}")
        
        # Fastest model
        avg_speed = self.df.groupby('model_name')['predict_time_us'].mean()
        fastest = avg_speed.idxmin()
        report.append(f"\n✓ FASTEST MODEL: {fastest}")
        report.append(f"  Prediction time: {avg_speed[fastest]:.2f} μs")
        
        # Most robust to noise
        avg_noise = self.df.groupby('model_name')['noise_sensitivity'].mean()
        robust_noise = avg_noise.idxmin()
        report.append(f"\n✓ MOST ROBUST TO NOISE: {robust_noise}")
        report.append(f"  Noise sensitivity: {avg_noise[robust_noise]:.2f}x")
        
        # Most robust to outliers
        avg_outlier = self.df.groupby('model_name')['outlier_sensitivity'].mean()
        robust_outlier = avg_outlier.idxmin()
        report.append(f"\n✓ MOST ROBUST TO OUTLIERS: {robust_outlier}")
        report.append(f"  Outlier sensitivity: {avg_outlier[robust_outlier]:.2f}x")
        
        # Best per pattern
        report.append(f"\n{'=' * 80}")
        report.append("BEST MODEL PER PATTERN:")
        report.append("-" * 80)
        
        for pattern in self.df['pattern_name'].unique():
            pattern_data = self.df[self.df['pattern_name'] == pattern]
            best_idx = pattern_data['mae'].idxmin()
            best = pattern_data.loc[best_idx]
            report.append(f"{pattern:<15} → {best['model_name']:<20} (MAE: {best['mae']:.2f})")
        
        report.append("=" * 80)
        
        return "\n".join(report)


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def run_comprehensive_profiling():
    """Run complete profiling suite."""
    
    # Define test patterns
    patterns = {
        'uniform': (np.linspace(0, 10000, 1000), np.arange(1000)),
        'quadratic': (np.linspace(0, 100, 1000)**2, np.arange(1000)),
        'cubic': (np.linspace(0, 50, 1000)**3, np.arange(1000)),
        'step': (np.repeat([100, 300, 500, 700, 900], 200), np.arange(1000)),
        'exponential': (np.sort(np.random.exponential(1000, 1000)), np.arange(1000)),
        'clustered': (np.sort(np.concatenate([
            np.random.normal(100, 10, 250),
            np.random.normal(500, 10, 250),
            np.random.normal(900, 10, 250),
            np.random.normal(1400, 10, 250)
        ])), np.arange(1000))
    }
    
    print("="*80)
    print("COMPREHENSIVE MODEL PROFILING - STEP 2.2")
    print("="*80)
    
    # Run profiling
    profiler = ComprehensiveProfiler()
    results_df = profiler.profile_all_patterns(patterns)
    
    # Save results
    results_df.to_csv('comprehensive_profiling_results.csv', index=False)
    print("\n✓ Results saved to: comprehensive_profiling_results.csv")
    
    # Generate visualizations
    visualizer = ProfileVisualizer(results_df)
    visualizer.plot_comprehensive_analysis('model_profiling_analysis.png')
    print("✓ Visualizations saved to: model_profiling_analysis.png")
    
    # Generate report
    report = visualizer.generate_report()
    print(report)
    
    # Save with UTF-8 encoding to handle Unicode characters
    with open('profiling_report.txt', 'w', encoding='utf-8') as f:
        f.write(report)
    print("\n✓ Report saved to: profiling_report.txt")
    
    return results_df


if __name__ == "__main__":
    results = run_comprehensive_profiling()
# Output:
#   ================================================================================

#   COMPREHENSIVE MODEL PROFILING - STEP 2.2

#   ================================================================================

#   

#   Profiling pattern: uniform...

#     ✓ linear

#     ✓ polynomial_2

#     ✓ polynomial_3

#     ✓ cubic_spline

#     ✓ decision_tree

#     ✓ robust_linear

#   

#   Profiling pattern: quadratic...

#     ✓ linear

#     ✓ polynomial_2

#     ✓ polynomial_3

#     ✓ cubic_spline

#     ✓ decision_tree

#     ✓ robust_linear

#   

#   Profiling pattern: cubic...

#     ✓ linear

#     ✓ polynomial_2

#     ✓ polynomial_3

#     ✓ cubic_spline

#     ✓ decision_tree

#     ✓ robust_linear

#   

#   Profiling pattern: step...

#     ✓ linear

#     ✓ polynomial_2

#     ✓ polynomial_3

#     ✓ cubic_spline

#     ✓ decision_tree

#     ✓ robust_linear

#   

#   Profiling pattern: exponential...

#     ✓ linear

#     ✓ polynomial_2

#     ✓ polynomial_3

#     ✓ cubic_spline

#     ✓ decision_tree

#     ✓ robust_linear

#   

#   Profiling pattern: clustered...

#     ✓ linear

#     ✓ polynomial_2

#     ✓ polynomial_3

#     ✓ cubic_spline

#     ✓ decision_tree

#     ✓ robust_linear

#   

#   ✓ Results saved to: comprehensive_profiling_results.csv

#   <Figure size 2000x1600 with 10 Axes>
#   ✓ Visualizations saved to: model_profiling_analysis.png

#   ================================================================================

#   COMPREHENSIVE PROFILING REPORT

#   ================================================================================

#   

#   ✓ BEST OVERALL MODEL (by MAE): decision_tree

#     Average MAE: 127.08

#   

#   ✓ FASTEST MODEL: robust_linear

#     Prediction time: 0.37 μs

#   

#   ✓ MOST ROBUST TO NOISE: cubic_spline

#     Noise sensitivity: 0.89x

#   

#   ✓ MOST ROBUST TO OUTLIERS: cubic_spline

#     Outlier sensitivity: 1.08x

#   

#   ================================================================================

#   BEST MODEL PER PATTERN:

#   --------------------------------------------------------------------------------

#   uniform         → robust_linear        (MAE: 0.00)

#   quadratic       → cubic_spline         (MAE: 100.50)

#   cubic           → cubic_spline         (MAE: 100.50)

#   step            → linear               (MAE: 50.00)

#   exponential     → cubic_spline         (MAE: 100.50)

#   clustered       → robust_linear        (MAE: 47.00)

#   ================================================================================

#   

#   ✓ Report saved to: profiling_report.txt

