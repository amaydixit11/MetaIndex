"""
Complete Meta-Learning Dataset Generator - ALL 32 PATTERNS
DSL501 Machine Learning Project

Generates diverse synthetic datasets for meta-learner training.
Target: 32 datasets × 1000 segments = 32,000+ training examples
"""

import numpy as np
from typing import Tuple, List


class MetaDatasetGenerator:
    """Generate 32 diverse synthetic datasets for meta-learning."""
    
    def __init__(self, random_seed: int = 42):
        np.random.seed(random_seed)
    
    def generate_all_datasets(self, n: int = 10000) -> List[Tuple[str, Tuple[np.ndarray, np.ndarray]]]:
        """
        Generate all 32 datasets.
        
        Args:
            n: Number of keys per dataset
        
        Returns:
            List of (dataset_name, (keys, positions)) tuples
        """
        datasets = []
        
        print("="*70)
        print("GENERATING 32 META-LEARNING DATASETS")
        print("="*70)
        
        # A. PURE PATTERNS (7 datasets)
        print("\nA. Pure Patterns (7 datasets)...")
        datasets.extend([
            ('uniform', self._uniform(n)),
            ('uniform_noisy', self._uniform_noisy(n)),
            ('quadratic', self._quadratic(n)),
            ('cubic', self._cubic(n)),
            ('step_function', self._step(n)),
            ('clustered', self._clustered(n)),
            ('exponential', self._exponential(n))
        ])
        for name, _ in datasets[-7:]:
            print(f"  ✓ {name}")
        
        # B. HYBRID PATTERNS (15 datasets)
        print("\nB. Hybrid Patterns (15 datasets)...")
        hybrid_datasets = [
            ('linear_to_exponential', self._linear_to_exponential(n)),
            ('step_with_noise', self._step_with_noise(n)),
            ('quadratic_with_gaps', self._quadratic_with_gaps(n)),
            ('multi_cluster', self._multi_cluster(n)),
            ('sine_wave', self._sine_wave(n)),
            ('zipfian', self._zipfian(n)),
            ('bimodal', self._bimodal(n)),
            ('lognormal', self._lognormal(n)),
            ('piecewise_linear', self._piecewise_linear(n)),
            ('exponential_decay', self._exponential_decay(n)),
            ('periodic', self._periodic(n)),
            ('random_walk', self._random_walk(n)),
            ('heavy_tailed', self._heavy_tailed(n)),
            ('fractal', self._fractal(n)),
            ('adversarial', self._adversarial(n))
        ]
        datasets.extend(hybrid_datasets)
        for name, _ in hybrid_datasets:
            print(f"  ✓ {name}")
        
        # C. REAL-WORLD INSPIRED (10 datasets)
        print("\nC. Real-World Inspired (10 datasets)...")
        realworld_datasets = [
            ('book_rankings', self._book_rankings(n)),
            ('social_network_ids', self._social_network_ids(n)),
            ('geo_coordinates', self._geo_coordinates(n)),
            ('timestamps', self._timestamps(n)),
            ('stock_prices', self._stock_prices(n)),
            ('order_ids', self._order_ids(n)),
            ('ip_addresses', self._ip_addresses(n)),
            ('hash_values', self._hash_values(n)),
            ('measurements', self._measurements(n)),
            ('sensor_data', self._sensor_data(n))
        ]
        datasets.extend(realworld_datasets)
        for name, _ in realworld_datasets:
            print(f"  ✓ {name}")
        
        print(f"\n{'='*70}")
        print(f"✓ Generated {len(datasets)} diverse datasets")
        print(f"  Each with {n:,} keys")
        print(f"  Expected segments per dataset: ~1,000")
        print(f"  Expected total training examples: ~32,000")
        print(f"{'='*70}\n")
        
        return datasets
    
    # =========================================================================
    # A. PURE PATTERNS (7)
    # =========================================================================
    
    def _uniform(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Uniformly spaced keys."""
        keys = np.linspace(0, 1000000, n)
        return keys, np.arange(n)
    
    def _uniform_noisy(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Uniform with Gaussian noise."""
        keys = np.linspace(0, 1000000, n)
        keys += np.random.normal(0, 5000, n)
        keys = np.sort(keys)
        return keys, np.arange(n)
    
    def _quadratic(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Quadratic distribution (x²)."""
        x = np.linspace(0, 100, n)
        keys = x ** 2
        keys = (keys - keys.min()) / (keys.max() - keys.min()) * 1000000
        return keys, np.arange(n)
    
    def _cubic(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Cubic distribution (x³)."""
        x = np.linspace(0, 50, n)
        keys = x ** 3
        keys = (keys - keys.min()) / (keys.max() - keys.min()) * 1000000
        return keys, np.arange(n)
    
    def _step(self, n: int, num_steps: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """Step function with discrete levels."""
        step_size = n // num_steps
        keys = np.zeros(n)
        for i in range(num_steps):
            start = i * step_size
            end = (i + 1) * step_size if i < num_steps - 1 else n
            keys[start:end] = np.linspace(i * 200000, i * 200000 + 150000, end - start)
        return keys, np.arange(n)
    
    def _clustered(self, n: int, num_clusters: int = 4) -> Tuple[np.ndarray, np.ndarray]:
        """Clustered distribution with gaps."""
        keys_per_cluster = n // num_clusters
        all_keys = []
        for i in range(num_clusters):
            center = i * 300000 + 100000
            cluster_keys = np.random.normal(center, 20000, keys_per_cluster)
            all_keys.extend(cluster_keys)
        keys = np.sort(np.array(all_keys))
        return keys, np.arange(len(keys))
    
    def _exponential(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Exponential distribution."""
        keys = np.random.exponential(scale=50000, size=n)
        keys = np.sort(keys)
        keys = (keys / keys.max()) * 1000000
        return keys, np.arange(n)
    
    # =========================================================================
    # B. HYBRID PATTERNS (15)
    # =========================================================================
    
    def _linear_to_exponential(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """First 50% linear, last 50% exponential."""
        half = n // 2
        linear_keys = np.linspace(0, 500000, half)
        exp_keys = np.random.exponential(scale=30000, size=half)
        exp_keys = np.sort(exp_keys)
        exp_keys = (exp_keys / exp_keys.max()) * 500000 + 500000
        keys = np.concatenate([linear_keys, exp_keys])
        return keys, np.arange(n)
    
    def _step_with_noise(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Step function with Gaussian noise."""
        keys, positions = self._step(n, num_steps=5)
        keys += np.random.normal(0, 10000, n)
        sorted_idx = np.argsort(keys)
        keys = keys[sorted_idx]
        return keys, np.arange(n)
    
    def _quadratic_with_gaps(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Quadratic with periodic large gaps."""
        keys, positions = self._quadratic(n)
        for i in range(1, 5):
            gap_idx = int(i * n * 0.2)
            keys[gap_idx:] += 100000
        return keys, positions
    
    def _multi_cluster(self, n: int, num_clusters: int = 8) -> Tuple[np.ndarray, np.ndarray]:
        """5-10 tight clusters with varying sizes."""
        cluster_sizes = np.random.multinomial(n, [1/num_clusters] * num_clusters)
        all_keys = []
        for i, size in enumerate(cluster_sizes):
            center = i * 150000
            spread = np.random.uniform(5000, 20000)
            cluster_keys = np.random.normal(center, spread, size)
            all_keys.extend(cluster_keys)
        keys = np.sort(np.array(all_keys))
        return keys, np.arange(len(keys))
    
    def _sine_wave(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Keys follow sin(x) * amplitude."""
        x = np.linspace(0, 4 * np.pi, n)
        keys = x * 100000 + np.sin(x) * 50000
        keys = keys - keys.min()
        return keys, np.arange(n)
    
    def _zipfian(self, n: int, alpha: float = 1.5) -> Tuple[np.ndarray, np.ndarray]:
        """Zipfian (power-law) distribution."""
        keys = np.random.zipf(alpha, n)
        keys = np.sort(keys)
        keys = (keys / keys.max()) * 1000000
        return keys, np.arange(n)
    
    def _bimodal(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Two distinct Gaussian clusters."""
        half = n // 2
        cluster1 = np.random.normal(200000, 30000, half)
        cluster2 = np.random.normal(800000, 40000, n - half)
        keys = np.sort(np.concatenate([cluster1, cluster2]))
        return keys, np.arange(n)
    
    def _lognormal(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Log-normal distribution."""
        keys = np.random.lognormal(mean=10, sigma=1.5, size=n)
        keys = np.sort(keys)
        keys = (keys / keys.max()) * 1000000
        return keys, np.arange(n)
    
    def _piecewise_linear(self, n: int, num_pieces: int = 4) -> Tuple[np.ndarray, np.ndarray]:
        """3-5 linear segments with different slopes."""
        piece_size = n // num_pieces
        all_keys = []
        current_start = 0
        
        for i in range(num_pieces):
            slope = np.random.uniform(0.5, 3.0)
            size = n - i * piece_size if i == num_pieces - 1 else piece_size
            
            segment = np.linspace(0, size * slope * 100, size) + current_start
            all_keys.extend(segment)
            current_start = segment[-1] + np.random.uniform(10000, 50000)
        
        keys = np.array(all_keys)
        return keys, np.arange(n)
    
    def _exponential_decay(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Reverse exponential (decay pattern)."""
        x = np.linspace(0, 10, n)
        keys = 1000000 - np.exp(x) * 10000
        keys = keys - keys.min()
        return keys, np.arange(n)
    
    def _periodic(self, n: int, periods: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """Repeating sawtooth pattern."""
        period_size = n // periods
        all_keys = []
        for i in range(periods):
            segment = np.linspace(i * 100000, i * 100000 + 80000, period_size)
            all_keys.extend(segment)
        keys = np.array(all_keys[:n])
        return keys, np.arange(n)
    
    def _random_walk(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Cumulative sum of random steps."""
        steps = np.random.normal(100, 50, n)
        keys = np.cumsum(steps)
        keys = keys - keys.min()
        return keys, np.arange(n)
    
    def _heavy_tailed(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Normal core + extreme outliers."""
        core = np.random.normal(500000, 100000, int(n * 0.9))
        outliers_low = np.random.uniform(0, 100000, int(n * 0.05))
        outliers_high = np.random.uniform(900000, 1000000, int(n * 0.05))
        keys = np.sort(np.concatenate([core, outliers_low, outliers_high]))
        return keys, np.arange(len(keys))
    
    def _fractal(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Self-similar pattern at different scales."""
        base = np.linspace(0, 1, n)
        keys = base * 1000000
        for scale in [0.1, 0.01, 0.001]:
            keys += np.sin(base * 2 * np.pi / scale) * 50000 * scale
        keys = np.sort(keys)
        return keys, np.arange(n)
    
    def _adversarial(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Designed to confuse linear models."""
        keys = []
        x = 0
        for i in range(n):
            if i % 100 < 50:
                x += 100  # Slow growth
            else:
                x += 10000  # Fast growth
            keys.append(x)
        keys = np.array(keys)
        return keys, np.arange(n)
    
    # =========================================================================
    # C. REAL-WORLD INSPIRED (10)
    # =========================================================================
    
    def _book_rankings(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Amazon book popularity (power-law)."""
        keys = np.random.pareto(1.5, n) * 10000
        keys = np.sort(keys)
        keys = (keys / keys.max()) * 1000000
        return keys, np.arange(n)
    
    def _social_network_ids(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Social network user IDs (clustered with gaps)."""
        num_batches = 20
        batch_size = n // num_batches
        all_keys = []
        
        for i in range(num_batches):
            batch_start = i * 50000 + np.random.randint(0, 10000)
            batch_keys = batch_start + np.arange(batch_size) + np.random.randint(0, 1000, batch_size)
            all_keys.extend(batch_keys)
        
        keys = np.sort(np.array(all_keys[:n]))
        return keys, np.arange(n)
    
    def _geo_coordinates(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Geographic coordinates (latitude/longitude)."""
        keys = np.random.uniform(-90, 90, n)
        keys = np.sort(keys)
        keys = (keys - keys.min()) / (keys.max() - keys.min()) * 1000000
        return keys, np.arange(n)
    
    def _timestamps(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Event timestamps (power-law + periodic)."""
        base = np.random.pareto(2.0, n) * 1000
        daily_pattern = np.sin(np.arange(n) * 2 * np.pi / 1000) * 500
        keys = np.sort(base + daily_pattern)
        keys = (keys - keys.min()) / (keys.max() - keys.min()) * 1000000
        return keys, np.arange(n)
    
    def _stock_prices(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Stock price indices (trending with noise)."""
        trend = np.linspace(0, 500000, n)
        noise = np.random.normal(0, 10000, n)
        drift = np.cumsum(np.random.normal(0, 100, n))
        keys = np.sort(trend + noise + drift)
        return keys, np.arange(n)
    
    def _order_ids(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """E-commerce order IDs (sequential with gaps)."""
        keys = np.arange(n) * 10 + np.random.randint(0, 10, n)
        gap_positions = np.random.choice(n, size=5, replace=False)
        for pos in sorted(gap_positions):
            keys[pos:] += np.random.randint(1000, 10000)
        keys = keys.astype(float)
        return keys, np.arange(n)
    
    def _ip_addresses(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """IP addresses as integers (hierarchical)."""
        subnets = np.random.choice([192, 172, 10], size=n, p=[0.5, 0.3, 0.2])
        subnet2 = np.random.randint(0, 256, n)
        subnet3 = np.random.randint(0, 256, n)
        host = np.random.randint(0, 256, n)
        
        keys = (subnets * 256**3 + subnet2 * 256**2 + subnet3 * 256 + host).astype(float)
        keys = np.sort(keys)
        return keys, np.arange(n)
    
    def _hash_values(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Hash values (uniform with collision clusters)."""
        keys = np.random.uniform(0, 1000000, n)
        n_outliers = max(1, int(n * 0.1))
        collision_base = np.random.choice(keys, size=n_outliers//10)
        for base in collision_base:
            keys[np.random.choice(n, size=10)] = base + np.random.uniform(0, 100, 10)
        keys = np.sort(keys)
        return keys, np.arange(n)
    
    def _measurements(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Scientific measurements (normal with systematic error)."""
        true_values = np.linspace(0, 1000000, n)
        random_error = np.random.normal(0, 1000, n)
        systematic_error = np.sin(np.arange(n) * 2 * np.pi / 500) * 2000
        
        keys = np.sort(true_values + random_error + systematic_error)
        return keys, np.arange(n)
    
    def _sensor_data(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Sensor readings (smooth with drift)."""
        base = np.linspace(0, 1000000, n)
        drift = np.cumsum(np.random.normal(0, 50, n))
        noise = np.random.normal(0, 500, n)
        
        keys = np.sort(base + drift + noise)
        return keys, np.arange(n)


# TEST FUNCTION
if __name__ == "__main__":
    generator = MetaDatasetGenerator(random_seed=42)
    datasets = generator.generate_all_datasets(n=10000)
    
    print("\n" + "="*70)
    print("DATASET GENERATION COMPLETE")
    print("="*70)
    print(f"Total datasets: {len(datasets)}")
    print(f"Ready for ground truth generation!")