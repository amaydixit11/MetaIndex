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
    
# =============================================================================
# TESTING AND DEMONSTRATION
# =============================================================================

def test_feature_extractor():
    """Test feature extractor on synthetic patterns."""
    
    print("="*70)
    print("FEATURE EXTRACTOR TEST")
    print("="*70)
    
    extractor = FeatureExtractor()
    
    # Test patterns
    patterns = {
        'linear': (np.arange(1000), np.arange(1000)),
        'quadratic': (np.arange(1000)**2, np.arange(1000)),
        'exponential': (np.exp(np.linspace(0, 5, 1000)), np.arange(1000)),
        'clustered': (np.concatenate([
            np.random.normal(100, 10, 250),
            np.random.normal(500, 10, 250),
            np.random.normal(900, 10, 250),
            np.random.normal(1400, 10, 250)
        ]), np.arange(1000)),
        'step': (np.repeat([100, 300, 500, 700, 900], 200), np.arange(1000))
    }
    
    # Sort clustered pattern
    idx = np.argsort(patterns['clustered'][0])
    patterns['clustered'] = (patterns['clustered'][0][idx], patterns['clustered'][1])
    
    print("\nFeature extraction results:\n")
    print(f"{'Pattern':<15} {'Linearity':<12} {'Skewness':<12} {'Gap_Var':<12} {'Curvature':<12}")
    print("-"*70)
    
    for pattern_name, (keys, positions) in patterns.items():
        features = extractor.extract_segment_features(keys, positions)
        
        print(f"{pattern_name:<15} {features['linearity']:<12.4f} "
              f"{features['skewness']:<12.4f} {features['gap_variance']:<12.4f} "
              f"{features['curvature']:<12.4f}")
    
    print("\n" + "="*70)
    print("Key Observations:")
    print("-"*70)
    print("• Linear: High linearity (R² ≈ 1.0), low curvature")
    print("• Quadratic: Low linearity, high curvature, positive skew")
    print("• Exponential: Very low linearity, very high gap variance")
    print("• Clustered: Medium linearity, high skewness, high gap variance")
    print("• Step: Low gap variance, high run length (not shown)")
    print("="*70)
    
    # Test batch extraction
    print("\nTesting batch extraction...")
    segments = [(keys, positions) for keys, positions in patterns.values()]
    features_matrix = extractor.extract_batch(segments)
    
    print(f"✓ Extracted features for {len(segments)} segments")
    print(f"✓ Feature matrix shape: {features_matrix.shape}")
    print(f"✓ Feature names: {', '.join(extractor.get_feature_names()[:5])}...")


if __name__ == "__main__":
    test_feature_extractor()