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