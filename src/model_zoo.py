"""
Model Zoo - Consolidated from 08 and 10
"""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.tree import DecisionTreeRegressor
from scipy.interpolate import CubicSpline
from abc import ABC, abstractmethod
import warnings
warnings.filterwarnings('ignore')


class BaseModel(ABC):
    """Base class for all models."""
    
    @abstractmethod
    def fit(self, keys: np.ndarray, positions: np.ndarray):
        pass
    
    @abstractmethod
    def predict(self, key: float) -> float:
        pass
    
    def predict_batch(self, keys: np.ndarray) -> np.ndarray:
        return np.array([self.predict(k) for k in keys])
    
    @abstractmethod
    def get_name(self) -> str:
        pass


class LinearModel(BaseModel):
    """Simple linear regression."""
    
    def __init__(self):
        self.slope = 0.0
        self.intercept = 0.0
        self.is_fitted = False
    
    def fit(self, keys: np.ndarray, positions: np.ndarray):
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
        
        if np.var(keys) == 0:
            self.intercept = float(np.mean(positions))
            self.slope = 0.0
            self.is_fitted = True
            return
        
        X = keys.reshape(-1, 1)
        model = LinearRegression()
        model.fit(X, positions)
        self.slope = float(model.coef_[0])
        self.intercept = float(model.intercept_)
        self.is_fitted = True
    
    def predict(self, key: float) -> float:
        return self.slope * key + self.intercept
    
    def predict_batch(self, keys: np.ndarray) -> np.ndarray:
        return self.slope * keys + self.intercept
    
    def get_name(self) -> str:
        return "linear"


class PolynomialModel(BaseModel):
    """Polynomial regression."""
    
    def __init__(self, degree: int = 2):
        self.degree = degree
        self.poly = PolynomialFeatures(degree=degree)
        self.model = LinearRegression()
        self.is_fitted = False
    
    def fit(self, keys: np.ndarray, positions: np.ndarray):
        if len(keys) < self.degree + 1:
            self.degree = max(1, len(keys) - 1)
            self.poly = PolynomialFeatures(degree=self.degree)
        
        if len(keys) == 0:
            self.is_fitted = False
            return
        
        X = keys.reshape(-1, 1)
        X_poly = self.poly.fit_transform(X)
        self.model.fit(X_poly, positions)
        self.is_fitted = True
    
    def predict(self, key: float) -> float:
        if not self.is_fitted:
            return 0.0
        X = np.array([[key]])
        X_poly = self.poly.transform(X)
        return float(self.model.predict(X_poly)[0])
    
    def get_name(self) -> str:
        return f"polynomial_{self.degree}"


class CubicSplineModel(BaseModel):
    """Cubic spline interpolation."""
    
    def __init__(self):
        self.spline = None
        self.min_key = None
        self.max_key = None
        self.linear_fallback = None
        self.is_fitted = False
    
    def fit(self, keys: np.ndarray, positions: np.ndarray):
        if len(keys) < 4:
            self.linear_fallback = LinearModel()
            self.linear_fallback.fit(keys, positions)
            self.is_fitted = True
            return
        
        unique_keys, unique_indices = np.unique(keys, return_index=True)
        if len(unique_keys) < len(keys):
            keys = unique_keys
            positions = positions[unique_indices]
        
        if len(keys) < 4:
            self.linear_fallback = LinearModel()
            self.linear_fallback.fit(keys, positions)
            self.is_fitted = True
            return
        
        try:
            self.spline = CubicSpline(keys, positions, bc_type='natural')
            self.min_key = float(keys[0])
            self.max_key = float(keys[-1])
            self.is_fitted = True
        except:
            self.linear_fallback = LinearModel()
            self.linear_fallback.fit(keys, positions)
            self.is_fitted = True
    
    def predict(self, key: float) -> float:
        if self.linear_fallback is not None:
            return self.linear_fallback.predict(key)
        key_clamped = np.clip(key, self.min_key, self.max_key)
        return float(self.spline(key_clamped))
    
    def get_name(self) -> str:
        return "cubic_spline"


class RobustLinearModel(BaseModel):
    """Linear model excluding outliers."""
    
    def __init__(self, outlier_percentile: float = 0.0001):
        self.outlier_percentile = outlier_percentile
        self.slope = 0.0
        self.intercept = 0.0
        self.is_fitted = False
    
    def fit(self, keys: np.ndarray, positions: np.ndarray):
        if len(keys) < 2:
            self.intercept = float(positions[0]) if len(positions) > 0 else 0.0
            self.slope = 0.0
            self.is_fitted = True
            return
        
        n = len(keys)
        boundary = max(1, int(n * self.outlier_percentile))
        
        if boundary * 2 + 1 >= n:
            subset_keys = keys
            subset_positions = positions
        else:
            subset_keys = keys[boundary:-boundary]
            subset_positions = positions[boundary:-boundary]
        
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
        return self.slope * key + self.intercept
    
    def get_name(self) -> str:
        return "robust_linear"


class DecisionTreeModel(BaseModel):
    """Decision tree for irregular patterns."""
    
    def __init__(self, max_depth: int = 5):
        self.max_depth = max_depth
        self.model = DecisionTreeRegressor(max_depth=max_depth, random_state=42)
        self.is_fitted = False
        self.fallback_value = 0.0
    
    def fit(self, keys: np.ndarray, positions: np.ndarray):
        if len(keys) < 2:
            self.is_fitted = False
            self.fallback_value = float(positions[0]) if len(positions) > 0 else 0.0
            return
        
        X = keys.reshape(-1, 1)
        self.model.fit(X, positions)
        self.is_fitted = True
    
    def predict(self, key: float) -> float:
        if not self.is_fitted:
            return self.fallback_value
        return float(self.model.predict([[key]])[0])
    
    def get_name(self) -> str:
        return "decision_tree"
    
    
class RadixModel(BaseModel):
    """
    Radix-based model using key range mapping.
    Extremely fast prediction (O(1) arithmetic).
    Best for: uniform distributions.
    """
    
    def __init__(self):
        self.min_key = 0.0
        self.max_key = 1.0
        self.scale = 1.0
        self.offset = 0.0
        self.is_fitted = False
    
    def fit(self, keys: np.ndarray, positions: np.ndarray):
        if len(keys) == 0:
            self.is_fitted = False
            return
        
        if len(keys) == 1:
            self.offset = float(positions[0])
            self.scale = 0.0
            self.is_fitted = True
            return
        
        self.min_key = float(keys[0])
        self.max_key = float(keys[-1])
        
        key_range = self.max_key - self.min_key
        
        if key_range < 1e-10:
            self.scale = 0.0
            self.offset = float(np.mean(positions))
        else:
            pos_range = positions[-1] - positions[0]
            self.scale = pos_range / key_range
            self.offset = positions[0] - self.min_key * self.scale
        
        self.is_fitted = True
    
    def predict(self, key: float) -> float:
        if not self.is_fitted:
            return 0.0
        return self.scale * key + self.offset
    
    def predict_batch(self, keys: np.ndarray) -> np.ndarray:
        return self.scale * keys + self.offset
    
    def get_name(self) -> str:
        return "radix"


class PiecewiseLinearModel(BaseModel):
    """
    Piecewise linear regression with multiple segments.
    Fast prediction (O(log k) for k segments).
    Best for: step functions, multi-trend data.
    """
    
    def __init__(self, num_segments: int = 4):
        self.num_segments = num_segments
        self.breakpoints = []
        self.slopes = []
        self.intercepts = []
        self.is_fitted = False
    
    def fit(self, keys: np.ndarray, positions: np.ndarray):
        if len(keys) == 0:
            self.is_fitted = False
            return
        
        if len(keys) < self.num_segments * 2:
            self.num_segments = max(1, len(keys) // 2)
        
        if self.num_segments == 1:
            # Fallback to single linear
            if len(keys) >= 2 and np.var(keys) > 1e-10:
                X = keys.reshape(-1, 1)
                model = LinearRegression()
                model.fit(X, positions)
                self.slopes = [float(model.coef_[0])]
                self.intercepts = [float(model.intercept_)]
            else:
                self.slopes = [0.0]
                self.intercepts = [float(np.mean(positions))]
            
            self.breakpoints = [keys[0], keys[-1]]
            self.is_fitted = True
            return
        
        # Create breakpoints
        self.breakpoints = np.linspace(keys[0], keys[-1], self.num_segments + 1)
        
        # Fit each segment
        self.slopes = []
        self.intercepts = []
        
        for i in range(self.num_segments):
            if i == self.num_segments - 1:
                mask = (keys >= self.breakpoints[i]) & (keys <= self.breakpoints[i+1])
            else:
                mask = (keys >= self.breakpoints[i]) & (keys < self.breakpoints[i+1])
            
            seg_keys = keys[mask]
            seg_pos = positions[mask]
            
            if len(seg_keys) >= 2 and np.var(seg_keys) > 1e-10:
                slope, intercept = np.polyfit(seg_keys, seg_pos, 1)
                self.slopes.append(float(slope))
                self.intercepts.append(float(intercept))
            else:
                self.slopes.append(0.0)
                self.intercepts.append(float(np.mean(seg_pos)) if len(seg_pos) > 0 else 0.0)
        
        self.is_fitted = True
    
    def predict(self, key: float) -> float:
        if not self.is_fitted:
            return 0.0
        
        # Find segment using binary search
        idx = np.searchsorted(self.breakpoints[1:-1], key)
        idx = min(idx, len(self.slopes) - 1)
        
        return self.slopes[idx] * key + self.intercepts[idx]
    
    def get_name(self) -> str:
        return f"piecewise_linear_{self.num_segments}"


class HistogramModel(BaseModel):
    """
    Histogram-based binning model.
    Fast prediction (O(log n_bins)).
    Best for: clustered data with clear modes.
    """
    
    def __init__(self, num_bins: int = 100):
        self.num_bins = num_bins
        self.bin_edges = []
        self.bin_positions = []
        self.is_fitted = False
    
    def fit(self, keys: np.ndarray, positions: np.ndarray):
        if len(keys) == 0:
            self.is_fitted = False
            return
        
        if len(keys) == 1:
            self.bin_edges = [keys[0], keys[0]]
            self.bin_positions = [float(positions[0])]
            self.is_fitted = True
            return
        
        # Adjust bins if not enough data
        actual_bins = min(self.num_bins, max(2, len(keys) // 10))
        
        # Create bin edges
        self.bin_edges = np.linspace(keys[0], keys[-1], actual_bins + 1)
        
        # Compute mean position for each bin
        self.bin_positions = []
        
        for i in range(actual_bins):
            if i == actual_bins - 1:
                mask = (keys >= self.bin_edges[i]) & (keys <= self.bin_edges[i+1])
            else:
                mask = (keys >= self.bin_edges[i]) & (keys < self.bin_edges[i+1])
            
            bin_pos = positions[mask]
            
            if len(bin_pos) > 0:
                self.bin_positions.append(float(np.mean(bin_pos)))
            else:
                # Empty bin - interpolate
                if i == 0:
                    self.bin_positions.append(float(positions[0]))
                else:
                    self.bin_positions.append(self.bin_positions[-1])
        
        self.is_fitted = True
    
    def predict(self, key: float) -> float:
        if not self.is_fitted:
            return 0.0
        
        # Find bin using binary search
        idx = np.searchsorted(self.bin_edges[1:], key)
        idx = min(idx, len(self.bin_positions) - 1)
        
        return self.bin_positions[idx]
    
    def get_name(self) -> str:
        return "histogram"