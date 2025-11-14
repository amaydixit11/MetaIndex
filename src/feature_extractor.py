"""
Feature Extractor - Consolidated from 07_feature_extractor.ipynb
"""

import numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')


class FeatureExtractor:
    """Extract 15 statistical features from data segments."""
    
    def __init__(self):
        self.feature_names = [
            'skewness', 'kurtosis', 'entropy', 'cv', 'range', 'iqr',
            'mean_gap', 'gap_variance', 'local_slope', 'curvature', 'autocorr',
            'gap_density', 'monotonicity', 'run_length', 'linearity'
        ]
        self.scaler = StandardScaler()
        self.is_fitted = False
    
    def extract_segment_features(self, keys: np.ndarray, positions: np.ndarray) -> Dict[str, float]:
        """Extract all features for one segment."""
        if len(keys) == 0:
            return self._zero_features()
        if len(keys) == 1:
            return self._single_point_features()
        if len(keys) < 4:
            return self._minimal_features(keys, positions)
        
        features = {}
        features['skewness'] = self._skewness(keys)
        features['kurtosis'] = self._kurtosis(keys)
        features['entropy'] = self._entropy(keys)
        features['cv'] = self._coefficient_variation(keys)
        features['range'] = self._range(keys)
        features['iqr'] = self._iqr(keys)
        features['mean_gap'] = self._mean_gap(keys)
        features['gap_variance'] = self._gap_variance(keys)
        features['local_slope'] = self._local_slope(keys, positions)
        features['curvature'] = self._curvature(keys, positions)
        features['autocorr'] = self._autocorrelation(keys)
        features['gap_density'] = self._gap_density(keys)
        features['monotonicity'] = self._monotonicity(keys)
        features['run_length'] = self._run_length(keys)
        features['linearity'] = self._linearity_score(keys, positions)
        
        return features
    
    def extract_batch(self, segments: List[Tuple[np.ndarray, np.ndarray]], 
                     normalize: bool = False) -> np.ndarray:
        """Extract features for multiple segments."""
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
    
    def get_feature_names(self) -> List[str]:
        return self.feature_names.copy()
    
    # === Feature implementations ===
    
    def _skewness(self, keys): return float(stats.skew(keys)) if len(keys) >= 3 else 0.0
    def _kurtosis(self, keys): return float(stats.kurtosis(keys)) if len(keys) >= 4 else 0.0
    
    def _entropy(self, keys, bins=50):
        if len(keys) < 2: return 0.0
        hist, _ = np.histogram(keys, bins=min(bins, len(keys)))
        probs = hist[hist > 0] / len(keys)
        return float(-np.sum(probs * np.log2(probs + 1e-10)))
    
    def _coefficient_variation(self, keys):
        mean = np.mean(keys)
        return float(np.std(keys) / abs(mean)) if abs(mean) > 1e-10 else 0.0
    
    def _range(self, keys): return float(np.max(keys) - np.min(keys))
    
    def _iqr(self, keys):
        if len(keys) < 4: return 0.0
        q75, q25 = np.percentile(keys, [75, 25])
        return float(q75 - q25)
    
    def _mean_gap(self, keys):
        return float(np.mean(np.abs(np.diff(keys)))) if len(keys) >= 2 else 0.0
    
    def _gap_variance(self, keys):
        return float(np.var(np.diff(keys))) if len(keys) >= 2 else 0.0
    
    def _local_slope(self, keys, positions):
        if len(keys) < 2: return 0.0
        key_range = keys[-1] - keys[0]
        if abs(key_range) < 1e-10: return 0.0
        return float((positions[-1] - positions[0]) / key_range)
    
    def _curvature(self, keys, positions):
        if len(keys) < 3: return 0.0
        n_windows = min(10, len(keys) - 1)
        window_size = len(keys) // n_windows
        if window_size < 2: return 0.0
        
        slopes = []
        for i in range(0, len(keys) - window_size, window_size):
            end = min(i + window_size, len(keys) - 1)
            key_diff = keys[end] - keys[i]
            if abs(key_diff) > 1e-10:
                slopes.append((positions[end] - positions[i]) / key_diff)
        
        return float(np.var(slopes)) if len(slopes) >= 2 else 0.0
    
    def _autocorrelation(self, keys, lag=1):
        if len(keys) < lag + 2: return 0.0
        gaps = np.diff(keys)
        if len(gaps) < lag + 1: return 0.0
        x, y = gaps[:-lag], gaps[lag:]
        if len(x) == 0 or np.std(x) < 1e-10 or np.std(y) < 1e-10: return 0.0
        corr = np.corrcoef(x, y)[0, 1]
        return 0.0 if np.isnan(corr) else float(corr)
    
    def _gap_density(self, keys):
        if len(keys) < 2: return 0.0
        gaps = np.diff(keys)
        median_gap = np.median(gaps)
        if abs(median_gap) < 1e-10: return 1.0
        threshold = median_gap * 0.1
        return float(np.sum(gaps < threshold) / len(gaps))
    
    def _monotonicity(self, keys):
        if len(keys) < 2: return 1.0
        return float(np.sum(keys[:-1] <= keys[1:]) / (len(keys) - 1))
    
    def _run_length(self, keys):
        if len(keys) < 2: return 0.0
        gaps = np.diff(keys)
        if len(gaps) == 0: return 0.0
        max_run = current_run = 1
        for i in range(1, len(gaps)):
            if abs(gaps[i] - gaps[i-1]) < 1e-10:
                current_run += 1
                max_run = max(max_run, current_run)
            else:
                current_run = 1
        return float(max_run)
    
    def _linearity_score(self, keys, positions):
        if len(keys) < 2: return 1.0
        X = keys.reshape(-1, 1)
        if np.var(X) < 1e-10: return 1.0
        try:
            model = LinearRegression()
            model.fit(X, positions)
            r2 = model.score(X, positions)
            return float(max(0.0, min(1.0, r2)))
        except:
            return 1.0
    
    def _zero_features(self): return {name: 0.0 for name in self.feature_names}
    def _single_point_features(self):
        features = self._zero_features()
        features['monotonicity'] = features['linearity'] = 1.0
        return features
    
    def _minimal_features(self, keys, positions):
        features = self._zero_features()
        features['range'] = float(np.max(keys) - np.min(keys))
        features['monotonicity'] = 1.0 if len(keys) == 1 or np.all(keys[:-1] <= keys[1:]) else 0.0
        if len(keys) >= 2:
            features['mean_gap'] = float(np.mean(np.abs(np.diff(keys))))
        return features
    
    def extract_batch_parallel(self, segments, n_jobs=-1):
        """Parallel feature extraction"""
        from joblib import Parallel, delayed
        
        def extract_one(seg_data):
            keys, positions = seg_data
            return self.extract_segment_features(keys, positions)
        
        features_list = Parallel(n_jobs=n_jobs, backend='threading')(
            delayed(extract_one)(seg) for seg in segments
        )
        
        # Convert to matrix
        X = np.array([[f[name] for name in self.feature_names] 
                    for f in features_list])
        return X