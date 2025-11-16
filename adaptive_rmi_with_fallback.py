import numpy as np
from typing import Tuple, Dict
import time
from dataclasses import dataclass

from src.smart_feature_extractor import SmartFeatureExtractor
from src.model_zoo import LinearModel, PolynomialModel, RobustLinearModel, RadixModel, HistogramModel, PiecewiseLinearModel


@dataclass
class SegmentInfo:
    segment_id: int
    primary_model_type: str      # Meta-learner's choice
    primary_model: object
    fallback_model: object        # Fast fallback (always linear)
    error_bound: int
    start_pos: int
    end_pos: int
    use_fallback: bool = False    # Flag to switch to fallback
    first_key: float = None
    last_key: float = None


class AdaptiveRMIWithFallback:
    """
    Adaptive RMI with intelligent fallback to fast models.
    
    Strategy:
    1. Meta-learner selects "optimal" model
    2. If model is slow (polynomial, spline, tree), also train a fast fallback (linear)
    3. During lookup, use fallback for speed if primary model is slow
    """
    
    # Model speed tiers (from your profiling results)
    MODEL_SPEEDS = {
        'linear': 0.28,
        'robust_linear': 0.18,
        'radix': 0.25,  # NEW
        'piecewise_linear': 0.5,  # NEW
        'histogram': 0.4,  # NEW
        'polynomial_2': 65.13,
        'polynomial_3': 68.86,
        'cubic_spline': 6.14,
        'decision_tree': 35.01,
    }
    
    FAST_THRESHOLD = 1.0  # μs - models faster than this are "fast"
    
    def __init__(self, 
                meta_learner_path: str = 'models/meta_learner_v2.pkl',  # Changed!
                scaler_path: str = 'models/feature_scaler_v2.pkl',      # Changed!
                use_smart_fallback: bool = True):
        import joblib
        self.meta_learner = joblib.load(meta_learner_path)
        self.scaler = joblib.load(scaler_path)
        self.feature_extractor = SmartFeatureExtractor()  # Use smart extractor
        self.use_smart_fallback = use_smart_fallback
        
        self.model_classes = {
            'linear': LinearModel,
            'robust_linear': RobustLinearModel,
            'radix': RadixModel,
            'piecewise_linear': lambda: PiecewiseLinearModel(num_segments=4),
            'histogram': lambda: HistogramModel(num_bins=50),
            'polynomial_2': lambda: PolynomialModel(degree=2),
            'polynomial_3': lambda: PolynomialModel(degree=3),
        }
        
        self.top_model = None
        self.segments = []
        self.keys = None
        self.positions = None
        self.build_time = 0.0
        self.model_selection_counts = {}
        self.fallback_usage_count = 0
    
    def build(self, keys: np.ndarray, positions: np.ndarray, num_segments: int = 1000):
        """Build adaptive RMI with fallback models."""
        start_time = time.time()
        
        self.keys = keys
        self.positions = positions
        n = len(keys)
        
        print(f"\n{'='*70}")
        print(f"BUILDING ADAPTIVE RMI WITH SMART FALLBACK")
        print(f"{'='*70}")
        print(f"Dataset: {n:,} keys, {num_segments} segments")
        
        # Step 1: Train top model
        print("\n[1/4] Training top model...")
        self.top_model = LinearModel()
        self.top_model.fit(keys, positions * num_segments / n)
        
        # Step 2: Partition data
        print("[2/4] Partitioning data...")
        segments_data = self._partition_fast(keys, positions, num_segments)
        
        # Step 3: Extract features (using smart extractor)
        print("[3/4] Extracting features (smart extractor)...")
        from src.smart_feature_extractor import extract_features_batch_vectorized
        features_matrix = extract_features_batch_vectorized(segments_data, self.feature_extractor)
        
        # Step 4: Train models with fallback
        print("[4/4] Training models with smart fallback...")
        self._train_models_with_fallback(segments_data, features_matrix)
        
        self.build_time = time.time() - start_time
        
        # Statistics
        avg_error = np.mean([s.error_bound for s in self.segments])
        fallback_count = sum(1 for s in self.segments if s.use_fallback)
        
        print(f"\n{'='*70}")
        print(f"BUILD COMPLETE: {self.build_time:.2f}s")
        print(f"{'='*70}")
        print(f"Avg error bound: {avg_error:.1f}")
        print(f"Segments with fallback: {fallback_count}/{len(self.segments)}")
        print(f"\nModel distribution:")
        for model, count in sorted(self.model_selection_counts.items()):
            speed = self.MODEL_SPEEDS.get(model, 1.0)
            speed_label = "FAST" if speed < self.FAST_THRESHOLD else "SLOW"
            print(f"  {model:<20} {count:>4} ({speed_label}, {speed:.2f}μs)")
        print(f"{'='*70}\n")
    
    def _partition_fast(self, keys, positions, num_segments):
        """Vectorized partitioning."""
        predictions = self.top_model.predict_batch(keys).astype(int)
        predictions = np.clip(predictions, 0, num_segments - 1)
        
        segments = []
        for seg_id in range(num_segments):
            mask = (predictions == seg_id)
            seg_keys = keys[mask]
            seg_pos = positions[mask]
            segments.append((seg_keys, seg_pos))
        
        return segments

    def _compute_tight_error_bound(self, model, seg_keys, seg_pos):
        """
        Compute TIGHT error bounds.
        
        Key insight: Use 95th percentile instead of 99th.
        Add minimal safety margin.
        """
        if len(seg_keys) < 2:
            return 8  # Minimum
        
        # Predict on training data
        predictions = model.predict_batch(seg_keys)
        errors = np.abs(predictions - seg_pos)
        
        # Use 95th percentile (tighter than 99th)
        base_error = np.percentile(errors, 95)
        
        # Adaptive safety margin based on data size
        if len(seg_keys) < 100:
            safety_margin = 1.5
        elif len(seg_keys) < 1000:
            safety_margin = 1.3
        else:
            safety_margin = 1.2
        
        final_error = int(base_error * safety_margin)
        
        # Minimum bound: 8 (allows 4-step binary search)
        # Maximum bound: 32 (prevents excessive search)
        final_error = max(8, min(final_error, 32))
        
        return final_error
    def _train_models_with_fallback(self, segments_data, features_matrix):
        """
        Train models with intelligent fallback strategy.
        
        For slow models (polynomial, spline, tree):
        1. Train the "optimal" model
        2. ALSO train a fast linear fallback
        3. Compare error bounds
        4. If fallback error is < 2x primary error, use fallback for speed
        """
        features_scaled = self.scaler.transform(features_matrix)
        predicted_models = self.meta_learner.predict(features_scaled)
        
        for seg_id, (seg_keys, seg_pos) in enumerate(segments_data):
            if seg_id % 100 == 0:
                print(f"  Processing segment {seg_id}/{len(segments_data)}...")
            
            model_type = predicted_models[seg_id]
            self.model_selection_counts[model_type] = \
                self.model_selection_counts.get(model_type, 0) + 1
            
            # Handle empty segments
            if len(seg_keys) < 10:
                model = LinearModel()
                model.fit(np.array([0.0]), np.array([0]))
                self.segments.append(SegmentInfo(
                    segment_id=seg_id,
                    primary_model_type='linear',
                    primary_model=model,
                    fallback_model=model,  # Same model
                    error_bound=0,
                    start_pos=0,
                    end_pos=0,
                    use_fallback=False
                ))
                continue
            
            # Train primary model (meta-learner's choice)
            model_class = self.model_classes.get(model_type, LinearModel)
            primary_model = model_class()
            primary_model.fit(seg_keys, seg_pos)
            
            # Evaluate primary model
            primary_predictions = primary_model.predict_batch(seg_keys)
            primary_errors = np.abs(primary_predictions - seg_pos)
            # primary_error_bound = int(np.percentile(primary_errors, 99)) + 1
            primary_error_bound = self._compute_tight_error_bound(primary_model, seg_keys, seg_pos)
            
            # Check if model is slow
            model_speed = self.MODEL_SPEEDS.get(model_type, 1.0)
            is_slow_model = model_speed > self.FAST_THRESHOLD
            
            # Train fallback if primary is slow
            use_fallback = False
            if is_slow_model and self.use_smart_fallback:
                # Train fast linear fallback
                fallback_model = LinearModel()
                fallback_model.fit(seg_keys, seg_pos)
                
                # Evaluate fallback
                fallback_predictions = fallback_model.predict_batch(seg_keys)
                fallback_errors = np.abs(fallback_predictions - seg_pos)
                fallback_error_bound = int(np.percentile(fallback_errors, 99)) + 1
                
                # Decision: Use fallback if error is acceptable
                # Heuristic: Fallback is acceptable if error < 2x primary error
                # This trades 2x accuracy for 20-200x speed
                error_ratio = fallback_error_bound / (primary_error_bound + 1)
                
                if error_ratio < 2.0:
                    # Fallback is good enough - use it for SPEED!
                    use_fallback = True
                    actual_model = fallback_model
                    actual_error_bound = fallback_error_bound
                else:
                    # Fallback too inaccurate - stick with primary
                    use_fallback = False
                    actual_model = primary_model
                    actual_error_bound = primary_error_bound
                    fallback_model = LinearModel()  # Create fallback anyway
                    fallback_model.fit(seg_keys, seg_pos)
            else:
                # Primary is fast OR fallback disabled
                use_fallback = False
                actual_model = primary_model
                actual_error_bound = primary_error_bound
                fallback_model = primary_model  # No separate fallback needed
            
            self.segments.append(SegmentInfo(
                segment_id=seg_id,
                primary_model_type=model_type,
                primary_model=actual_model,
                fallback_model=fallback_model,
                error_bound=actual_error_bound,
                start_pos=int(seg_pos[0]) if len(seg_pos) > 0 else 0,
                end_pos=int(seg_pos[-1]) if len(seg_pos) > 0 else 0,
                use_fallback=use_fallback,
                first_key=float(seg_keys[0]) if len(seg_keys) > 0 else None,
                last_key=float(seg_keys[-1]) if len(seg_keys) > 0 else None
            ))
    
    def lookup(self, key: float) -> Tuple[int, bool]:
        """OPTIMIZED lookup using fast model selection."""
        
        # Route to segment (fast linear operation)
        segment_pred = self.top_model.predict(key)
        segment_id = min(len(self.segments) - 1, max(0, int(segment_pred)))
        
        segment = self.segments[segment_id]
        
        # CRITICAL: Always use the trained model (no fallback logic here)
        # The meta-learner already selected the right model
        predicted_pos = int(segment.primary_model.predict(key))
        
        # Get TIGHT error bound
        error_bound = segment.error_bound
        
        # Search range
        lower = max(0, predicted_pos - error_bound)
        upper = min(len(self.keys) - 1, predicted_pos + error_bound)
        
        # Adaptive search based on range size
        search_range = upper - lower
        
        if search_range <= 16:
            # Small range: Linear search (faster for tiny ranges)
            for i in range(lower, upper + 1):
                if i < len(self.keys) and abs(self.keys[i] - key) < 1e-10:
                    return i, True
            return predicted_pos, False
        
        else:
            # Larger range: Binary search
            search_array = self.keys[lower:upper+1]
            
            if len(search_array) == 0:
                return predicted_pos, False
            
            # Use numpy's searchsorted (C-optimized)
            pos = np.searchsorted(search_array, key, side='left')
            actual_pos = lower + pos
            
            # Check match
            if actual_pos < len(self.keys) and abs(self.keys[actual_pos] - key) < 1e-10:
                return actual_pos, True
            
            # Check previous position
            if pos > 0:
                check_pos = lower + pos - 1
                if check_pos < len(self.keys) and abs(self.keys[check_pos] - key) < 1e-10:
                    return check_pos, True
            
            return predicted_pos, False
    
    def get_statistics(self) -> Dict:
        """Get statistics including fallback usage."""
        fallback_count = sum(1 for s in self.segments if s.use_fallback)
        
        return {
            'num_segments': len(self.segments),
            'build_time': self.build_time,
            'model_distribution': self.model_selection_counts,
            'fallback_usage': fallback_count,
            'fallback_percentage': fallback_count / len(self.segments) * 100,
            'avg_error_bound': np.mean([s.error_bound for s in self.segments]),
            'max_error_bound': max([s.error_bound for s in self.segments]),
            'total_keys': len(self.keys)
        }