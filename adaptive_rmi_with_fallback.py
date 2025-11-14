import numpy as np
from typing import Tuple, Dict
import time
from dataclasses import dataclass

from src.smart_feature_extractor import SmartFeatureExtractor
from src.model_zoo import LinearModel, PolynomialModel, RobustLinearModel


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
        'linear': 0.28,          # Fast
        'robust_linear': 0.18,   # Fast
        'polynomial_2': 65.13,   # SLOW (200x slower!)
        'polynomial_3': 68.86,   # SLOW (240x slower!)
        'cubic_spline': 6.14,    # Slow (20x slower)
        'decision_tree': 35.01,  # Slow (120x slower)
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
            'polynomial_2': lambda: PolynomialModel(degree=2),
            'polynomial_3': lambda: PolynomialModel(degree=3),
            'robust_linear': RobustLinearModel,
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
            primary_error_bound = int(np.percentile(primary_errors, 99)) + 1
            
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
        """Lookup using primary or fallback model."""
        # Route to segment
        segment_pred = self.top_model.predict(key)
        segment_id = min(len(self.segments) - 1, max(0, int(segment_pred)))
        
        segment = self.segments[segment_id]
        
        # Use the appropriate model (primary or fallback)
        model = segment.primary_model
        predicted_pos = int(model.predict(key))
        
        # Search in bounded range
        error_bound = segment.error_bound
        lower = max(0, predicted_pos - error_bound)
        upper = min(len(self.keys) - 1, predicted_pos + error_bound)
        
        # Use numpy searchsorted for fast search
        search_array = self.keys[lower:upper+1]
        
        if len(search_array) == 0:
            return predicted_pos, False
        
        pos = np.searchsorted(search_array, key, side='left')
        actual_pos = lower + pos
        
        if actual_pos < len(self.keys) and abs(self.keys[actual_pos] - key) < 1e-10:
            return actual_pos, True
        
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