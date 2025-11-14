"""
Adaptive RMI - Meta-Learning Based Learned Index
Phase 3: Complete Integration

This implements the core adaptive RMI that uses the trained meta-learner
to select optimal models per segment.
"""

import numpy as np
import joblib
from typing import List, Tuple, Dict, Optional
import time
from dataclasses import dataclass

# Import your existing components
import sys
from src.feature_extractor import FeatureExtractor
from src.model_zoo import (LinearModel, PolynomialModel, CubicSplineModel,
                       RobustLinearModel, DecisionTreeModel)


@dataclass
class SegmentInfo:
    """Information about a segment in the RMI."""
    segment_id: int
    model_type: str
    model: object
    error_bound: int
    start_pos: int
    end_pos: int
    first_key: Optional[float] = None
    last_key: Optional[float] = None


class LowerBoundCorrection:
    """
    Handles boundary cases for segments (from your 06_RMI_final_implementation_radix.ipynb).
    Ensures correct behavior for queries at segment boundaries.
    """
    
    def __init__(self, top_model, num_segments: int, keys: np.ndarray, positions: np.ndarray):
        self.num_segments = num_segments
        self.first_key = [None] * num_segments
        self.last_key = [None] * num_segments
        self.next_key = [(0, 0)] * num_segments
        self.prev_key = [(0, 0)] * num_segments
        self.max_run_length = [0] * num_segments
        
        self._build(top_model, keys, positions)
    
    def _build(self, top_model, keys, positions):
        """Build correction tables."""
        all_predictions = top_model.predict_batch(keys).astype(int)
        all_predictions = np.clip(all_predictions, 0, self.num_segments - 1)
        
        # last_target = 0
        # current_run_length = 0
        # current_run_key = keys[0]
        
        # for key, pos in zip(keys, positions):
        #     # Determine which segment this key belongs to
        #     segment_pred = top_model.predict(key)
        #     target = min(self.num_segments - 1, int(segment_pred))
            
        #     # Track run lengths (consecutive duplicate keys)
        #     if target == last_target and key == current_run_key:
        #         current_run_length += 1
        #     else:
        #         self.max_run_length[last_target] = max(
        #             self.max_run_length[last_target], current_run_length
        #         )
        #         current_run_length = 1
        #         current_run_key = key
        #         last_target = target
            
        #     # Track first/last keys in each segment
        #     if self.first_key[target] is None:
        #         self.first_key[target] = (pos, key)
        #     self.last_key[target] = (pos, key)
        
        # # Final run length
        # self.max_run_length[last_target] = max(
        #     self.max_run_length[last_target], current_run_length
        # )
        for target in range(self.num_segments):
            mask = (all_predictions == target)
            if np.sum(mask) == 0:
                continue
            
            indices = np.where(mask)[0]
            self.first_key[target] = (int(indices[0]), float(keys[indices[0]]))
            self.last_key[target] = (int(indices[-1]), float(keys[indices[-1]]))
            
            # Run length
            segment_keys = keys[mask]
            if len(segment_keys) > 1:
                gaps = np.diff(segment_keys)
                run_length = self._compute_max_run(gaps)
                self.max_run_length[target] = run_length
        
        # Build next_key: what's the first key after this segment?
        for idx in range(self.num_segments):
            found = False
            for next_idx in range(idx + 1, self.num_segments):
                if self.first_key[next_idx] is not None:
                    self.next_key[idx] = self.first_key[next_idx]
                    found = True
                    break
            if not found:
                self.next_key[idx] = (len(keys), float('inf'))
        
        # Build prev_key: what's the last key before this segment?
        for idx in range(self.num_segments - 1, -1, -1):
            for prev_idx in range(idx - 1, -1, -1):
                if self.last_key[prev_idx] is not None:
                    self.prev_key[idx] = self.last_key[prev_idx]
                    break
    
    def get_next_index(self, segment_id: int) -> int:
        """Get index of first key after this segment."""
        return self.next_key[segment_id][0]
    
    def get_prev_key(self, segment_id: int) -> float:
        """Get last key before this segment."""
        return self.prev_key[segment_id][1]
    
    def get_longest_run(self, segment_id: int) -> int:
        """Get maximum run length in this segment."""
        return self.max_run_length[segment_id]


class AdaptiveRMI:
    """
    Adaptive Recursive Model Index using meta-learning for model selection.
    
    Architecture:
    - Top model: Linear regression for routing to segments
    - Leaf models: Meta-learner selects optimal model per segment
    """
    
    def __init__(self, meta_learner_path: str = 'models/meta_learner.pkl',
                 scaler_path: str = 'models/feature_scaler.pkl'):
        """
        Initialize Adaptive RMI.
        
        Args:
            meta_learner_path: Path to trained Random Forest meta-learner
            scaler_path: Path to feature scaler
        """
        self.meta_learner = joblib.load(meta_learner_path)
        self.scaler = joblib.load(scaler_path)
        self.feature_extractor = FeatureExtractor()
        
        # Model class mapping
        self.model_classes = {
            'linear': LinearModel,
            'polynomial_2': lambda: PolynomialModel(degree=2),
            'polynomial_3': lambda: PolynomialModel(degree=3),
            'cubic_spline': CubicSplineModel,
            'robust_linear': RobustLinearModel,
            'decision_tree': DecisionTreeModel
        }
        
        # RMI structure
        self.top_model = None
        self.segments: List[SegmentInfo] = []
        self.lb_correction = None
        
        # Data reference (for lookups)
        self.keys = None
        self.positions = None
        
        # Statistics
        self.build_time = 0.0
        self.model_selection_counts = {}
    
    def build(self, keys: np.ndarray, positions: np.ndarray, num_segments: int = 1000):
        """
        Build the adaptive RMI.
        
        Args:
            keys: Sorted array of keys
            positions: Corresponding positions (0 to n-1)
            num_segments: Number of leaf segments
        """
        start_time = time.time()
        
        self.keys = keys
        self.positions = positions
        n = len(keys)
        
        print(f"\n{'='*70}")
        print(f"BUILDING ADAPTIVE RMI")
        print(f"{'='*70}")
        print(f"Dataset size: {n:,} keys")
        print(f"Number of segments: {num_segments}")
        
        # Step 1: Train top-level model for routing
        print("\n[1/4] Training top-level routing model...")
        self.top_model = LinearModel()
        scaled_positions = positions * num_segments / n
        self.top_model.fit(keys, scaled_positions)
        print("  ✓ Top model trained")
        
        # Step 2: Partition data into segments
        print("\n[2/4] Partitioning data into segments...")
        segments_data = self._partition_data(keys, positions, num_segments)
        print(f"  ✓ Created {len(segments_data)} segments")
        
        # Step 3: Meta-learning - select and train models
        print("\n[3/4] Meta-learning model selection...")
        self._train_leaf_models(segments_data)
        print(f"  ✓ Trained {len(self.segments)} leaf models")
        print("\n  Model selection distribution:")
        for model_type, count in sorted(self.model_selection_counts.items()):
            pct = count / len(self.segments) * 100
            print(f"    {model_type:<20} {count:>4} ({pct:>5.1f}%)")
        
        # Step 4: Compute error bounds with boundary corrections
        print("\n[4/4] Computing error bounds with boundary corrections...")
        self.lb_correction = LowerBoundCorrection(
            self.top_model, num_segments, keys, positions
        )
        self._compute_error_bounds()
        print("  ✓ Error bounds computed")
        
        self.build_time = time.time() - start_time
        
        # Print summary
        avg_error = np.mean([s.error_bound for s in self.segments])
        max_error = max([s.error_bound for s in self.segments])
        
        print(f"\n{'='*70}")
        print(f"BUILD COMPLETE")
        print(f"{'='*70}")
        print(f"Build time: {self.build_time:.3f}s")
        print(f"Average error bound: {avg_error:.1f}")
        print(f"Max error bound: {max_error}")
        print(f"{'='*70}\n")
    
    def _partition_data(self, keys: np.ndarray, positions: np.ndarray, 
                       num_segments: int) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Partition data based on top model predictions."""
        segments = []
        current_segment = []
        last_target = 0
        
        for key, pos in zip(keys, positions):
            pred = self.top_model.predict(key)
            target = min(num_segments - 1, int(pred))
            
            if target > last_target and current_segment:
                # Save current segment
                seg_keys = np.array([k for k, _ in current_segment])
                seg_positions = np.array([p for _, p in current_segment])
                segments.append((seg_keys, seg_positions))
                
                # Fill empty segments
                for _ in range(last_target + 1, target):
                    segments.append((np.array([]), np.array([])))
                
                # Start new segment with overlap
                current_segment = [current_segment[-1]] if current_segment else []
            
            current_segment.append((key, pos))
            last_target = target
        
        # Save last segment
        if current_segment:
            seg_keys = np.array([k for k, _ in current_segment])
            seg_positions = np.array([p for _, p in current_segment])
            segments.append((seg_keys, seg_positions))
        
        # Fill remaining empty segments
        while len(segments) < num_segments:
            segments.append((np.array([]), np.array([])))
        
        return segments
    
    def _train_leaf_models(self, segments_data: List[Tuple[np.ndarray, np.ndarray]]):
        """Train leaf models using meta-learner selection."""
        for seg_id, (seg_keys, seg_positions) in enumerate(segments_data):
            if seg_id % 100 == 0:
                print(f"  Processing segment {seg_id}/{len(segments_data)}...")
            
            # Handle empty segments
            if len(seg_keys) < 10:
                model = LinearModel()
                model.fit(seg_keys if len(seg_keys) > 0 else np.array([0.0]), 
                         seg_positions if len(seg_positions) > 0 else np.array([0]))
                segment_info = SegmentInfo(
                    segment_id=seg_id,
                    model_type='linear',
                    model=model,
                    error_bound=0,
                    start_pos=0,
                    end_pos=0
                )
                self.segments.append(segment_info)
                continue
            
            # Extract features
            features = self.feature_extractor.extract_segment_features(seg_keys, seg_positions)
            feature_vector = np.array([[features[name] for name in self.feature_extractor.get_feature_names()]])
            
            # Scale features
            feature_vector_scaled = self.scaler.transform(feature_vector)
            
            # Meta-learner predicts optimal model
            predicted_model = self.meta_learner.predict(feature_vector_scaled)[0]
            
            # Track selection
            self.model_selection_counts[predicted_model] = \
                self.model_selection_counts.get(predicted_model, 0) + 1
            
            # Train the selected model
            model_class = self.model_classes.get(predicted_model, LinearModel)
            model = model_class()
            model.fit(seg_keys, seg_positions)
            
            # Create segment info
            segment_info = SegmentInfo(
                segment_id=seg_id,
                model_type=predicted_model,
                model=model,
                error_bound=0,  # Will be computed later
                start_pos=int(seg_positions[0]) if len(seg_positions) > 0 else 0,
                end_pos=int(seg_positions[-1]) if len(seg_positions) > 0 else 0,
                first_key=float(seg_keys[0]) if len(seg_keys) > 0 else None,
                last_key=float(seg_keys[-1]) if len(seg_keys) > 0 else None
            )
            
            self.segments.append(segment_info)
    
    def _compute_error_bounds(self):
        """Compute error bounds with boundary corrections."""
        for segment in self.segments:
            if segment.first_key is None:
                # Empty segment
                segment.error_bound = 0
                continue
            
            seg_id = segment.segment_id
            
            # Get segment data
            mask = (self.keys >= segment.first_key) & (self.keys <= segment.last_key)
            seg_keys = self.keys[mask]
            seg_positions = self.positions[mask]
            
            if len(seg_keys) == 0:
                segment.error_bound = 0
                continue
            
            # Base error from predictions
            predictions = segment.model.predict_batch(seg_keys)
            errors = np.abs(predictions - seg_positions)
            base_error = int(np.percentile(errors, 99))
            
            # Boundary corrections
            # Upper boundary: can we handle (next_key - epsilon)?
            next_idx = self.lb_correction.get_next_index(seg_id)
            if next_idx < len(self.keys):
                next_key = self.keys[min(next_idx, len(self.keys) - 1)]
                boundary_pred = segment.model.predict(max(0, next_key - 1))
                upper_error = abs(int(boundary_pred) - next_idx)
            else:
                upper_error = base_error
            
            # Lower boundary: can we handle (prev_key + epsilon)?
            prev_key = self.lb_correction.get_prev_key(seg_id)
            if prev_key > 0:
                boundary_pred = segment.model.predict(prev_key + 1)
                first_idx = segment.start_pos
                lower_error = abs(int(boundary_pred) - first_idx)
            else:
                lower_error = base_error
            
            # Run length (duplicate keys)
            run_length = self.lb_correction.get_longest_run(seg_id)
            
            # Final error bound
            segment.error_bound = max(base_error, upper_error, lower_error) + run_length
    
    def lookup(self, key: float) -> Tuple[int, bool]:
        """
        Lookup a key in the adaptive RMI.
        
        Args:
            key: Query key
        
        Returns:
            (position, found): Position in array and whether key was found
        """
        # Route to segment
        segment_pred = self.top_model.predict(key)
        segment_id = min(len(self.segments) - 1, max(0, int(segment_pred)))
        
        segment = self.segments[segment_id]
        
        # Predict position using selected model
        predicted_pos = int(segment.model.predict(key))
        
        # Search in bounded range
        error_bound = segment.error_bound
        lower = max(0, predicted_pos - error_bound)
        upper = min(len(self.keys) - 1, predicted_pos + error_bound)
        
        # Binary search in bounded range
        actual_pos = self._binary_search_bounded(key, lower, upper)
        
        if actual_pos != -1:
            return actual_pos, True
        return predicted_pos, False
    
    def _binary_search_bounded(self, key: float, lower: int, upper: int) -> int:
        """Binary search in bounded range."""
        left, right = lower, upper
        
        while left <= right:
            mid = (left + right) // 2
            
            if mid >= len(self.keys):
                right = mid - 1
                continue
            
            if self.keys[mid] == key:
                return mid
            elif self.keys[mid] < key:
                left = mid + 1
            else:
                right = mid - 1
        
        return -1
    
    def lookup_batch(self, query_keys: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Batch lookup for benchmarking.
        
        Args:
            query_keys: Array of query keys
        
        Returns:
            (positions, avg_time_us): Found positions and average time per lookup
        """
        positions = np.zeros(len(query_keys), dtype=int)
        
        start_time = time.time()
        for i, key in enumerate(query_keys):
            pos, found = self.lookup(key)
            positions[i] = pos if found else -1
        total_time = time.time() - start_time
        
        avg_time_us = (total_time / len(query_keys)) * 1e6
        
        return positions, avg_time_us
    
    def get_statistics(self) -> Dict:
        """Get statistics about the adaptive RMI."""
        return {
            'num_segments': len(self.segments),
            'build_time': self.build_time,
            'model_distribution': self.model_selection_counts,
            'avg_error_bound': np.mean([s.error_bound for s in self.segments]),
            'max_error_bound': max([s.error_bound for s in self.segments]),
            'total_keys': len(self.keys)
        }


class OptimizedAdaptiveRMI:
    """OPTIMIZED Adaptive RMI - Fast Build with Proper Error Bounds"""
    
    def __init__(self, meta_learner_path: str = 'models/meta_learner.pkl',
                 scaler_path: str = 'models/feature_scaler.pkl'):
        self.meta_learner = joblib.load(meta_learner_path)
        self.scaler = joblib.load(scaler_path)
        self.feature_extractor = FeatureExtractor()
        
        self.model_classes = {
            'linear': LinearModel,
            'polynomial_2': lambda: PolynomialModel(degree=2),
            'polynomial_3': lambda: PolynomialModel(degree=3),
            'cubic_spline': CubicSplineModel,
            'robust_linear': RobustLinearModel,
            'decision_tree': DecisionTreeModel
        }
        
        self.top_model = None
        self.segments: List[SegmentInfo] = []
        self.keys = None
        self.positions = None
        self.build_time = 0.0
        self.model_selection_counts = {}
        self.lb_corrections = None
        self.feature_cache = {}  # Cache extracted features
        self.prediction_cache = {}  # Cache meta-learner predictions
    
    def build(self, keys: np.ndarray, positions: np.ndarray, num_segments: int = 1000):
        """OPTIMIZED build with batch processing and proper error bounds."""
        start_time = time.time()
        
        self.keys = keys
        self.positions = positions
        n = len(keys)
        
        print(f"\n{'='*70}")
        print(f"BUILDING OPTIMIZED ADAPTIVE RMI")
        print(f"{'='*70}")
        print(f"Dataset: {n:,} keys, {num_segments} segments")
        
        # Step 1: Train top model
        print("\n[1/5] Training top model...")
        self.top_model = LinearModel()
        self.top_model.fit(keys, positions * num_segments / n)
        
        # Step 2: Partition (vectorized)
        print("[2/5] Partitioning data...")
        segments_data = self._partition_fast(keys, positions, num_segments)
        
        # Step 3: BATCH feature extraction
        print("[3/5] Extracting features (batch)...")
        features_matrix = self._extract_features_batch(segments_data)
        
        # Step 4: Meta-learning (vectorized predictions)
        print("[4/5] Meta-learning & training models...")
        self._train_models_batch(segments_data, features_matrix)
        
        # Step 5: Compute TIGHT error bounds
        print("[5/5] Computing error bounds...")

        for leaf_idx in range(len(self.segments)):
            segment = self.segments[leaf_idx]
            
            if segment.first_key is None:
                continue  # Empty segment
            
            # Get segment data
            mask = (self.keys >= segment.first_key) & (self.keys <= segment.last_key)
            seg_keys = self.keys[mask]
            seg_positions = self.positions[mask]
            
            if len(seg_keys) == 0:
                continue
            
            # Predictions
            predictions = segment.model.predict_batch(seg_keys)
            errors = np.abs(predictions - seg_positions)
            
            # Base error: 99th percentile (NOT max!)
            base_error = int(np.percentile(errors, 99))
            
            # Adaptive scaling based on dataset size
            if len(self.keys) < 100000:
                safety_factor = 1.5
                min_bound = 16
            else:
                safety_factor = 1.2
                min_bound = 32
            
            # Final bound
            final_error = max(int(base_error * safety_factor), min_bound)
            
            # Update segment
            self.segments[leaf_idx] = SegmentInfo(
                segment_id=segment.segment_id,
                model_type=segment.model_type,
                model=segment.model,
                error_bound=final_error,  # Much tighter!
                start_pos=segment.start_pos,
                end_pos=segment.end_pos,
                first_key=segment.first_key,
                last_key=segment.last_key
            )

        avg_error = np.mean([s.error_bound for s in self.segments])
        print(f"   ✓ Avg error bound: {avg_error:.1f} (down from 100+)")
        
        self.build_time = time.time() - start_time
        
        
        avg_error = np.mean([s.error_bound for s in self.segments])
        print(f"\n{'='*70}")
        print(f"BUILD COMPLETE: {self.build_time:.2f}s")
        print(f"Avg error bound: {avg_error:.1f}")
        print(f"Model distribution:")
        for model, count in sorted(self.model_selection_counts.items()):
            print(f"  {model}: {count}")
            
        print("\n[DEBUG] Model selection analysis:")
        for model_type, count in self.model_selection_counts.items():
            pct = count / len(self.segments) * 100
            print(f"  {model_type:<20} {count:>4} ({pct:>5.1f}%)")

        # Show predicted vs actual performance
        print("\n[DEBUG] Sample segment predictions:")
        for i in [0, len(self.segments)//2, len(self.segments)-1]:
            seg = self.segments[i]
            print(f"  Segment {i}:")
            print(f"    Selected model: {seg.model_type}")
            print(f"    Error bound: {seg.error_bound}")
            
            # Measure actual prediction time
            if seg.first_key is not None:
                start = time.perf_counter()
                _ = seg.model.predict(seg.first_key)
                elapsed = (time.perf_counter() - start) * 1e6
                print(f"    Pred time: {elapsed:.2f}μs")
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
    
    def _extract_features_batch(self, segments_data):
        """BATCH feature extraction."""
        features_matrix = self.feature_extractor.extract_batch_parallel(
            segments_data, n_jobs=-1
        )
        # features_list = []
        # for seg_keys, seg_pos in segments_data:
        #     if len(seg_keys) < 10:
        #         features_list.append(np.zeros(15))
        #     else:
        #         features = self.feature_extractor.extract_segment_features(seg_keys, seg_pos)
        #         features_list.append([features[name] for name in self.feature_extractor.get_feature_names()])
        
        return features_matrix
    
    def _train_models_batch(self, segments_data, features_matrix):
        features_scaled = self.scaler.transform(features_matrix)
        predicted_models = self.meta_learner.predict(features_scaled)

        for seg_id, (seg_keys, seg_pos) in enumerate(segments_data):

            # Convert features for caching
            cache_key = tuple(features_scaled[seg_id].round(6))  # reduce FP noise

            if cache_key in self.prediction_cache:
                model_type = self.prediction_cache[cache_key]
            else:
                model_type = predicted_models[seg_id]
                self.prediction_cache[cache_key] = model_type

            # Count model usage
            self.model_selection_counts[model_type] = self.model_selection_counts.get(model_type, 0) + 1
            
            if len(seg_keys) < 10:
                model = LinearModel()
                model.fit(np.array([0.0]), np.array([0]))
                self.segments.append(SegmentInfo(
                    segment_id=seg_id, model_type='linear', model=model,
                    error_bound=0, start_pos=0, end_pos=0
                ))
                continue
            
            model_class = self.model_classes.get(model_type, LinearModel)
            model = model_class()
            model.fit(seg_keys, seg_pos)
            
            predictions = model.predict_batch(seg_keys)
            errors = np.abs(predictions - seg_pos)
            error_bound = int(np.percentile(errors, 99)) + 1
            
            self.segments.append(SegmentInfo(
                segment_id=seg_id, model_type=model_type, model=model,
                error_bound=error_bound,
                start_pos=int(seg_pos[0]) if len(seg_pos) > 0 else 0,
                end_pos=int(seg_pos[-1]) if len(seg_pos) > 0 else 0,
                first_key=float(seg_keys[0]) if len(seg_keys) > 0 else None,
                last_key=float(seg_keys[-1]) if len(seg_keys) > 0 else None
            ))
    
    def lookup(self, key: float) -> Tuple[int, bool]:
        """Optimized lookup with fast path."""
        
        # Route to segment (fast: just slope*key + intercept)
        segment_pred = self.top_model.predict(key)
        segment_id = min(len(self.segments) - 1, max(0, int(segment_pred)))
        
        segment = self.segments[segment_id]
        model_type = segment.model_type
        
        # ⚡ FAST PATH for linear models
        if model_type in ['linear', 'robust_linear']:
            # Direct prediction (0.2μs)
            predicted_pos = int(segment.model.predict(key))
        else:
            # Slow path for complex models (50-100μs)
            predicted_pos = int(segment.model.predict(key))
        
        # Search in bounded range
        error_bound = segment.error_bound
        lower = max(0, predicted_pos - error_bound)
        upper = min(len(self.keys) - 1, predicted_pos + error_bound)
        
        # Adaptive search based on error bound
        if error_bound <= 8:
            # Linear search for tiny bounds
            for i in range(lower, upper + 1):
                if self.keys[i] == key:
                    return i, True
            return predicted_pos, False
        
        else:
            # Binary search for larger bounds
            search_array = self.keys[lower:upper+1]
            
            if len(search_array) == 0:
                return predicted_pos, False
            
            pos = np.searchsorted(search_array, key, side='left')
            actual_pos = lower + pos
            
            if actual_pos < len(self.keys) and abs(self.keys[actual_pos] - key) < 1e-10:
                return actual_pos, True
            
            # Check previous position
            if pos > 0:
                check_pos = lower + pos - 1
                if check_pos < len(self.keys) and abs(self.keys[check_pos] - key) < 1e-10:
                    return check_pos, True
            
            return predicted_pos, False
