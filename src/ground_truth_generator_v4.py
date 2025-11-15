# src/ground_truth_generator_v4.py

import numpy as np
import time
from typing import List, Tuple, Dict
from collections import Counter
import joblib
import sys
sys.path.append('src')

from smart_feature_extractor import SmartFeatureExtractor
from model_zoo import LinearModel, PolynomialModel, RobustLinearModel


class SpeedFirstGroundTruthGenerator:
    """
    SPEED-FIRST ground truth generation.
    
    Key principle: Only use slow models if they provide MASSIVE accuracy gain.
    """
    
    def __init__(self, feature_extractor: SmartFeatureExtractor):
        self.feature_extractor = feature_extractor
        
        self.features = []
        self.labels = []
        
        # ONLY fast models by default
        self.models = {
            'linear': LinearModel,
            'robust_linear': RobustLinearModel,
            'polynomial_2': lambda: PolynomialModel(degree=2),
            'polynomial_3': lambda: PolynomialModel(degree=3),
        }
        
        # Model speeds (microseconds per prediction)
        self.model_speeds = {
            'linear': 0.28,
            'robust_linear': 0.18,
            'polynomial_2': 65.13,
            'polynomial_3': 68.86,
        }
    
    def partition_dataset(self, keys: np.ndarray, positions: np.ndarray, 
                         num_segments: int = 100) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Partition dataset into segments."""
        segment_size = len(keys) // num_segments
        segments = []
        
        for i in range(num_segments):
            start_idx = i * segment_size
            end_idx = (i + 1) * segment_size if i < num_segments - 1 else len(keys)
            
            seg_keys = keys[start_idx:end_idx]
            seg_positions = positions[start_idx:end_idx]
            
            if len(seg_keys) >= 10:
                segments.append((seg_keys, seg_positions))
        
        return segments
    
    def evaluate_models(self, keys: np.ndarray, positions: np.ndarray) -> str:
        """
        SPEED-FIRST model selection.
        
        Decision tree:
        1. Try linear/robust_linear first (ALWAYS)
        2. If error < 1% of data size → USE IT
        3. If error > 5% → try polynomial_2
        4. If polynomial_2 gives >3x improvement → use it
        5. Otherwise → stick with linear
        
        polynomial_3 is NEVER selected (too slow, minimal gain over poly_2)
        """
        if len(keys) < 10:
            return 'linear'
        
        # Split data
        split_idx = int(len(keys) * 0.8)
        train_keys = keys[:split_idx]
        train_positions = positions[:split_idx]
        test_keys = keys[split_idx:]
        test_positions = positions[split_idx:]
        
        if len(test_keys) < 1:
            return 'linear'
        
        # STEP 1: Try linear
        linear_model = LinearModel()
        linear_model.fit(train_keys, train_positions)
        linear_preds = linear_model.predict_batch(test_keys)
        linear_errors = np.abs(linear_preds - test_positions)
        linear_error = np.mean(linear_errors)
        linear_normalized_error = linear_error / len(train_positions)
        
        # STEP 2: If linear is good enough (< 1% normalized error), USE IT
        if linear_normalized_error < 0.01:
            return 'linear'
        
        # STEP 3: Try robust_linear (handles outliers better)
        robust_model = RobustLinearModel()
        robust_model.fit(train_keys, train_positions)
        robust_preds = robust_model.predict_batch(test_keys)
        robust_errors = np.abs(robust_preds - test_positions)
        robust_error = np.mean(robust_errors)
        robust_normalized_error = robust_error / len(train_positions)
        
        # If robust_linear is good (< 1%), use it
        if robust_normalized_error < 0.01:
            return 'robust_linear'
        
        # STEP 4: Linear/robust failed. Check if error is LARGE (> 5%)
        best_fast_error = min(linear_normalized_error, robust_normalized_error)
        best_fast_model = 'linear' if linear_normalized_error < robust_normalized_error else 'robust_linear'
        
        if best_fast_error < 0.05:
            # Error is acceptable - stick with fast model
            return best_fast_model
        
        # STEP 5: Error is large (> 5%). Try polynomial_2 ONLY
        try:
            poly2_model = PolynomialModel(degree=2)
            poly2_model.fit(train_keys, train_positions)
            poly2_preds = poly2_model.predict_batch(test_keys)
            poly2_errors = np.abs(poly2_preds - test_positions)
            poly2_error = np.mean(poly2_errors)
            poly2_normalized_error = poly2_error / len(train_positions)
            
            # STEP 6: Only use polynomial_2 if it's 3x better than linear
            improvement_ratio = best_fast_error / poly2_normalized_error
            
            if improvement_ratio > 3.0:
                # Polynomial gives MASSIVE improvement - worth the speed cost
                return 'polynomial_2'
            else:
                # Not enough improvement - stick with fast model
                return best_fast_model
        
        except:
            return best_fast_model
        
        # Default fallback
        return best_fast_model
    
    def generate_from_dataset(self, dataset_name: str, keys: np.ndarray, 
                             positions: np.ndarray, num_segments: int = 100,
                             verbose: bool = True):
        """Generate ground truth for one dataset."""
        if verbose:
            print(f"\nProcessing {dataset_name}...")
        
        segments = self.partition_dataset(keys, positions, num_segments)
        
        for i, (seg_keys, seg_positions) in enumerate(segments):
            if verbose and (i + 1) % 20 == 0:
                print(f"  Segment {i+1}/{len(segments)}...")
            
            # Extract features
            features = self.feature_extractor.extract_segment_features(seg_keys, seg_positions)
            
            # Select best model (speed-first)
            best_model = self.evaluate_models(seg_keys, seg_positions)
            
            # Store
            self.features.append(features)
            self.labels.append(best_model)
        
        if verbose:
            print(f"  ✓ Generated {len(segments)} segments")
    
    def get_training_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get X, y for meta-learner."""
        feature_names = self.feature_extractor.get_feature_names()
        X = np.array([[f[name] for name in feature_names] for f in self.features])
        y = np.array(self.labels)
        return X, y
    
    def print_statistics(self):
        """Print label distribution."""
        label_counts = Counter(self.labels)
        total = len(self.labels)
        
        print("\n" + "="*70)
        print("GROUND TRUTH STATISTICS (SPEED-FIRST)")
        print("="*70)
        print(f"Total segments: {total}")
        print("\nLabel Distribution:")
        print("-"*70)
        
        for label in sorted(label_counts.keys()):
            count = label_counts[label]
            pct = count / total * 100
            speed = self.model_speeds.get(label, 1.0)
            speed_label = "FAST" if speed < 1.0 else "SLOW"
            print(f"  {label:<20} {count:>6} ({pct:>5.1f}%) [{speed_label}]")
        
        print("="*70)
    
    def save(self, filepath: str = 'data/meta_learning_data_v4.pkl'):
        """Save generated data."""
        import os
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        X, y = self.get_training_data()
        joblib.dump((X, y), filepath)
        print(f"\n✓ Saved to {filepath}")


# GENERATE GROUND TRUTH
if __name__ == "__main__":
    print("="*70)
    print("GENERATING SPEED-FIRST GROUND TRUTH")
    print("="*70)
    
    # Import dataset generator
    from meta_dataset_generator import MetaDatasetGenerator
    
    # Create generator
    generator = SpeedFirstGroundTruthGenerator(
        feature_extractor=SmartFeatureExtractor()
    )
    
    # Generate diverse datasets
    dataset_generator = MetaDatasetGenerator(random_seed=42)
    
    datasets = [
        ('uniform', dataset_generator._uniform(10000)),
        ('quadratic', dataset_generator._quadratic(10000)),
        ('cubic', dataset_generator._cubic(10000)),
        ('clustered', dataset_generator._clustered(10000)),
        ('exponential', dataset_generator._exponential(10000)),
        ('linear_to_exp', dataset_generator._linear_to_exponential(10000)),
        ('step_noise', dataset_generator._step_with_noise(10000)),
        ('multi_cluster', dataset_generator._multi_cluster(10000)),
        ('bimodal', dataset_generator._bimodal(10000)),
        ('lognormal', dataset_generator._lognormal(10000)),
    ]
    
    # Generate ground truth
    for name, (keys, positions) in datasets:
        generator.generate_from_dataset(name, keys, positions, num_segments=100)
    
    # Print statistics
    generator.print_statistics()
    
    # Save
    generator.save('data/meta_learning_data_v4.pkl')
    
    print("\n✓ Speed-first ground truth generation complete!")
    print("  Next: python train_meta_learner_v2.py (update paths to v4)")