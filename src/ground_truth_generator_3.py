# src/ground_truth_generator_v3.py

import numpy as np
import time
from typing import List, Tuple, Dict
from collections import Counter
import joblib
import sys
sys.path.append('src')

from smart_feature_extractor import SmartFeatureExtractor
from model_zoo import (LinearModel, PolynomialModel, CubicSplineModel, 
                       RobustLinearModel, DecisionTreeModel)
from meta_dataset_generator import MetaDatasetGenerator


class SpeedAwareGroundTruthGenerator:
    """
    Generate ground truth with SPEED-AWARE model selection.
    
    Key insight: Use composite score that heavily weights speed,
    but still allows slow models when accuracy gain is significant.
    """
    
    def __init__(self, feature_extractor: SmartFeatureExtractor, 
                 speed_weight: float = 10.0,  # Reduced from 100 for balance
                 accuracy_threshold: float = 0.05):  # Allow slow if <5% error
        self.feature_extractor = feature_extractor
        self.speed_weight = speed_weight
        self.accuracy_threshold = accuracy_threshold
        
        self.features = []
        self.labels = []
        
        # Model speed from your profiling
        self.model_speeds = {
            'linear': 0.28,
            'polynomial_2': 65.13,
            'polynomial_3': 68.86,
            'cubic_spline': 6.14,
            'robust_linear': 0.18,
            'decision_tree': 35.01
        }
        
        self.models = {
            'linear': LinearModel,
            'polynomial_2': lambda: PolynomialModel(degree=2),
            'polynomial_3': lambda: PolynomialModel(degree=3),
            'robust_linear': RobustLinearModel,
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
    
    def evaluate_models(self, keys: np.ndarray, positions: np.ndarray, 
                       train_split: float = 0.8) -> str:
        """
        Evaluate all models with SPEED-AWARE selection.
        
        Strategy:
        1. Compute normalized error for each model
        2. Compute speed penalty
        3. Use composite score, BUT:
           - If fast model has <5% error, always choose it
           - If slow model has significantly better accuracy (>20% improvement), allow it
        """
        if len(keys) < 10:
            return 'linear'
        
        split_idx = int(len(keys) * train_split)
        train_keys = keys[:split_idx]
        train_positions = positions[:split_idx]
        test_keys = keys[split_idx:]
        test_positions = positions[split_idx:]
        
        if len(test_keys) < 1:
            return 'linear'
        
        # Evaluate all models
        results = {}
        
        for model_name, model_class in self.models.items():
            try:
                # Train
                model = model_class()
                model.fit(train_keys, train_positions)
                
                # Predict
                predictions = model.predict_batch(test_keys)
                
                # Accuracy metrics
                errors = np.abs(predictions - test_positions)
                avg_error = np.mean(errors)
                max_error = np.max(errors)
                
                # Normalize by dataset size
                normalized_error = avg_error / len(train_positions)
                
                # Get model speed
                speed = self.model_speeds.get(model_name, 1.0)
                
                # Composite score
                score = normalized_error + self.speed_weight * (speed / 100.0)
                
                results[model_name] = {
                    'score': score,
                    'normalized_error': normalized_error,
                    'avg_error': avg_error,
                    'max_error': max_error,
                    'speed': speed
                }
            
            except Exception as e:
                continue
        
        if not results:
            return 'linear'
        
        # Smart selection logic
        best_model = min(results.items(), key=lambda x: x[1]['score'])[0]
        
        # Check if fast model (linear/robust_linear) is "good enough"
        fast_models = [m for m in results if m in ['linear', 'robust_linear']]
        slow_models = [m for m in results if m not in ['linear', 'robust_linear']]
        
        if fast_models and slow_models:
            best_fast = min(fast_models, key=lambda m: results[m]['normalized_error'])
            best_slow = min(slow_models, key=lambda m: results[m]['normalized_error'])
            
            fast_error = results[best_fast]['normalized_error']
            slow_error = results[best_slow]['normalized_error']
            
            # If fast model has <5% normalized error, use it
            if fast_error < self.accuracy_threshold:
                return best_fast
            
            # If slow model is >20% better, allow it
            if slow_error < fast_error * 0.8:
                return best_slow
            
            # Otherwise use composite score
            return best_model
        
        return best_model
    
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
            
            # Select best model (speed-aware)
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
        print("GROUND TRUTH STATISTICS (SPEED-AWARE)")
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
    
    def save(self, filepath: str = 'data/meta_learning_data_v3.pkl'):
        """Save generated data."""
        import os
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        X, y = self.get_training_data()
        joblib.dump((X, y), filepath)
        print(f"\n✓ Saved to {filepath}")


# GENERATE GROUND TRUTH
if __name__ == "__main__":
    print("="*70)
    print("GENERATING SPEED-AWARE GROUND TRUTH")
    print("="*70)
    
    # Create generator
    generator = SpeedAwareGroundTruthGenerator(
        feature_extractor=SmartFeatureExtractor(),
        speed_weight=10.0,  # Balanced speed penalty
        accuracy_threshold=0.05  # 5% error threshold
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
    generator.save('data/meta_learning_data_v3.pkl')
    
    print("\n✓ Speed-aware ground truth generation complete!")
    print("  Next step: python train_meta_learner_v3.py")