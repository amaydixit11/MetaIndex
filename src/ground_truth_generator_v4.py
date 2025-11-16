# src/ground_truth_generator_v4.py

import numpy as np
import time
from typing import List, Tuple, Dict
from collections import Counter
import joblib
import sys
sys.path.append('src')

from smart_feature_extractor import SmartFeatureExtractor
from model_zoo import LinearModel, PolynomialModel, RobustLinearModel, RadixModel, HistogramModel, PiecewiseLinearModel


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
            'radix': RadixModel,
            'piecewise_linear': lambda: PiecewiseLinearModel(num_segments=4),
            'histogram': lambda: HistogramModel(num_bins=50),
            'polynomial_2': lambda: PolynomialModel(degree=2),
            'polynomial_3': lambda: PolynomialModel(degree=3),
        }
        
        # Model speeds (microseconds per prediction)
        self.model_speeds = {
            'linear': 0.28,
            'robust_linear': 0.18,
            'radix': 0.25,
            'piecewise_linear': 0.5,
            'histogram': 0.4,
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
        COMPREHENSIVE model evaluation with speed awareness.
        
        Strategy:
        1. Evaluate ALL models (including new ones)
        2. Compute composite score: normalized_error + speed_penalty
        3. Select model with best composite score
        4. BUT: Apply speed-first heuristics to avoid slow models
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
        
        # Evaluate ALL models
        results = {}
        
        for model_name, model_class in self.models.items():
            try:
                # Train model
                model = model_class()
                model.fit(train_keys, train_positions)
                
                # Predict on test set
                predictions = model.predict_batch(test_keys)
                
                # Compute accuracy metrics
                errors = np.abs(predictions - test_positions)
                avg_error = np.mean(errors)
                normalized_error = avg_error / len(train_positions)  # Normalize by dataset size
                
                # Get model speed
                speed = self.model_speeds.get(model_name, 1.0)
                
                # Composite score: error + speed penalty
                # Speed weight: 0.01 means 1μs costs same as 1% error
                speed_penalty_weight = 0.01
                composite_score = normalized_error + speed_penalty_weight * (speed / 100.0)
                
                results[model_name] = {
                    'score': composite_score,
                    'normalized_error': normalized_error,
                    'avg_error': avg_error,
                    'speed': speed
                }
            
            except Exception as e:
                # Model failed - skip it
                continue
        
        if not results:
            return 'linear'
        
        # ==================================================================
        # SPEED-FIRST DECISION LOGIC
        # ==================================================================
        
        # Get best models by speed category
        fast_models = {k: v for k, v in results.items() 
                    if k in ['linear', 'robust_linear', 'radix', 'piecewise_linear', 'histogram']}
        slow_models = {k: v for k, v in results.items() 
                    if k in ['polynomial_2', 'polynomial_3']}
        
        # Rule 1: If ANY fast model has < 2% error, use the BEST fast model
        if fast_models:
            best_fast = min(fast_models.items(), key=lambda x: x[1]['normalized_error'])
            if best_fast[1]['normalized_error'] < 0.02:
                return best_fast[0]
        
        # Rule 2: If fast models have < 5% error, use best fast model
        if fast_models:
            best_fast = min(fast_models.items(), key=lambda x: x[1]['normalized_error'])
            if best_fast[1]['normalized_error'] < 0.05:
                # Check if any slow model is DRAMATICALLY better (3x)
                if slow_models:
                    best_slow = min(slow_models.items(), key=lambda x: x[1]['normalized_error'])
                    improvement_ratio = best_fast[1]['normalized_error'] / best_slow[1]['normalized_error']
                    
                    if improvement_ratio > 3.0:
                        # Slow model is 3x better - worth the speed cost
                        return best_slow[0]
                
                # Otherwise stick with fast
                return best_fast[0]
        
        # Rule 3: All models have high error (>5%) - use best overall by composite score
        best_model = min(results.items(), key=lambda x: x[1]['score'])
        return best_model[0]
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