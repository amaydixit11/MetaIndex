"""
Ground Truth Generator - Creates training data for meta-learner
"""

import numpy as np
import time
from typing import List, Tuple, Dict
from collections import Counter
import joblib

from feature_extractor import FeatureExtractor
from model_zoo import (LinearModel, PolynomialModel, CubicSplineModel, 
                       RobustLinearModel, DecisionTreeModel)


class GroundTruthGenerator:
    """Generate ground truth labels for meta-learning."""
    
    def __init__(self, feature_extractor: FeatureExtractor, time_penalty: float = 0.01):
        self.feature_extractor = feature_extractor
        self.time_penalty = time_penalty
        
        self.features = []
        self.labels = []
        
        self.models = {
            'linear': LinearModel,
            'polynomial_2': lambda: PolynomialModel(degree=2),
            'polynomial_3': lambda: PolynomialModel(degree=3),
            'cubic_spline': CubicSplineModel,
            'robust_linear': RobustLinearModel,
            'decision_tree': DecisionTreeModel
        }
    
    def partition_dataset(self, keys: np.ndarray, positions: np.ndarray, 
                         num_segments: int = 1000) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Partition dataset into segments."""
        segment_size = len(keys) // num_segments
        segments = []
        
        for i in range(num_segments):
            start_idx = i * segment_size
            if i == num_segments - 1:
                end_idx = len(keys)
            else:
                end_idx = (i + 1) * segment_size
            
            seg_keys = keys[start_idx:end_idx]
            seg_positions = positions[start_idx:end_idx]
            
            if len(seg_keys) >= 10:  # Minimum viable segment
                segments.append((seg_keys, seg_positions))
        
        return segments
    
    def evaluate_models(self, keys: np.ndarray, positions: np.ndarray, 
                       train_split: float = 0.8) -> str:
        """Evaluate all models and return best."""
        if len(keys) < 10:
            return 'linear'
        
        split_idx = int(len(keys) * train_split)
        train_keys = keys[:split_idx]
        train_positions = positions[:split_idx]
        test_keys = keys[split_idx:]
        test_positions = positions[split_idx:]
        
        if len(test_keys) < 1:
            return 'linear'
        
        best_model = 'linear'
        best_score = float('inf')
        
        for model_name, model_class in self.models.items():
            try:
                # Train
                model = model_class()
                start_time = time.time()
                model.fit(train_keys, train_positions)
                train_time = time.time() - start_time
                
                # Predict
                start_time = time.time()
                predictions = model.predict_batch(test_keys)
                predict_time = (time.time() - start_time) / len(test_keys)
                
                # Error
                errors = np.abs(predictions - test_positions)
                avg_error = np.mean(errors)
                
                # Normalize error by dataset size
                normalized_error = avg_error / len(train_positions)
                
                # Composite score
                score = normalized_error + self.time_penalty * predict_time
                
                if score < best_score:
                    best_score = score
                    best_model = model_name
            
            except Exception as e:
                continue
        
        return best_model
    
    def generate_from_dataset(self, dataset_name: str, keys: np.ndarray, 
                             positions: np.ndarray, num_segments: int = 1000,
                             verbose: bool = True):
        """Generate ground truth for one dataset."""
        if verbose:
            print(f"\nProcessing {dataset_name}...")
        
        segments = self.partition_dataset(keys, positions, num_segments)
        
        for i, (seg_keys, seg_positions) in enumerate(segments):
            if verbose and (i + 1) % 100 == 0:
                print(f"  Segment {i+1}/{len(segments)}...")
            
            # Extract features
            features = self.feature_extractor.extract_segment_features(seg_keys, seg_positions)
            
            # Select best model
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
        print("GROUND TRUTH STATISTICS")
        print("="*70)
        print(f"Total segments: {total}")
        print("\nLabel Distribution:")
        print("-"*70)
        
        for label in sorted(label_counts.keys()):
            count = label_counts[label]
            pct = count / total * 100
            print(f"  {label:<20} {count:>6} ({pct:>5.1f}%)")
        
        print("="*70)
    
    def save(self, filepath: str = 'data/meta_learning_data.pkl'):
        """Save generated data."""
        import os
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        X, y = self.get_training_data()
        joblib.dump((X, y), filepath)
        print(f"\n✓ Saved to {filepath}")