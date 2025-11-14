"""
FIXED Ground Truth Generation - 32K+ Examples
Run: python generate_ground_truth_fixed.py
"""

import sys
sys.path.append('src')
import numpy as np
import joblib
import os
from src.feature_extractor import FeatureExtractor
from src.ground_truth_generator import GroundTruthGenerator

# Import FIXED meta dataset generator (use the artifact above)
from src.meta_dataset_generator import MetaDatasetGenerator


def main():
    print("="*70)
    print("FIXED GROUND TRUTH GENERATION - 32,000+ EXAMPLES")
    print("="*70)
    
    # Initialize
    feature_extractor = FeatureExtractor()
    gt_generator = GroundTruthGenerator(feature_extractor, time_penalty=0.01)
    dataset_generator = MetaDatasetGenerator(random_seed=42)
    
    # Generate all 32 datasets
    print("\n[1/3] Generating 32 diverse datasets...")
    datasets = dataset_generator.generate_all_datasets(n=10000)
    
    # Generate ground truth for each
    print("\n[2/3] Generating ground truth labels...")
    for dataset_name, (keys, positions) in datasets:
        gt_generator.generate_from_dataset(
            dataset_name, keys, positions, 
            num_segments=1000, verbose=True
        )
    
    # Save
    print("\n[3/3] Saving results...")
    os.makedirs('data', exist_ok=True)
    gt_generator.save('data/meta_learning_data.pkl')
    
    # Statistics
    gt_generator.print_statistics()
    
    X, y = gt_generator.get_training_data()
    print(f"\n{'='*70}")
    print(f"FINAL DATASET:")
    print(f"  X shape: {X.shape}")
    print(f"  y shape: {y.shape}")
    print(f"  Expected: ~32,000 examples")
    print(f"  Actual: {len(X):,} examples")
    
    if len(X) < 20000:
        print(f"\n⚠️  WARNING: Only {len(X):,} examples generated!")
        print("  Target was 32,000+. Check segment filtering.")
    else:
        print(f"\n✅ SUCCESS: Generated {len(X):,} training examples!")
    
    print("="*70)


if __name__ == "__main__":
    main()