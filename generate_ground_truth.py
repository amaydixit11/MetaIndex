"""
Generate Ground Truth Dataset - Run this script
"""

import sys
sys.path.append('src')

from feature_extractor import FeatureExtractor
from meta_dataset_generator import MetaDatasetGenerator
from ground_truth_generator import GroundTruthGenerator


def main():
    print("="*70)
    print("GROUND TRUTH GENERATION PIPELINE")
    print("="*70)
    
    # Initialize
    feature_extractor = FeatureExtractor()
    dataset_generator = MetaDatasetGenerator(random_seed=42)
    gt_generator = GroundTruthGenerator(feature_extractor, time_penalty=0.01)
    
    # Generate 32 datasets
    print("\n[1/3] Generating 32 diverse datasets...")
    datasets = dataset_generator.generate_all_datasets(n=10000)
    print(f"✓ Generated {len(datasets)} datasets")
    
    # Generate ground truth
    print("\n[2/3] Generating ground truth labels...")
    for dataset_name, (keys, positions) in datasets:
        gt_generator.generate_from_dataset(
            dataset_name, keys, positions, 
            num_segments=1000, verbose=True
        )
    
    # Save
    print("\n[3/3] Saving results...")
    gt_generator.save('data/meta_learning_data.pkl')
    
    # Statistics
    gt_generator.print_statistics()
    
    X, y = gt_generator.get_training_data()
    print(f"\nFinal dataset shape: X={X.shape}, y={y.shape}")
    print("\n" + "="*70)
    print("✓ GROUND TRUTH GENERATION COMPLETE!")
    print("="*70)


if __name__ == "__main__":
    main()