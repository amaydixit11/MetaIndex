# generate_ground_truth_v2.py

import numpy as np
import sys
sys.path.append('src')

from smart_feature_extractor import SmartFeatureExtractor
from ground_truth_generator import GroundTruthGenerator
from meta_dataset_generator import MetaDatasetGenerator

print("="*70)
print("GENERATING GROUND TRUTH WITH SMART FEATURES (5 features)")
print("="*70)

# Create generator with smart feature extractor
generator = GroundTruthGenerator(
    feature_extractor=SmartFeatureExtractor(),  # 5 features instead of 15
    time_penalty=0.01
)

# Generate diverse datasets
dataset_generator = MetaDatasetGenerator(random_seed=42)

# Use smaller subset for faster testing (10 datasets instead of 32)
print("\nGenerating 10 diverse datasets...")
datasets = [
    dataset_generator._uniform(10000),
    dataset_generator._quadratic(10000),
    dataset_generator._cubic(10000),
    dataset_generator._clustered(10000),
    dataset_generator._exponential(10000),
    dataset_generator._linear_to_exponential(10000),
    dataset_generator._step_with_noise(10000),
    dataset_generator._multi_cluster(10000),
    dataset_generator._bimodal(10000),
    dataset_generator._lognormal(10000),
]

dataset_names = [
    'uniform', 'quadratic', 'cubic', 'clustered', 'exponential',
    'linear_to_exp', 'step_noise', 'multi_cluster', 'bimodal', 'lognormal'
]

# Generate ground truth for each dataset
for name, (keys, positions) in zip(dataset_names, datasets):
    generator.generate_from_dataset(name, keys, positions, num_segments=100)

# Print statistics
generator.print_statistics()

# Save
generator.save('data/meta_learning_data_v2.pkl')

print("\n✓ Ground truth generation complete!")
print("  Next step: python train_meta_learner_v2.py")