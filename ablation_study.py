"""
Ablation Study - Analyze Impact of:
1. Number of features (all 15 vs subsets)
2. Number of segments (100, 500, 1000, 5000)
3. Model diversity (all 6 vs 2-3 models)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
import joblib


class AblationStudy:
    """Comprehensive ablation study."""
    
    def __init__(self):
        self.results = []
    
    def feature_ablation(self, X, y):
        """Test impact of removing each feature."""
        print("\n" + "="*70)
        print("ABLATION STUDY: FEATURE IMPORTANCE")
        print("="*70)
        
        feature_names = [
            'skewness', 'kurtosis', 'entropy', 'cv', 'range', 'iqr',
            'mean_gap', 'gap_variance', 'local_slope', 'curvature', 'autocorr',
            'gap_density', 'monotonicity', 'run_length', 'linearity'
        ]
        
        # Baseline (all features)
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        baseline_score = cross_val_score(rf, X, y, cv=5, scoring='accuracy').mean()
        print(f"\nBaseline (all 15 features): {baseline_score:.3f}")
        
        # Remove each feature
        print("\nRemoving individual features:")
        for i, feat in enumerate(feature_names):
            X_removed = np.delete(X, i, axis=1)
            score = cross_val_score(rf, X_removed, y, cv=5, scoring='accuracy').mean()
            drop = baseline_score - score
            print(f"  {feat:<20} {score:.3f} (drop: {drop:+.3f})")
            
            self.results.append({
                'study': 'feature_ablation',
                'removed': feat,
                'accuracy': score,
                'drop': drop
            })
        
        # Feature groups
        print("\nRemoving feature groups:")
        groups = {
            'distribution': [0, 1, 2, 3, 4, 5],
            'trend': [6, 7, 8, 9, 10],
            'structural': [11, 12, 13, 14]
        }
        
        for group_name, indices in groups.items():
            X_removed = np.delete(X, indices, axis=1)
            score = cross_val_score(rf, X_removed, y, cv=5, scoring='accuracy').mean()
            drop = baseline_score - score
            print(f"  {group_name:<20} {score:.3f} (drop: {drop:+.3f})")
    
    def segment_ablation(self, keys, positions):
        """Test different numbers of segments."""
        print("\n" + "="*70)
        print("ABLATION STUDY: NUMBER OF SEGMENTS")
        print("="*70)
        
        from adaptive_rmi import OptimizedAdaptiveRMI
        
        segment_counts = [100, 500, 1000, 2000, 5000]
        
        for num_seg in segment_counts:
            print(f"\nTesting {num_seg} segments...")
            
            rmi = OptimizedAdaptiveRMI()
            rmi.build(keys, positions, num_segments=num_seg)
            
            # Test queries
            test_keys = np.random.choice(keys, 1000)
            times = []
            for key in test_keys:
                import time
                start = time.perf_counter()
                rmi.lookup(key)
                times.append((time.perf_counter() - start) * 1e6)
            
            print(f"  Build: {rmi.build_time:.2f}s")
            print(f"  Avg lookup: {np.mean(times):.2f} μs")
            
            self.results.append({
                'study': 'segment_count',
                'num_segments': num_seg,
                'build_time': rmi.build_time,
                'avg_lookup_us': np.mean(times)
            })
    
    def model_diversity_ablation(self, X, y):
        """Test with different model subsets."""
        print("\n" + "="*70)
        print("ABLATION STUDY: MODEL DIVERSITY")
        print("="*70)
        
        # Filter to specific model classes
        model_subsets = {
            'linear_only': ['linear', 'robust_linear'],
            'poly_only': ['polynomial_2', 'polynomial_3'],
            'all_6': None  # Use all
        }
        
        for subset_name, allowed_models in model_subsets.items():
            print(f"\n{subset_name}:")
            
            if allowed_models:
                mask = np.isin(y, allowed_models)
                X_sub, y_sub = X[mask], y[mask]
                if len(X_sub) < 100:
                    print("  Insufficient data")
                    continue
            else:
                X_sub, y_sub = X, y
            
            rf = RandomForestClassifier(n_estimators=100, random_state=42)
            score = cross_val_score(rf, X_sub, y_sub, cv=5, scoring='accuracy').mean()
            print(f"  Accuracy: {score:.3f}")
            
            self.results.append({
                'study': 'model_diversity',
                'subset': subset_name,
                'accuracy': score,
                'num_examples': len(X_sub)
            })
    
    def save_results(self, filepath='results/ablation_study.csv'):
        """Save all results."""
        df = pd.DataFrame(self.results)
        df.to_csv(filepath, index=False)
        print(f"\n✓ Saved ablation results to {filepath}")
    
    def visualize(self):
        """Create visualizations."""
        df = pd.DataFrame(self.results)
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # Feature importance
        feat_data = df[df['study'] == 'feature_ablation']
        if len(feat_data) > 0:
            feat_data = feat_data.sort_values('drop')
            axes[0].barh(feat_data['removed'], feat_data['drop'])
            axes[0].set_xlabel('Accuracy Drop')
            axes[0].set_title('Feature Importance (Ablation)')
        
        # Segment count
        seg_data = df[df['study'] == 'segment_count']
        if len(seg_data) > 0:
            axes[1].plot(seg_data['num_segments'], seg_data['avg_lookup_us'], 'o-')
            axes[1].set_xlabel('Number of Segments')
            axes[1].set_ylabel('Avg Lookup Time (μs)')
            axes[1].set_title('Segment Count vs Performance')
            axes[1].set_xscale('log')
        
        # Model diversity
        div_data = df[df['study'] == 'model_diversity']
        if len(div_data) > 0:
            axes[2].bar(div_data['subset'], div_data['accuracy'])
            axes[2].set_ylabel('Accuracy')
            axes[2].set_title('Model Diversity Impact')
        
        plt.tight_layout()
        plt.savefig('results/ablation_study.png', dpi=150)
        print("✓ Saved visualization to results/ablation_study.png")


# RUN ABLATION
def run_ablation():
    print("="*70)
    print("COMPREHENSIVE ABLATION STUDY")
    print("="*70)
    
    # Load data
    X, y = joblib.load('data/meta_learning_data.pkl')
    
    study = AblationStudy()
    
    # Run all ablations
    study.feature_ablation(X, y)
    
    # For segment ablation, need dataset
    keys = np.linspace(0, 1e6, 50000)
    positions = np.arange(50000)
    study.segment_ablation(keys, positions)
    
    study.model_diversity_ablation(X, y)
    
    # Save and visualize
    study.save_results()
    study.visualize()
    
    print("\n✓ Ablation study complete!")


if __name__ == "__main__":
    run_ablation()