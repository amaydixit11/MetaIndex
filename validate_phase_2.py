"""
Validate Phase 2 Completion
"""

import os
import joblib
import numpy as np
from pathlib import Path


def check_file_exists(filepath, description):
    """Check if file exists."""
    exists = Path(filepath).exists()
    status = "✅" if exists else "❌"
    print(f"{status} {description}: {filepath}")
    return exists


def validate_phase2():
    print("="*70)
    print("PHASE 2 VALIDATION")
    print("="*70)
    
    all_passed = True
    
    # Check source files
    print("\n[1/4] Source Code Structure:")
    files_to_check = [
        ('src/feature_extractor.py', 'Feature Extractor'),
        ('src/model_zoo.py', 'Model Zoo'),
        ('src/meta_dataset_generator.py', 'Dataset Generator'),
        ('src/ground_truth_generator.py', 'Ground Truth Generator'),
    ]
    
    for filepath, desc in files_to_check:
        if not check_file_exists(filepath, desc):
            all_passed = False
    
    # Check generated data
    print("\n[2/4] Generated Data:")
    if check_file_exists('data/meta_learning_data.pkl', 'Ground Truth Dataset'):
        try:
            X, y = joblib.load('data/meta_learning_data.pkl')
            print(f"     Shape: X={X.shape}, y={y.shape}")
            
            if len(X) < 20000:
                print(f"  ⚠️  Warning: Only {len(X)} examples (target: 20,000+)")
                all_passed = False
            else:
                print(f"  ✅ Sufficient training data: {len(X):,} examples")
            
            if X.shape[1] != 15:
                print(f"  ❌ Wrong feature count: {X.shape[1]} (expected 15)")
                all_passed = False
        except Exception as e:
            print(f"  ❌ Error loading data: {e}")
            all_passed = False
    else:
        all_passed = False
    
    # Check trained models
    print("\n[3/4] Trained Models:")
    if check_file_exists('models/meta_learner.pkl', 'Meta-Learner'):
        try:
            meta_learner = joblib.load('models/meta_learner.pkl')
            print(f"     Model: {type(meta_learner).__name__}")
            print(f"     Trees: {meta_learner.n_estimators}")
        except Exception as e:
            print(f"  ❌ Error loading model: {e}")
            all_passed = False
    else:
        all_passed = False
    
    if check_file_exists('models/feature_scaler.pkl', 'Feature Scaler'):
        try:
            scaler = joblib.load('models/feature_scaler.pkl')
            print(f"     Scaler: {type(scaler).__name__}")
        except Exception as e:
            print(f"  ❌ Error loading scaler: {e}")
            all_passed = False
    else:
        all_passed = False
    
    # Check results
    print("\n[4/4] Results & Visualizations:")
    check_file_exists('results/confusion_matrix.png', 'Confusion Matrix')
    check_file_exists('results/feature_importance.png', 'Feature Importance')
    
    # Test meta-learner prediction
    print("\n" + "="*70)
    print("FUNCTIONALITY TEST")
    print("="*70)
    
    try:
        from src.feature_extractor import FeatureExtractor
        
        # Test feature extraction
        extractor = FeatureExtractor()
        test_keys = np.linspace(0, 1000, 100)
        test_positions = np.arange(100)
        features = extractor.extract_segment_features(test_keys, test_positions)
        
        print("\n✅ Feature extraction works")
        print(f"   Sample features: linearity={features['linearity']:.4f}, "
              f"curvature={features['curvature']:.4f}")
        
        # Test meta-learner prediction
        meta_learner = joblib.load('models/meta_learner.pkl')
        scaler = joblib.load('models/feature_scaler.pkl')
        
        feature_vector = np.array([[features[name] for name in extractor.get_feature_names()]])
        feature_vector_scaled = scaler.transform(feature_vector)
        prediction = meta_learner.predict(feature_vector_scaled)[0]
        
        print(f"✅ Meta-learner prediction works")
        print(f"   Predicted model: {prediction}")
        
    except Exception as e:
        print(f"❌ Functionality test failed: {e}")
        all_passed = False
    
    # Final verdict
    print("\n" + "="*70)
    if all_passed:
        print("🎉 PHASE 2 COMPLETE - READY FOR PHASE 3!")
        print("="*70)
        print("\nNext Steps:")
        print("  1. Review confusion matrix and feature importance")
        print("  2. Check meta-learner accuracy (target: >85%)")
        print("  3. Proceed to Phase 3: Adaptive RMI Integration")
    else:
        print("❌ PHASE 2 INCOMPLETE - FIX ISSUES ABOVE")
        print("="*70)
    
    return all_passed


if __name__ == "__main__":
    validate_phase2()