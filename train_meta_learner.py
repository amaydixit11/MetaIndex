"""
Train Random Forest Meta-Learner - FIXED VERSION
"""

import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter


def train_meta_learner():
    print("="*70)
    print("META-LEARNER TRAINING")
    print("="*70)
    
    # Load data
    print("\n[1/6] Loading ground truth data...")
    X_meta, y_meta = joblib.load('data/meta_learning_data.pkl')
    print(f"  Loaded {len(X_meta)} examples, {X_meta.shape[1]} features")
    print(f"  Classes: {np.unique(y_meta)}")
    
    # Check class distribution
    class_counts = Counter(y_meta)
    print("\n  Class distribution:")
    for cls, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"    {cls:<20} {count:>6} ({count/len(y_meta)*100:>5.1f}%)")
    
    # Remove classes with too few samples (< 10)
    print("\n[2/6] Handling rare classes...")
    min_samples = 10
    rare_classes = [cls for cls, count in class_counts.items() if count < min_samples]
    
    if rare_classes:
        print(f"  Removing rare classes (< {min_samples} samples): {rare_classes}")
        mask = ~np.isin(y_meta, rare_classes)
        X_meta = X_meta[mask]
        y_meta = y_meta[mask]
        print(f"  Dataset size after filtering: {len(X_meta)} examples")
    else:
        print(f"  ✓ All classes have >= {min_samples} samples")
    
    # Normalize features
    print("\n[3/6] Normalizing features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_meta)
    
    # Split data (stratified) - now safe because we removed rare classes
    print("\n[4/6] Splitting data...")
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_scaled, y_meta, test_size=0.3, stratify=y_meta, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
    )
    
    print(f"  Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    
    # Hyperparameter tuning
    print("\n[5/6] Hyperparameter tuning (5-10 minutes)...")
    param_grid = {
        'n_estimators': [100, 300, 500],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5, 10],
        'max_features': ['sqrt', 'log2']
    }
    
    # rf = RandomForestClassifier(random_state=42, n_jobs=-1)
    rf = RandomForestClassifier(
        n_estimators=20,      # Down from 100
        max_depth=5,          # Down from None
        min_samples_leaf=10,  # Up from 1
        random_state=42
    )
    grid_search = GridSearchCV(
        rf, param_grid, 
        cv=5, 
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )
    grid_search.fit(X_train, y_train)
    
    print(f"\n  Best parameters: {grid_search.best_params_}")
    print(f"  Best CV score: {grid_search.best_score_:.3f}")
    
    # Final evaluation
    print("\n[6/6] Final evaluation...")
    best_model = grid_search.best_estimator_
    
    train_acc = best_model.score(X_train, y_train)
    val_acc = best_model.score(X_val, y_val)
    test_acc = best_model.score(X_test, y_test)
    
    print(f"  Train accuracy: {train_acc:.1%}")
    print(f"  Val accuracy:   {val_acc:.1%}")
    print(f"  Test accuracy:  {test_acc:.1%}")
    
    if train_acc - test_acc > 0.05:
        print("\n  ⚠️  Warning: Possible overfitting (train-test gap > 5%)")
    
    # Classification report
    y_pred = best_model.predict(X_test)
    print("\n" + "="*70)
    print("CLASSIFICATION REPORT")
    print("="*70)
    print(classification_report(y_test, y_pred))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    
    # Get unique classes in test set for labels
    unique_classes = np.unique(np.concatenate([y_test, y_pred]))
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=unique_classes,
                yticklabels=unique_classes)
    plt.ylabel('True Model')
    plt.xlabel('Predicted Model')
    plt.title('Meta-Learner Confusion Matrix')
    plt.tight_layout()
    plt.savefig('results/confusion_matrix.png', dpi=150)
    print("\n✓ Saved confusion matrix: results/confusion_matrix.png")
    plt.close()
    
    # Feature importance
    feature_names = [
        'skewness', 'kurtosis', 'entropy', 'cv', 'range', 'iqr',
        'mean_gap', 'gap_variance', 'local_slope', 'curvature', 'autocorr',
        'gap_density', 'monotonicity', 'run_length', 'linearity'
    ]
    
    importances = best_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    print("\n" + "="*70)
    print("FEATURE IMPORTANCE (Top 10)")
    print("="*70)
    for i in range(min(10, len(feature_names))):
        idx = indices[i]
        print(f"{i+1:2d}. {feature_names[idx]:<20s}: {importances[idx]:.4f}")
    
    plt.figure(figsize=(12, 6))
    plt.bar(range(15), importances[indices])
    plt.xticks(range(15), [feature_names[i] for i in indices], rotation=45, ha='right')
    plt.ylabel('Importance')
    plt.title('Feature Importance')
    plt.tight_layout()
    plt.savefig('results/feature_importance.png', dpi=150)
    print("\n✓ Saved feature importance: results/feature_importance.png")
    plt.close()
    
    # Save models
    import os
    os.makedirs('models', exist_ok=True)
    joblib.dump(best_model, 'models/meta_learner.pkl')
    joblib.dump(scaler, 'models/feature_scaler.pkl')
    
    # Also save the list of classes the model was trained on
    joblib.dump(unique_classes, 'models/model_classes.pkl')
    
    print("\n" + "="*70)
    print("✓ TRAINING COMPLETE!")
    print("="*70)
    print(f"\nSaved artifacts:")
    print(f"  - models/meta_learner.pkl")
    print(f"  - models/feature_scaler.pkl")
    print(f"  - models/model_classes.pkl")
    print(f"  - results/confusion_matrix.png")
    print(f"  - results/feature_importance.png")
    
    # Success criteria check
    print("\n" + "="*70)
    print("SUCCESS CRITERIA")
    print("="*70)
    target_accuracy = 0.85
    if test_acc >= target_accuracy:
        print(f"✅ Test accuracy {test_acc:.1%} >= {target_accuracy:.1%} target")
        print("✅ Phase 2 complete and ready for Phase 3!")
    else:
        print(f"⚠️  Test accuracy {test_acc:.1%} < {target_accuracy:.1%} target")
        if test_acc >= 0.75:
            print("   Acceptable for prototype - can proceed to Phase 3")
        else:
            print("   Consider: More training data (add more synthetic patterns)")
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Training examples: {len(X_train):,}")
    print(f"Test examples: {len(X_test):,}")
    print(f"Number of classes: {len(unique_classes)}")
    print(f"Test accuracy: {test_acc:.1%}")
    print(f"Classes used: {', '.join(unique_classes)}")
    
    return best_model, scaler


if __name__ == "__main__":
    import os
    os.makedirs('results', exist_ok=True)
    
    try:
        meta_learner, scaler = train_meta_learner()
        print("\n✅ Training completed successfully!")
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        import traceback
        traceback.print_exc()