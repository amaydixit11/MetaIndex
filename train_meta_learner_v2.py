# train_meta_learner_v4.py

import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

print("="*70)
print("TRAINING META-LEARNER WITH SMART FEATURES (5 features)")
print("="*70)

# Load data
print("\n[1/5] Loading ground truth data...")
X_meta, y_meta = joblib.load('data/meta_learning_data_v4.pkl')

print(f"  Loaded {len(X_meta)} examples")
print(f"  Features: {X_meta.shape[1]} (should be 5)")
print(f"  Classes: {np.unique(y_meta)}")

# Check class distribution
class_counts = Counter(y_meta)
print("\n  Class distribution:")
for cls, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
    print(f"    {cls:<20} {count:>6} ({count/len(y_meta)*100:>5.1f}%)")

# Remove rare classes
print("\n[2/5] Handling rare classes...")
min_samples = 10
rare_classes = [cls for cls, count in class_counts.items() if count < min_samples]

if rare_classes:
    print(f"  Removing rare classes: {rare_classes}")
    mask = ~np.isin(y_meta, rare_classes)
    X_meta = X_meta[mask]
    y_meta = y_meta[mask]
    print(f"  Dataset size after filtering: {len(X_meta)}")
else:
    print(f"  ✓ All classes have >= {min_samples} samples")

# Normalize features
print("\n[3/5] Normalizing features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_meta)

# Split data
print("\n[4/5] Splitting data...")
X_train, X_temp, y_train, y_temp = train_test_split(
    X_scaled, y_meta, test_size=0.3, stratify=y_meta, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
)

print(f"  Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

# Train meta-learner (smaller for speed)
print("\n[5/5] Training meta-learner...")
meta_learner = RandomForestClassifier(
    n_estimators=50,      # Reduced from 100+
    max_depth=10,         # Limit depth
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

meta_learner.fit(X_train, y_train)

# Evaluate
train_acc = meta_learner.score(X_train, y_train)
val_acc = meta_learner.score(X_val, y_val)
test_acc = meta_learner.score(X_test, y_test)

print(f"\n  Train accuracy: {train_acc:.1%}")
print(f"  Val accuracy:   {val_acc:.1%}")
print(f"  Test accuracy:  {test_acc:.1%}")

# Classification report
y_pred = meta_learner.predict(X_test)
print("\n" + "="*70)
print("CLASSIFICATION REPORT")
print("="*70)
print(classification_report(y_test, y_pred))

# Save models
import os
os.makedirs('models', exist_ok=True)

joblib.dump(meta_learner, 'models/meta_learner_v4.pkl')
joblib.dump(scaler, 'models/feature_scaler_v4.pkl')

print("\n" + "="*70)
print("✓ TRAINING COMPLETE!")
print("="*70)
print(f"\nSaved artifacts:")
print(f"  - models/meta_learner_v4.pkl")
print(f"  - models/feature_scaler_v4.pkl")
print(f"\nTest accuracy: {test_acc:.1%}")

if test_acc >= 0.80:
    print("✅ Meta-learner ready for use!")
else:
    print("⚠️  Accuracy < 80%, consider:")
    print("   - More training data")
    print("   - Feature engineering")