# Step 1: Create directory structure
mkdir -p src data models results

# Step 2: Create all source files
# (Copy the code above into the respective files)

# Step 3: Generate ground truth (20-30 minutes)
python generate_ground_truth.py

# Step 4: Train meta-learner (5-10 minutes)
python train_meta_learner.py

# Step 5: Validate completion (1 minute)
python validate_phase2.py
```

---

## **Expected Final Directory Structure**
```
DSL501_ML_Project/
├── src/
│   ├── feature_extractor.py          ✅ 15 features
│   ├── model_zoo.py                  ✅ 6 models
│   ├── meta_dataset_generator.py     ✅ 32 datasets
│   └── ground_truth_generator.py     ✅ Ground truth pipeline
├── data/
│   └── meta_learning_data.pkl        ✅ ~28,000 examples
├── models/
│   ├── meta_learner.pkl              ✅ Trained RF
│   └── feature_scaler.pkl            ✅ StandardScaler
├── results/
│   ├── confusion_matrix.png          ✅ Visualization
│   └── feature_importance.png        ✅ Visualization
├── generate_ground_truth.py          ✅ Script
├── train_meta_learner.py             ✅ Script
└── validate_phase2.py                ✅ Validation