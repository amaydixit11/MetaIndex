# 2. Regenerate training data
python generate_ground_truth.py

# 3. Retrain meta-learner
python train_meta_learner.py

# 4. Run comprehensive benchmark
python benchmark_adaptive_rmi.py

# 5. Run ablation study
python ablation_study.py