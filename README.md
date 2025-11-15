python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

pip install numpy pandas scikit-learn matplotlib seaborn jupyter

# points to be kept in the report 

Based on the SOSD benchmark research, the original RMI paper used error thresholds of 128 and 64 for hybrid indexes University of CambridgeLearned, and ALEX and other learned indexes keep min and max error bounds per model to perform binary search within these bounds Microsoft.

# 2. Regenerate training data
python generate_ground_truth.py

# 3. Retrain meta-learner
python train_meta_learner.py

# 4. Run comprehensive benchmark
python benchmark_adaptive_rmi.py

# 5. Run ablation study
python ablation_study.py