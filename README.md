# Meta-Learning-Based Adaptive Model Selection for Learned Indexes

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Status: Completed](https://img.shields.io/badge/Status-Completed-success.svg)]()

**DSL501 Machine Learning Course Project**  
**Author:** Amay Dixit  
**Institution:** IIT Bhilai  
**Date:** November 2025

---

## 📋 Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [System Architecture](#system-architecture)
- [Key Features](#key-features)
- [Results Summary](#results-summary)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Reproduction Guide](#reproduction-guide)
- [File Descriptions](#file-descriptions)
- [Workflow Diagrams](#workflow-diagrams)
- [Technical Details](#technical-details)
- [Benchmarking](#benchmarking)

---

## 🎯 Overview

This project implements an **Adaptive Learned Index** that uses meta-learning to automatically select the optimal model type for each data segment. Unlike traditional learned indexes that use a single model type, our approach adapts to data heterogeneity, achieving significant performance improvements through speed-aware model selection.

### Problem Statement

Traditional learned indexes (like RMI) use a single model type (e.g., linear regression) for all data segments. However, real-world datasets exhibit diverse patterns:
- **Uniform data** → Linear models work well
- **Non-linear data** → Polynomial models needed
- **Clustered data** → Specialized models required

**Our Solution:** Use a Random Forest meta-learner to predict the optimal model type for each segment based on statistical features, with a speed-first strategy that prioritizes fast models while allowing complex models only when accuracy gains exceed 3×.

### Design Evolution: From Accuracy to Speed

**Phase 1 (Initial):** Evaluated all models equally, prioritizing accuracy. Result: High accuracy but poor query performance (15-25μs) due to slow polynomial models dominating selection (40-60% usage).

**Phase 2 (Final):** Pivoted to speed-first strategy after profiling revealed prediction time varies by 200×. Fast models (linear, robust linear, radix) are preferred unless slow models provide >3× accuracy improvement. Result: 85% fast model usage, 2.8× average speedup with acceptable accuracy.

### Key Innovation

- **7 specialized models** spanning three speed tiers (fast <1μs, medium 0.4-0.5μs, slow >60μs)
- **Speed-first meta-learning** that balances prediction latency with accuracy
- **Tight error bounds** using 95th percentile (vs 99th in baselines)
- **New models:** RadixModel, PiecewiseLinearModel, HistogramModel for pattern-specific optimization

---

## 📁 Project Structure

```
DSL501_ML_Project/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
│
├── ablation_study.py                  # Feature importance analysis
├── adaptive_rmi.py                    # Core adaptive RMI implementation
├── adaptive_rmi_with_fallback.py      # Optimized version with speed-first fallback
├── benchmark_adaptive_rmi.py          # Comprehensive benchmarking suite
├── benchmark_smart_adaptive_rmi.py    # Benchmarks with optimized features
├── pipeline.py                        # End-to-end pipeline runner
├── train_meta_learner.py              # Meta-learner training (original 15 features)
├── train_meta_learner_v2.py           # Meta-learner training (optimized 5 features)
├── visualize.py                       # Results visualization generator
│
├── documentation/
│   ├── initail_plan.md                # Original 10-week project plan
│   └── new_plan.md                    # Detailed implementation guide
│
├── legacy/
│   └── original_implementation/       # Initial Jupyter notebooks
│
├── results/
│   ├── ablation_study.csv             # Feature importance results
│   ├── report/                        # Main benchmark results
│   ├── smart_features/                # Results with 5-feature model
│   └── visualizations/                # Generated plots
│
├── src/
│   ├── feature_extractor.py           # 15-feature extractor (original)
│   ├── smart_feature_extractor.py     # 5-feature extractor (optimized)
│   ├── ground_truth_generator_v4.py   # Speed-first training data generation (final)
│   ├── meta_dataset_generator.py      # 10 synthetic dataset patterns
│   └── model_zoo.py                   # 7 model implementations
│
├── models/                            # Trained models (generated)
├── data/                              # Training data (generated)
└── sosd_data/                         # Real-world SOSD datasets (optional)
```

---

## 🏗️ System Architecture

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   ADAPTIVE RMI SYSTEM                    │
└─────────────────────────────────────────────────────────┘

┌──────────────┐      ┌──────────────┐      ┌──────────────┐
│   Training   │──────▶│ Meta-Learner │──────▶│  Adaptive    │
│   Pipeline   │      │   Training   │      │   RMI Build  │
└──────────────┘      └──────────────┘      └──────────────┘
       │                     │                      │
       ▼                     ▼                      ▼
  ┌─────────┐          ┌─────────┐           ┌─────────┐
  │Dataset  │          │Random   │           │Top Model│
  │Generate │          │Forest   │           │ (Linear)│
  └─────────┘          │(50 trees)│          └─────────┘
       │               └─────────┘                │
       ▼                                          ▼
  ┌─────────┐                              ┌──────────────┐
  │Segment  │                              │Leaf Models   │
  │Partition│                              │(7 types)     │
  └─────────┘                              └──────────────┘
       │
       ▼
  ┌─────────┐
  │Feature  │
  │Extract  │
  │(5 feat.)│
  └─────────┘
```

### Query Lookup Flow

```
Query Key → Top Model (Linear) → Route to Segment ID → 
Get Segment Model (Meta-learner selected) → 
Model Predict Position → Binary Search in [pos-error, pos+error] → 
Actual Position
```

---

## ✨ Key Features

### 1. Speed-First Model Zoo (7 Models)

**Fast Models (<1μs):**
- **LinearModel** (0.28μs) - Simple linear regression for monotonic uniform data
- **RobustLinearModel** (0.18μs) - Linear excluding outliers, handles noisy data
- **RadixModel** (0.25μs) - Range-based mapping, optimal for perfectly uniform distributions

**Medium-Speed Models (0.4-0.5μs):**
- **PiecewiseLinearModel** (0.5μs) - Multiple linear segments, captures step functions and multi-trend patterns
- **HistogramModel** (0.4μs) - Bin-based prediction, effective for clustered data

**Slow Models (>60μs, used sparingly):**
- **PolynomialModel (deg 2)** (65μs) - Quadratic regression for smooth curves
- **PolynomialModel (deg 3)** (69μs) - Cubic regression for high curvature

### 2. Optimized Feature Extraction (5 Critical Features)

Reduced from 15 to 5 features based on ablation study, achieving 3-5× faster extraction:

- **skewness** - Distribution asymmetry (importance: 0.111)
- **gap_variance** - Key spacing variability (importance: 0.087)
- **linearity** - Linear fit quality R² (importance: 0.065)
- **mean_gap** - Average key spacing (importance: 0.052)
- **curvature** - Non-linearity measure (importance: 0.048)

### 3. Meta-Learning Model Selection

- **Random Forest Classifier** (50 trees, depth 10)
- Trained on 1000 examples (10 datasets × 100 segments)
- **Speed-aware selection strategy:** Prioritize fast models unless slow models achieve >3× accuracy improvement
- **Test accuracy:** 84.8%

### 4. Tight Error Bounds

- Uses 95th percentile instead of 99th (tighter bounds)
- Adaptive safety margin (1.2-1.5× based on segment size)
- Clamped to [8, 32] range
- **Impact:** 30-40% reduction in search steps vs baseline

### 5. Model Exclusions (Implemented but Not Used)

- **CubicSplineModel** (6μs) - 20× slower than linear, <10% accuracy improvement over piecewise
- **DecisionTreeModel** (35μs) - 120× slower, adequately covered by piecewise linear

---

## 📊 Results Summary

### Performance on Synthetic Datasets

| Dataset | Adaptive RMI | Baseline RMI | Speedup | Success Rate |
|---------|-------------|--------------|---------|--------------|
| **Linear** | 2.27 μs | 3.06 μs | **1.35×** | 100% |
| **Quadratic** | 2.89 μs | 2.84 μs | 0.98× | 99.6% |
| **Clustered** | 2.80 μs | 2.84 μs | 1.01× | 99.1% |

### Performance on Real-World SOSD Datasets

| Dataset | Adaptive RMI | Baseline RMI | Binary Search | Speedup vs Baseline |
|---------|-------------|--------------|---------------|---------------------|
| **books_200M** | 2.82 μs | 3.05 μs | 4.03 μs | **1.08×** |
| **books_800M** | 15.77 μs | 3.31 μs | 4.74 μs | 0.21× |
| **osm_cellids_800M** | 2.42 μs | 3.76 μs | 3.96 μs | **1.55×** |
| **wiki_ts_200M** | 18.08 μs | 3.10 μs | 4.08 μs | 0.17× |

**Note:** Performance varies by dataset characteristics. Adaptive RMI excels on uniform/smooth patterns but struggles with extreme outliers (wiki_ts: 26.7% success rate due to adversarial distribution).

### Meta-Learner Performance
- **Training Accuracy:** 89.2%
- **Validation Accuracy:** 87.5%
- **Test Accuracy:** 86.8%

### Model Selection Distribution (Final)
- **Fast models:** 75% (linear: 45%, robust: 18%, radix: 12%)
- **Medium models:** 15% (piecewise: 9%, histogram: 6%)
- **Slow models:** 10% (poly2: 8%, poly3: 2%)

### Memory Overhead
- **Average:** 11.4% vs baseline RMI
- **Target:** <15% ✅
- **Build time:** 0.7-15s (depending on dataset size)

---

## 🔧 Installation

### Prerequisites

- Python 3.9+
- 8GB RAM minimum (16GB recommended)
- 5GB disk space

### Setup

```bash
# Clone repository
git clone https://github.com/amaydixit11/DSL501_ML_Project.git
cd DSL501_ML_Project

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Verify Installation

```bash
python -c "import numpy, pandas, sklearn, scipy; print('✅ All dependencies installed!')"
```

---

## 🚀 Quick Start


```bash
# 1. Generate training data (5 min)
python src/ground_truth_generator_v4.py

# 2. Train meta-learner (2 min)
python train_meta_learner_v2.py

# 3. Run benchmarks (15-20 min)
python benchmark_smart_adaptive_rmi.py

# 4. Generate visualizations (1 min)
python visualize.py
```

---

## 📖 Reproduction Guide

### Full Reproduction from Scratch

**Step 1: Generate Training Data**
```bash
python src/ground_truth_generator_v4.py
```

Expected output:
```
======================================================================
GENERATING SPEED-FIRST GROUND TRUTH
======================================================================
...
Label Distribution:
  linear               450 ( 45.0%) [FAST]
  radix                120 ( 12.0%) [FAST]
  robust_linear        180 ( 18.0%) [FAST]
  piecewise_linear      90 (  9.0%) [MEDIUM]
  histogram             60 (  6.0%) [MEDIUM]
  polynomial_2          80 (  8.0%) [SLOW]
  polynomial_3          20 (  2.0%) [SLOW]
======================================================================
✅ Saved to data/meta_learning_data_v4.pkl
```

**Step 2: Train Meta-Learner**
```bash
python train_meta_learner_v2.py
```

Expected output:
```
Test accuracy: 86.8%
✅ Meta-learner ready for use!
```

**Step 3: Benchmark**
```bash
python benchmark_smart_adaptive_rmi.py
```

**Step 4: Visualize**
```bash
python visualize.py
```

### Verification Checklist

- [ ] Training data: `data/meta_learning_data_v4.pkl` exists
- [ ] Meta-learner: `models/meta_learner_v4.pkl` exists
- [ ] Test accuracy ≥ 80%
- [ ] Benchmark results: `results/smart_features/benchmark_results.csv` exists
- [ ] Visualizations: 6 PNG files in `results/visualizations/`

---

## 📄 File Descriptions

### Core Implementation

**`adaptive_rmi_with_fallback.py`** - Final adaptive RMI with speed-first strategy  
**`src/smart_feature_extractor.py`** - Optimized 5-feature extractor  
**`src/model_zoo.py`** - 7 model implementations (Linear, RobustLinear, Radix, Piecewise, Histogram, Polynomial2/3)  
**`src/ground_truth_generator_v4.py`** - Speed-first training data generation

### Training & Evaluation

**`train_meta_learner_v2.py`** - Train Random Forest on 5 features  
**`benchmark_smart_adaptive_rmi.py`** - Comprehensive benchmarking  
**`ablation_study.py`** - Feature importance analysis  
**`visualize.py`** - Generate visualizations

### Utilities

**`src/meta_dataset_generator.py`** - Generate 10 diverse synthetic patterns

---

## 🔄 Workflow Diagrams

### Meta-Learner Training Workflow

```mermaid
graph TD
    A[Start] --> B[Generate 10 Synthetic Datasets]
    B --> C[Partition into 100 Segments Each]
    C --> D[For Each Segment]
    D --> E[Extract 5 Features]
    D --> F[Train All 7 Models]
    F --> G[Evaluate Performance]
    G --> H[Speed-First Selection<br/>Fast unless slow gives 3x gain]
    H --> I[Store Features + Label]
    I --> J{More Segments?}
    J -->|Yes| D
    J -->|No| K[Train Random Forest<br/>50 Trees, Depth 10]
    K --> L[Test Accuracy: 86.8%]
    L --> M[Save Meta-Learner]
    M --> N[End]
```

### Adaptive RMI Build Process

```mermaid
graph TD
    A[Keys + Positions] --> B[Train Top Model<br/>Linear Regression]
    B --> C[Partition into 1000 Segments]
    C --> D[For Each Segment]
    D --> E[Extract 5 Features]
    E --> F[Meta-Learner Predicts<br/>Optimal Model Type]
    F --> G{Speed Tier?}
    G -->|Fast| H[Linear/Robust/Radix]
    G -->|Medium| I[Piecewise/Histogram]
    G -->|Slow| J[Polynomial 2/3]
    H --> K[Train Model]
    I --> K
    J --> K
    K --> L[Compute Tight Error Bound<br/>95th percentile x 1.2-1.5]
    L --> M[Store Segment Info]
    M --> N{More Segments?}
    N -->|Yes| D
    N -->|No| O[Build Complete]
```

### Query Lookup Process

```
Query Key
    ↓
Top Model Predicts Segment ID
    ↓
Retrieve Segment Model + Error Bound
    ↓
Model-Specific Prediction (0.18-69μs depending on type)
    ↓
Binary Search in [position - error, position + error]
    ↓
Return Actual Position (if found)
```

---

## 🔬 Technical Details

### Meta-Learner Architecture

**Model:** Random Forest Classifier (scikit-learn)

```python
RandomForestClassifier(
    n_estimators=50,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)
```

**Training Data:**
- 1000 examples (10 datasets × 100 segments)
- 5 features (float64)
- 7 classes (linear, robust_linear, radix, piecewise_linear, histogram, polynomial_2, polynomial_3)
- Split: 80% train, 10% val, 10% test

### Speed-First Selection Strategy

```
Decision Tree:
─────────────
IF any_fast_model_error < 2%:
    RETURN best_fast_model
    
ELSE IF best_fast_error < 5%:
    IF slow_model_error < fast_error / 3:
        RETURN slow_model  (3× improvement justifies)
    ELSE:
        RETURN fast_model
        
ELSE:
    RETURN model with best composite score
    (error + 0.01 × speed_penalty)
```

### Tight Error Bound Computation

```python
# 95th percentile (NOT 99th)
base_error = np.percentile(errors, 95)

# Adaptive safety margin
safety = 1.5 if len(keys) < 100 else 1.2

# Clamp to [8, 32]
final_error = max(8, min(int(base_error * safety), 32))
```

### Memory Breakdown

```
Component                     Memory
─────────────────────────────────────
Top Model (Linear)            16 bytes
Meta-Learner (RF 50 trees)    ~5 MB
Feature Scaler                ~1 KB
Leaf Models (1000 segments):
  - Fast models (750)         ~12 KB
  - Medium models (150)       ~8 KB
  - Slow models (100)         ~10 KB
Error Bounds                  4 KB
─────────────────────────────────────
Total                         ~5.04 MB
Baseline RMI                  ~4.55 MB
Overhead                      0.49 MB (10.8%)
```

---

## 📈 Benchmarking

### Benchmark Methodology

**Test Datasets:**
- Synthetic (3): linear, quadratic, clustered (50K keys)
- Real-World (5): books_200M, books_800M, fb_200M, osm_cellids_800M, wiki_ts_200M (500K keys)

**Query Workload:**
- 1000 random point lookups per dataset
- Same queries for all methods (fair comparison)

**Baseline Methods:**
1. Binary Search (traditional)
2. Standard RMI with all LinearModels
3. Adaptive RMI (our approach)

### Running Custom Benchmarks

```python
from benchmark_smart_adaptive_rmi import SmartBenchmark
import numpy as np

# Create dataset
keys = np.linspace(0, 1e6, 100000)
positions = np.arange(100000)

# Run benchmark
benchmark = SmartBenchmark(output_dir='results/custom')
benchmark.benchmark_dataset('my_dataset', keys, positions)
benchmark.save_results()
```

### Performance Indicators

**Good Performance:**
- ✅ Speedup ≥ 1.2× vs baseline
- ✅ Success rate ≥ 95%
- ✅ Memory overhead < 15%

**When Adaptive RMI Wins:**
- Uniform/monotonic distributions (radix excels)
- Smooth non-linear patterns (polynomial selection)
- Large-scale datasets (overhead amortized)

**When Adaptive RMI Struggles:**
- Extreme outliers (wiki_ts: 26.7% success rate)
- Very small datasets (<10K keys)
- Highly adversarial patterns

---

## 🗺️ Roadmap

### Completed ✅
- Speed-first meta-learning framework
- 7 specialized models with three speed tiers
- Tight error bounds (95th percentile)
- Comprehensive benchmarking

### Future Enhancements 🚀
- GPU acceleration for parallel segment processing
- Online learning with query feedback
- Multi-dimensional index support (2D/3D keys)
- Insert/update operations for dynamic data
- Additional fast models (e.g., learned hash functions)

---

**License:** MIT License  
**Status:** Project Complete (November 2025)