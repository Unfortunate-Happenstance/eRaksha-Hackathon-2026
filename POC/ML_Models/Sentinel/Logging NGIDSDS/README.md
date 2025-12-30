# NGIDS-DS Machine Learning Pipeline

This directory contains a comprehensive machine learning pipeline for the NGIDS-DS (Next-Generation Intrusion Detection System Dataset) host-based intrusion detection.

## Overview

The NGIDS-DS dataset contains host log data with system calls, process information, and temporal features. This pipeline provides:

1. **Enhanced EDA** - Comprehensive exploratory data analysis
2. **Model Training** - Multiple baseline and boosting models
3. **Hyperparameter Optimization** - Optuna-based LightGBM optimization
4. **Model Testing** - Inference testing and validation

## Scripts

### 1. Enhanced EDA (`ngidsds_eda_enhanced.py`)

**Purpose**: Comprehensive exploratory data analysis with enhanced feature engineering

**Features**:
- Loads and merges 99 host log CSV files with sampling
- Creates temporal features (hour, day of week, day of month)
- Engineers process-based features (system vs user processes)
- Categorizes system calls into functional groups
- Creates path-based features (depth, extensions, directory types)
- Generates comprehensive visualizations
- Saves processed data for model training

**Outputs**:
- `eda_output/processed_ngidsds_data.csv` - Processed dataset
- `eda_output/basic_statistics.csv` - Statistical summaries
- `eda_output/dataset_statistics.json` - Dataset metadata
- Multiple visualization PNG files

**Usage**:
```bash
uv run ngidsds_eda_enhanced.py
```

### 2. Model Training (`ngidsds_model_training.py`)

**Purpose**: Trains and evaluates multiple ML models for host-based intrusion detection

**Models Included**:
- **Baseline Models**: PassiveAggressive, SGD, GaussianNB, BernoulliNB, DecisionTree, RandomForest, ExtraTrees, KNN, SVM
- **Boosting Models**: XGBoost, LightGBM, CatBoost

**Features**:
- Advanced feature engineering from process and system call data
- Process activity features (frequency, diversity, ratios)
- Temporal interaction features
- Path-based attack indicators
- Stratified train-test splitting
- Comprehensive model comparison
- Feature importance analysis

**Outputs**:
- `model_training_output/model_comparison.png` - Model performance comparison
- `model_training_output/model_results.csv` - Detailed results table
- `model_training_output/best_model_*.pkl` - Trained models

**Usage**:
```bash
uv run ngidsds_model_training.py
```

### 3. Hyperparameter Optimization (`ngidsds_model_optimization.py`)

**Purpose**: Optimizes LightGBM hyperparameters using Optuna

**Features**:
- 100 Optuna trials with 5-fold cross-validation
- GPU acceleration support
- Comprehensive hyperparameter search space
- Interactive Optuna visualizations
- Final model training with best parameters

**Hyperparameters Optimized**:
- Core: n_estimators, learning_rate, max_depth, num_leaves
- Regularization: reg_alpha, reg_lambda
- Sampling: subsample, colsample_bytree, subsample_freq
- Advanced: min_child_samples, min_child_weight

**Outputs**:
- `final_model/lightgbm_optimized_model.pkl` - Optimized model
- `final_model/best_parameters.json` - Best hyperparameters
- `final_model/final_model_results.json` - Final metrics
- `final_model/visualizations/` - Interactive plots

**Usage**:
```bash
uv run ngidsds_model_optimization.py
```

### 4. Model Testing (`test_model_inference.py`)

**Purpose**: Tests trained models on sample data

**Features**:
- Model loading verification
- Sample data inference testing
- Performance benchmarking
- Scalability testing
- Real-time inference simulation

**Usage**:
```bash
uv run test_model_inference.py
```

## Data Structure

The NGIDS-DS dataset contains host log entries with the following features:

**Core Features**:
- `date`, `time` - Temporal information
- `pro_id` - Process ID
- `path` - File path accessed
- `sys_call` - System call number
- `event_id` - Event identifier
- `attack_cat`, `attack_subcat` - Attack categories
- `label` - Binary label (0=normal, 1=attack)

**Engineered Features**:
- Temporal: hour, day_of_week, day_of_month, is_weekend, is_night
- Process: process_name, is_system_process, process_activity_level
- System calls: sys_call_group, syscall_frequency
- Path: path_length, path_depth, has_extension, is_root_dir, is_system_dir
- Statistical: process_syscall_diversity, syscall_process_diversity
- Interaction: system_process_attack, night_attack, weekend_attack

## Workflow

1. **Run EDA**: `uv run ngidsds_eda_enhanced.py`
2. **Train Models**: `uv run ngidsds_model_training.py`
3. **Optimize Best Model**: `uv run ngidsds_model_optimization.py`
4. **Test Models**: `uv run test_model_inference.py`

## Requirements

The scripts require the following packages (managed by uv):
- pandas, numpy, matplotlib, seaborn
- scikit-learn, lightgbm, xgboost, catboost
- optuna, plotly
- Additional dependencies in `pyproject.toml`

## Key Features

### Host-Based Intrusion Detection
- Focuses on system call patterns and process behavior
- Detects anomalies in file access, process creation, and system operations
- Considers temporal patterns and process relationships

### Feature Engineering
- **Process-System Call Relationships**: Frequency and diversity metrics
- **Temporal Patterns**: Time-based attack indicators
- **Path Analysis**: Directory structure and file access patterns
- **Statistical Features**: Activity levels and ratios

### Model Performance
- Optimized for F1 score to handle class imbalance
- Cross-validation for robust evaluation
- Feature importance analysis for interpretability
- Real-time inference capabilities

## Expected Results

Based on the CICIDS pipeline structure, you can expect:
- **Attack Rate**: ~1-2% (highly imbalanced dataset)
- **Best F1 Score**: 0.85-0.95 (after optimization)
- **Training Time**: 10-30 minutes (depending on data size)
- **Inference Time**: <1ms per sample

## Notes

- The dataset is large (~99 files, up to 1M rows each), so sampling is used for faster processing
- GPU acceleration is recommended for LightGBM optimization
- The pipeline is designed to handle the highly imbalanced nature of intrusion detection data
- All scripts include comprehensive error handling and progress reporting
