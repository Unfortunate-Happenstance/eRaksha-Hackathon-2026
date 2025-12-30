# CICIDS Sentinel Network Intrusion Detection Model Documentation

## Dataset Overview

### Data Sources
The CICIDS2017 dataset contains network flow data from 8 different attack scenarios:
- **Total Records**: 2,830,743 network flow records
- **Original Features**: 79 features per flow
- **Attack Rate**: 19.7% (557,646 attacks out of 2,830,743 total samples)
- **Data Type**: Network flow characteristics, packet statistics, timing information

### Data Structure
The dataset comprises 8 CSV files representing different attack scenarios:

**Baseline Days (Benign Traffic):**
- **Monday-WorkingHours**: 529,918 samples (benign baseline)
- **Tuesday-WorkingHours**: 445,909 samples (benign baseline)  
- **Wednesday-WorkingHours**: 692,703 samples (benign baseline)
- **Friday-WorkingHours-Morning**: 191,033 samples (benign baseline)

**Attack Days (Mixed Traffic):**
- **Thursday-WorkingHours-Morning-WebAttacks**: 170,366 samples (Web attacks + benign)
- **Thursday-WorkingHours-Afternoon-Infiltration**: 288,602 samples (Infiltration + benign)
- **Friday-WorkingHours-Afternoon-PortScan**: 286,467 samples (Port scan + benign)
- **Friday-WorkingHours-Afternoon-DDoS**: 225,745 samples (DDoS + benign)

### Attack Types Distribution
- **DoS Hulk**: 231,073 attacks (41.4% of total attacks)
- **PortScan**: 158,930 attacks (28.5% of total attacks)
- **DDoS**: 128,027 attacks (23.0% of total attacks)
- **DoS GoldenEye**: 10,293 attacks (1.8% of total attacks)
- **Other attacks**: 29,323 attacks (5.3% of total attacks)

## Methodology

### 1. Data Preprocessing Pipeline

#### 1.1 Data Loading and Merging
- **File Merging**: Combined 8 CSV files into a unified dataset
- **Temporal Feature Extraction**: Parsed filenames to extract day-of-week and time-period information
- **Data Quality Assessment**: Analyzed missing values, data types, and statistical distributions
- **Binary Classification Conversion**: Consolidated 15 attack types into binary labels (benign vs. attack)

#### 1.2 Feature Selection and Engineering
We extracted 14 scapy-compatible features from the original 79 features and engineered 23 additional features:

**Original Scapy-Compatible Features:**
- **Flow Characteristics**: `flow_duration`, `total_fwd_packets`, `total_length_fwd_packets`
- **Packet Statistics**: `fwd_packet_length_mean`, `fwd_packet_length_std`, `fwd_packet_length_max`, `fwd_packet_length_min`
- **Inter-arrival Times**: `flow_iat_mean`, `flow_iat_std`, `flow_iat_max`, `flow_iat_min`
- **Temporal Features**: `day_of_week`, `time_period`
- **Target Variable**: `binary_label` (benign/attack)

**Engineered Bidirectional Features:**
- `packet_ratio`: Ratio of backward to forward packets
- `packet_asymmetry`: Asymmetry in packet flow direction
- `flow_direction`: Binary indicator for flow direction
- `byte_ratio`: Ratio of backward to forward bytes
- `byte_asymmetry`: Asymmetry in byte flow direction
- `avg_fwd_packet_size`: Average forward packet size
- `avg_bwd_packet_size`: Average backward packet size
- `packet_size_ratio`: Ratio of backward to forward packet sizes

**Temporal Pattern Features:**
- `iat_ratio`: Ratio of backward to forward inter-arrival times
- `iat_diff`: Difference in inter-arrival times
- `timing_asymmetry`: Asymmetry in timing patterns
- `packet_rate_ratio`: Ratio of packet rates
- `packet_rate_asymmetry`: Asymmetry in packet rates

**Statistical and Interaction Features:**
- `packets_per_second`: Flow efficiency metric
- `bytes_per_second`: Data transfer rate
- `avg_bytes_per_packet`: Average bytes per packet
- `packet_length_variability`: Variability in packet lengths
- `timing_variability`: Variability in timing patterns
- `flow_symmetry`: Binary symmetry indicator

**Subflow Features:**
- `subflow_packet_ratio`: Subflow packet ratios
- `subflow_asymmetry`: Subflow asymmetry metrics
- `subflow_byte_ratio`: Subflow byte ratios
- `subflow_byte_asymmetry`: Subflow byte asymmetry

### 2. Exploratory Data Analysis

#### 2.1 Data Quality Assessment
- **Missing Values**: 1,358 null values identified and handled
- **Infinite Values**: 4,376 infinite values replaced with appropriate bounds
- **Data Types**: Verified proper data types for all features
- **Outlier Detection**: Applied percentile-based outlier handling (1st-99th percentile)

#### 2.2 Statistical Analysis
- **Attack Distribution**: 19.7% attack rate across the dataset
- **Feature Distributions**: Analyzed distributions for all numeric features
- **Correlation Analysis**: Identified feature correlations and multicollinearity
- **Temporal Patterns**: Analyzed attack patterns by day and time period

#### 2.3 Temporal Pattern Analysis
- **Day-of-Week Attack Rates**:
- **Friday**: 41.1% (highest attack concentration)
- **Wednesday**: 36.5% (second highest)
- **Tuesday**: 3.1% (moderate)
- **Thursday**: 0.5% (low)
- **Monday**: 0.0% (no attacks - baseline day)

- **Time Period Analysis**:
- **Afternoon sessions** show higher attack rates, particularly on Friday
- **Morning sessions** generally have lower attack rates
- **Working hours** baseline days maintain 0% attack rates

### 3. Model Development

#### 3.1 Baseline Model Training
We trained and evaluated multiple baseline models:

**Linear Models:**
- **SGDClassifier**: Stochastic gradient descent with hinge/log loss
- **PassiveAggressiveClassifier**: Online learning approach

**Probabilistic Models:**
- **GaussianNB**: Gaussian Naive Bayes classifier
- **BernoulliNB**: Bernoulli Naive Bayes classifier

**Tree-Based Models:**
- **DecisionTreeClassifier**: Single decision tree with max_depth=10
- **RandomForestClassifier**: Ensemble of 100 trees with max_depth=10
- **ExtraTreesClassifier**: Extremely randomized trees ensemble

**Gradient Boosting Models:**
- **XGBoostClassifier**: Extreme gradient boosting
- **LightGBMClassifier**: Light gradient boosting machine
- **CatBoostClassifier**: Categorical boosting

#### 3.2 Model Performance Results

| Model | Configuration | Accuracy | F1-Score | False Negative Rate | Inference Time (s) | Training Time (s) |
|-------|---------------|----------|----------|-------------------|-------------------|-------------------|
| **LightGBM** | n_est=200, depth=8 | **99.70%** | **0.9924** | **0.37%** | 5.43s | 12.63s |
| **XGBoost** | n_est=200, depth=8 | **99.69%** | **0.9922** | **0.39%** | **4.48s** | 12.57s |
| **DecisionTree** | max_depth=15 | 99.62% | 0.9903 | 0.62% | **0.20s** | 16.47s |
| **CatBoost** | iterations=400, depth=12 | 99.67% | 0.9917 | 0.12% | 0.40s | 152.25s |
| **RandomForest** | n_est=100, depth=10 | 99.56% | 0.9901 | 0.44% | 20.75s | 23.36s |
| **ExtraTrees** | n_est=100, depth=10 | 99.56% | 0.9901 | 0.44% | 14.12s | 15.96s |
| **BernoulliNB** | Default | 99.56% | 0.8181 | 20.49% | 0.10s | 0.10s |
| **GaussianNB** | Default | 99.58% | 0.0000 | 1.90% | 0.10s | 0.11s |
| **PassiveAggressive** | Default | 98.58% | 0.0000 | 44.48% | 0.47s | 0.37s |
| **SGD** | Default | 98.54% | 0.0007 | 99.00% | 27.27s | 34.59s |

#### 3.3 Hyperparameter Optimization

We implemented Optuna-based hyperparameter optimization for LightGBM with the following configuration:

**Optimization Parameters:**
- **Objective**: Binary classification with screening focus
- **Metric**: Composite score (F1-score - 10.0 * false_negative_rate - 0.5 * time_penalty)
- **Trials**: 100 optimization trials
- **Cross-Validation**: 5-fold stratified cross-validation
- **Class Weighting**: scale_pos_weight range 10.0-50.0

**Best Parameters Found:**
```json
{
    "n_estimators": 842,
    "learning_rate": 0.037,
    "max_depth": 7,
    "num_leaves": 47,
    "min_child_samples": 20,
    "min_child_weight": 0.001,
    "reg_alpha": 0.001,
    "reg_lambda": 0.01,
    "subsample": 0.814,
    "colsample_bytree": 0.801,
    "subsample_freq": 3,
    "scale_pos_weight": 6.14
}
```

### 4. Results and Analysis

#### 4.1 Model Performance Comparison

**Top Performing Models:**
1. **LightGBM (Optimized)**: 99.70% accuracy, 0.9924 F1-score, 0.37% false negative rate
2. **XGBoost**: 99.69% accuracy, 0.9922 F1-score, 0.39% false negative rate
3. **DecisionTree**: 99.62% accuracy, 0.9903 F1-score, 0.62% false negative rate
4. **CatBoost**: 99.67% accuracy, 0.9917 F1-score, 0.12% false negative rate

**Screening Model Characteristics:**
- **High Sensitivity**: All top models achieve >99% accuracy
- **Low False Negative Rate**: Critical for security screening (0.12-0.62%)
- **Fast Inference**: Sub-second to few-second inference times
- **Scalable**: Handle large datasets efficiently

#### 4.2 Feature Importance Analysis

**Top 10 Most Important Features:**
1. **Flow Duration** (15,582,424 importance score) - Primary discriminator
2. **Total Forward Packets** (7,635,826) - Packet count patterns
3. **Total Length Forward Packets** (2,409,303) - Byte volume analysis
4. **Flow IAT Mean** (1,886,917) - Timing patterns
5. **Forward IAT Mean** (1,257,663) - Forward flow timing
6. **Total Length Backward Packets** (1,051,576) - Response volume
7. **Forward Packet Length Mean** (863,749) - Packet size patterns
8. **Flow Packets per Second** (848,561) - Flow efficiency
9. **Flow Bytes per Second** (549,363) - Data transfer rate
10. **Forward IAT Standard Deviation** (383,221) - Timing variability

#### 4.3 Final Optimized Model Performance

**Primary Performance Metrics:**
- **Accuracy**: 99.66% (improved from baseline)
- **F1-Score**: 99.14% (excellent balance)
- **Precision**: 98.48% (low false positive rate)
- **Recall**: 99.80% (excellent attack detection)

**Critical Security Metrics:**
- **False Negative Rate**: 0.20% (only 445 missed attacks out of 223,059 total attacks)
- **False Positive Rate**: 0.38% (3,435 false alarms out of 909,239 benign samples)
- **Specificity**: 99.62% (excellent benign traffic classification)
- **NPV**: 99.95% (high confidence in negative predictions)

**Performance Characteristics:**
- **Training Time**: 91.88 seconds for 1.7M training samples
- **Inference Time**: 4.81ms per sample (5.45s for full test set)
- **Model Size**: 4.1MB (efficient storage)
- **Memory Usage**: Optimized for production deployment

### 5. Deployment and Usage

#### 5.1 Model Files

**Available Models:**
- `final_model/lightgbm_optimized_model.pkl` - Optimized LightGBM model
- `final_model/lightgbm_optimized_model.txt` - LightGBM native format
- `final_model/best_parameters.json` - Optimized hyperparameters
- `model_training_output/best_model_*.pkl` - Baseline models

**Model Formats:**
- **Python Pickle (.pkl)**: For Python-based deployment
- **LightGBM Native (.txt)**: For production LightGBM servers
- **JSON Parameters**: For model recreation and fine-tuning

#### 5.2 Running the Models

**Prerequisites:**
```bash
# Install required packages using uv
uv sync
```

**Training Pipeline:**
```bash
# Run exploratory data analysis
uv run cicids_eda.py

# Train baseline models
uv run cicids_model_training.py

# Optimize LightGBM model
uv run cicids_model_optimization.py

# Test model inference
uv run test_model_inference.py
```

**Inference Usage:**
```python
import pickle
import pandas as pd

# Load the optimized model
with open('final_model/lightgbm_optimized_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Prepare input data (72 features)
input_data = pd.DataFrame({
    'flow_duration': [10.5],
    'total_fwd_packets': [15],
    'total_length_fwd_packets': [1200],
    'fwd_packet_length_mean': [80.0],
    'fwd_packet_length_std': [20.0],
    'fwd_packet_length_max': [150],
    'fwd_packet_length_min': [40],
    'flow_iat_mean': [0.5],
    'flow_iat_std': [0.2],
    'flow_iat_max': [2.0],
    'flow_iat_min': [0.1],
    # ... additional features as required
})

# Make prediction
prediction_proba = model.predict(input_data)
prediction = (prediction_proba > 0.5).astype(int)
print(f"Attack probability: {prediction_proba[0]:.4f}")
print(f"Prediction: {'Attack' if prediction[0] == 1 else 'Normal'}")
```

#### 5.3 Data Download Instructions

**CICIDS2017 Dataset:**
1. Visit the official CICIDS2017 repository: https://www.unb.ca/cic/datasets/ids-2017.html
2. Download the 8 CSV files representing different attack scenarios
3. Place CSV files in the project directory
4. Ensure file names match the expected format

**Expected File Structure:**
```
CICIDS2017/
├── Monday-WorkingHours.pcap_ISCX.csv
├── Tuesday-WorkingHours.pcap_ISCX.csv
├── Wednesday-workingHours.pcap_ISCX.csv
├── Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
├── Thursday-WorkingHours-Afternoon-Infiltration.pcap_ISCX.csv
├── Friday-WorkingHours-Morning.pcap_ISCX.csv
├── Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
└── Friday-WorkingHours-Afternoon-DDoS.pcap_ISCX.csv
```

**Alternative Download Sources:**
- **Kaggle**: https://www.kaggle.com/datasets/cicdataset/cicids2017
- **Official Repository**: https://www.unb.ca/cic/datasets/ids-2017.html
- **Direct Download**: Available through the Canadian Institute for Cybersecurity website

### 6. Technical Implementation Details

#### 6.1 Code Structure

**Core Scripts:**
- `cicids_eda.py` - Exploratory data analysis pipeline
- `cicids_model_training.py` - Baseline model training
- `cicids_model_optimization.py` - Hyperparameter optimization
- `test_model_inference.py` - Model testing and inference

**Output Directories:**
- `eda_output/` - EDA results and visualizations
- `model_training_output/` - Baseline model results
- `final_model/` - Optimized model and parameters
- `catboost_info/` - CatBoost training information

#### 6.2 Data Pipeline

1. **Data Loading**: Merge 8 CSV files with temporal feature extraction
2. **Data Cleaning**: Handle missing values and outliers
3. **Feature Engineering**: Create 23 additional bidirectional features
4. **Feature Selection**: Extract 14 scapy-compatible features
5. **Model Training**: Train baseline models
6. **Optimization**: Optimize LightGBM hyperparameters
7. **Evaluation**: Comprehensive model evaluation

#### 6.3 Performance Metrics

**Primary Metrics:**
- Accuracy: Overall classification accuracy
- F1-Score: Harmonic mean of precision and recall
- AUC: Area under the ROC curve
- Training Time: Time required for model training
- Inference Time: Time required for prediction

**Security-Specific Metrics:**
- False Negative Rate: Critical for security applications
- False Positive Rate: Important for operational efficiency
- Precision: Accuracy of positive predictions
- Recall: Sensitivity to attack detection
- Specificity: Accuracy of negative predictions
- NPV: Negative predictive value

### 7. Model Deployment Package

#### 7.1 Directory Structure
```
final_model/
├── models/
│   ├── lightgbm_optimized_model.pkl (Python pickle format)
│   ├── lightgbm_optimized_model.txt (LightGBM native format)
│   └── best_parameters.json (optimized hyperparameters)
├── metrics/
│   ├── final_model_results.json (comprehensive results)
│   └── final_model_metrics.csv (performance metrics)
└── visualizations/
    ├── feature_importance.png (top features)
    ├── confusion_matrix.png (classification results)
    ├── roc_curve.png (ROC analysis)
    ├── precision_recall_curve.png (PR analysis)
    └── performance_summary.png (comprehensive overview)
```