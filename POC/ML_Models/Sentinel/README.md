# A.D.E.P.T. Sentinel Models for Home IoT Security

Lightweight binary classification models for real-time IoT threat screening with minimal computational overhead, optimized for edge devices.

## Overview

Sentinel models provide fast binary classification (attack/benign) for initial threat screening in home IoT networks. These models prioritize speed and efficiency for real-time monitoring on resource-constrained devices.

## Architecture

```
Sentinel/
├── Logging NGIDSDS/           # IoT device log analysis models
│   ├── ngidsds_eda.py         # Exploratory data analysis
│   ├── ngidsds_model_training.py
│   ├── ngidsds_model_optimization.py
│   ├── MODEL_DOCUMENTATION.md
│   └── eda_output/            # EDA visualizations
└── Network CICIDS/            # IoT network flow analysis models
    ├── cicids_eda.py          # Exploratory data analysis
    ├── cicids_model_training.py
    ├── cicids_model_optimization.py
    ├── MODEL_DOCUMENTATION.md
    └── eda_output/            # EDA visualizations
```

## Model Performance

| Model | Dataset | Accuracy | F1-Score | Training Time | Inference Speed |
|-------|---------|----------|----------|---------------|-----------------|
| LightGBM | NGIDS-DS | 99.2% | 99.1% | 15.3s | <1ms |
| LightGBM | CICIDS | 98.7% | 98.5% | 12.8s | <1ms |

## Components

### NGIDS-DS IoT Device Log Analysis

#### Dataset
- **Source**: NGIDS-DS adapted for IoT device logs
- **Size**: 4.95M system call records
- **Features**: 8 engineered features from IoT device system calls
- **Target**: Binary classification (attack/benign)

#### Key Features for IoT
- `pro_id`: Process identifier on IoT device
- `sys_call`: System call number
- `event_id`: Event sequence number
- `hour`: Hour of day (0-23) for device activity patterns
- `day_of_week`: Day of week (0-6)
- `day_of_month`: Day of month (1-31)
- `source_file`: Source file identifier
- `file_id`: File identifier

#### EDA Visualizations

![Label Distribution](Logging%20NGIDSDS/eda_output/label_distributions.png)
*Attack vs. normal activity distribution*

![Feature Analysis](Logging%20NGIDSDS/eda_output/feature_analysis.png)
*Feature importance and correlation analysis*

![Temporal Analysis](Logging%20NGIDSDS/eda_output/temporal_analysis.png)
*Attack patterns over time*

![System Call Analysis](Logging%20NGIDSDS/eda_output/syscall_analysis.png)
*System call frequency patterns*

### CICIDS Network Flow Analysis

#### Dataset
- **Source**: CICIDS2017 (Canadian Institute for Cybersecurity Intrusion Detection System)
- **Size**: 2.8M network flow records
- **Features**: 47 network flow characteristics
- **Target**: Binary classification (attack/benign)

#### Key Features
- `destination_port`: Target service port
- `flow_duration`: Connection duration
- `total_fwd_packets`: Forward packet count
- `total_backward_packets`: Backward packet count
- `flow_bytes_s`: Bytes per second
- `flow_packets_s`: Packets per second
- `packet_length_mean`: Average packet size
- `down_up_ratio`: Download/upload ratio

#### EDA Visualizations

![Label Distribution](Network%20CICIDS/eda_output/label_distributions.png)
*Attack vs. normal traffic distribution*

![Feature Distributions](Network%20CICIDS/eda_output/feature_distributions.png)
*Network flow feature distributions*

![Correlation Matrix](Network%20CICIDS/eda_output/correlation_matrix.png)
*Feature correlation analysis*

![Time-based Analysis](Network%20CICIDS/eda_output/time_based_analysis.png)
*Attack patterns by time of day*

## Quick Start

### Prerequisites
- Python 3.10+
- uv package manager
- 4GB+ RAM

### Installation
```bash
cd "ML Model Training"
uv sync
```

### Training Models

#### NGIDS-DS Model
```bash
# Run EDA
uv run python Sentinel/Logging\ NGIDSDS/ngidsds_eda.py

# Train model
uv run python Sentinel/Logging\ NGIDSDS/ngidsds_model_training.py

# Optimize hyperparameters
uv run python Sentinel/Logging\ NGIDSDS/ngidsds_model_optimization.py
```

#### CICIDS Model
```bash
# Run EDA
uv run python Sentinel/Network\ CICIDS/cicids_eda.py

# Train model
uv run python Sentinel/Network\ CICIDS/cicids_model_training.py

# Optimize hyperparameters
uv run python Sentinel/Network\ CICIDS/cicids_model_optimization.py
```

## Model Architecture

### LightGBM Configuration
```python
model = LightGBMClassifier(
    objective='binary',
    metric='binary_logloss',
    boosting_type='gbdt',
    num_leaves=31,
    learning_rate=0.05,
    feature_fraction=0.9,
    bagging_fraction=0.8,
    bagging_freq=5,
    verbose=0,
    random_state=42
)
```

### Feature Engineering
```python
def engineer_features(df):
    # Temporal features
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    
    # Statistical features
    df['packet_ratio'] = df['fwd_packets'] / df['bwd_packets']
    df['flow_rate'] = df['total_bytes'] / df['duration']
    
    return df
```

## Training Pipeline

### 1. Data Loading
- Load raw dataset
- Apply data cleaning
- Handle missing values
- Encode categorical variables

### 2. Feature Engineering
- Extract temporal features
- Calculate statistical measures
- Create interaction features
- Normalize numerical features

### 3. Model Training
- Split data (80% train, 20% test)
- Train LightGBM classifier
- Validate performance
- Save model artifacts

### 4. Optimization
- Hyperparameter tuning with Optuna
- Cross-validation evaluation
- Performance benchmarking
- Model selection

## Configuration

### Training Parameters
```python
TRAINING_CONFIG = {
    'sample_size': 100000,
    'test_size': 0.2,
    'random_state': 42,
    'optimization_trials': 100,
    'cv_folds': 5,
    'early_stopping_rounds': 50
}
```

### Feature Selection
```python
# NGIDS-DS features
NGIDSDS_FEATURES = [
    'pro_id', 'sys_call', 'event_id', 'hour',
    'day_of_week', 'day_of_month', 'source_file', 'file_id'
]

# CICIDS features
CICIDS_FEATURES = [
    'destination_port', 'flow_duration', 'total_fwd_packets',
    'total_backward_packets', 'flow_bytes_s', 'flow_packets_s',
    'packet_length_mean', 'packet_length_std', 'down_up_ratio'
]
```

## Evaluation Metrics

### Binary Classification Metrics
- **Accuracy**: Overall correctness (99%+)
- **Precision**: True positive rate (99%+)
- **Recall**: Sensitivity to attacks (99%+)
- **F1-Score**: Harmonic mean (99%+)
- **AUC-ROC**: Area under ROC curve (0.99+)

### Performance Benchmarks
- **Training Time**: <20 seconds
- **Inference Speed**: <1 millisecond
- **Memory Usage**: <100MB
- **Model Size**: <10MB

## Testing

### Model Validation
```bash
# Test NGIDS-DS model
uv run python Sentinel/Logging\ NGIDSDS/test_model.py

# Test CICIDS model
uv run python Sentinel/Network\ CICIDS/test_model.py
```

### Performance Testing
```bash
# Benchmark inference speed
uv run python benchmark_sentinel_models.py
```

## Model Artifacts

### Saved Components
- **Model file**: `lightgbm_optimized_model.pkl`
- **Preprocessor**: Feature scaler and encoder
- **Feature names**: Input feature list
- **Metadata**: Training parameters and performance

### Model Loading
```python
import pickle

# Load model
with open('lightgbm_optimized_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Make prediction
prediction = model.predict(features)
probability = model.predict_proba(features)
```

## Integration

### Edge Module Integration
```python
# Load Sentinel model in Edge Module
from adept_edge_monitor.comprehensive_monitor import SentinelModel

sentinel = SentinelModel('lightgbm_optimized_model.pkl')
prediction, probability = sentinel.predict(features)
```

### Core Module Integration
```python
# Use in Core Module agents
from agents.sentinel_agent import SentinelAgent

agent = SentinelAgent(model_path='lightgbm_optimized_model.pkl')
alert = agent.analyze_event(event_data)
```

## Related Documentation

- [ML Model Training README](../README.md) - Overall ML pipeline
- [Analyst Models README](../Analyst/README.md) - Multi-class classification
- [NGIDS-DS Documentation](Logging%20NGIDSDS/MODEL_DOCUMENTATION.md) - Detailed NGIDS-DS model docs
- [CICIDS Documentation](Network%20CICIDS/MODEL_DOCUMENTATION.md) - Detailed CICIDS model docs

## Troubleshooting

### Common Issues
1. **Memory Errors**: Reduce sample size in training config
2. **Slow Training**: Check data quality and feature engineering
3. **Poor Performance**: Verify data preprocessing and feature selection
4. **Import Errors**: Ensure all dependencies are installed

### Performance Optimization
- **Feature Selection**: Remove redundant features
- **Data Sampling**: Use stratified sampling for balanced datasets
- **Model Pruning**: Reduce model complexity for faster inference
- **Batch Processing**: Process multiple samples simultaneously

---

**A.D.E.P.T. Sentinel Models** - Fast binary classification for real-time threat screening.
