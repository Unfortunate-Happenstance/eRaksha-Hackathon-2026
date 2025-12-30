# A.D.E.P.T. Analyst Models for Home IoT Security

Advanced multi-class classification models adapted for home IoT threat analysis and attack type identification in consumer environments, with explainable AI capabilities.

## Overview

Analyst models implement detailed threat analysis for home IoT devices, providing multi-class classification for specific attack type identification. These models are optimized for edge deployment and prioritize accuracy and explainability for consumer-friendly security.

## Architecture

```
Analyst/
├── Logging NGIDSDS/           # Host log analysis for IoT devices
│   ├── ngidsds_eda.py         # Enhanced EDA
│   ├── ngidsds_nn_model.py   # Neural network training
│   ├── ngidsds_explanation_inference.py
│   ├── MODEL_DOCUMENTATION.md
│   └── eda_output/            # Enhanced EDA outputs
└── Network CICIDS/            # Network flow analysis for IoT traffic
    ├── cicids_eda.py          # Enhanced EDA
    ├── cicids_nn_model.py    # Neural network training
    ├── cicids_explanation_inference.py
    ├── MODEL_DOCUMENTATION.md
    └── eda_output/            # Enhanced EDA outputs
```

## Model Performance

| Model | Dataset | Accuracy | F1-Score | Classes | Training Time | Inference Speed |
|-------|---------|----------|----------|---------|---------------|-----------------|
| Neural Network | NGIDS-DS | 31.0% | 20.4% | 54 | 7.6s | <2ms |
| Neural Network | CICIDS | 97.9% | 97.5% | 15 | 418s | <2ms |

## Components

### NGIDS-DS Host Log Analysis for IoT

#### Dataset
- **Source**: NGIDS-DS adapted for IoT device logs
- **Size**: 4.95M system call records (balanced to 101K samples)
- **Features**: 8 engineered features from IoT device system calls
- **Target**: Multi-class classification (54 attack categories + normal)

#### Attack Categories Relevant to IoT
- **Exploits**: Firmware vulnerabilities, protocol exploits
- **Denial of Service**: IoT botnets like Mirai
- **Reconnaissance**: Device scanning, port probing
- **Backdoors**: Persistent malware in IoT devices
- **Worms**: All Batch attacks

#### EDA Visualizations

![Label Analysis](Logging%20NGIDSDS/eda_output/label_analysis.png)
*Multi-class attack distribution in NGIDS-DS*

![Feature Analysis](Logging%20NGIDSDS/eda_output/feature_analysis.png)
*Feature importance and correlation analysis*

![Process Analysis](Logging%20NGIDSDS/eda_output/process_analysis.png)
*Process activity patterns*

![System Call Analysis](Logging%20NGIDSDS/eda_output/syscall_analysis.png)
*System call frequency patterns*

![Temporal Analysis](Logging%20NGIDSDS/eda_output/temporal_analysis.png)
*Attack patterns over time*

### CICIDS Advanced Network Flow Analysis

#### Dataset
- **Source**: CICIDS2017 (Canadian Institute for Cybersecurity Intrusion Detection System)
- **Size**: 2.8M network flow records (balanced to 1M+ samples)
- **Features**: 47 network flow characteristics
- **Target**: Multi-class classification (15 attack categories + normal)

#### Attack Categories
- **DoS Attacks**: Hulk, GoldenEye, slowloris, Slowhttptest
- **DDoS**: Distributed denial of service
- **Brute Force**: FTP-Patator, SSH-Patator
- **Web Attacks**: Brute Force, XSS, SQL Injection
- **Botnets**: Bot traffic
- **Infiltration**: Advanced persistent threats
- **Heartbleed**: Vulnerability exploitation

#### EDA Visualizations

![Label Distribution](Network%20CICIDS/eda_output/label_distributions.png)
*Multi-class attack distribution in CICIDS*

![Feature Distributions](Network%20CICIDS/eda_output/feature_distributions.png)
*Network flow feature distributions*

![Correlation Matrix](Network%20CICIDS/eda_output/correlation_matrix.png)
*Feature correlation analysis*

![Feature Variability](Network%20CICIDS/eda_output/feature_variability.png)
*Feature variance across attack types*

![Time-based Analysis](Network%20CICIDS/eda_output/time_based_analysis.png)
*Attack patterns by time of day*

## Quick Start

### Prerequisites
- Python 3.10+
- uv package manager
- 8GB+ RAM (for full dataset processing)
- GPU (optional, for faster training)

### Installation
```bash
cd "ML Model Training"
uv sync
```

### Training Models

#### NGIDS-DS Model
```bash
# Run enhanced EDA
uv run python Analyst/Logging\ NGIDSDS/ngidsds_eda.py

# Train neural network
uv run python Analyst/Logging\ NGIDSDS/ngidsds_nn_model.py

# Test explanation inference
uv run python Analyst/Logging\ NGIDSDS/ngidsds_explanation_inference.py
```

#### CICIDS Model
```bash
# Run enhanced EDA
uv run python Analyst/Network\ CICIDS/cicids_eda.py

# Train neural network
uv run python Analyst/Network\ CICIDS/cicids_nn_model.py

# Test explanation inference
uv run python Analyst/Network\ CICIDS/cicids_explanation_inference.py
```

## Model Architecture

### Neural Network Configuration
```python
model = MLPClassifier(
    hidden_layer_sizes=(256, 128, 64),  # CICIDS
    # hidden_layer_sizes=(128, 64, 32),  # NGIDS-DS
    activation='relu',
    solver='adam',
    alpha=0.001,
    learning_rate='adaptive',
    max_iter=500,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=10
)
```

### Data Preprocessing
```python
def preprocess_data(df):
    # Encode categorical features
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))
    
    # Clean infinite values
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.fillna(df.median())
    
    # Scale features
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, scaler
```

## Training Pipeline

### 1. Data Loading and Balancing
- Load full dataset
- Apply intelligent undersampling (normal class only)
- Maintain all attack samples
- Balance dataset for training

### 2. Feature Engineering
- Extract comprehensive features
- Handle categorical variables
- Clean infinite values
- Apply robust scaling

### 3. Model Training
- Train neural network with early stopping
- Validate performance with cross-validation
- Save model and preprocessing artifacts
- Generate performance reports

### 4. Explanation Generation
- Implement explainable AI framework
- Generate human-readable explanations
- Provide confidence scores
- Create feature importance analysis

## Configuration

### Training Parameters
```python
TRAINING_CONFIG = {
    'sample_size': 'full',  # Use all available data
    'test_size': 0.2,
    'random_state': 42,
    'balance_classes': True,
    'early_stopping': True,
    'validation_fraction': 0.1
}
```

### Model Architecture
```python
# NGIDS-DS architecture (simpler due to high class count)
NGIDSDS_ARCHITECTURE = {
    'hidden_layers': (128, 64, 32),
    'activation': 'relu',
    'solver': 'adam',
    'alpha': 0.001
}

# CICIDS architecture (more complex for better performance)
CICIDS_ARCHITECTURE = {
    'hidden_layers': (256, 128, 64),
    'activation': 'relu',
    'solver': 'adam',
    'alpha': 0.001
}
```

## Evaluation Metrics

### Multi-class Classification Metrics
- **Accuracy**: Overall correctness
- **Weighted F1-Score**: Class-weighted F1 score
- **Macro F1-Score**: Unweighted F1 score
- **Confusion Matrix**: Per-class performance
- **Classification Report**: Detailed per-class metrics

### Explainability Metrics
- **Confidence Scores**: Prediction confidence levels
- **Feature Importance**: Key contributing factors
- **Explanation Quality**: Human readability assessment
- **Alternative Predictions**: Top-k predictions

## Testing

### Model Validation
```bash
# Test NGIDS-DS model with explanations
uv run python Analyst/Logging\ NGIDSDS/ngidsds_explanation_inference.py

# Test CICIDS model with explanations
uv run python Analyst/Network\ CICIDS/cicids_explanation_inference.py
```

### Explanation Testing
```bash
# Test explanation quality
uv run python test_explanation_quality.py
```

## Model Artifacts

### Saved Components
- **Model file**: `analyst_model.pkl`
- **Preprocessor**: RobustScaler and LabelEncoder
- **Feature names**: Input feature list
- **Label encoder**: Class mapping
- **Metadata**: Training parameters and performance

### Model Loading
```python
import pickle

# Load model artifacts
with open('analyst_model.pkl', 'rb') as f:
    model_data = pickle.load(f)

model = model_data['model']
scaler = model_data['scaler']
label_encoder = model_data['label_encoder']

# Make prediction with explanation
prediction = model.predict(features)
confidence = model.predict_proba(features).max()
explanation = generate_explanation(features, prediction, confidence)
```

## Integration

### Edge Module Integration
```python
# Load Analyst model in Edge Module
from adept_edge_monitor.comprehensive_monitor import AnalystModel

analyst = AnalystModel('analyst_model.pkl')
prediction, confidence, top_predictions = analyst.predict(features)
```

### Core Module Integration
```python
# Use in Core Module Analyst agent
from agents.analyst_agent import AnalystAgent

agent = AnalystAgent(model_path='analyst_model.pkl')
analysis = agent.analyze_threat(threat_data)
explanation = agent.explain_analysis(analysis)
```

## Related Documentation

- [ML Model Training README](../README.md) - Overall ML pipeline
- [Sentinel Models README](../Sentinel/README.md) - Binary classification
- [NGIDS-DS Documentation](Logging%20NGIDSDS/MODEL_DOCUMENTATION.md) - Detailed NGIDS-DS model docs
- [CICIDS Documentation](Network%20CICIDS/MODEL_DOCUMENTATION.md) - Detailed CICIDS model docs

## Troubleshooting

### Common Issues
1. **High Class Imbalance**: Use intelligent undersampling strategies
2. **Memory Errors**: Process data in batches or reduce sample size
3. **Poor Performance**: Check data quality and feature engineering
4. **Slow Training**: Enable GPU acceleration or reduce model complexity

### Performance Optimization
- **Class Consolidation**: Combine similar attack types
- **Feature Selection**: Remove redundant or low-variance features
- **Data Augmentation**: Generate synthetic samples for rare classes
- **Ensemble Methods**: Combine multiple models for better performance

---

**A.D.E.P.T. Analyst Models** - Advanced multi-class classification with explainable AI.
