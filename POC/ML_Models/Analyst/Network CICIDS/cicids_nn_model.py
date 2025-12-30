#!/usr/bin/env python3
"""
CICIDS Neural Network Model
Simple neural network for multi-class network attack classification
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import os
import pickle
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.neural_network import MLPClassifier
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class CICIDSNNModel:
    """Neural Network model for CICIDS multi-class classification"""

    def __init__(self):
        self.model = None
        self.label_encoder = None
        self.scaler = None
        self.feature_names = None

    def fit(self, X_train, y_train):
        """Train the neural network"""
        print("Training Neural Network...")
        
        # Create neural network with optimized architecture for network data
        self.model = MLPClassifier(
            hidden_layer_sizes=(256, 128, 64),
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
        
        self.model.fit(X_train, y_train)
        print("Neural Network training completed!")

    def predict(self, X):
        """Make predictions"""
        return self.model.predict(X)

    def predict_proba(self, X):
        """Make probability predictions"""
        return self.model.predict_proba(X)

    def get_feature_importance(self):
        """Get feature importance (not available for MLP, return None)"""
        return None

def load_and_preprocess_data():
    """Load and preprocess data for NN training with intelligent sampling"""
    print("Loading and preprocessing CICIDS data...")

    # Load data
    df = pd.read_csv('eda_output/processed_cicids_data.csv', engine='python')
    print(f"Total data loaded: {len(df)} rows")

    # Prepare features and target
    X = df.drop(['binary_label', 'is_attack', 'multi_class_label'], axis=1)
    y = df['multi_class_label']

    print(f"Original data shape: {X.shape}")
    print(f"Classes: {len(y.unique())}")
    
    # Check class distribution
    class_counts = y.value_counts()
    print("\nClass distribution:")
    print(class_counts.head(10))
    
    # Undersample only the largest class (normal) to balance the dataset
    largest_class = class_counts.index[0]  # Should be 'normal'
    largest_count = class_counts.iloc[0]
    
    # Keep all attack samples and undersample normal to 2x the largest attack class
    attack_samples = df[df['multi_class_label'] != largest_class]
    normal_samples = df[df['multi_class_label'] == largest_class]
    
    # Calculate target normal sample size (2x largest attack class)
    largest_attack_count = class_counts.iloc[1]  # Second largest should be an attack
    target_normal_size = largest_attack_count * 2
    
    if len(normal_samples) > target_normal_size:
        normal_samples_sampled = normal_samples.sample(target_normal_size, random_state=42)
        print(f"Undersampled normal class from {len(normal_samples)} to {len(normal_samples_sampled)}")
    else:
        normal_samples_sampled = normal_samples
        print(f"Normal class already small enough: {len(normal_samples)}")
    
    # Combine undersampled data
    df_balanced = pd.concat([attack_samples, normal_samples_sampled], ignore_index=True)
    df_balanced = df_balanced.sample(frac=1, random_state=42)  # Shuffle
    
    # Update X and y
    X = df_balanced.drop(['binary_label', 'is_attack', 'multi_class_label'], axis=1)
    y = df_balanced['multi_class_label']
    
    print(f"Balanced data shape: {X.shape}")
    print("Balanced class distribution:")
    print(y.value_counts().head(10))

    # Encode categorical features first
    for col in X.select_dtypes(include=['object']).columns:
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))

    # Clean infinite values
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())

    # Encode target
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # Scale features
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y_encoded, X.columns.tolist(), label_encoder, scaler

def main():
    """Main training function"""
    print("CICIDS Neural Network Model Training")
    print("=" * 50)

    # Load and preprocess data
    X, y, feature_names, label_encoder, scaler = load_and_preprocess_data()

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    print(f"Number of classes: {len(np.unique(y))}")

    # Train model
    model = CICIDSNNModel()
    start_train_time = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_train_time

    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')

    print("\nModel Results:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"Training time: {train_time:.2f}s")

    # Classification report
    print("\nClassification Report:")
    y_pred_decoded = label_encoder.inverse_transform(y_pred)
    y_test_decoded = label_encoder.inverse_transform(y_test)
    print(classification_report(y_test_decoded, y_pred_decoded))

    # Save model
    os.makedirs('nn_model_output', exist_ok=True)

    model_artifacts = {
        'model': model,
        'scaler': scaler,
        'label_encoder': label_encoder,
        'feature_names': feature_names,
        'accuracy': accuracy,
        'f1_score': f1,
        'training_time': train_time,
        'num_classes': len(np.unique(y)),
        'sample_size': len(X)
    }

    with open('nn_model_output/cicids_nn_model.pkl', 'wb') as f:
        pickle.dump(model_artifacts, f)

    # Save model for Analyst deployment (not Sentinel)
    print("\nSaving model for Analyst deployment...")
    os.makedirs('analyst_models', exist_ok=True)
    
    # Save the trained NN model
    with open('analyst_models/cicids_analyst_model.pkl', 'wb') as f:
        pickle.dump(model_artifacts, f)
    
    print("Model saved to analyst_models/cicids_analyst_model.pkl")

    # Save results
    results = {
        'model_type': 'Neural Network (MLPClassifier)',
        'dataset': 'CICIDS',
        'task': 'Multi-class Network Attack Classification',
        'accuracy': accuracy,
        'f1_score': f1,
        'training_time': train_time,
        'num_classes': len(np.unique(y)),
        'sample_size': len(X),
        'feature_count': len(feature_names),
        'architecture': '256-128-64 neurons, ReLU activation, Adam optimizer'
    }

    with open('nn_model_output/nn_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nModel saved to nn_model_output/cicids_nn_model.pkl")
    print("Results saved to nn_model_output/nn_results.json")

    # Print model architecture
    print(f"\nModel Architecture:")
    print(f"Hidden layers: {model.model.hidden_layer_sizes}")
    print(f"Activation: {model.model.activation}")
    print(f"Solver: {model.model.solver}")
    print(f"Alpha (L2 regularization): {model.model.alpha}")

if __name__ == "__main__":
    main()
