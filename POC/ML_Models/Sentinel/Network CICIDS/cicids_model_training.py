#!/usr/bin/env python3
"""
CICIDS Model Training Script - Enhanced Version
Trains and evaluates multiple baseline models for network intrusion detection
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import os
import sys
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import PassiveAggressiveClassifier, SGDClassifier
from sklearn.naive_bayes import GaussianNB, BernoulliNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import ExtraTreesClassifier
import catboost as cb
import xgboost as xgb
import lightgbm as lgb
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_and_preprocess_data():
    """Load processed data and prepare for training"""
    print("Loading and preprocessing data...")
    
    df = pd.read_csv('eda_output/processed_cicids_data.csv')
    print(f"Loaded {len(df)} samples with {len(df.columns)} features")
    
    # Drop temporal features as requested
    df = df.drop(['day_of_week', 'time_period'], axis=1)
    print(f"After dropping temporal features: {len(df.columns)} features")
    
    # Clean data by handling infinite values
    df = clean_data_for_training(df)
    
    # Engineer new features from backward packet data
    df = engineer_backward_packet_features(df)
    
    # Separate features and target
    X = df.drop('binary_label', axis=1)
    y = df['binary_label']
    
    # Convert target to numeric
    y = (y == 'attack').astype(int)
    
    print(f"Feature matrix shape: {X.shape}")
    print(f"Target distribution: {np.bincount(y)}")
    
    return X, y

def clean_data_for_training(df):
    """Clean data by handling infinite values and extreme outliers"""
    print("Cleaning data for training...")
    
    # Replace infinite values with NaN
    df = df.replace([np.inf, -np.inf], np.nan)
    
    # For numeric columns, handle extreme values
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if col != 'binary_label':  # Skip target variable
            # Calculate percentiles to identify extreme values
            q1 = df[col].quantile(0.01)
            q99 = df[col].quantile(0.99)
            
            # Replace extreme outliers with percentiles
            df[col] = df[col].clip(lower=q1, upper=q99)
            
            # Fill any remaining NaN values with median
            if df[col].isnull().sum() > 0:
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
    
    print(f"Data cleaned. Shape: {df.shape}")
    return df

def engineer_backward_packet_features(df):
    """Engineer new features from backward packet data to improve model performance"""
    print("Engineering backward packet features...")
    
    # Create bidirectional flow features
    if 'total_fwd_packets' in df.columns and 'total_backward_packets' in df.columns:
        # Packet ratio features
        df['packet_ratio'] = df['total_backward_packets'] / (df['total_fwd_packets'] + 1e-8)
        df['packet_asymmetry'] = abs(df['total_fwd_packets'] - df['total_backward_packets']) / (df['total_fwd_packets'] + df['total_backward_packets'] + 1e-8)
        
        # Flow direction indicator
        df['flow_direction'] = np.where(df['total_fwd_packets'] > df['total_backward_packets'], 1, 0)
    
    if 'total_length_of_fwd_packets' in df.columns and 'total_length_of_bwd_packets' in df.columns:
        # Byte ratio features
        df['byte_ratio'] = df['total_length_of_bwd_packets'] / (df['total_length_of_fwd_packets'] + 1e-8)
        df['byte_asymmetry'] = abs(df['total_length_of_fwd_packets'] - df['total_length_of_bwd_packets']) / (df['total_length_of_fwd_packets'] + df['total_length_of_bwd_packets'] + 1e-8)
        
        # Average packet sizes
        df['avg_fwd_packet_size'] = df['total_length_of_fwd_packets'] / (df['total_fwd_packets'] + 1e-8)
        df['avg_bwd_packet_size'] = df['total_length_of_bwd_packets'] / (df['total_backward_packets'] + 1e-8)
        df['packet_size_ratio'] = df['avg_bwd_packet_size'] / (df['avg_fwd_packet_size'] + 1e-8)
    
    if 'fwd_packet_length_mean' in df.columns and 'bwd_packet_length_mean' in df.columns:
        # Packet length statistics
        df['packet_length_diff'] = df['fwd_packet_length_mean'] - df['bwd_packet_length_mean']
        df['packet_length_ratio'] = df['bwd_packet_length_mean'] / (df['fwd_packet_length_mean'] + 1e-8)
    
    if 'fwd_iat_mean' in df.columns and 'bwd_iat_mean' in df.columns:
        # Inter-arrival time features
        df['iat_ratio'] = df['bwd_iat_mean'] / (df['fwd_iat_mean'] + 1e-8)
        df['iat_diff'] = df['fwd_iat_mean'] - df['bwd_iat_mean']
        
        # Flow timing asymmetry
        df['timing_asymmetry'] = abs(df['fwd_iat_mean'] - df['bwd_iat_mean']) / (df['fwd_iat_mean'] + df['bwd_iat_mean'] + 1e-8)
    
    if 'fwd_packets_s' in df.columns and 'bwd_packets_s' in df.columns:
        # Packet rate features
        df['packet_rate_ratio'] = df['bwd_packets_s'] / (df['fwd_packets_s'] + 1e-8)
        df['packet_rate_asymmetry'] = abs(df['fwd_packets_s'] - df['bwd_packets_s']) / (df['fwd_packets_s'] + df['bwd_packets_s'] + 1e-8)
    
    if 'subflow_fwd_packets' in df.columns and 'subflow_bwd_packets' in df.columns:
        # Subflow features
        df['subflow_packet_ratio'] = df['subflow_bwd_packets'] / (df['subflow_fwd_packets'] + 1e-8)
        df['subflow_asymmetry'] = abs(df['subflow_fwd_packets'] - df['subflow_bwd_packets']) / (df['subflow_fwd_packets'] + df['subflow_bwd_packets'] + 1e-8)
    
    if 'subflow_fwd_bytes' in df.columns and 'subflow_bwd_bytes' in df.columns:
        # Subflow byte features
        df['subflow_byte_ratio'] = df['subflow_bwd_bytes'] / (df['subflow_fwd_bytes'] + 1e-8)
        df['subflow_byte_asymmetry'] = abs(df['subflow_fwd_bytes'] - df['subflow_bwd_bytes']) / (df['subflow_fwd_bytes'] + df['subflow_bwd_bytes'] + 1e-8)
    
    # Create interaction features
    if 'flow_duration' in df.columns and 'total_fwd_packets' in df.columns and 'total_backward_packets' in df.columns:
        # Flow efficiency features
        df['packets_per_second'] = (df['total_fwd_packets'] + df['total_backward_packets']) / (df['flow_duration'] + 1e-8)
        df['bytes_per_second'] = (df['total_length_of_fwd_packets'] + df['total_length_of_bwd_packets']) / (df['flow_duration'] + 1e-8)
    
    # Create statistical features
    if 'fwd_packet_length_std' in df.columns and 'bwd_packet_length_std' in df.columns:
        # Variability features
        df['packet_length_variability'] = (df['fwd_packet_length_std'] + df['bwd_packet_length_std']) / 2
        df['packet_length_variability_ratio'] = df['bwd_packet_length_std'] / (df['fwd_packet_length_std'] + 1e-8)
    
    if 'fwd_iat_std' in df.columns and 'bwd_iat_std' in df.columns:
        # Timing variability features
        df['timing_variability'] = (df['fwd_iat_std'] + df['bwd_iat_std']) / 2
        df['timing_variability_ratio'] = df['bwd_iat_std'] / (df['fwd_iat_std'] + 1e-8)
    
    # Create ratio features for flow characteristics
    if 'flow_bytes_s' in df.columns and 'flow_packets_s' in df.columns:
        df['avg_bytes_per_packet'] = df['flow_bytes_s'] / (df['flow_packets_s'] + 1e-8)
    
    # Create symmetry indicators
    if 'packet_ratio' in df.columns:
        df['flow_symmetry'] = np.where((df['packet_ratio'] > 0.8) & (df['packet_ratio'] < 1.2), 1, 0)
    
    print(f"Added {len([col for col in df.columns if col not in ['day_of_week', 'time_period', 'binary_label']])} engineered features")
    
    return df

def create_train_test_split(X, y, test_size=0.4, random_state=42):
    """Create stratified train-test split"""
    print(f"\nCreating train-test split (60-40)...")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    print(f"Training set attack rate: {y_train.mean():.3f}")
    print(f"Test set attack rate: {y_test.mean():.3f}")
    
    return X_train, X_test, y_train, y_test

def sample_data(X_train, y_train, sample_size=400000):
    """Sample data for faster training"""
    print(f"\nSampling {sample_size} samples for training...")
    
    if sample_size < len(X_train):
        n_attack = int(sample_size * y_train.mean())
        n_benign = sample_size - n_attack
        
        attack_indices = np.where(y_train == 1)[0]
        benign_indices = np.where(y_train == 0)[0]
        
        sampled_attack = np.random.choice(attack_indices, n_attack, replace=False)
        sampled_benign = np.random.choice(benign_indices, n_benign, replace=False)
        
        sampled_indices = np.concatenate([sampled_attack, sampled_benign])
        np.random.shuffle(sampled_indices)
        
        X_train_sampled = X_train.iloc[sampled_indices]
        y_train_sampled = y_train.iloc[sampled_indices]
        
        print(f"Sampled training set: {len(X_train_sampled)} samples")
        print(f"Sampled attack rate: {y_train_sampled.mean():.3f}")
        
        return X_train_sampled, y_train_sampled
    else:
        return X_train, y_train

def get_model_configs():
    """Define model configurations with hyperparameters - increased complexity"""
    return {
        'SGD Classifier': {
            'model': SGDClassifier,
            'params': [
                {'loss': 'hinge', 'penalty': 'l2', 'alpha': 0.0001, 'max_iter': 2000, 'random_state': 42, 'class_weight': 'balanced'},
                {'loss': 'log_loss', 'penalty': 'l1', 'alpha': 0.001, 'max_iter': 2000, 'random_state': 42, 'class_weight': 'balanced'}
            ]
        },
        'Passive-Aggressive': {
            'model': PassiveAggressiveClassifier,
            'params': [
                {'C': 1.0, 'loss': 'hinge', 'max_iter': 2000, 'random_state': 42, 'class_weight': 'balanced'},
                {'C': 0.1, 'loss': 'squared_hinge', 'max_iter': 2000, 'random_state': 42, 'class_weight': 'balanced'}
            ]
        },
        'Gaussian Naive Bayes': {
            'model': GaussianNB,
            'params': [
                {'var_smoothing': 1e-9, 'priors': [0.8, 0.2]},
                {'var_smoothing': 1e-8, 'priors': [0.8, 0.2]}
            ]
        },
        'Bernoulli Naive Bayes': {
            'model': BernoulliNB,
            'params': [
                {'alpha': 1.0, 'binarize': 0.0, 'class_prior': [0.8, 0.2]},
                {'alpha': 0.1, 'binarize': 0.0, 'class_prior': [0.8, 0.2]}
            ]
        },
        'Decision Tree': {
            'model': DecisionTreeClassifier,
            'params': [
                {'max_depth': 10, 'min_samples_split': 5, 'min_samples_leaf': 2, 'random_state': 42, 'class_weight': 'balanced'},
                {'max_depth': 15, 'min_samples_split': 3, 'min_samples_leaf': 1, 'random_state': 42, 'class_weight': 'balanced'}
            ]
        },
        'Extra Trees': {
            'model': ExtraTreesClassifier,
            'params': [
                {'n_estimators': 100, 'max_depth': 10, 'min_samples_split': 5, 'random_state': 42, 'class_weight': 'balanced'},
                {'n_estimators': 200, 'max_depth': 15, 'min_samples_split': 3, 'random_state': 42, 'class_weight': 'balanced'}
            ]
        },
        'CatBoost': {
            'model': cb.CatBoostClassifier,
            'params': [
                {'iterations': 200, 'depth': 8, 'learning_rate': 0.1, 'random_seed': 42, 'verbose': False, 'task_type': 'CPU', 'class_weights': [0.8, 0.2]},
                {'iterations': 400, 'depth': 12, 'learning_rate': 0.05, 'random_seed': 42, 'verbose': False, 'task_type': 'CPU', 'class_weights': [0.8, 0.2]}
            ]
        },
        'XGBoost': {
            'model': xgb.XGBClassifier,
            'params': [
                {'n_estimators': 200, 'max_depth': 8, 'learning_rate': 0.1, 'random_state': 42, 'n_jobs': 1, 'tree_method': 'hist', 'scale_pos_weight': 4.0},
                {'n_estimators': 400, 'max_depth': 12, 'learning_rate': 0.05, 'random_state': 42, 'n_jobs': 1, 'tree_method': 'hist', 'scale_pos_weight': 4.0}
            ]
        },
        'LightGBM': {
            'model': lgb.LGBMClassifier,
            'params': [
                {'n_estimators': 200, 'max_depth': 8, 'learning_rate': 0.1, 'random_state': 42, 'n_jobs': 1, 'device': 'cpu', 'class_weight': 'balanced'},
                {'n_estimators': 400, 'max_depth': 12, 'learning_rate': 0.05, 'random_state': 42, 'n_jobs': 1, 'device': 'cpu', 'class_weight': 'balanced'}
            ]
        }
    }

def get_model_size_mb(model):
    """Get model size in memory using sys.getsizeof"""
    try:
        model_size = sys.getsizeof(model)
        
        # For tree-based models, add size of estimators if available
        if hasattr(model, 'estimators_'):
            for est in model.estimators_:
                model_size += sys.getsizeof(est)
        
        return model_size / (1024 * 1024)
    except:
        return 0.0

def measure_inference_time(model, X_test, scaler, model_name):
    """Measure inference time more accurately"""
    # Scale features if needed
    if model_name in ['SGDClassifier', 'PassiveAggressiveClassifier']:
        X_test_scaled = scaler.transform(X_test)
    else:
        X_test_scaled = X_test
    
    # Warm up the model
    _ = model.predict(X_test_scaled[:100])
    
    # Measure inference time
    start_time = time.perf_counter()
    predictions = model.predict(X_test_scaled)
    end_time = time.perf_counter()
    
    total_inference_time = end_time - start_time
    
    return total_inference_time, predictions

def train_and_evaluate_model(model_class, params, X_train, y_train, X_test, y_test, scaler):
    """Train and evaluate a single model"""
    model_name = model_class.__name__
    
    # Initialize model
    model = model_class(**params)
    
    # Training
    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time
    
    # Get model size
    model_size_mb = get_model_size_mb(model)
    
    # Measure inference time
    total_inference_time, y_pred = measure_inference_time(model, X_test, scaler, model_name)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # Error rates
    type1_error = fp / (fp + tn) if (fp + tn) > 0 else 0
    type2_error = fn / (fn + tp) if (fn + tp) > 0 else 0
    
    # Calculate FNR (False Negative Rate) - this is what we want to minimize
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
    
    return {
        'model_name': model_name,
        'params': str(params),
        'accuracy': accuracy,
        'f1_score': f1,
        'type1_error': type1_error,
        'type2_error': type2_error,
        'false_negative_rate': fnr,
        'training_time': training_time,
        'total_inference_time': total_inference_time,
        'model_size_mb': model_size_mb,
        'confusion_matrix': cm
    }

def create_output_directory():
    """Create output directory for results"""
    output_dir = 'model_testing_output'
    os.makedirs(output_dir, exist_ok=True)
    return output_dir

def save_results_to_csv(results, output_dir):
    """Save results to CSV file"""
    csv_data = []
    for result in results:
        csv_data.append({
            'Model': result['model_name'],
            'Parameters': result['params'],
            'Accuracy': f"{result['accuracy']:.4f}",
            'F1_Score': f"{result['f1_score']:.4f}",
            'Type1_Error_Rate': f"{result['type1_error']:.4f}",
            'Type2_Error_Rate': f"{result['type2_error']:.4f}",
            'False_Negative_Rate': f"{result['false_negative_rate']:.4f}",
            'Training_Time_sec': f"{result['training_time']:.4f}",
            'Total_Inference_Time_sec': f"{result['total_inference_time']:.4f}",
            'Model_Size_MB': f"{result['model_size_mb']:.4f}"
        })
    
    results_df = pd.DataFrame(csv_data)
    csv_path = os.path.join(output_dir, 'model_performance_results.csv')
    results_df.to_csv(csv_path, index=False)
    print(f"\nResults saved to: {csv_path}")
    
    return results_df

def create_performance_visualizations(results, output_dir):
    """Create performance comparison visualizations"""
    print("\nCreating performance visualizations...")
    
    # Extract metrics
    model_names = [r['model_name'] for r in results]
    accuracies = [r['accuracy'] for r in results]
    f1_scores = [r['f1_score'] for r in results]
    false_negative_rates = [r['false_negative_rate'] for r in results]
    training_times = [r['training_time'] for r in results]
    model_sizes = [r['model_size_mb'] for r in results]
    
    # 1. Performance comparison
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    axes[0, 0].bar(range(len(model_names)), accuracies, color='skyblue')
    axes[0, 0].set_title('Model Accuracy Comparison')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].set_xticks(range(len(model_names)))
    axes[0, 0].set_xticklabels(model_names, rotation=45, ha='right')
    axes[0, 0].set_ylim(0, 1)
    
    axes[0, 1].bar(range(len(model_names)), f1_scores, color='lightgreen')
    axes[0, 1].set_title('Model F1 Score Comparison')
    axes[0, 1].set_ylabel('F1 Score')
    axes[0, 1].set_xticks(range(len(model_names)))
    axes[0, 1].set_xticklabels(model_names, rotation=45, ha='right')
    axes[0, 1].set_ylim(0, 1)
    
    axes[1, 0].bar(range(len(model_names)), false_negative_rates, color='red', alpha=0.7)
    axes[1, 0].set_title('False Negative Rate Comparison (Lower is Better)')
    axes[1, 0].set_ylabel('False Negative Rate')
    axes[1, 0].set_xticks(range(len(model_names)))
    axes[1, 0].set_xticklabels(model_names, rotation=45, ha='right')
    
    axes[1, 1].bar(range(len(model_names)), training_times, color='purple', alpha=0.7)
    axes[1, 1].set_title('Training Time Comparison')
    axes[1, 1].set_ylabel('Training Time (seconds)')
    axes[1, 1].set_xticks(range(len(model_names)))
    axes[1, 1].set_xticklabels(model_names, rotation=45, ha='right')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'model_performance_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Model size comparison
    plt.figure(figsize=(12, 8))
    plt.bar(range(len(model_names)), model_sizes, color='blue', alpha=0.7)
    plt.title('Model Size in Memory')
    plt.ylabel('Model Size (MB)')
    plt.xlabel('Models')
    plt.xticks(range(len(model_names)), model_names, rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'model_size_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Confusion matrices
    n_models = len(results)
    n_cols = 5
    n_rows = (n_models + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 4*n_rows))
    if n_rows == 1:
        axes = [axes] if n_cols == 1 else axes
    else:
        axes = axes.flatten()
    
    for i, result in enumerate(results):
        if i < len(axes):
            cm = result['confusion_matrix']
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i])
            axes[i].set_title(f"{result['model_name']}\nAccuracy: {result['accuracy']:.3f}\nFNR: {result['false_negative_rate']:.3f}")
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
    
    for i in range(n_models, len(axes)):
        axes[i].set_visible(False)
    
    plt.suptitle('Confusion Matrices for All Models', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrices.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Visualizations saved to:", output_dir)

def main():
    """Main execution function"""
    print("CICIDS Model Training and Evaluation - Enhanced Version")
    print("=" * 60)
    
    # 1. Load and preprocess data
    X, y = load_and_preprocess_data()
    
    # 2. Create train-test split
    X_train, X_test, y_train, y_test = create_train_test_split(X, y)
    
    # 3. Sample data for faster training
    X_train_sampled, y_train_sampled = sample_data(X_train, y_train, 400000)
    
    # 4. Prepare scaler
    scaler = StandardScaler()
    scaler.fit(X_train_sampled)
    
    # 5. Get model configurations
    model_configs = get_model_configs()
    
    # 6. Train and evaluate models
    print(f"\nTraining and evaluating {len(model_configs)} models...")
    results = []
    
    for model_name, config in model_configs.items():
        print(f"\n{'='*20} {model_name} {'='*20}")
        
        for i, params in enumerate(config['params']):
            print(f"Training {model_name} with params {i+1}: {params}")
            
            try:
                result = train_and_evaluate_model(
                    config['model'], params, X_train_sampled, y_train_sampled, 
                    X_test, y_test, scaler
                )
                
                result['param_set'] = f"Set {i+1}"
                results.append(result)
                
                print(f"  Accuracy: {result['accuracy']:.4f}")
                print(f"  F1 Score: {result['f1_score']:.4f}")
                print(f"  False Negative Rate: {result['false_negative_rate']:.4f}")
                print(f"  Training Time: {result['training_time']:.2f}s")
                print(f"  Model Size: {result['model_size_mb']:.2f} MB")
                
            except Exception as e:
                print(f"  Error training {model_name}: {e}")
                continue
    
    # 7. Create output directory and save results
    output_dir = create_output_directory()
    results_df = save_results_to_csv(results, output_dir)
    create_performance_visualizations(results, output_dir)
    
    # 8. Print summary
    print("\n" + "=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)
    print(f"Models trained: {len(results)}")
    print(f"Best accuracy: {max([r['accuracy'] for r in results]):.4f}")
    print(f"Best F1 score: {max([r['f1_score'] for r in results]):.4f}")
    print(f"Lowest False Negative Rate: {min([r['false_negative_rate'] for r in results]):.4f}")
    print(f"Results saved to: {output_dir}/")
    
    return results, results_df

if __name__ == "__main__":
    main()
