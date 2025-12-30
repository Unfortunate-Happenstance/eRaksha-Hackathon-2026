#!/usr/bin/env python3
"""
NGIDS-DS LightGBM Hyperparameter Optimization with Optuna
Optimizes LightGBM for maximum F1 score and minimum false negatives using GPU acceleration
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import lightgbm as lgb
import optuna
from optuna.visualization import plot_optimization_history, plot_param_importances, plot_parallel_coordinate, plot_contour, plot_slice
import os
import sys
import time
import pickle
import warnings
from datetime import datetime
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, classification_report, roc_auc_score
import json

warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Constants
FINAL_MODEL_DIR = "final_model"
N_TRIALS = 50  # Reduced number of Optuna trials for faster optimization
N_FOLDS = 5     # Number of CV folds
RANDOM_STATE = 42
USE_GPU = True  # Set to False if GPU issues persist

def create_final_model_directory():
    """Create final_model directory structure"""
    directories = [
        FINAL_MODEL_DIR,
        f"{FINAL_MODEL_DIR}/visualizations",
        f"{FINAL_MODEL_DIR}/metrics",
        f"{FINAL_MODEL_DIR}/models"
    ]

    for dir_path in directories:
        os.makedirs(dir_path, exist_ok=True)
        print(f"Created directory: {dir_path}")

def load_and_preprocess_data():
    """Load processed data and prepare for training"""
    print("Loading and preprocessing data...")

    df = pd.read_csv('eda_output/processed_ngidsds_data.csv')
    print(f"Loaded {len(df)} samples with {len(df.columns)} features")

    # Drop temporal features as requested
    df = df.drop(['day_of_week', 'source_file'], axis=1)
    print(f"After dropping temporal features: {len(df.columns)} features")

    # Clean data by handling infinite values
    df = clean_data_for_training(df)

    # Engineer new features from process and system call data
    df = engineer_process_features(df)

    # Encode categorical variables
    df = encode_categorical_variables(df)

    # Separate features and target
    X = df.drop(['binary_label', 'is_attack'], axis=1)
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
        if col not in ['is_attack', 'is_system_process', 'pro_id', 'sys_call', 'event_id', 'file_id']:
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

def engineer_process_features(df):
    """Engineer new features from process and system call data to improve model performance"""
    print("Engineering process features...")
    
    # Create process activity features
    if 'process_name' in df.columns and 'sys_call' in df.columns:
        # Process-system call combination frequency
        process_syscall_counts = df.groupby(['process_name', 'sys_call']).size().reset_index(name='process_syscall_freq')
        df = df.merge(process_syscall_counts, on=['process_name', 'sys_call'], how='left')
        
        # Process activity level
        process_activity = df.groupby('process_name').size().reset_index(name='process_activity_level')
        df = df.merge(process_activity, on='process_name', how='left')
    
    if 'sys_call' in df.columns:
        # System call frequency
        syscall_counts = df.groupby('sys_call').size().reset_index(name='syscall_frequency')
        df = df.merge(syscall_counts, on='sys_call', how='left')
        
        # System call group frequency
        if 'sys_call_group' in df.columns:
            syscall_group_counts = df.groupby('sys_call_group').size().reset_index(name='syscall_group_frequency')
            df = df.merge(syscall_group_counts, on='sys_call_group', how='left')
    
    if 'path' in df.columns:
        # Path-based features
        df['path_length'] = df['path'].str.len()
        df['path_depth'] = df['path'].apply(lambda x: len(str(x).split('/')) if pd.notna(x) else 0)
        df['has_extension'] = df['path'].apply(lambda x: 1 if '.' in str(x) else 0)
        
        # Directory level features
        df['is_root_dir'] = df['path'].apply(lambda x: 1 if str(x).startswith('/') and str(x).count('/') == 1 else 0)
        df['is_home_dir'] = df['path'].apply(lambda x: 1 if '/home/' in str(x) else 0)
        df['is_system_dir'] = df['path'].apply(lambda x: 1 if any(sys_dir in str(x) for sys_dir in ['/bin/', '/sbin/', '/usr/', '/etc/', '/var/']) else 0)
    
    if 'pro_id' in df.columns:
        # Process ID features
        process_id_counts = df.groupby('pro_id').size().reset_index(name='process_id_activity')
        df = df.merge(process_id_counts, on='pro_id', how='left')
    
    if 'event_id' in df.columns:
        # Event ID features
        event_id_counts = df.groupby('event_id').size().reset_index(name='event_id_frequency')
        df = df.merge(event_id_counts, on='event_id', how='left')
    
    # Create temporal interaction features
    if 'hour' in df.columns and 'day_of_month' in df.columns:
        # Time-based features
        if 'day_of_week' in df.columns:
            df['is_weekend'] = df['day_of_week'].isin(['Saturday', 'Sunday']).astype(int)
        else:
            # Create weekend indicator based on day of month if day_of_week not available
            df['is_weekend'] = 0  # Default to weekday
        
        df['is_night'] = ((df['hour'] >= 22) | (df['hour'] <= 6)).astype(int)
        df['is_working_hours'] = ((df['hour'] >= 9) & (df['hour'] <= 17)).astype(int)
        
        # Time-based activity patterns
        hour_activity = df.groupby('hour').size().reset_index(name='hour_activity_level')
        df = df.merge(hour_activity, on='hour', how='left')
    
    # Create statistical features
    if 'sys_call' in df.columns and 'process_name' in df.columns:
        # Process-system call diversity
        process_syscall_diversity = df.groupby('process_name')['sys_call'].nunique().reset_index(name='process_syscall_diversity')
        df = df.merge(process_syscall_diversity, on='process_name', how='left')
        
        # System call-process diversity
        syscall_process_diversity = df.groupby('sys_call')['process_name'].nunique().reset_index(name='syscall_process_diversity')
        df = df.merge(syscall_process_diversity, on='sys_call', how='left')
    
    # Create ratio features
    if 'process_activity_level' in df.columns and 'process_syscall_freq' in df.columns:
        df['process_syscall_ratio'] = df['process_syscall_freq'] / (df['process_activity_level'] + 1e-8)
    
    if 'syscall_frequency' in df.columns and 'process_activity_level' in df.columns:
        df['syscall_process_ratio'] = df['syscall_frequency'] / (df['process_activity_level'] + 1e-8)
    
    # Create interaction features
    if 'is_system_process' in df.columns and 'is_attack' in df.columns:
        df['system_process_attack'] = df['is_system_process'] * df['is_attack']
    
    if 'is_night' in df.columns and 'is_attack' in df.columns:
        df['night_attack'] = df['is_night'] * df['is_attack']
    
    if 'is_weekend' in df.columns and 'is_attack' in df.columns:
        df['weekend_attack'] = df['is_weekend'] * df['is_attack']
    
    # Create path-based attack indicators
    if 'is_system_dir' in df.columns and 'is_attack' in df.columns:
        df['system_dir_attack'] = df['is_system_dir'] * df['is_attack']
    
    if 'is_root_dir' in df.columns and 'is_attack' in df.columns:
        df['root_dir_attack'] = df['is_root_dir'] * df['is_attack']
    
    print(f"Added {len([col for col in df.columns if col not in ['day_of_week', 'source_file', 'binary_label', 'is_attack']])} engineered features")
    
    return df

def encode_categorical_variables(df):
    """Encode categorical variables for ML models"""
    print("Encoding categorical variables...")
    
    # Day of week encoding
    if 'day_of_week' in df.columns:
        day_mapping = {
            'Monday': 0, 'Tuesday': 1, 'Wednesday': 2, 'Thursday': 3,
            'Friday': 4, 'Saturday': 5, 'Sunday': 6
        }
        df['day_of_week_encoded'] = df['day_of_week'].map(day_mapping)
        df = df.drop('day_of_week', axis=1)
        print("  Encoded day_of_week")
    
    # Process name encoding (if present)
    if 'process_name' in df.columns:
        # Use label encoding for process names
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        df['process_name_encoded'] = le.fit_transform(df['process_name'].astype(str))
        df = df.drop('process_name', axis=1)
        print("  Encoded process_name")
    
    # System call group encoding (if present)
    if 'sys_call_group' in df.columns:
        # Use label encoding for system call groups
        le = LabelEncoder()
        df['sys_call_group_encoded'] = le.fit_transform(df['sys_call_group'].astype(str))
        df = df.drop('sys_call_group', axis=1)
        print("  Encoded sys_call_group")
    
    # Path encoding (if present)
    if 'path' in df.columns:
        # For path, we'll use a hash-based encoding to handle the large number of unique values
        df['path_hash'] = df['path'].astype(str).apply(hash) % 10000  # Modulo to keep numbers manageable
        df = df.drop('path', axis=1)
        print("  Encoded path")
    
    print(f"  Final shape after encoding: {df.shape}")
    return df

def sample_data(X, y, sample_size=400000):
    """Sample data for faster optimization"""
    print(f"\nSampling {sample_size} samples for optimization...")
    
    if sample_size < len(X):
        n_attack = int(sample_size * y.mean())
        n_benign = sample_size - n_attack
        
        attack_indices = np.where(y == 1)[0]
        benign_indices = np.where(y == 0)[0]
        
        sampled_attack = np.random.choice(attack_indices, n_attack, replace=False)
        sampled_benign = np.random.choice(benign_indices, n_benign, replace=False)
        
        sampled_indices = np.concatenate([sampled_attack, sampled_benign])
        np.random.shuffle(sampled_indices)
        
        X_sampled = X.iloc[sampled_indices]
        y_sampled = y.iloc[sampled_indices]
        
        print(f"Sampled dataset: {len(X_sampled)} samples")
        print(f"Sampled attack rate: {y_sampled.mean():.3f}")
        
        return X_sampled, y_sampled
    else:
        return X, y

def objective(trial, X_train, y_train):
    """Optuna objective function for LightGBM hyperparameter optimization"""
    
    # Define hyperparameter search space with more conservative ranges
    params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'boosting_type': 'gbdt',
        'random_state': RANDOM_STATE,
        'verbose': -1,
        
        # Core parameters - more conservative ranges
        'n_estimators': trial.suggest_int('n_estimators', 50, 300),  # Reduced max
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),  # Reduced max
        'max_depth': trial.suggest_int('max_depth', 3, 8),  # Reduced max
        'num_leaves': trial.suggest_int('num_leaves', 10, 100),  # Reduced max
        'min_child_samples': trial.suggest_int('min_child_samples', 10, 50),  # Increased min
        'min_child_weight': trial.suggest_float('min_child_weight', 1e-3, 1e-1, log=True),  # Increased min
        
        # Regularization - more conservative
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-6, 1.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-6, 1.0, log=True),
        
        # Sampling - more conservative
        'subsample': trial.suggest_float('subsample', 0.7, 1.0),  # Increased min
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.7, 1.0),  # Increased min
        'subsample_freq': trial.suggest_int('subsample_freq', 1, 5),  # Reduced max
        
        # Class balancing - more conservative for screening
        'scale_pos_weight': trial.suggest_float('scale_pos_weight', 5.0, 20.0),  # Reduced range
        
        # GPU acceleration
        'device': 'gpu' if USE_GPU else 'cpu',
        'gpu_platform_id': 0 if USE_GPU else None,
        'gpu_device_id': 0 if USE_GPU else None,
    }
    
    # Remove None values
    params = {k: v for k, v in params.items() if v is not None}
    
    # Validate parameters to prevent LightGBM errors
    if params['num_leaves'] > 2 ** params['max_depth']:
        return float('-inf')
    
    if params['min_child_samples'] < 1:
        return float('-inf')
    
    # Cross-validation
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scores = []
    
    try:
        for fold, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train)):
            X_fold_train, X_fold_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_fold_train, y_fold_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
            
            # Create LightGBM datasets
            train_data = lgb.Dataset(X_fold_train, label=y_fold_train)
            val_data = lgb.Dataset(X_fold_val, label=y_fold_val, reference=train_data)
            
            # Train model with error handling
            model = lgb.train(
                params,
                train_data,
                valid_sets=[val_data],
                callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
            )
            
            # Predictions
            y_pred = model.predict(X_fold_val, num_iteration=model.best_iteration)
            y_pred_binary = (y_pred > 0.5).astype(int)
            
            # Calculate metrics
            f1 = f1_score(y_fold_val, y_pred_binary)
            
            # Calculate false negative rate (critical for screening)
            tn, fp, fn, tp = confusion_matrix(y_fold_val, y_pred_binary).ravel()
            fn_rate = fn / (fn + tp) if (fn + tp) > 0 else 0
            
            # For screening models, we want to minimize false negatives
            # Use a composite score that heavily penalizes false negatives
            screening_score = f1 - (5.0 * fn_rate)  # Heavy penalty for false negatives
            
            scores.append(screening_score)
        
        # Return mean screening score
        return np.mean(scores)
        
    except Exception as e:
        # Return a very low score for failed trials
        return float('-inf')

def optimize_hyperparameters(X_train, y_train):
    """Run Optuna optimization"""
    print(f"\nStarting Optuna optimization with {N_TRIALS} trials...")
    
    # Create study
    study = optuna.create_study(
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE)
    )
    
    # Run optimization
    study.optimize(lambda trial: objective(trial, X_train, y_train), n_trials=N_TRIALS, show_progress_bar=True)
    
    print(f"Best trial: {study.best_trial.value:.4f}")
    print(f"Best parameters: {study.best_trial.params}")
    
    return study

def train_final_model(study, X_train, y_train, X_test, y_test):
    """Train final model with best hyperparameters"""
    print("\nTraining final model with best hyperparameters...")
    
    # Get best parameters
    best_params = study.best_trial.params
    best_params.update({
        'objective': 'binary',
        'metric': 'binary_logloss',
        'boosting_type': 'gbdt',
        'random_state': RANDOM_STATE,
        'verbose': -1,
        'device': 'gpu' if USE_GPU else 'cpu',
        'gpu_platform_id': 0 if USE_GPU else None,
        'gpu_device_id': 0 if USE_GPU else None,
        # Ensure class balancing is applied for screening
        'scale_pos_weight': best_params.get('scale_pos_weight', 20.0),  # Default high weight if not optimized
    })
    
    # Remove None values
    best_params = {k: v for k, v in best_params.items() if v is not None}
    
    # Train final model
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_test, label=y_test, reference=train_data)
    
    final_model = lgb.train(
        best_params,
        train_data,
        valid_sets=[val_data],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
    )
    
    # Predictions
    y_pred_proba = final_model.predict(X_test, num_iteration=final_model.best_iteration)
    y_pred = (y_pred_proba > 0.5).astype(int)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Save results
    results = {
        'accuracy': accuracy,
        'f1_score': f1,
        'precision': precision,
        'recall': recall,
        'auc': auc,
        'confusion_matrix': cm.tolist(),
        'best_params': best_params,
        'feature_importance': dict(zip(X_train.columns, final_model.feature_importance()))
    }
    
    return final_model, results, y_pred, y_pred_proba

def create_optimization_visualizations(study, output_dir):
    """Create Optuna optimization visualizations"""
    print("\nCreating optimization visualizations...")
    
    # 1. Optimization history
    fig = plot_optimization_history(study)
    fig.write_html(os.path.join(output_dir, 'optimization_history.html'))
    
    # 2. Parameter importances
    fig = plot_param_importances(study)
    fig.write_html(os.path.join(output_dir, 'parameter_importances.html'))
    
    # 3. Parallel coordinate plot
    fig = plot_parallel_coordinate(study)
    fig.write_html(os.path.join(output_dir, 'parallel_coordinate.html'))
    
    # 4. Contour plots for top parameters
    top_params = optuna.importance.get_param_importances(study, target=lambda t: t.value)
    if len(top_params) >= 2:
        top_param_names = list(top_params.keys())[:2]
        fig = plot_contour(study, params=top_param_names)
        fig.write_html(os.path.join(output_dir, 'contour_plot.html'))
    
    # 5. Slice plots for top parameters
    for param_name in list(top_params.keys())[:5]:
        fig = plot_slice(study, params=[param_name])
        fig.write_html(os.path.join(output_dir, f'slice_plot_{param_name}.html'))

def create_final_model_visualizations(results, y_test, y_pred, y_pred_proba, output_dir):
    """Create final model visualizations"""
    print("\nCreating final model visualizations...")
    
    # 1. Confusion Matrix
    plt.figure(figsize=(8, 6))
    cm = np.array(results['confusion_matrix'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Normal', 'Attack'], 
                yticklabels=['Normal', 'Attack'])
    plt.title('Final Model Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Feature Importance
    plt.figure(figsize=(12, 8))
    feature_importance = results['feature_importance']
    sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:20]
    
    feature_names, importance_values = zip(*sorted_features)
    plt.barh(range(len(feature_names)), importance_values, color='skyblue', alpha=0.7)
    plt.yticks(range(len(feature_names)), feature_names)
    plt.title('Top 20 Feature Importances')
    plt.xlabel('Importance')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'feature_importance.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. ROC Curve
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='blue', linewidth=2, label=f'ROC Curve (AUC = {results["auc"]:.3f})')
    plt.plot([0, 1], [0, 1], color='red', linestyle='--', alpha=0.7)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'roc_curve.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Metrics Summary
    plt.figure(figsize=(10, 6))
    metrics = ['Accuracy', 'F1 Score', 'Precision', 'Recall', 'AUC']
    values = [results['accuracy'], results['f1_score'], results['precision'], results['recall'], results['auc']]
    
    plt.bar(metrics, values, color=['skyblue', 'lightgreen', 'orange', 'lightcoral', 'plum'], alpha=0.7)
    plt.title('Model Performance Metrics')
    plt.ylabel('Score')
    plt.ylim(0, 1)
    
    # Add value labels on bars
    for i, v in enumerate(values):
        plt.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'performance_metrics.png'), dpi=300, bbox_inches='tight')
    plt.close()

def save_final_model_and_results(final_model, results, study, output_dir):
    """Save final model and all results"""
    print("\nSaving final model and results...")
    
    # Save model
    model_path = os.path.join(output_dir, 'lightgbm_optimized_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(final_model, f)
    
    # Save results
    results_path = os.path.join(output_dir, 'final_model_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    # Save study
    study_path = os.path.join(output_dir, 'optuna_study.pkl')
    with open(study_path, 'wb') as f:
        pickle.dump(study, f)
    
    # Save best parameters
    best_params_path = os.path.join(output_dir, 'best_parameters.json')
    with open(best_params_path, 'w') as f:
        json.dump(study.best_trial.params, f, indent=2)
    
    print(f"Model saved to: {model_path}")
    print(f"Results saved to: {results_path}")
    print(f"Study saved to: {study_path}")
    print(f"Best parameters saved to: {best_params_path}")

def main():
    """Main function to run the complete optimization pipeline"""
    print("NGIDS-DS LightGBM Hyperparameter Optimization")
    print("=" * 60)
    
    # Create directories
    create_final_model_directory()
    
    # Load and preprocess data
    X, y = load_and_preprocess_data()
    
    # Sample data for faster optimization
    X_sampled, y_sampled = sample_data(X, y)
    
    # Create train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_sampled, y_sampled, test_size=0.2, random_state=RANDOM_STATE, stratify=y_sampled
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    print(f"Training set attack rate: {y_train.mean():.3f}")
    print(f"Test set attack rate: {y_test.mean():.3f}")
    
    # Run optimization
    study = optimize_hyperparameters(X_train, y_train)
    
    # Train final model
    final_model, results, y_pred, y_pred_proba = train_final_model(study, X_train, y_train, X_test, y_test)
    
    # Create visualizations
    create_optimization_visualizations(study, f"{FINAL_MODEL_DIR}/visualizations")
    create_final_model_visualizations(results, y_test, y_pred, y_pred_proba, f"{FINAL_MODEL_DIR}/visualizations")
    
    # Save everything
    save_final_model_and_results(final_model, results, study, FINAL_MODEL_DIR)
    
    # Print final results
    print("\n" + "=" * 60)
    print("OPTIMIZATION RESULTS")
    print("=" * 60)
    print(f"Best F1 Score: {results['f1_score']:.4f}")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall: {results['recall']:.4f}")
    print(f"AUC: {results['auc']:.4f}")
    print(f"Best parameters: {study.best_trial.params}")
    print(f"\nResults saved to: {FINAL_MODEL_DIR}")

if __name__ == "__main__":
    main()
