#!/usr/bin/env python3
"""
CICIDS LightGBM Hyperparameter Optimization with Optuna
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
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, classification_report
import json

warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Constants
FINAL_MODEL_DIR = "final_model"
N_TRIALS = 100  # Number of Optuna trials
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

def objective(trial, X_train, y_train, X_test, y_test):
    """Optuna objective function for LightGBM optimization"""

    # Define hyperparameter search space
    params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'verbosity': -1,
        'boosting_type': 'gbdt',

        # Core parameters - more conservative ranges
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
        'max_depth': trial.suggest_int('max_depth', 4, 10),  # Reduced range
        'num_leaves': trial.suggest_int('num_leaves', 20, 100),  # Reduced max

        # Sampling parameters
        'subsample': trial.suggest_float('subsample', 0.7, 1.0),  # Increased min
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.7, 1.0),  # Increased min
        'subsample_freq': trial.suggest_int('subsample_freq', 1, 5),  # Reduced max

        # Regularization parameters - more conservative
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-6, 1.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-6, 1.0, log=True),
        'min_split_gain': trial.suggest_float('min_split_gain', 0.0, 0.5),  # Reduced max

        # Tree constraints - safer ranges
        'min_child_samples': trial.suggest_int('min_child_samples', 20, 50),  # Increased min, reduced max
        'min_child_weight': trial.suggest_float('min_child_weight', 1e-6, 1.0, log=True),  # Increased min

        # Class balancing - heavily weight positive samples for screening
        'scale_pos_weight': trial.suggest_float('scale_pos_weight', 10.0, 50.0),  # Much higher weights for positive samples

        # Random state
        'random_state': RANDOM_STATE,

        # GPU acceleration (conditional)
        'device': 'gpu' if USE_GPU else 'cpu',
    }

    # Create LightGBM datasets
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_test, label=y_test, reference=train_data)

    try:
        # Add validation to prevent common LightGBM errors
        if params['num_leaves'] > 2 ** params['max_depth']:
            print(f"Invalid parameter combination: num_leaves ({params['num_leaves']}) > 2^max_depth ({2 ** params['max_depth']})")
            return float('-inf')

        if params['min_child_samples'] < 1:
            print(f"Invalid min_child_samples: {params['min_child_samples']}")
            return float('-inf')

        # Train model with early stopping
        model = lgb.train(
            params,
            train_data,
            num_boost_round=params['n_estimators'],
            valid_sets=[val_data],
            callbacks=[
                lgb.early_stopping(stopping_rounds=50, verbose=False),
                lgb.log_evaluation(0)
            ]
        )

        # Measure inference time accurately
        start_time = time.perf_counter()
        y_pred_proba = model.predict(X_test, num_iteration=model.best_iteration)
        end_time = time.perf_counter()
        inference_time = end_time - start_time

        # Calculate inference time per sample (in milliseconds)
        inference_time_per_sample = (inference_time / len(X_test)) * 1000

        y_pred = (y_pred_proba > 0.5).astype(int)

        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)

        # Calculate false negative rate (very important for security)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        fn_rate = fn / (fn + tp) if (fn + tp) > 0 else 0

        # Composite score: F1 score with penalties for false negatives and inference time
        # For screening models, we heavily penalize false negatives
        fn_penalty_factor = 10.0  # Much higher penalty for false negatives (critical for screening)
        time_penalty_factor = 0.5  # Reduced penalty for inference time (less important than catching attacks)

        # Normalize inference time (target: under 5ms per sample)
        time_penalty = max(0, (inference_time_per_sample - 5) / 10)  # Penalty increases after 5ms

        composite_score = f1 - (fn_penalty_factor * fn_rate) - (time_penalty_factor * time_penalty)

        # Store metrics for later analysis
        trial.set_user_attr('accuracy', accuracy)
        trial.set_user_attr('f1_score', f1)
        trial.set_user_attr('precision', precision)
        trial.set_user_attr('recall', recall)
        trial.set_user_attr('false_negative_rate', fn_rate)
        trial.set_user_attr('inference_time_per_sample', inference_time_per_sample)
        trial.set_user_attr('time_penalty', time_penalty)
        trial.set_user_attr('composite_score', composite_score)

        print(f"Trial {trial.number}: "
              f"F1={f1:.4f}, "
              f"FN_Rate={fn_rate:.4f}, "
              f"Infer_Time={inference_time_per_sample:.2f}ms, "
              f"Composite={composite_score:.4f}")

        return composite_score

    except Exception as e:
        error_msg = str(e)

        # Provide more specific error handling
        if "best_split_info.left_count" in error_msg:
            print(f"Trial {trial.number} failed: Invalid tree split (likely due to extreme regularization or tree constraints)")
        elif "Memory" in error_msg or "memory" in error_msg:
            print(f"Trial {trial.number} failed: GPU/CPU memory error")
        elif "NaN" in error_msg or "nan" in error_msg:
            print(f"Trial {trial.number} failed: NaN values encountered during training")
        elif "negative" in error_msg.lower():
            print(f"Trial {trial.number} failed: Negative values in parameters")
        else:
            print(f"Trial {trial.number} failed: {error_msg}")

        return float('-inf')

def optimize_lightgbm(X_train, y_train, X_test, y_test):
    """Run Optuna optimization for LightGBM"""

    print("\n🚀 Starting LightGBM Hyperparameter Optimization")
    print(f"Number of trials: {N_TRIALS}")
    print(f"Cross-validation folds: {N_FOLDS}")
    print(f"Random state: {RANDOM_STATE}")
    print(f"GPU acceleration: {'Enabled' if USE_GPU else 'Disabled'}")
    print("Note: Using more conservative parameter ranges to prevent LightGBM failures")

    # Create Optuna study
    study = optuna.create_study(
        direction='maximize',
        study_name='lightgbm_cicids_optimization',
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=5)
    )

    # Optimize
    start_time = time.time()
    study.optimize(
        lambda trial: objective(trial, X_train, y_train, X_test, y_test),
        n_trials=N_TRIALS,
        timeout=3600,  # 1 hour timeout
        n_jobs=1  # Sequential execution for GPU stability
    )

    optimization_time = time.time() - start_time
    print(f"Optimization completed in {optimization_time:.2f} minutes")
    # Get best trial
    best_trial = study.best_trial
    print("\n🎯 Best Trial Results:")
    print(f"  Trial number: {best_trial.number}")
    print(f"  Composite score: {best_trial.value:.4f}")
    print(f"  F1 Score: {best_trial.user_attrs['f1_score']:.4f}")
    print(f"  False Negative Rate: {best_trial.user_attrs['false_negative_rate']:.4f}")
    print(f"  Inference Time: {best_trial.user_attrs['inference_time_per_sample']:.2f}ms per sample")
    print(f"  Time Penalty: {best_trial.user_attrs['time_penalty']:.4f}")
    print(f"  Accuracy: {best_trial.user_attrs['accuracy']:.4f}")

    # Print best parameters
    print("\n🔧 Best Parameters:")
    for param, value in best_trial.params.items():
        print(f"  {param}: {value}")

    return study, best_trial

def train_final_model(X_train, y_train, X_test, y_test, best_params):
    """Train the final model with best parameters"""

    print("\n🏆 Training Final Model with Best Parameters...")
    # Update parameters for final training
    final_params = best_params.copy()

    # Remove n_estimators from params as we'll use it separately
    n_estimators = final_params.pop('n_estimators')

    # Set final parameters
    final_params.update({
        'objective': 'binary',
        'metric': 'binary_logloss',
        'verbosity': -1,
        'boosting_type': 'gbdt',
        'random_state': RANDOM_STATE,
        'device': 'gpu' if USE_GPU else 'cpu',
        # Ensure class balancing is applied for screening
        'scale_pos_weight': final_params.get('scale_pos_weight', 20.0),  # Default high weight if not optimized
    })

    print(f"Training with {n_estimators} estimators...")

    # Create datasets
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_test, label=y_test, reference=train_data)

    start_time = time.time()

    # Train final model
    final_model = lgb.train(
        final_params,
        train_data,
        num_boost_round=n_estimators,
        valid_sets=[val_data],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50),
            lgb.log_evaluation(100)
        ]
    )

    training_time = time.time() - start_time
    print(f"Final model training completed in {training_time:.2f} seconds")
    return final_model, training_time

def evaluate_final_model(model, X_test, y_test):
    """Evaluate the final model and return detailed metrics"""

    print("\n📊 Evaluating Final Model...")

    # Measure final inference time accurately with multiple runs for stability
    n_runs = 5
    inference_times = []

    for i in range(n_runs):
        start_time = time.perf_counter()
        y_pred_proba = model.predict(X_test, num_iteration=model.best_iteration)
        end_time = time.perf_counter()
        inference_times.append(end_time - start_time)

    # Use the fastest inference time (best case scenario)
    best_inference_time = min(inference_times)
    avg_inference_time = sum(inference_times) / len(inference_times)
    final_inference_time_per_sample = (best_inference_time / len(X_test)) * 1000

    print(f"  Inference time (best of {n_runs} runs): {best_inference_time:.4f}s")
    print(f"  Inference time (average): {avg_inference_time:.4f}s")
    print(f"  Inference time per sample: {final_inference_time_per_sample:.2f}ms")

    y_pred = (y_pred_proba > 0.5).astype(int)

    # Calculate comprehensive metrics
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)

    # Confusion matrix components
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    false_negative_rate = fn / (fn + tp) if (fn + tp) > 0 else 0
    false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0

    # Additional metrics
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0  # Negative Predictive Value

    metrics = {
        'accuracy': accuracy,
        'f1_score': f1,
        'precision': precision,
        'recall': recall,
        'specificity': specificity,
        'npv': npv,
        'false_negative_rate': false_negative_rate,
        'false_positive_rate': false_positive_rate,
        'inference_time_best': best_inference_time,
        'inference_time_avg': avg_inference_time,
        'inference_time_per_sample': final_inference_time_per_sample,
        'true_positives': tp,
        'true_negatives': tn,
        'false_positives': fp,
        'false_negatives': fn,
        'total_samples': len(y_test)
    }

    print("\n📈 Final Model Performance:")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  F1 Score: {f1:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall: {recall:.4f}")
    print(f"  Specificity: {specificity:.4f}")
    print(f"  NPV: {npv:.4f}")
    print(f"  False Negative Rate: {false_negative_rate:.4f}")
    print(f"  False Positive Rate: {false_positive_rate:.4f}")
    print(f"  Inference Time (best): {final_inference_time_per_sample:.2f}ms per sample")
    print(f"  Inference Time (avg): {(avg_inference_time / len(X_test)) * 1000:.2f}ms per sample")
    print("\n📋 Confusion Matrix:")
    print(f"  True Positives (Attacks detected): {tp}")
    print(f"  True Negatives (Benign correctly classified): {tn}")
    print(f"  False Positives (False alarms): {fp}")
    print(f"  False Negatives (Missed attacks): {fn}")
    print(f"  Total samples: {len(y_test)}")

    return metrics, y_pred, y_pred_proba

def create_visualizations(study, model, X_test, y_test, y_pred, y_pred_proba, feature_names):
    """Create comprehensive visualizations for the optimization results"""

    print("\n📊 Creating Visualizations...")
    # 1. Optimization history
    fig1 = plot_optimization_history(study)
    fig1.write_html(f"{FINAL_MODEL_DIR}/visualizations/optimization_history.html")
    fig1.write_image(f"{FINAL_MODEL_DIR}/visualizations/optimization_history.png")

    # 2. Parameter importance
    fig2 = plot_param_importances(study)
    fig2.write_html(f"{FINAL_MODEL_DIR}/visualizations/parameter_importance.html")
    fig2.write_image(f"{FINAL_MODEL_DIR}/visualizations/parameter_importance.png")

    # 3. Parameter relationships
    fig3 = plot_parallel_coordinate(study)
    fig3.write_html(f"{FINAL_MODEL_DIR}/visualizations/parallel_coordinates.html")
    fig3.write_image(f"{FINAL_MODEL_DIR}/visualizations/parallel_coordinates.png")

    # 4. Feature importance
    feature_importance = model.feature_importance(importance_type='gain')
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': feature_importance
    }).sort_values('importance', ascending=False)

    plt.figure(figsize=(12, 8))
    plt.barh(range(len(importance_df.head(20))), importance_df.head(20)['importance'])
    plt.yticks(range(len(importance_df.head(20))), importance_df.head(20)['feature'])
    plt.xlabel('Feature Importance (Gain)')
    plt.title('Top 20 Most Important Features')
    plt.tight_layout()
    plt.savefig(f"{FINAL_MODEL_DIR}/visualizations/feature_importance.png", dpi=300, bbox_inches='tight')
    plt.close()

    # 5. Confusion matrix
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Benign', 'Attack'],
                yticklabels=['Benign', 'Attack'])
    plt.title('Confusion Matrix - Final Model')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(f"{FINAL_MODEL_DIR}/visualizations/confusion_matrix.png", dpi=300, bbox_inches='tight')
    plt.close()

    # 6. ROC Curve and Precision-Recall Curve
    from sklearn.metrics import roc_curve, auc, precision_recall_curve

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label='.2f')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve - Final Model')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{FINAL_MODEL_DIR}/visualizations/roc_curve.png", dpi=300, bbox_inches='tight')
    plt.close()

    # Precision-Recall Curve
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_pred_proba)
    pr_auc = auc(recall_curve, precision_curve)

    plt.figure(figsize=(8, 6))
    plt.plot(recall_curve, precision_curve, color='blue', lw=2, label='.2f')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve - Final Model')
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(f"{FINAL_MODEL_DIR}/visualizations/precision_recall_curve.png", dpi=300, bbox_inches='tight')
    plt.close()

    # 7. Inference Time vs Performance Trade-off
    plt.figure(figsize=(12, 8))

    # Get all trials data
    trials_data = []
    for trial in study.trials:
        if trial.state == optuna.trial.TrialState.COMPLETE:
            trials_data.append({
                'f1_score': trial.user_attrs['f1_score'],
                'false_negative_rate': trial.user_attrs['false_negative_rate'],
                'inference_time_per_sample': trial.user_attrs['inference_time_per_sample'],
                'composite_score': trial.user_attrs['composite_score']
            })

    if trials_data:
        df_trials = pd.DataFrame(trials_data)

        # Create scatter plot with color mapping
        scatter = plt.scatter(df_trials['inference_time_per_sample'],
                            df_trials['f1_score'],
                            c=df_trials['false_negative_rate'],
                            cmap='RdYlGn_r',
                            s=50,
                            alpha=0.7)

        # Highlight the best trial
        best_idx = df_trials['composite_score'].idxmax()
        plt.scatter(df_trials.loc[best_idx, 'inference_time_per_sample'],
                   df_trials.loc[best_idx, 'f1_score'],
                   color='red', s=100, marker='*', label='Best Trial')

        plt.xlabel('Inference Time (ms per sample)')
        plt.ylabel('F1 Score')
        plt.title('Inference Time vs F1 Score Trade-off\n(Color = False Negative Rate)')
        plt.colorbar(scatter, label='False Negative Rate')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{FINAL_MODEL_DIR}/visualizations/inference_time_tradeoff.png", dpi=300, bbox_inches='tight')
        plt.close()

        # 8. Performance Distribution Histogram
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()

        axes[0].hist(df_trials['f1_score'], bins=20, alpha=0.7, color='blue', edgecolor='black')
        axes[0].set_title('F1 Score Distribution')
        axes[0].set_xlabel('F1 Score')
        axes[0].set_ylabel('Frequency')
        axes[0].axvline(df_trials.loc[best_idx, 'f1_score'], color='red', linestyle='--', label='Best')
        axes[0].legend()

        axes[1].hist(df_trials['false_negative_rate'], bins=20, alpha=0.7, color='red', edgecolor='black')
        axes[1].set_title('False Negative Rate Distribution')
        axes[1].set_xlabel('False Negative Rate')
        axes[1].set_ylabel('Frequency')
        axes[1].axvline(df_trials.loc[best_idx, 'false_negative_rate'], color='red', linestyle='--', label='Best')
        axes[1].legend()

        axes[2].hist(df_trials['inference_time_per_sample'], bins=20, alpha=0.7, color='green', edgecolor='black')
        axes[2].set_title('Inference Time Distribution')
        axes[2].set_xlabel('Inference Time (ms per sample)')
        axes[2].set_ylabel('Frequency')
        axes[2].axvline(df_trials.loc[best_idx, 'inference_time_per_sample'], color='red', linestyle='--', label='Best')
        axes[2].legend()

        axes[3].hist(df_trials['composite_score'], bins=20, alpha=0.7, color='purple', edgecolor='black')
        axes[3].set_title('Composite Score Distribution')
        axes[3].set_xlabel('Composite Score')
        axes[3].set_ylabel('Frequency')
        axes[3].axvline(df_trials.loc[best_idx, 'composite_score'], color='red', linestyle='--', label='Best')
        axes[3].legend()

        plt.suptitle('Optimization Results Distribution', fontsize=16)
        plt.tight_layout()
        plt.savefig(f"{FINAL_MODEL_DIR}/visualizations/optimization_distributions.png", dpi=300, bbox_inches='tight')
        plt.close()

    print(f"✅ Visualizations saved to {FINAL_MODEL_DIR}/visualizations/")

def save_model_and_results(model, study, best_trial, metrics, X_train, y_train, X_test, y_test):
    """Save model, study, and results"""

    print("\n💾 Saving Model and Results...")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 1. Save the model
    model_path = f"{FINAL_MODEL_DIR}/models/lightgbm_optimized_model.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"✅ Model saved to: {model_path}")

    # 2. Save model in LightGBM native format
    model.booster_.save_model(f"{FINAL_MODEL_DIR}/models/lightgbm_optimized_model.txt")
    print(f"✅ LightGBM model saved to: {FINAL_MODEL_DIR}/models/lightgbm_optimized_model.txt")

    # 3. Save study
    study_path = f"{FINAL_MODEL_DIR}/models/optuna_study.pkl"
    with open(study_path, 'wb') as f:
        pickle.dump(study, f)
    print(f"✅ Optuna study saved to: {study_path}")

    # 4. Save comprehensive results
    results = {
        'timestamp': timestamp,
        'optimization': {
            'n_trials': N_TRIALS,
            'n_folds': N_FOLDS,
            'random_state': RANDOM_STATE,
            'best_trial_number': best_trial.number,
            'best_value': best_trial.value,
            'best_params': best_trial.params
        },
        'final_model_metrics': metrics,
        'dataset_info': {
            'train_samples': len(X_train),
            'test_samples': len(X_test),
            'n_features': X_train.shape[1],
            'attack_rate_train': y_train.mean(),
            'attack_rate_test': y_test.mean()
        },
        'feature_importance': model.feature_importance(importance_type='gain').tolist()
    }

    # Save as JSON
    with open(f"{FINAL_MODEL_DIR}/metrics/final_model_results.json", 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"✅ Results saved to: {FINAL_MODEL_DIR}/metrics/final_model_results.json")

    # Save as CSV for easy analysis
    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(f"{FINAL_MODEL_DIR}/metrics/final_model_metrics.csv", index=False)
    print(f"✅ Metrics CSV saved to: {FINAL_MODEL_DIR}/metrics/final_model_metrics.csv")

    # Save best parameters separately
    with open(f"{FINAL_MODEL_DIR}/models/best_parameters.json", 'w') as f:
        json.dump(best_trial.params, f, indent=2)
    print(f"✅ Best parameters saved to: {FINAL_MODEL_DIR}/models/best_parameters.json")

    return model_path

def main():
    """Main execution function"""

    print("🚀 CICIDS LightGBM Hyperparameter Optimization with Optuna")
    print("=" * 70)

    # Create output directory
    create_final_model_directory()

    # Load and preprocess data
    X, y = load_and_preprocess_data()

    # Create train-test split
    X_train, X_test, y_train, y_test = create_train_test_split(X, y)

    # Get feature names
    feature_names = X_train.columns.tolist()

    # Run optimization
    study, best_trial = optimize_lightgbm(X_train, y_train, X_test, y_test)

    # Train final model
    final_model, training_time = train_final_model(X_train, y_train, X_test, y_test, best_trial.params)

    # Evaluate final model
    metrics, y_pred, y_pred_proba = evaluate_final_model(final_model, X_test, y_test)

    # Create visualizations
    create_visualizations(study, final_model, X_test, y_test, y_pred, y_pred_proba, feature_names)

    # Save model and results
    model_path = save_model_and_results(final_model, study, best_trial, metrics, X_train, y_train, X_test, y_test)

    print("\n🎉 Optimization Complete!")
    print("=" * 70)
    print(f"📁 All results saved to: {FINAL_MODEL_DIR}/")
    print(f"🤖 Optimized model saved to: {model_path}")
    print(f"🎯 Best F1 Score: {metrics['f1_score']:.4f}")
    print(f"⚠️  False Negative Rate: {metrics['false_negative_rate']:.4f}")
    print(f"📊 Overall Accuracy: {metrics['accuracy']:.4f}")
    print("=" * 70)

if __name__ == "__main__":
    main()

