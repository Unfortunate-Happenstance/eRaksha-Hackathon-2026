#!/usr/bin/env python3
"""
NGIDS-DS Model Training Script - Enhanced Version
Trains and evaluates multiple baseline models for host-based intrusion detection
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import os
import sys
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import PassiveAggressiveClassifier, SGDClassifier
from sklearn.naive_bayes import GaussianNB, BernoulliNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
import catboost as cb
import xgboost as xgb
import lightgbm as lgb
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_and_preprocess_data():
    """Load processed data and prepare for training"""
    print("Loading and preprocessing data...")
    
    df = pd.read_csv('eda_output/processed_ngidsds_data.csv')
    print(f"Loaded {len(df)} samples with {len(df.columns)} features")
    
    # Drop file features as requested
    df = df.drop(['source_file'], axis=1)
    print(f"After dropping file features: {len(df.columns)} features")
    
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
        from sklearn.preprocessing import LabelEncoder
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

def train_baseline_models(X_train, y_train, X_test, y_test):
    """Train and evaluate baseline models"""
    print("\nTraining baseline models...")
    
    models = {
        'PassiveAggressive': PassiveAggressiveClassifier(random_state=42, max_iter=1000),
        'SGD': SGDClassifier(random_state=42, max_iter=1000),
        'GaussianNB': GaussianNB(),
        'BernoulliNB': BernoulliNB(),
        'DecisionTree': DecisionTreeClassifier(random_state=42, max_depth=10),
        'RandomForest': RandomForestClassifier(random_state=42, n_estimators=100, max_depth=10),
        'ExtraTrees': ExtraTreesClassifier(random_state=42, n_estimators=100, max_depth=10)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        start_time = time.time()
        
        try:
            model.fit(X_train, y_train)
            train_time = time.time() - start_time
            
            # Predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Metrics
            accuracy = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            auc = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else None
            
            results[name] = {
                'accuracy': accuracy,
                'f1_score': f1,
                'auc': auc,
                'train_time': train_time,
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            
            print(f"  Accuracy: {accuracy:.4f}")
            print(f"  F1 Score: {f1:.4f}")
            print(f"  AUC: {auc:.4f}" if auc else "  AUC: N/A")
            print(f"  Training time: {train_time:.2f}s")
            
        except Exception as e:
            print(f"  Error training {name}: {e}")
            results[name] = None
    
    return results

def train_boosting_models(X_train, y_train, X_test, y_test):
    """Train and evaluate boosting models"""
    print("\nTraining boosting models...")
    
    models = {
        'XGBoost': xgb.XGBClassifier(
            random_state=42, 
            n_estimators=100, 
            max_depth=6, 
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric='logloss'
        ),
        'LightGBM': lgb.LGBMClassifier(
            random_state=42,
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            verbose=-1
        ),
        'CatBoost': cb.CatBoostClassifier(
            iterations=100,
            depth=6,
            learning_rate=0.1,
            random_seed=42,
            verbose=False
        )
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        start_time = time.time()
        
        try:
            model.fit(X_train, y_train)
            train_time = time.time() - start_time
            
            # Predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Metrics
            accuracy = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            auc = roc_auc_score(y_test, y_pred_proba)
            
            results[name] = {
                'accuracy': accuracy,
                'f1_score': f1,
                'auc': auc,
                'train_time': train_time,
                'predictions': y_pred,
                'probabilities': y_pred_proba,
                'model': model
            }
            
            print(f"  Accuracy: {accuracy:.4f}")
            print(f"  F1 Score: {f1:.4f}")
            print(f"  AUC: {auc:.4f}")
            print(f"  Training time: {train_time:.2f}s")
            
        except Exception as e:
            print(f"  Error training {name}: {e}")
            results[name] = None
    
    return results

def create_visualizations(results, output_dir, X_train, y_test):
    """Create comprehensive visualizations of model results"""
    print("\nCreating visualizations...")
    
    # Filter out None results
    valid_results = {k: v for k, v in results.items() if v is not None}
    
    if not valid_results:
        print("No valid results to visualize!")
        return
    
    # 1. Model Performance Comparison
    plt.figure(figsize=(15, 10))
    
    # Accuracy comparison
    plt.subplot(2, 3, 1)
    accuracies = [valid_results[name]['accuracy'] for name in valid_results.keys()]
    plt.bar(range(len(valid_results)), accuracies, color='skyblue', alpha=0.7)
    plt.title('Model Accuracy Comparison')
    plt.xlabel('Models')
    plt.ylabel('Accuracy')
    plt.xticks(range(len(valid_results)), list(valid_results.keys()), rotation=45)
    
    # F1 Score comparison
    plt.subplot(2, 3, 2)
    f1_scores = [valid_results[name]['f1_score'] for name in valid_results.keys()]
    plt.bar(range(len(valid_results)), f1_scores, color='lightgreen', alpha=0.7)
    plt.title('Model F1 Score Comparison')
    plt.xlabel('Models')
    plt.ylabel('F1 Score')
    plt.xticks(range(len(valid_results)), list(valid_results.keys()), rotation=45)
    
    # AUC comparison
    plt.subplot(2, 3, 3)
    auc_scores = [valid_results[name]['auc'] for name in valid_results.keys() if valid_results[name]['auc'] is not None]
    auc_names = [name for name in valid_results.keys() if valid_results[name]['auc'] is not None]
    if auc_scores:
        plt.bar(range(len(auc_scores)), auc_scores, color='orange', alpha=0.7)
        plt.title('Model AUC Comparison')
        plt.xlabel('Models')
        plt.ylabel('AUC')
        plt.xticks(range(len(auc_scores)), auc_names, rotation=45)
    
    # Training time comparison
    plt.subplot(2, 3, 4)
    train_times = [valid_results[name]['train_time'] for name in valid_results.keys()]
    plt.bar(range(len(valid_results)), train_times, color='lightcoral', alpha=0.7)
    plt.title('Model Training Time Comparison')
    plt.xlabel('Models')
    plt.ylabel('Training Time (seconds)')
    plt.xticks(range(len(valid_results)), list(valid_results.keys()), rotation=45)
    
    # Best model confusion matrix
    plt.subplot(2, 3, 5)
    best_model_name = max(valid_results.keys(), key=lambda x: valid_results[x]['f1_score'])
    best_model_results = valid_results[best_model_name]
    cm = confusion_matrix(y_test, best_model_results['predictions'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Normal', 'Attack'], 
                yticklabels=['Normal', 'Attack'])
    plt.title(f'Confusion Matrix - {best_model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    # Feature importance (for tree-based models)
    plt.subplot(2, 3, 6)
    tree_models = ['XGBoost', 'LightGBM', 'CatBoost', 'RandomForest', 'ExtraTrees', 'DecisionTree']
    for model_name in tree_models:
        if (model_name in valid_results and 
            'model' in valid_results[model_name] and 
            hasattr(valid_results[model_name]['model'], 'feature_importances_')):
            importances = valid_results[model_name]['model'].feature_importances_
            feature_names = X_train.columns
            top_features_idx = np.argsort(importances)[-10:]  # Top 10 features
            plt.barh(range(len(top_features_idx)), importances[top_features_idx], 
                    label=model_name, alpha=0.7)
            plt.yticks(range(len(top_features_idx)), [feature_names[i] for i in top_features_idx])
            plt.title('Top 10 Feature Importances')
            plt.xlabel('Importance')
            break
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'model_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Detailed results table
    results_data = []
    for name in valid_results.keys():
        results_data.append({
            'Model': name,
            'Accuracy': valid_results[name]['accuracy'],
            'F1_Score': valid_results[name]['f1_score'],
            'AUC': valid_results[name]['auc'] if valid_results[name]['auc'] is not None else 'N/A',
            'Training_Time': valid_results[name]['train_time']
        })
    
    results_df = pd.DataFrame(results_data)
    
    results_df.to_csv(os.path.join(output_dir, 'model_results.csv'), index=False)
    
    # 3. Save best model
    best_model_name = max(valid_results.keys(), key=lambda x: valid_results[x]['f1_score'])
    
    # Safety check for model key
    if 'model' not in valid_results[best_model_name]:
        print(f"Warning: No model found for {best_model_name}")
        return
    
    best_model = valid_results[best_model_name]['model']
    
    import pickle
    with open(os.path.join(output_dir, f'best_model_{best_model_name.lower()}.pkl'), 'wb') as f:
        pickle.dump(best_model, f)
    
    print(f"Best model ({best_model_name}) saved!")
    print(f"Best F1 Score: {valid_results[best_model_name]['f1_score']:.4f}")

def main():
    """Main function to run the complete training pipeline"""
    print("NGIDS-DS Model Training")
    print("=" * 50)
    
    # Set output directory
    output_dir = "model_training_output"
    os.makedirs(output_dir, exist_ok=True)
    
    # Load and preprocess data
    X, y = load_and_preprocess_data()
    
    # Create train-test split
    X_train, X_test, y_train, y_test = create_train_test_split(X, y)
    
    # Sample data for faster training
    X_train_sampled, y_train_sampled = sample_data(X_train, y_train)
    
    # Train baseline models
    baseline_results = train_baseline_models(X_train_sampled, y_train_sampled, X_test, y_test)
    
    # Train boosting models
    boosting_results = train_boosting_models(X_train_sampled, y_train_sampled, X_test, y_test)
    
    # Combine results
    all_results = {**baseline_results, **boosting_results}
    
    # Create visualizations
    create_visualizations(all_results, output_dir, X_train_sampled, y_test)
    
    # Print summary
    print("\n" + "=" * 50)
    print("TRAINING SUMMARY")
    print("=" * 50)
    
    valid_results = {k: v for k, v in all_results.items() if v is not None}
    
    if valid_results:
        best_model = max(valid_results.keys(), key=lambda x: valid_results[x]['f1_score'])
        print(f"Best Model: {best_model}")
        print(f"Best F1 Score: {valid_results[best_model]['f1_score']:.4f}")
        print(f"Best Accuracy: {valid_results[best_model]['accuracy']:.4f}")
        if valid_results[best_model]['auc']:
            print(f"Best AUC: {valid_results[best_model]['auc']:.4f}")
        
        print(f"\nAll Results:")
        for name, results in valid_results.items():
            print(f"{name}: F1={results['f1_score']:.4f}, Acc={results['accuracy']:.4f}, Time={results['train_time']:.2f}s")
    
    print(f"\nResults saved to: {output_dir}")

if __name__ == "__main__":
    main()
