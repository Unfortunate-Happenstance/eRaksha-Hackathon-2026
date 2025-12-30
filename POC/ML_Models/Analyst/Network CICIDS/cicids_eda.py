#!/usr/bin/env python3
"""
CICIDS Dataset EDA Script
Merges multiple CSV files, adds time-based features, and performs comprehensive EDA
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import re
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def extract_time_info(filename):
    """Extract day of week and time period from filename"""
    filename = filename.lower()
    
    # Day mapping
    day_mapping = {
        'monday': 'Monday',
        'tuesday': 'Tuesday', 
        'wednesday': 'Wednesday',
        'thursday': 'Thursday',
        'friday': 'Friday'
    }
    
    # Time period mapping
    time_mapping = {
        'morning': 'Morning',
        'afternoon': 'Afternoon',
        'workinghours': 'Working Hours'
    }
    
    day = None
    time_period = None
    
    for day_key, day_value in day_mapping.items():
        if day_key in filename:
            day = day_value
            break
    
    for time_key, time_value in time_mapping.items():
        if time_key in filename:
            time_period = time_value
            break
    
    return day, time_period

def load_and_merge_csvs(cicids_dir):
    """Load and merge all CICIDS CSV files with time information"""
    print("Loading and merging CICIDS CSV files...")
    
    all_data = []
    
    for filename in os.listdir(cicids_dir):
        if filename.endswith('.csv'):
            filepath = os.path.join(cicids_dir, filename)
            print(f"Processing: {filename}")
            
            # Extract time info from filename
            day, time_period = extract_time_info(filename)
            
            # Load CSV
            try:
                df = pd.read_csv(filepath)
                print(f"  Loaded {len(df)} rows")
                
                # Add time-based features
                df['day_of_week'] = day
                df['time_period'] = time_period
                df['source_file'] = filename
                
                all_data.append(df)
                
            except Exception as e:
                print(f"  Error loading {filename}: {e}")
    
    # Merge all dataframes
    if all_data:
        merged_df = pd.concat(all_data, ignore_index=True)
        print(f"\nTotal merged data: {len(merged_df)} rows")
        return merged_df
    else:
        print("No data loaded!")
        return None

def convert_to_binary_classification(df):
    """Convert multi-class labels to binary (benign/attack)"""
    print("\nConverting to binary classification...")
    
    # Find the label column (handle leading spaces)
    label_col = None
    for col in df.columns:
        if 'Label' in col:
            label_col = col
            break
    
    if label_col is None:
        print("Error: Label column not found!")
        print("Available columns:", list(df.columns))
        return df
    
    print(f"Using label column: '{label_col}'")
    
    # Create binary label
    df['binary_label'] = df[label_col].apply(lambda x: 'attack' if x != 'BENIGN' else 'benign')
    
    # Create multi-class labels for Analyst model
    df['multi_class_label'] = df[label_col].apply(lambda x: x if x != 'BENIGN' else 'normal')
    
    # Create is_attack flag
    df['is_attack'] = df['binary_label'].apply(lambda x: 1 if x == 'attack' else 0)
    
    # Print label distribution
    print("Binary label distribution:")
    print(df['binary_label'].value_counts())
    
    print("\nOriginal label distribution:")
    print(df[label_col].value_counts())
    
    print("\nMulti-class label distribution:")
    print(df['multi_class_label'].value_counts())
    
    return df

def select_scapy_compatible_features(df):
    """Select features that match scapy data structure"""
    print("\nSelecting scapy-compatible features...")
    
    # Updated features that match the new scapy sample data (with leading spaces)
    scapy_features = [
        ' Destination Port',
        ' Flow Duration',
        ' Total Fwd Packets',
        ' Total Backward Packets',  # New backward packet feature
        'Total Length of Fwd Packets',
        ' Total Length of Bwd Packets',  # New backward packet feature
        ' Fwd Packet Length Max',
        ' Fwd Packet Length Min',
        ' Fwd Packet Length Mean',
        ' Fwd Packet Length Std',
        'Bwd Packet Length Max',  # New backward packet feature
        ' Bwd Packet Length Min',  # New backward packet feature
        ' Bwd Packet Length Mean',  # New backward packet feature
        ' Bwd Packet Length Std',  # New backward packet feature
        'Flow Bytes/s',
        ' Flow Packets/s',
        ' Flow IAT Mean',
        ' Flow IAT Std',
        ' Flow IAT Max',
        ' Flow IAT Min',
        'Fwd IAT Total',
        ' Fwd IAT Mean',
        ' Fwd IAT Std',
        ' Fwd IAT Max',
        ' Fwd IAT Min',
        'Bwd IAT Total',  # New backward packet feature
        ' Bwd IAT Mean',  # New backward packet feature
        ' Bwd IAT Std',  # New backward packet feature
        ' Bwd IAT Max',  # New backward packet feature
        ' Bwd IAT Min',  # New backward packet feature
        'Fwd Packets/s',
        ' Bwd Packets/s',  # New backward packet feature
        ' Min Packet Length',
        ' Max Packet Length',
        ' Packet Length Mean',
        ' Packet Length Std',
        ' Packet Length Variance',
        ' Down/Up Ratio',
        ' Average Packet Size',
        ' Avg Fwd Segment Size',
        ' Avg Bwd Segment Size',  # New backward packet feature
        'Subflow Fwd Packets',
        ' Subflow Fwd Bytes',
        ' Subflow Bwd Packets',  # New backward packet feature
        ' Subflow Bwd Bytes'  # New backward packet feature
    ]
    
    # Check which features exist in the dataframe
    available_features = [col for col in scapy_features if col in df.columns]
    missing_features = [col for col in scapy_features if col not in df.columns]
    
    print(f"Available features: {len(available_features)}")
    print(f"Missing features: {len(missing_features)}")
    
    if missing_features:
        print(f"Missing: {missing_features}")
    
    # Add temporal features
    temporal_features = ['day_of_week', 'time_period', 'binary_label', 'is_attack', 'multi_class_label']
    all_selected_features = available_features + temporal_features
    
    # Select available features
    selected_df = df[all_selected_features].copy()
    
    # Rename columns to match scapy format (remove leading spaces and convert to snake_case)
    column_mapping = {}
    for col in available_features:
        # Remove leading space and convert to snake_case
        clean_name = col.strip().lower().replace(' ', '_').replace('/', '_')
        column_mapping[col] = clean_name
    
    # Rename temporal features too
    column_mapping.update({
        'day_of_week': 'day_of_week',
        'time_period': 'time_period',
        'binary_label': 'binary_label',
        'is_attack': 'is_attack',
        'multi_class_label': 'multi_class_label'
    })
    
    selected_df = selected_df.rename(columns=column_mapping)
    
    print(f"Final selected features: {list(selected_df.columns)}")
    print(f"Final shape: {selected_df.shape}")
    
    return selected_df

def comprehensive_eda(df, output_dir):
    """Perform comprehensive EDA and save all outputs"""
    print(f"\nPerforming comprehensive EDA...")
    print(f"Output directory: {output_dir}")
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Clean data for visualization (handle infinite values)
    print("Cleaning data for visualization...")
    df_clean = df.copy()
    
    # Replace infinite values with NaN
    df_clean = df_clean.replace([np.inf, -np.inf], np.nan)
    
    # For numeric columns, clip extreme values for visualization
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if col != 'binary_label':  # Skip target variable
            # Calculate percentiles to identify extreme values
            q1 = df_clean[col].quantile(0.01)
            q99 = df_clean[col].quantile(0.99)
            # Clip values to reasonable range for visualization
            df_clean[col] = df_clean[col].clip(lower=q1, upper=q99)
    
    print(f"Data cleaned for visualization. Shape: {df_clean.shape}")
    
    # 1. Basic Statistics
    print("1. Generating basic statistics...")
    basic_stats = df.describe()
    basic_stats.to_csv(os.path.join(output_dir, 'basic_statistics.csv'))
    
    # 2. Data Quality Report
    print("2. Generating data quality report...")
    quality_report = pd.DataFrame({
        'column': df.columns,
        'dtype': df.dtypes,
        'non_null_count': df.count(),
        'null_count': df.isnull().sum(),
        'null_percentage': (df.isnull().sum() / len(df)) * 100,
        'unique_values': df.nunique(),
        'infinite_count': df.isin([np.inf, -np.inf]).sum(),
        'min_value': df.min(),
        'max_value': df.max()
    })
    quality_report.to_csv(os.path.join(output_dir, 'data_quality_report.csv'), index=False)
    
    # 3. Label Distribution Analysis
    print("3. Analyzing label distributions...")
    
    # Binary label distribution
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    binary_counts = df['binary_label'].value_counts()
    plt.pie(binary_counts.values, labels=binary_counts.index, autopct='%1.1f%%')
    plt.title('Binary Label Distribution')
    
    plt.subplot(1, 2, 2)
    day_counts = df['day_of_week'].value_counts()
    plt.bar(day_counts.index, day_counts.values)
    plt.title('Distribution by Day of Week')
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'label_distributions.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Time-based Analysis
    print("4. Analyzing time-based patterns...")
    
    # Day vs Attack distribution
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    attack_by_day = df.groupby('day_of_week')['binary_label'].apply(lambda x: (x == 'attack').mean())
    plt.bar(attack_by_day.index, attack_by_day.values)
    plt.title('Attack Rate by Day of Week')
    plt.ylabel('Attack Rate')
    plt.xticks(rotation=45)
    
    plt.subplot(1, 2, 2)
    attack_by_time = df.groupby('time_period')['binary_label'].apply(lambda x: (x == 'attack').mean())
    plt.bar(attack_by_time.index, attack_by_time.values)
    plt.title('Attack Rate by Time Period')
    plt.ylabel('Attack Rate')
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'time_based_analysis.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save attack rates to CSV
    attack_by_day.to_csv(os.path.join(output_dir, 'attack_rate_by_day.csv'))
    attack_by_time.to_csv(os.path.join(output_dir, 'attack_rate_by_time.csv'))
    
    # 5. Feature Distributions
    print("5. Analyzing feature distributions...")
    
    # Select numeric features for distribution analysis (exclude target and temporal)
    numeric_features = df_clean.select_dtypes(include=[np.number]).columns.tolist()
    numeric_features = [f for f in numeric_features if f not in ['binary_label', 'day_of_week', 'time_period']]
    
    # Limit to first 20 features to avoid overwhelming plots
    if len(numeric_features) > 20:
        numeric_features = numeric_features[:20]
        print(f"  Analyzing first 20 numeric features for visualization")
    
    # Create distribution plots
    n_features = len(numeric_features)
    n_cols = 5
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 4*n_rows))
    if n_rows == 1:
        axes = [axes] if n_cols == 1 else axes
    else:
        axes = axes.flatten()
    
    for i, feature in enumerate(numeric_features):
        if i < len(axes):
            try:
                # Filter out NaN values for this feature
                feature_data = df_clean[feature].dropna()
                if len(feature_data) > 0:
                    # Create histogram with proper error handling
                    benign_data = feature_data[df_clean['binary_label'] == 'benign']
                    attack_data = feature_data[df_clean['binary_label'] == 'attack']
                    
                    if len(benign_data) > 0:
                        axes[i].hist(benign_data, alpha=0.7, label='Benign', bins=30, density=True)
                    if len(attack_data) > 0:
                        axes[i].hist(attack_data, alpha=0.7, label='Attack', bins=30, density=True)
                    
                    axes[i].set_title(f'{feature[:20]}...' if len(feature) > 20 else feature)
                    axes[i].set_xlabel('Value')
                    axes[i].set_ylabel('Density')
                    axes[i].legend()
                    axes[i].tick_params(axis='x', rotation=45)
                else:
                    axes[i].text(0.5, 0.5, f'No data for\n{feature}', ha='center', va='center', transform=axes[i].transAxes)
                    axes[i].set_title(f'{feature[:20]}...' if len(feature) > 20 else feature)
            except Exception as e:
                print(f"  Error plotting {feature}: {e}")
                axes[i].text(0.5, 0.5, f'Error plotting\n{feature}', ha='center', va='center', transform=axes[i].transAxes)
                axes[i].set_title(f'{feature[:20]}...' if len(feature) > 20 else feature)
    
    # Hide empty subplots
    for i in range(n_features, len(axes)):
        axes[i].set_visible(False)
    
    plt.suptitle('Feature Distributions by Label', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'feature_distributions.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 6. Correlation Analysis
    print("6. Analyzing correlations...")
    
    # Calculate correlation matrix for numeric features
    correlation_matrix = df_clean[numeric_features].corr()
    
    # Create correlation heatmap
    plt.figure(figsize=(16, 14))
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
    sns.heatmap(correlation_matrix, mask=mask, annot=False, cmap='coolwarm', center=0,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
    plt.title('Feature Correlation Matrix')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'correlation_matrix.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save correlation matrix
    correlation_matrix.to_csv(os.path.join(output_dir, 'correlation_matrix.csv'))
    
    # 7. Statistical Analysis by Label
    print("7. Analyzing statistical differences by label...")
    
    # Calculate statistics for each label
    benign_stats = df_clean[df_clean['binary_label'] == 'benign'][numeric_features].describe()
    attack_stats = df_clean[df_clean['binary_label'] == 'attack'][numeric_features].describe()
    
    # Save statistics
    benign_stats.to_csv(os.path.join(output_dir, 'statistics_by_label.csv'))
    
    # 8. Feature Variability Analysis
    print("8. Analyzing feature variability...")
    
    # Calculate coefficient of variation for each feature
    feature_variability = {}
    for feature in numeric_features:
        feature_data = df_clean[feature].dropna()
        if len(feature_data) > 0 and feature_data.std() > 0:
            cv = feature_data.std() / abs(feature_data.mean())
            feature_variability[feature] = cv
    
    # Sort by variability
    feature_variability = dict(sorted(feature_variability.items(), key=lambda x: x[1], reverse=True))
    
    # Plot top 20 most variable features
    plt.figure(figsize=(12, 8))
    top_features = list(feature_variability.keys())[:20]
    top_values = [feature_variability[f] for f in top_features]
    
    plt.barh(range(len(top_features)), top_values)
    plt.yticks(range(len(top_features)), [f[:25] + '...' if len(f) > 25 else f for f in top_features])
    plt.xlabel('Coefficient of Variation')
    plt.title('Top 20 Most Variable Features')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'feature_variability.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save variability data
    variability_df = pd.DataFrame(list(feature_variability.items()), columns=['Feature', 'Coefficient_of_Variation'])
    variability_df.to_csv(os.path.join(output_dir, 'feature_variability.csv'), index=False)
    
    # 9. Box Plots for Key Features
    print("9. Creating box plots for key features...")
    
    # Select top 10 most variable features for box plots
    top_10_features = list(feature_variability.keys())[:10]
    
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.flatten()
    
    for i, feature in enumerate(top_10_features):
        if i < len(axes):
            try:
                # Create box plot
                data_to_plot = [df_clean[df_clean['binary_label'] == 'benign'][feature].dropna(),
                               df_clean[df_clean['binary_label'] == 'attack'][feature].dropna()]
                
                axes[i].boxplot(data_to_plot, labels=['Benign', 'Attack'])
                axes[i].set_title(f'{feature[:20]}...' if len(feature) > 20 else feature)
                axes[i].tick_params(axis='x', rotation=45)
            except Exception as e:
                print(f"  Error creating box plot for {feature}: {e}")
                axes[i].text(0.5, 0.5, f'Error plotting\n{feature}', ha='center', va='center', transform=axes[i].transAxes)
    
    plt.suptitle('Box Plots of Top 10 Most Variable Features by Label', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'box_plots_by_label.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 10. Summary Statistics
    print("10. Generating summary report...")
    
    summary_report = {
        'total_samples': len(df),
        'benign_samples': len(df[df['binary_label'] == 'benign']),
        'attack_samples': len(df[df['binary_label'] == 'attack']),
        'attack_rate': len(df[df['binary_label'] == 'attack']) / len(df),
        'total_features': len(df.columns),
        'numeric_features': len(numeric_features),
        'temporal_features': 2,  # day_of_week, time_period
        'target_feature': 1,     # binary_label
        'data_quality_issues': {
            'null_values': df.isnull().sum().sum(),
            'infinite_values': df.isin([np.inf, -np.inf]).sum().sum()
        }
    }
    
    # Save summary report
    with open(os.path.join(output_dir, 'eda_summary.txt'), 'w') as f:
        f.write("CICIDS Dataset EDA Summary Report\n")
        f.write("=" * 50 + "\n\n")
        for key, value in summary_report.items():
            f.write(f"{key}: {value}\n")
    
    print(f"\nEDA completed successfully!")
    print(f"All outputs saved to: {output_dir}")
    
    return summary_report

def main():
    """Main execution function"""
    print("CICIDS Dataset EDA")
    print("=" * 50)
    
    # Paths
    cicids_dir = "CICIDS"
    output_dir = "eda_output"
    
    # Check if we're in the right directory
    if not os.path.exists(cicids_dir):
        print(f"Error: {cicids_dir} directory not found!")
        print("Please run this script from the Network CICIDS directory")
        return
    
    # 1. Load and merge CSVs
    merged_df = load_and_merge_csvs(cicids_dir)
    if merged_df is None:
        return
    
    # 2. Convert to binary classification
    merged_df = convert_to_binary_classification(merged_df)
    
    # 3. Select scapy-compatible features
    selected_df = select_scapy_compatible_features(merged_df)
    
    # 4. Save processed data
    print(f"\nSaving processed data...")
    selected_df.to_csv(os.path.join(output_dir, 'processed_cicids_data.csv'), index=False)
    print(f"Processed data saved to: {os.path.join(output_dir, 'processed_cicids_data.csv')}")
    
    # 5. Perform comprehensive EDA
    eda_results = comprehensive_eda(selected_df, output_dir)
    
    # 6. Print summary
    print("\n" + "=" * 50)
    print("EDA SUMMARY")
    print("=" * 50)
    print(f"Total samples: {len(selected_df)}")
    print(f"Features: {len(selected_df.columns)}")
    print(f"Benign samples: {(selected_df['binary_label'] == 'benign').sum()}")
    print(f"Attack samples: {(selected_df['binary_label'] == 'attack').sum()}")
    print(f"Attack rate: {(selected_df['binary_label'] == 'attack').mean()*100:.2f}%")
    print(f"Output files saved to: {output_dir}/")
    
    return selected_df, eda_results

if __name__ == "__main__":
    main()
