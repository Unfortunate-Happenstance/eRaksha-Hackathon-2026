#!/usr/bin/env python3
"""
Test Script for LightGBM Model Inference
Demonstrates how to load the trained model and use it for prediction
"""

import pandas as pd
import numpy as np
import pickle
import lightgbm as lgb
import time
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

class LightGBMInference:
    """Class for loading and using the trained LightGBM model"""
    
    def __init__(self, model_path="final_model/models/lightgbm_optimized_model.pkl"):
        """Initialize the inference class with model path"""
        self.model_path = Path(model_path)
        self.model = None
        self.feature_names = None
        self.load_model()
        
    def load_model(self):
        """Load the trained LightGBM model"""
        try:
            print(f"🔄 Loading model from: {self.model_path}")
            
            if self.model_path.suffix == '.pkl':
                # Load Python pickle format
                with open(self.model_path, 'rb') as f:
                    self.model = pickle.load(f)
                print("✅ Model loaded successfully from pickle file")
                
            elif self.model_path.suffix == '.txt':
                # Load LightGBM native format
                self.model = lgb.Booster(model_file=str(self.model_path))
                print("✅ Model loaded successfully from LightGBM native format")
            else:
                raise ValueError(f"Unsupported model format: {self.model_path.suffix}")
                
            # Get feature names if available
            if hasattr(self.model, 'feature_name_'):
                self.feature_names = self.model.feature_name_
                print(f"📊 Model has {len(self.feature_names)} features")
            else:
                print("⚠️  Feature names not available in model")
                
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise
    
    def create_sample_data(self, n_samples=10):
        """Create sample data for testing inference"""
        print(f"\n🔧 Creating {n_samples} sample records for testing...")
        
        # Create sample data with ALL features that the model was trained on
        # These are example values - in real usage, you'd extract these from network traffic
        
        sample_data = {
            # Original features (48 total)
            'destination_port': np.random.randint(1, 65535, n_samples),
            'flow_duration': np.random.uniform(0.1, 100.0, n_samples),
            'total_fwd_packets': np.random.randint(1, 1000, n_samples),
            'total_backward_packets': np.random.randint(0, 500, n_samples),
            'total_length_of_fwd_packets': np.random.randint(64, 10000, n_samples),
            'total_length_of_bwd_packets': np.random.randint(0, 5000, n_samples),
            'fwd_packet_length_max': np.random.uniform(64.0, 1500.0, n_samples),
            'fwd_packet_length_min': np.random.uniform(64.0, 1500.0, n_samples),
            'fwd_packet_length_mean': np.random.uniform(64.0, 1500.0, n_samples),
            'fwd_packet_length_std': np.random.uniform(0.0, 500.0, n_samples),
            'bwd_packet_length_max': np.random.uniform(0.0, 1500.0, n_samples),
            'bwd_packet_length_min': np.random.uniform(0.0, 1500.0, n_samples),
            'bwd_packet_length_mean': np.random.uniform(0.0, 1500.0, n_samples),
            'bwd_packet_length_std': np.random.uniform(0.0, 500.0, n_samples),
            'flow_bytes_s': np.random.uniform(64.0, 15000.0, n_samples),
            'flow_packets_s': np.random.uniform(0.1, 150.0, n_samples),
            'flow_iat_mean': np.random.uniform(0.001, 10.0, n_samples),
            'flow_iat_std': np.random.uniform(0.001, 5.0, n_samples),
            'flow_iat_max': np.random.uniform(0.001, 20.0, n_samples),
            'flow_iat_min': np.random.uniform(0.001, 1.0, n_samples),
            'fwd_iat_total': np.random.uniform(0.001, 100.0, n_samples),
            'fwd_iat_mean': np.random.uniform(0.001, 10.0, n_samples),
            'fwd_iat_std': np.random.uniform(0.001, 5.0, n_samples),
            'fwd_iat_max': np.random.uniform(0.001, 20.0, n_samples),
            'fwd_iat_min': np.random.uniform(0.001, 1.0, n_samples),
            'bwd_iat_total': np.random.uniform(0.001, 100.0, n_samples),
            'bwd_iat_mean': np.random.uniform(0.001, 10.0, n_samples),
            'bwd_iat_std': np.random.uniform(0.001, 5.0, n_samples),
            'bwd_iat_max': np.random.uniform(0.001, 20.0, n_samples),
            'bwd_iat_min': np.random.uniform(0.001, 1.0, n_samples),
            'fwd_packets_s': np.random.uniform(0.1, 100.0, n_samples),
            'bwd_packets_s': np.random.uniform(0.0, 50.0, n_samples),
            'min_packet_length': np.random.uniform(64.0, 1500.0, n_samples),
            'max_packet_length': np.random.uniform(64.0, 1500.0, n_samples),
            'packet_length_mean': np.random.uniform(64.0, 1500.0, n_samples),
            'packet_length_std': np.random.uniform(0.0, 500.0, n_samples),
            'packet_length_variance': np.random.uniform(0.0, 250000.0, n_samples),
            'down_up_ratio': np.random.uniform(0.0, 10.0, n_samples),
            'average_packet_size': np.random.uniform(64.0, 1500.0, n_samples),
            'avg_fwd_segment_size': np.random.uniform(64.0, 1500.0, n_samples),
            'avg_bwd_segment_size': np.random.uniform(0.0, 1500.0, n_samples),
            'subflow_fwd_packets': np.random.randint(1, 100, n_samples),
            'subflow_fwd_bytes': np.random.randint(64, 1000, n_samples),
            'subflow_bwd_packets': np.random.randint(0, 50, n_samples),
            'subflow_bwd_bytes': np.random.randint(0, 500, n_samples)
        }
        
        # Create DataFrame
        df = pd.DataFrame(sample_data)
        
        # Add engineered features (same as training)
        df = self.engineer_features(df)
        
        print(f"✅ Created sample data with {df.shape[1]} features")
        return df
    
    def engineer_features(self, df):
        """Engineer the same features used during training"""
        print("🔧 Engineering features...")
        
        # Add epsilon to prevent division by zero
        epsilon = 1e-8
        
        # Bidirectional flow features
        if 'total_fwd_packets' in df.columns and 'total_backward_packets' in df.columns:
            df['packet_ratio'] = df['total_backward_packets'] / (df['total_fwd_packets'] + epsilon)
            df['packet_asymmetry'] = abs(df['total_fwd_packets'] - df['total_backward_packets']) / (df['total_fwd_packets'] + df['total_backward_packets'] + epsilon)
            df['flow_direction'] = np.where(df['total_fwd_packets'] > df['total_backward_packets'], 1, 0)

        if 'total_length_of_fwd_packets' in df.columns and 'total_length_of_bwd_packets' in df.columns:
            df['byte_ratio'] = df['total_length_of_bwd_packets'] / (df['total_length_of_fwd_packets'] + epsilon)
            df['byte_asymmetry'] = abs(df['total_length_of_fwd_packets'] - df['total_length_of_bwd_packets']) / (df['total_length_of_fwd_packets'] + df['total_length_of_bwd_packets'] + epsilon)
            df['avg_fwd_packet_size'] = df['total_length_of_fwd_packets'] / (df['total_fwd_packets'] + epsilon)
            df['avg_bwd_packet_size'] = df['total_length_of_bwd_packets'] / (df['total_backward_packets'] + epsilon)
            df['packet_size_ratio'] = df['avg_bwd_packet_size'] / (df['avg_fwd_packet_size'] + epsilon)

        if 'fwd_packet_length_mean' in df.columns and 'bwd_packet_length_mean' in df.columns:
            df['packet_length_diff'] = df['fwd_packet_length_mean'] - df['bwd_packet_length_mean']
            df['packet_length_ratio'] = df['bwd_packet_length_mean'] / (df['fwd_packet_length_mean'] + epsilon)

        if 'fwd_iat_mean' in df.columns and 'bwd_iat_mean' in df.columns:
            df['iat_ratio'] = df['bwd_iat_mean'] / (df['fwd_iat_mean'] + epsilon)
            df['iat_diff'] = df['fwd_iat_mean'] - df['bwd_iat_mean']
            df['timing_asymmetry'] = abs(df['fwd_iat_mean'] - df['bwd_iat_mean']) / (df['fwd_iat_mean'] + df['bwd_iat_mean'] + epsilon)

        if 'fwd_packets_s' in df.columns and 'bwd_packets_s' in df.columns:
            df['packet_rate_ratio'] = df['bwd_packets_s'] / (df['fwd_packets_s'] + epsilon)
            df['packet_rate_asymmetry'] = abs(df['fwd_packets_s'] - df['bwd_packets_s']) / (df['fwd_packets_s'] + df['bwd_packets_s'] + epsilon)

        if 'subflow_fwd_packets' in df.columns and 'subflow_bwd_packets' in df.columns:
            df['subflow_packet_ratio'] = df['subflow_bwd_packets'] / (df['subflow_fwd_packets'] + epsilon)
            df['subflow_asymmetry'] = abs(df['subflow_fwd_packets'] - df['subflow_bwd_packets']) / (df['subflow_fwd_packets'] + df['subflow_bwd_packets'] + epsilon)

        if 'subflow_fwd_bytes' in df.columns and 'subflow_bwd_bytes' in df.columns:
            df['subflow_byte_ratio'] = df['subflow_bwd_bytes'] / (df['subflow_fwd_bytes'] + epsilon)
            df['subflow_byte_asymmetry'] = abs(df['subflow_fwd_bytes'] - df['subflow_bwd_bytes']) / (df['subflow_fwd_bytes'] + df['subflow_bwd_bytes'] + epsilon)

        # Flow efficiency features
        if 'flow_duration' in df.columns and 'total_fwd_packets' in df.columns and 'total_backward_packets' in df.columns:
            df['packets_per_second'] = (df['total_fwd_packets'] + df['total_backward_packets']) / (df['flow_duration'] + epsilon)
            df['bytes_per_second'] = (df['total_length_of_fwd_packets'] + df['total_length_of_bwd_packets']) / (df['flow_duration'] + epsilon)

        # Variability features
        if 'fwd_packet_length_std' in df.columns and 'bwd_packet_length_std' in df.columns:
            df['packet_length_variability'] = (df['fwd_packet_length_std'] + df['bwd_packet_length_std']) / 2
            df['packet_length_variability_ratio'] = df['bwd_packet_length_std'] / (df['fwd_packet_length_std'] + epsilon)

        if 'fwd_iat_std' in df.columns and 'bwd_iat_std' in df.columns:
            df['timing_variability'] = (df['fwd_iat_std'] + df['bwd_iat_std']) / 2
            df['timing_variability_ratio'] = df['bwd_iat_std'] / (df['fwd_iat_std'] + epsilon)

        # Ratio features
        if 'flow_bytes_s' in df.columns and 'flow_packets_s' in df.columns:
            df['avg_bytes_per_packet'] = df['flow_bytes_s'] / (df['flow_packets_s'] + epsilon)

        # Symmetry indicators
        if 'packet_ratio' in df.columns:
            df['flow_symmetry'] = np.where((df['packet_ratio'] > 0.8) & (df['packet_ratio'] < 1.2), 1, 0)

        print(f"✅ Engineered features: {df.shape[1]} total features")
        return df
    
    def predict(self, X, return_proba=True):
        """Make predictions using the loaded model"""
        try:
            print(f"\n🔮 Making predictions on {len(X)} samples...")
            
            start_time = time.perf_counter()
            
            if hasattr(self.model, 'predict'):
                # For trained LightGBM model
                if return_proba:
                    predictions = self.model.predict(X, num_iteration=self.model.best_iteration if hasattr(self.model, 'best_iteration') else None)
                else:
                    predictions = (self.model.predict(X, num_iteration=self.model.best_iteration if hasattr(self.model, 'best_iteration') else None) > 0.5).astype(int)
            else:
                # For LightGBM Booster
                if return_proba:
                    predictions = self.model.predict(X)
                else:
                    predictions = (self.model.predict(X) > 0.5).astype(int)
            
            inference_time = time.perf_counter() - start_time
            
            print(f"✅ Predictions completed in {inference_time:.4f} seconds")
            print(f"⚡ Average inference time: {(inference_time/len(X)*1000):.2f}ms per sample")
            
            return predictions, inference_time
            
        except Exception as e:
            print(f"❌ Error during prediction: {e}")
            raise
    
    def interpret_predictions(self, predictions, threshold=0.5):
        """Interpret prediction results"""
        print(f"\n📊 Prediction Results Analysis:")
        print(f"   Total samples: {len(predictions)}")
        print(f"   Prediction range: {predictions.min():.4f} to {predictions.max():.4f}")
        
        # Convert to binary predictions
        binary_predictions = (predictions > threshold).astype(int)
        
        # Count predictions
        benign_count = np.sum(binary_predictions == 0)
        attack_count = np.sum(binary_predictions == 1)
        
        print(f"   Predicted Benign: {benign_count} ({benign_count/len(predictions)*100:.1f}%)")
        print(f"   Predicted Attack: {attack_count} ({attack_count/len(predictions)*100:.1f}%)")
        
        # Show confidence levels
        high_confidence_benign = np.sum(predictions < 0.1)
        high_confidence_attack = np.sum(predictions > 0.9)
        uncertain = np.sum((predictions >= 0.1) & (predictions <= 0.9))
        
        print(f"\n🎯 Confidence Analysis:")
        print(f"   High confidence benign (p<0.1): {high_confidence_benign} ({high_confidence_benign/len(predictions)*100:.1f}%)")
        print(f"   High confidence attack (p>0.9): {high_confidence_attack} ({high_confidence_attack/len(predictions)*100:.1f}%)")
        print(f"   Uncertain (0.1≤p≤0.9): {uncertain} ({uncertain/len(predictions)*100:.1f}%)")
        
        return binary_predictions

def main():
    """Main test function"""
    print("🚀 LightGBM Model Inference Test")
    print("=" * 50)
    
    try:
        # Initialize inference class
        inference = LightGBMInference()
        
        # Create sample data
        sample_data = inference.create_sample_data(n_samples=1000000)
        
        # Display sample data info
        print(f"\n📋 Sample Data Info:")
        print(f"   Shape: {sample_data.shape}")
        print(f"   Features: {sample_data.columns.tolist()[:5]}... (showing first 5)")
        print(f"   Data types: {sample_data.dtypes.value_counts().to_dict()}")
        
        # Make predictions
        import time
        a = time.perf_counter()
        predictions, inference_time = inference.predict(sample_data)
        b = time.perf_counter()
        print(f"Time taken: {b-a} seconds")
        
        # Interpret results
        binary_predictions = inference.interpret_predictions(predictions)
        
        # Show sample predictions
        print(f"\n🔍 Sample Predictions (first 10):")
        for i in range(min(10, len(predictions))):
            pred_class = "ATTACK" if binary_predictions[i] == 1 else "BENIGN"
            confidence = predictions[i] if binary_predictions[i] == 1 else 1 - predictions[i]
            print(f"   Sample {i+1}: {pred_class} (confidence: {confidence:.3f})")
        
        print(f"\n✅ Model inference test completed successfully!")
        print(f"📊 Model loaded from: {inference.model_path}")
        print(f"⚡ Average inference time: {(inference_time/len(sample_data)*1000):.2f}ms per sample")
        
    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
