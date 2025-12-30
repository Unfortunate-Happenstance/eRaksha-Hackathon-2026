#!/usr/bin/env python3
"""
NGIDS-DS Model Testing Script
Tests the trained models on sample data
"""

import pandas as pd
import numpy as np
import pickle
import os
import time
import warnings
warnings.filterwarnings('ignore')

def test_model_inference():
    """Test model inference on sample data"""
    print("NGIDS-DS Model Inference Test")
    print("=" * 40)
    
    # Check if model exists
    model_path = "final_model/lightgbm_optimized_model.pkl"
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        print("Please run the optimization script first.")
        return
    
    # Load model
    print("Loading optimized model...")
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    # Create sample data with the exact features the model was trained on
    print("Creating sample data for inference...")
    
    # Based on the optimization output, the model was trained with 15 features
    # Let's create sample data with the correct feature set
    sample_data = {
        'pro_id': [1234, 5678, 9012],
        'sys_call': [2, 3, 1],
        'event_id': [100, 101, 102],
        'hour': [14, 15, 16],
        'day_of_month': [15, 15, 15],
        'is_system_process': [0, 1, 0],
        'path_depth': [3, 2, 4],
        'has_extension': [1, 0, 1],
        'is_root_dir': [0, 0, 0],
        'is_home_dir': [1, 0, 1],
        'is_system_dir': [0, 1, 0],
        'process_id_activity': [50, 100, 25],
        'event_id_frequency': [200, 150, 300],
        'is_weekend': [0, 0, 0],
        'is_night': [0, 0, 0]
    }
    
    # Create DataFrame
    df_sample = pd.DataFrame(sample_data)
    
    print(f"Sample data shape: {df_sample.shape}")
    print(f"Sample features: {list(df_sample.columns)}")
    
    # Test inference
    print("\nTesting model inference...")
    start_time = time.time()
    
    try:
        # Make predictions
        predictions_proba = model.predict(df_sample)
        predictions = (predictions_proba > 0.5).astype(int)
        
        inference_time = time.time() - start_time
        
        print(f"Inference completed in {inference_time:.4f} seconds")
        print(f"Average inference time per sample: {inference_time/len(df_sample):.6f} seconds")
        
        # Display results
        print("\nInference Results:")
        print("-" * 30)
        for i in range(len(df_sample)):
            print(f"Sample {i+1}:")
            print(f"  Process ID: {df_sample.iloc[i]['pro_id']}")
            print(f"  System Call: {df_sample.iloc[i]['sys_call']}")
            print(f"  Prediction Probability: {predictions_proba[i]:.4f}")
            print(f"  Prediction: {'Attack' if predictions[i] == 1 else 'Normal'}")
            print()
        
        # Performance metrics
        print("Performance Metrics:")
        print(f"  Total samples processed: {len(df_sample)}")
        print(f"  Average probability: {np.mean(predictions_proba):.4f}")
        print(f"  Attack predictions: {np.sum(predictions)}")
        print(f"  Normal predictions: {len(predictions) - np.sum(predictions)}")
        
    except Exception as e:
        print(f"Error during inference: {e}")
        print("This might be due to missing features or model compatibility issues.")
    
    # Test with different data sizes
    print("\nTesting scalability...")
    sizes = [100, 1000, 10000]
    
    for size in sizes:
        # Create larger sample
        large_sample = pd.concat([df_sample] * (size // len(df_sample) + 1), ignore_index=True)
        large_sample = large_sample.head(size)
        
        start_time = time.time()
        predictions_proba = model.predict(large_sample)
        inference_time = time.time() - start_time
        
        print(f"  {size} samples: {inference_time:.4f}s ({inference_time/size:.6f}s per sample)")

def test_model_loading():
    """Test loading different model types"""
    print("\nTesting model loading...")
    
    # Check for different model files
    model_files = [
        "final_model/lightgbm_optimized_model.pkl",
        "model_training_output/best_model_lightgbm.pkl",
        "model_training_output/best_model_xgboost.pkl",
        "model_training_output/best_model_catboost.pkl"
    ]
    
    for model_file in model_files:
        if os.path.exists(model_file):
            try:
                with open(model_file, 'rb') as f:
                    model = pickle.load(f)
                print(f"✓ Successfully loaded: {model_file}")
                print(f"  Model type: {type(model).__name__}")
            except Exception as e:
                print(f"✗ Failed to load: {model_file} - {e}")
        else:
            print(f"- Not found: {model_file}")

def main():
    """Main function"""
    print("NGIDS-DS Model Testing")
    print("=" * 50)
    
    # Test model loading
    test_model_loading()
    
    # Test inference
    test_model_inference()
    
    print("\nTesting completed!")

if __name__ == "__main__":
    main()
