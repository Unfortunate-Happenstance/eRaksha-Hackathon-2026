#!/usr/bin/env python3
"""
NGIDS-DS Explanation-Based Inference
Provides detailed explanations for model predictions
"""

import pandas as pd
import numpy as np
import pickle
import json
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.neural_network import MLPClassifier
import warnings
warnings.filterwarnings('ignore')

class NGIDSDSNNModel:
    """Neural Network model for NGIDS-DS multi-class classification"""

    def __init__(self):
        self.model = None
        self.label_encoder = None
        self.scaler = None
        self.feature_names = None

    def fit(self, X_train, y_train):
        """Train the neural network"""
        print("Training Neural Network...")
        
        # Create neural network with optimized architecture
        self.model = MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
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

class NGIDSDSExplanationInference:
    """Explanation-based inference for NGIDS-DS model"""

    def __init__(self, model_path='analyst_models/ngidsds_analyst_model.pkl'):
        """Load the trained model and preprocessing artifacts"""
        print(f"Loading model from {model_path}...")
        
        with open(model_path, 'rb') as f:
            self.model_artifacts = pickle.load(f)
        
        self.model = self.model_artifacts['model']
        self.scaler = self.model_artifacts['scaler']
        self.label_encoder = self.model_artifacts['label_encoder']
        self.feature_names = self.model_artifacts['feature_names']
        
        print("Model loaded successfully!")

    def preprocess_sample(self, sample_data):
        """Preprocess a single sample for prediction"""
        # Convert to DataFrame
        if isinstance(sample_data, dict):
            df = pd.DataFrame([sample_data])
        else:
            df = pd.DataFrame([sample_data])
        
        # Ensure all required features are present
        for feature in self.feature_names:
            if feature not in df.columns:
                df[feature] = 0  # Default value for missing features
        
        # Select only the features used in training
        X = df[self.feature_names]
        
        # Clean infinite values
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.median())
        
        # Encode categorical features
        for col in X.select_dtypes(include=['object']).columns:
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        return X_scaled

    def predict_with_explanation(self, sample_data):
        """Make prediction with detailed explanation"""
        print("Analyzing sample...")
        
        # Preprocess sample
        X_scaled = self.preprocess_sample(sample_data)
        
        # Make prediction
        prediction_encoded = self.model.predict(X_scaled)[0]
        prediction_proba = self.model.predict_proba(X_scaled)[0]
        
        # Decode prediction
        prediction_decoded = self.label_encoder.inverse_transform([prediction_encoded])[0]
        confidence = np.max(prediction_proba)
        
        # Get top 3 predictions
        top_indices = np.argsort(prediction_proba)[-3:][::-1]
        top_predictions = []
        for idx in top_indices:
            class_name = self.label_encoder.inverse_transform([idx])[0]
            prob = prediction_proba[idx]
            top_predictions.append({
                'class': class_name,
                'probability': float(prob),
                'confidence_percent': float(prob * 100)
            })
        
        # Generate explanation
        explanation = self._generate_explanation(sample_data, prediction_decoded, confidence, top_predictions)
        
        return {
            'prediction': prediction_decoded,
            'confidence': float(confidence),
            'confidence_percent': float(confidence * 100),
            'top_predictions': top_predictions,
            'explanation': explanation,
            'is_attack': prediction_decoded != 'normal',
            'attack_type': prediction_decoded if prediction_decoded != 'normal' else None
        }

    def _generate_explanation(self, sample_data, prediction, confidence, top_predictions):
        """Generate human-readable explanation for the prediction"""
        explanations = []
        
        # Basic prediction explanation
        if prediction == 'normal':
            explanations.append(f"✅ Normal Activity Detected (Confidence: {confidence:.1%})")
            explanations.append("The system call pattern appears to be typical user/system behavior.")
        else:
            explanations.append(f"🚨 Attack Detected: {prediction} (Confidence: {confidence:.1%})")
            explanations.append(f"This pattern matches known {prediction} attack characteristics.")
        
        # Feature-based explanations
        feature_explanations = self._analyze_features(sample_data, prediction)
        explanations.extend(feature_explanations)
        
        # Confidence explanation
        if confidence > 0.9:
            explanations.append("High confidence prediction - model is very certain about this classification.")
        elif confidence > 0.7:
            explanations.append("Good confidence prediction - model is reasonably certain.")
        else:
            explanations.append("Lower confidence prediction - consider manual review.")
        
        # Alternative predictions
        if len(top_predictions) > 1:
            alt_pred = top_predictions[1]
            explanations.append(f"Alternative prediction: {alt_pred['class']} ({alt_pred['confidence_percent']:.1f}%)")
        
        return explanations

    def _analyze_features(self, sample_data, prediction):
        """Analyze key features that influenced the prediction"""
        explanations = []
        
        # Analyze key features based on their values
        if 'pro_id' in sample_data:
            pro_id = sample_data['pro_id']
            if pro_id > 1000:
                explanations.append(f"High process ID ({pro_id}) - may indicate system-level activity")
            else:
                explanations.append(f"Low process ID ({pro_id}) - typical user process")
        
        if 'sys_call' in sample_data:
            sys_call = sample_data['sys_call']
            if sys_call > 200:
                explanations.append(f"System call {sys_call} - advanced system operation")
            else:
                explanations.append(f"System call {sys_call} - standard operation")
        
        if 'hour' in sample_data:
            hour = sample_data['hour']
            if 2 <= hour <= 6:
                explanations.append(f"Activity at {hour}:00 - unusual timing, may indicate automated attack")
            else:
                explanations.append(f"Activity at {hour}:00 - normal business hours")
        
        if 'day_of_week' in sample_data:
            day = sample_data['day_of_week']
            if day in [0, 6]:  # Weekend
                explanations.append("Weekend activity - may be suspicious depending on context")
            else:
                explanations.append("Weekday activity - normal business period")
        
        return explanations

    def batch_predict_with_explanations(self, samples_data):
        """Predict on multiple samples with explanations"""
        results = []
        
        for i, sample in enumerate(samples_data):
            print(f"Processing sample {i+1}/{len(samples_data)}...")
            result = self.predict_with_explanation(sample)
            results.append(result)
        
        return results

def main():
    """Example usage of explanation-based inference"""
    print("NGIDS-DS Explanation-Based Inference")
    print("=" * 50)
    
    # Initialize inference engine
    inference_engine = NGIDSDSExplanationInference()
    
    # Example samples
    samples = [
        {
            'pro_id': 1000,
            'sys_call': 142,
            'event_id': 50000,
            'hour': 14,
            'day_of_week': 2,
            'day_of_month': 15,
            'source_file': 5,
            'file_id': 5
        },
        {
            'pro_id': 2000,
            'sys_call': 300,
            'event_id': 100000,
            'hour': 3,
            'day_of_week': 6,
            'day_of_month': 20,
            'source_file': 2,
            'file_id': 2
        }
    ]
    
    # Process samples
    for i, sample in enumerate(samples):
        print(f"\n{'='*60}")
        print(f"SAMPLE {i+1} ANALYSIS")
        print(f"{'='*60}")
        
        result = inference_engine.predict_with_explanation(sample)
        
        print(f"\n🎯 PREDICTION: {result['prediction']}")
        print(f"📊 CONFIDENCE: {result['confidence_percent']:.1f}%")
        print(f"🚨 IS ATTACK: {'Yes' if result['is_attack'] else 'No'}")
        
        if result['attack_type']:
            print(f"⚔️  ATTACK TYPE: {result['attack_type']}")
        
        print(f"\n📋 EXPLANATION:")
        for explanation in result['explanation']:
            print(f"  • {explanation}")
        
        print(f"\n🔍 TOP PREDICTIONS:")
        for pred in result['top_predictions']:
            print(f"  • {pred['class']}: {pred['confidence_percent']:.1f}%")
        
        print(f"\n📊 INPUT FEATURES:")
        for key, value in sample.items():
            print(f"  • {key}: {value}")

if __name__ == "__main__":
    main()
