#!/usr/bin/env python3
"""
CICIDS Explanation-Based Inference
Provides detailed explanations for network attack predictions
"""

import pandas as pd
import numpy as np
import pickle
import json
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.neural_network import MLPClassifier
import warnings
warnings.filterwarnings('ignore')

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

class CICIDSExplanationInference:
    """Explanation-based inference for CICIDS model"""

    def __init__(self, model_path='analyst_models/cicids_analyst_model.pkl'):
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
        print("Analyzing network flow...")
        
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
            explanations.append(f"✅ Normal Network Traffic (Confidence: {confidence:.1%})")
            explanations.append("The network flow pattern appears to be legitimate user activity.")
        else:
            explanations.append(f"🚨 Network Attack Detected: {prediction} (Confidence: {confidence:.1%})")
            explanations.append(f"This flow exhibits characteristics of {prediction} attack patterns.")
        
        # Network flow analysis
        flow_explanations = self._analyze_network_flow(sample_data, prediction)
        explanations.extend(flow_explanations)
        
        # Confidence explanation
        if confidence > 0.9:
            explanations.append("High confidence prediction - strong attack signature detected.")
        elif confidence > 0.7:
            explanations.append("Good confidence prediction - clear attack indicators present.")
        else:
            explanations.append("Lower confidence prediction - may require additional analysis.")
        
        # Alternative predictions
        if len(top_predictions) > 1:
            alt_pred = top_predictions[1]
            explanations.append(f"Alternative classification: {alt_pred['class']} ({alt_pred['confidence_percent']:.1f}%)")
        
        return explanations

    def _analyze_network_flow(self, sample_data, prediction):
        """Analyze network flow characteristics"""
        explanations = []
        
        # Analyze packet patterns
        if 'total_fwd_packets' in sample_data and 'total_backward_packets' in sample_data:
            fwd_packets = sample_data['total_fwd_packets']
            bwd_packets = sample_data['total_backward_packets']
            
            if fwd_packets > 1000:
                explanations.append(f"High forward packet count ({fwd_packets}) - potential scanning/DoS activity")
            elif fwd_packets > 100:
                explanations.append(f"Moderate forward packet count ({fwd_packets}) - normal to suspicious")
            else:
                explanations.append(f"Low forward packet count ({fwd_packets}) - typical user activity")
            
            if bwd_packets == 0:
                explanations.append("No backward packets - unidirectional flow, potential attack")
            elif fwd_packets / bwd_packets > 10:
                explanations.append("Highly asymmetric flow - potential DoS/scanning")
        
        # Analyze flow duration
        if 'flow_duration' in sample_data:
            duration = sample_data['flow_duration']
            if duration > 1000000000:  # > 1 second
                explanations.append(f"Long flow duration ({duration/1000000:.1f}ms) - may indicate sustained attack")
            elif duration < 1000000:  # < 1ms
                explanations.append(f"Very short flow duration ({duration/1000:.1f}μs) - potential scanning")
            else:
                explanations.append(f"Normal flow duration ({duration/1000000:.1f}ms)")
        
        # Analyze packet sizes
        if 'fwd_packet_length_max' in sample_data:
            max_len = sample_data['fwd_packet_length_max']
            if max_len > 1500:
                explanations.append(f"Large packet size ({max_len} bytes) - potential fragmentation attack")
            elif max_len < 64:
                explanations.append(f"Small packet size ({max_len} bytes) - potential scanning/probing")
        
        # Analyze destination port
        if 'destination_port' in sample_data:
            port = sample_data['destination_port']
            if port < 1024:
                explanations.append(f"System port ({port}) - privileged service access")
            elif port in [80, 443, 22, 21, 25, 53]:
                explanations.append(f"Common service port ({port}) - standard protocol")
            elif port > 49152:
                explanations.append(f"Dynamic port ({port}) - ephemeral connection")
            else:
                explanations.append(f"Registered port ({port}) - application service")
        
        # Analyze timing patterns
        if 'day_of_week' in sample_data:
            day = sample_data['day_of_week']
            if day in [0, 6]:  # Weekend
                explanations.append("Weekend network activity - may be suspicious")
            else:
                explanations.append("Weekday network activity - normal business period")
        
        return explanations

    def batch_predict_with_explanations(self, samples_data):
        """Predict on multiple samples with explanations"""
        results = []
        
        for i, sample in enumerate(samples_data):
            print(f"Processing flow {i+1}/{len(samples_data)}...")
            result = self.predict_with_explanation(sample)
            results.append(result)
        
        return results

def main():
    """Example usage of explanation-based inference"""
    print("CICIDS Explanation-Based Inference")
    print("=" * 50)
    
    # Initialize inference engine
    inference_engine = CICIDSExplanationInference()
    
    # Example network flows
    flows = [
        {
            'destination_port': 80,
            'flow_duration': 120000000,
            'total_fwd_packets': 10,
            'total_backward_packets': 8,
            'total_length_of_fwd_packets': 1200,
            'total_length_of_bwd_packets': 960,
            'fwd_packet_length_max': 200,
            'fwd_packet_length_min': 40,
            'day_of_week': 3,
            'time_period': 2
        },
        {
            'destination_port': 22,
            'flow_duration': 5000000000,
            'total_fwd_packets': 2000,
            'total_backward_packets': 50,
            'total_length_of_fwd_packets': 50000,
            'total_length_of_bwd_packets': 2000,
            'fwd_packet_length_max': 1500,
            'fwd_packet_length_min': 20,
            'day_of_week': 6,
            'time_period': 1
        }
    ]
    
    # Process flows
    for i, flow in enumerate(flows):
        print(f"\n{'='*60}")
        print(f"NETWORK FLOW {i+1} ANALYSIS")
        print(f"{'='*60}")
        
        result = inference_engine.predict_with_explanation(flow)
        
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
        
        print(f"\n📊 NETWORK FLOW CHARACTERISTICS:")
        for key, value in flow.items():
            print(f"  • {key}: {value}")

if __name__ == "__main__":
    main()
