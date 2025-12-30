#!/usr/bin/env python3
"""
A.D.E.P.T. Edge Network Monitor
Real-time network intrusion detection using trained ML model with scapy traffic capture
"""

import os
import sys
import time
import json
import pickle
import logging
import argparse
import threading
from datetime import datetime
from collections import deque
from queue import Queue
import warnings
warnings.filterwarnings('ignore')

try:
    import numpy as np
    import pandas as pd
    import lightgbm as lgb
    from scapy.all import sniff, IP, TCP, UDP, ICMP
    import requests
except ImportError as e:
    print(f"❌ Missing required packages: {e}")
    print("Please install: pip install lightgbm pandas numpy scapy requests")
    sys.exit(1)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class NetworkFeatureExtractor:
    """Extract network flow features from packets for ML inference"""
    
    def __init__(self, flow_timeout=30):
        self.flows = {}
        self.flow_timeout = flow_timeout
        self.feature_names = [
            'destination_port', 'flow_duration', 'total_fwd_packets',
            'total_backward_packets', 'total_length_of_fwd_packets',
            'total_length_of_bwd_packets', 'fwd_packet_length_max',
            'fwd_packet_length_min', 'fwd_packet_length_mean',
            'fwd_packet_length_std', 'bwd_packet_length_max',
            'bwd_packet_length_min', 'bwd_packet_length_mean',
            'bwd_packet_length_std', 'flow_bytes_s', 'flow_packets_s',
            'flow_iat_mean', 'flow_iat_std', 'flow_iat_max', 'flow_iat_min',
            'fwd_iat_total', 'fwd_iat_mean', 'fwd_iat_std', 'fwd_iat_max',
            'fwd_iat_min', 'bwd_iat_total', 'bwd_iat_mean', 'bwd_iat_std',
            'bwd_iat_max', 'bwd_iat_min', 'fwd_packets_s', 'bwd_packets_s',
            'min_packet_length', 'max_packet_length', 'packet_length_mean',
            'packet_length_std', 'packet_length_variance', 'down_up_ratio',
            'average_packet_size', 'avg_fwd_segment_size', 'avg_bwd_segment_size',
            'subflow_fwd_packets', 'subflow_fwd_bytes', 'subflow_bwd_packets',
            'subflow_bwd_bytes'
        ]
    
    def create_flow_key(self, packet):
        """Create a unique flow key from packet"""
        if not packet.haslayer(IP):
            return None
            
        ip = packet[IP]
        proto = ip.proto
        
        if packet.haslayer(TCP):
            sport, dport = packet[TCP].sport, packet[TCP].dport
        elif packet.haslayer(UDP):
            sport, dport = packet[UDP].sport, packet[UDP].dport
        else:
            sport, dport = 0, 0
        
        # Create bidirectional flow key (sort IPs to handle both directions)
        src_ip, dst_ip = ip.src, ip.dst
        if src_ip > dst_ip:
            src_ip, dst_ip = dst_ip, src_ip
            sport, dport = dport, sport
        
        return f"{src_ip}:{sport}-{dst_ip}:{dport}-{proto}"
    
    def process_packet(self, packet):
        """Process a packet and update flow statistics"""
        flow_key = self.create_flow_key(packet)
        if not flow_key:
            return None
        
        current_time = time.time()
        packet_size = len(packet)
        
        # Clean old flows
        self.cleanup_old_flows(current_time)
        
        # Initialize flow if new
        if flow_key not in self.flows:
            self.flows[flow_key] = {
                'start_time': current_time,
                'last_seen': current_time,
                'fwd_packets': [],
                'bwd_packets': [],
                'fwd_packet_times': [],
                'bwd_packet_times': [],
                'src_ip': packet[IP].src,
                'dst_ip': packet[IP].dst,
                'dst_port': packet[TCP].dport if packet.haslayer(TCP) else 
                          (packet[UDP].dport if packet.haslayer(UDP) else 0),
                'protocol': packet[IP].proto
            }
        
        flow = self.flows[flow_key]
        flow['last_seen'] = current_time
        
        # Determine direction (forward or backward)
        is_forward = (packet[IP].src == flow['src_ip'])
        
        if is_forward:
            flow['fwd_packets'].append(packet_size)
            flow['fwd_packet_times'].append(current_time)
        else:
            flow['bwd_packets'].append(packet_size)
            flow['bwd_packet_times'].append(current_time)
        
        # Generate features if flow has enough data
        if len(flow['fwd_packets']) + len(flow['bwd_packets']) >= 5:
            return self.extract_features(flow_key)
        
        return None
    
    def cleanup_old_flows(self, current_time):
        """Remove flows that haven't been seen for flow_timeout seconds"""
        old_flows = [
            key for key, flow in self.flows.items()
            if current_time - flow['last_seen'] > self.flow_timeout
        ]
        for key in old_flows:
            del self.flows[key]
    
    def extract_features(self, flow_key):
        """Extract ML features from a flow"""
        if flow_key not in self.flows:
            return None
        
        flow = self.flows[flow_key]
        fwd_packets = flow['fwd_packets']
        bwd_packets = flow['bwd_packets']
        fwd_times = flow['fwd_packet_times']
        bwd_times = flow['bwd_packet_times']
        
        # Basic flow information
        flow_duration = flow['last_seen'] - flow['start_time']
        total_fwd = len(fwd_packets)
        total_bwd = len(bwd_packets)
        total_packets = total_fwd + total_bwd
        
        # Packet length statistics
        all_packet_sizes = fwd_packets + bwd_packets
        
        # Forward packet statistics
        fwd_len_max = max(fwd_packets) if fwd_packets else 0
        fwd_len_min = min(fwd_packets) if fwd_packets else 0
        fwd_len_mean = np.mean(fwd_packets) if fwd_packets else 0
        fwd_len_std = np.std(fwd_packets) if len(fwd_packets) > 1 else 0
        
        # Backward packet statistics
        bwd_len_max = max(bwd_packets) if bwd_packets else 0
        bwd_len_min = min(bwd_packets) if bwd_packets else 0
        bwd_len_mean = np.mean(bwd_packets) if bwd_packets else 0
        bwd_len_std = np.std(bwd_packets) if len(bwd_packets) > 1 else 0
        
        # Flow rates
        flow_bytes_s = sum(all_packet_sizes) / max(flow_duration, 0.001)
        flow_packets_s = total_packets / max(flow_duration, 0.001)
        fwd_packets_s = total_fwd / max(flow_duration, 0.001)
        bwd_packets_s = total_bwd / max(flow_duration, 0.001)
        
        # Inter-arrival times
        all_times = sorted(fwd_times + bwd_times)
        iats = [all_times[i] - all_times[i-1] for i in range(1, len(all_times))]
        
        fwd_iats = [fwd_times[i] - fwd_times[i-1] for i in range(1, len(fwd_times))]
        bwd_iats = [bwd_times[i] - bwd_times[i-1] for i in range(1, len(bwd_times))]
        
        # Flow IAT statistics
        flow_iat_mean = np.mean(iats) if iats else 0
        flow_iat_std = np.std(iats) if len(iats) > 1 else 0
        flow_iat_max = max(iats) if iats else 0
        flow_iat_min = min(iats) if iats else 0
        
        # Forward IAT statistics
        fwd_iat_total = sum(fwd_iats) if fwd_iats else 0
        fwd_iat_mean = np.mean(fwd_iats) if fwd_iats else 0
        fwd_iat_std = np.std(fwd_iats) if len(fwd_iats) > 1 else 0
        fwd_iat_max = max(fwd_iats) if fwd_iats else 0
        fwd_iat_min = min(fwd_iats) if fwd_iats else 0
        
        # Backward IAT statistics
        bwd_iat_total = sum(bwd_iats) if bwd_iats else 0
        bwd_iat_mean = np.mean(bwd_iats) if bwd_iats else 0
        bwd_iat_std = np.std(bwd_iats) if len(bwd_iats) > 1 else 0
        bwd_iat_max = max(bwd_iats) if bwd_iats else 0
        bwd_iat_min = min(bwd_iats) if bwd_iats else 0
        
        # Packet length statistics
        min_pkt_len = min(all_packet_sizes) if all_packet_sizes else 0
        max_pkt_len = max(all_packet_sizes) if all_packet_sizes else 0
        pkt_len_mean = np.mean(all_packet_sizes) if all_packet_sizes else 0
        pkt_len_std = np.std(all_packet_sizes) if len(all_packet_sizes) > 1 else 0
        pkt_len_var = np.var(all_packet_sizes) if len(all_packet_sizes) > 1 else 0
        
        # Ratios and averages
        down_up_ratio = sum(bwd_packets) / max(sum(fwd_packets), 1)
        avg_pkt_size = np.mean(all_packet_sizes) if all_packet_sizes else 0
        avg_fwd_seg_size = fwd_len_mean
        avg_bwd_seg_size = bwd_len_mean
        
        # Subflow features (simplified)
        subflow_fwd_packets = total_fwd
        subflow_fwd_bytes = sum(fwd_packets)
        subflow_bwd_packets = total_bwd
        subflow_bwd_bytes = sum(bwd_packets)
        
        # Create feature vector
        features = [
            flow['dst_port'],  # destination_port
            flow_duration,  # flow_duration
            total_fwd,  # total_fwd_packets
            total_bwd,  # total_backward_packets
            sum(fwd_packets),  # total_length_of_fwd_packets
            sum(bwd_packets),  # total_length_of_bwd_packets
            fwd_len_max,  # fwd_packet_length_max
            fwd_len_min,  # fwd_packet_length_min
            fwd_len_mean,  # fwd_packet_length_mean
            fwd_len_std,  # fwd_packet_length_std
            bwd_len_max,  # bwd_packet_length_max
            bwd_len_min,  # bwd_packet_length_min
            bwd_len_mean,  # bwd_packet_length_mean
            bwd_len_std,  # bwd_packet_length_std
            flow_bytes_s,  # flow_bytes_s
            flow_packets_s,  # flow_packets_s
            flow_iat_mean,  # flow_iat_mean
            flow_iat_std,  # flow_iat_std
            flow_iat_max,  # flow_iat_max
            flow_iat_min,  # flow_iat_min
            fwd_iat_total,  # fwd_iat_total
            fwd_iat_mean,  # fwd_iat_mean
            fwd_iat_std,  # fwd_iat_std
            fwd_iat_max,  # fwd_iat_max
            fwd_iat_min,  # fwd_iat_min
            bwd_iat_total,  # bwd_iat_total
            bwd_iat_mean,  # bwd_iat_mean
            bwd_iat_std,  # bwd_iat_std
            bwd_iat_max,  # bwd_iat_max
            bwd_iat_min,  # bwd_iat_min
            fwd_packets_s,  # fwd_packets_s
            bwd_packets_s,  # bwd_packets_s
            min_pkt_len,  # min_packet_length
            max_pkt_len,  # max_packet_length
            pkt_len_mean,  # packet_length_mean
            pkt_len_std,  # packet_length_std
            pkt_len_var,  # packet_length_variance
            down_up_ratio,  # down_up_ratio
            avg_pkt_size,  # average_packet_size
            avg_fwd_seg_size,  # avg_fwd_segment_size
            avg_bwd_seg_size,  # avg_bwd_segment_size
            subflow_fwd_packets,  # subflow_fwd_packets
            subflow_fwd_bytes,  # subflow_fwd_bytes
            subflow_bwd_packets,  # subflow_bwd_packets
            subflow_bwd_bytes  # subflow_bwd_bytes
        ]
        
        # Add flow metadata for context
        flow_info = {
            'flow_key': flow_key,
            'src_ip': flow['src_ip'],
            'dst_ip': flow['dst_ip'],
            'dst_port': flow['dst_port'],
            'protocol': flow['protocol'],
            'duration': flow_duration,
            'packet_count': total_packets
        }
        
        return features, flow_info

class IntrusionDetector:
    """ML-based network intrusion detection"""
    
    def __init__(self, model_path):
        self.model_path = model_path
        self.model = None
        self.load_model()
        self.alert_threshold = 0.5  # Probability threshold for attack detection
        
    def load_model(self):
        """Load the trained LightGBM model"""
        try:
            with open(self.model_path, 'rb') as f:
                self.model = pickle.load(f)
            logger.info(f"✅ Loaded ML model from {self.model_path}")
        except Exception as e:
            logger.error(f"❌ Failed to load model: {e}")
            sys.exit(1)
    
    def predict(self, features):
        """Predict if traffic features indicate an attack"""
        try:
            # Convert to numpy array and reshape for single prediction
            features_array = np.array(features).reshape(1, -1)
            
            # Get prediction probability
            prob = self.model.predict_proba(features_array)[0][1]  # Probability of attack class
            prediction = 1 if prob > self.alert_threshold else 0
            
            return prediction, prob
        except Exception as e:
            logger.error(f"❌ Prediction failed: {e}")
            return 0, 0.0

class AlertManager:
    """Manage and send alerts for detected intrusions"""
    
    def __init__(self, orchestrator_url=None, node_id=None):
        self.orchestrator_url = orchestrator_url
        self.node_id = node_id
        self.alert_queue = Queue()
        self.recent_alerts = deque(maxlen=100)  # Keep track of recent alerts
        
    def create_alert(self, flow_info, prediction_prob, features):
        """Create an alert object"""
        alert = {
            'timestamp': datetime.utcnow().isoformat(),
            'node_id': self.node_id,
            'alert_type': 'network_intrusion',
            'severity': self.get_severity(prediction_prob),
            'probability': float(prediction_prob),
            'flow_info': flow_info,
            'detection_method': 'ml_lightgbm',
            'description': f"Suspicious network activity detected from {flow_info['src_ip']} to {flow_info['dst_ip']}:{flow_info['dst_port']}"
        }
        return alert
    
    def get_severity(self, probability):
        """Determine alert severity based on prediction probability"""
        if probability >= 0.9:
            return 'critical'
        elif probability >= 0.7:
            return 'high'
        elif probability >= 0.5:
            return 'medium'
        else:
            return 'low'
    
    def send_alert(self, alert):
        """Send alert to orchestrator and log locally"""
        self.recent_alerts.append(alert)
        
        # Log locally
        logger.warning(f"🚨 INTRUSION ALERT: {alert['description']}")
        logger.warning(f"   Severity: {alert['severity'].upper()}")
        logger.warning(f"   Probability: {alert['probability']:.3f}")
        logger.warning(f"   Flow: {alert['flow_info']['src_ip']} -> {alert['flow_info']['dst_ip']}:{alert['flow_info']['dst_port']}")
        
        # Send to orchestrator if configured
        if self.orchestrator_url:
            try:
                url = f"{self.orchestrator_url}/alerts"
                response = requests.post(
                    url,
                    json=alert,
                    headers={"Content-Type": "application/json"},
                    timeout=5
                )
                if response.status_code == 200:
                    logger.info("✅ Alert sent to orchestrator")
                else:
                    logger.error(f"❌ Failed to send alert: {response.status_code}")
            except Exception as e:
                logger.error(f"❌ Error sending alert: {e}")

class NetworkMonitor:
    """Main network monitoring system"""
    
    def __init__(self, interface=None, model_path="lightgbm_optimized_model.pkl", 
                 orchestrator_url=None, node_id=None):
        self.interface = interface
        self.feature_extractor = NetworkFeatureExtractor()
        self.detector = IntrusionDetector(model_path)
        self.alert_manager = AlertManager(orchestrator_url, node_id)
        self.packet_count = 0
        self.alert_count = 0
        self.start_time = time.time()
        
    def packet_handler(self, packet):
        """Handle captured packets"""
        self.packet_count += 1
        
        try:
            # Extract features from packet
            result = self.feature_extractor.process_packet(packet)
            
            if result:
                features, flow_info = result
                
                # Run ML prediction
                prediction, probability = self.detector.predict(features)
                
                if prediction == 1:  # Attack detected
                    self.alert_count += 1
                    alert = self.alert_manager.create_alert(flow_info, probability, features)
                    self.alert_manager.send_alert(alert)
                
                # Log periodic stats
                if self.packet_count % 1000 == 0:
                    runtime = time.time() - self.start_time
                    logger.info(f"📊 Stats: {self.packet_count} packets, {self.alert_count} alerts, "
                              f"{runtime:.1f}s runtime, {len(self.feature_extractor.flows)} active flows")
        
        except Exception as e:
            logger.error(f"❌ Error processing packet: {e}")
    
    def start_monitoring(self):
        """Start network monitoring"""
        logger.info("🔍 Starting network monitoring...")
        logger.info(f"   Interface: {self.interface or 'all'}")
        logger.info(f"   Model: {self.detector.model_path}")
        logger.info(f"   Orchestrator: {self.alert_manager.orchestrator_url or 'local only'}")
        logger.info("-" * 50)
        
        try:
            sniff(
                iface=self.interface,
                prn=self.packet_handler,
                filter="ip",  # Only capture IP packets
                store=0  # Don't store packets in memory
            )
        except KeyboardInterrupt:
            logger.info("🛑 Monitoring stopped by user")
        except Exception as e:
            logger.error(f"❌ Monitoring error: {e}")

def main():
    parser = argparse.ArgumentParser(description="A.D.E.P.T. Edge Network Monitor")
    parser.add_argument(
        "--interface",
        help="Network interface to monitor (default: all interfaces)"
    )
    parser.add_argument(
        "--model",
        default="lightgbm_optimized_model.pkl",
        help="Path to trained ML model (default: lightgbm_optimized_model.pkl)"
    )
    parser.add_argument(
        "--orchestrator",
        help="Core Orchestrator URL for sending alerts"
    )
    parser.add_argument(
        "--node-id",
        help="Edge node ID (auto-generated if not provided)"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Alert threshold (0.0-1.0, default: 0.5)"
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Test mode: validate model loading and exit"
    )
    
    args = parser.parse_args()
    
    # Generate node ID if not provided
    if not args.node_id:
        import uuid
        args.node_id = f"edge-{uuid.uuid4().hex[:8]}"
    
    # Test mode
    if args.test:
        try:
            detector = IntrusionDetector(args.model)
            logger.info("✅ Model test successful")
            return
        except Exception as e:
            logger.error(f"❌ Model test failed: {e}")
            return
    
    # Start monitoring
    monitor = NetworkMonitor(
        interface=args.interface,
        model_path=args.model,
        orchestrator_url=args.orchestrator,
        node_id=args.node_id
    )
    
    # Set custom threshold if provided
    monitor.detector.alert_threshold = args.threshold
    
    monitor.start_monitoring()

if __name__ == "__main__":
    main()
