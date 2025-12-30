#!/usr/bin/env python3
"""
A.D.E.P.T. Comprehensive Edge Monitor
Advanced monitoring solution integrating Sentinel and Analyst models for:
- Network traffic analysis (Sentinel + Analyst)
- System log monitoring (Sentinel + Analyst)
- Real-time threat detection and classification
- Phone-home functionality with CNC server communication
"""

import os
import sys
import time
import json
import pickle
import threading
import argparse
import signal
import subprocess
import logging
from datetime import datetime, timedelta
from collections import deque, defaultdict
from queue import Queue
import warnings
warnings.filterwarnings('ignore')

try:
    import numpy as np
    import pandas as pd
    import lightgbm as lgb
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import LabelEncoder, RobustScaler
    from scapy.all import sniff, IP, TCP, UDP, ICMP
    import requests
    import psutil
except ImportError as e:
    print(f"❌ Missing required packages: {e}")
    print("Please install: pip install lightgbm pandas numpy scapy requests psutil scikit-learn")
    sys.exit(1)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class SentinelModel:
    """Sentinel binary classification model for initial screening"""
    
    def __init__(self, model_path):
        self.model_path = model_path
        self.model = None
        self.load_model()
        self.threshold = 0.5
    
    def load_model(self):
        """Load the trained Sentinel model"""
        try:
            with open(self.model_path, 'rb') as f:
                self.model = pickle.load(f)
            logger.info(f"✅ Loaded Sentinel model from {self.model_path}")
        except Exception as e:
            logger.error(f"❌ Failed to load Sentinel model: {e}")
            self.model = None
    
    def predict(self, features):
        """Binary prediction: 0=normal, 1=attack"""
        if self.model is None:
            return 0, 0.0
        
        try:
            features_array = np.array(features).reshape(1, -1)
            prob = self.model.predict_proba(features_array)[0][1]
            prediction = 1 if prob > self.threshold else 0
            return prediction, prob
        except Exception as e:
            logger.error(f"❌ Sentinel prediction failed: {e}")
            return 0, 0.0

class AnalystModel:
    """Analyst multi-class classification model for detailed threat analysis"""
    
    def __init__(self, model_path):
        self.model_path = model_path
        self.model = None
        self.scaler = None
        self.label_encoder = None
        self.feature_names = None
        self.load_model()
    
    def load_model(self):
        """Load the trained Analyst model with preprocessing artifacts"""
        try:
            with open(self.model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.label_encoder = model_data['label_encoder']
            self.feature_names = model_data['feature_names']
            
            logger.info(f"✅ Loaded Analyst model from {self.model_path}")
            logger.info(f"   Classes: {len(self.label_encoder.classes_)}")
        except Exception as e:
            logger.error(f"❌ Failed to load Analyst model: {e}")
            self.model = None
    
    def predict(self, features):
        """Multi-class prediction with attack type classification"""
        if self.model is None:
            return "unknown", 0.0, {}
        
        try:
            # Scale features
            features_scaled = self.scaler.transform([features])
            
            # Get prediction and probabilities
            prediction_encoded = self.model.predict(features_scaled)[0]
            probabilities = self.model.predict_proba(features_scaled)[0]
            
            # Decode prediction
            prediction_label = self.label_encoder.inverse_transform([prediction_encoded])[0]
            confidence = probabilities[prediction_encoded]
            
            # Get top predictions
            top_indices = np.argsort(probabilities)[::-1][:3]
            top_predictions = [
                (self.label_encoder.inverse_transform([idx])[0], probabilities[idx])
                for idx in top_indices
            ]
            
            return prediction_label, confidence, top_predictions
        except Exception as e:
            logger.error(f"❌ Analyst prediction failed: {e}")
            return "unknown", 0.0, {}

class NetworkFeatureExtractor:
    """Extract network flow features for ML inference"""
    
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
            'subflow_bwd_bytes', 'day_of_week', 'time_period'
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
        
        # Create bidirectional flow key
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
        
        # Determine direction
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
        
        # Subflow features
        subflow_fwd_packets = total_fwd
        subflow_fwd_bytes = sum(fwd_packets)
        subflow_bwd_packets = total_bwd
        subflow_bwd_bytes = sum(bwd_packets)
        
        # Temporal features
        now = datetime.now()
        day_of_week = now.weekday()
        hour = now.hour
        time_period = 0 if 6 <= hour < 12 else 1 if 12 <= hour < 18 else 2
        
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
            subflow_bwd_bytes,  # subflow_bwd_bytes
            day_of_week,  # day_of_week
            time_period  # time_period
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

class SystemLogMonitor:
    """Monitor system logs for suspicious activity"""
    
    def __init__(self, log_paths=None):
        self.log_paths = log_paths or [
            '/var/log/auth.log',
            '/var/log/syslog',
            '/var/log/kern.log',
            '/var/log/messages'
        ]
        self.active_logs = {}
        self.log_patterns = {
            'ssh_failed': r'Failed password for',
            'sudo_failed': r'sudo.*authentication failure',
            'privilege_escalation': r'su:|sudo:',
            'suspicious_login': r'Accepted password for.*from',
            'system_error': r'error|Error|ERROR',
            'network_anomaly': r'network|Network|NETWORK'
        }
        self.suspicious_events = deque(maxlen=1000)
    
    def start_monitoring(self):
        """Start monitoring system logs"""
        logger.info("📋 Starting system log monitoring...")
        
        for log_path in self.log_paths:
            if os.path.exists(log_path):
                try:
                    # Start tailing the log file
                    process = subprocess.Popen(
                        ['tail', '-f', log_path],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True
                    )
                    self.active_logs[log_path] = process
                    logger.info(f"✅ Monitoring {log_path}")
                except Exception as e:
                    logger.error(f"❌ Failed to start monitoring {log_path}: {e}")
    
    def stop_monitoring(self):
        """Stop monitoring system logs"""
        for log_path, process in self.active_logs.items():
            try:
                process.terminate()
                process.wait(timeout=5)
            except:
                process.kill()
        self.active_logs.clear()
        logger.info("🛑 System log monitoring stopped")
    
    def analyze_log_line(self, line, log_path):
        """Analyze a log line for suspicious patterns"""
        import re
        
        suspicious_score = 0
        detected_patterns = []
        
        for pattern_name, pattern in self.log_patterns.items():
            if re.search(pattern, line, re.IGNORECASE):
                suspicious_score += 1
                detected_patterns.append(pattern_name)
        
        if suspicious_score > 0:
            event = {
                'timestamp': datetime.utcnow().isoformat(),
                'log_path': log_path,
                'line': line.strip(),
                'suspicious_score': suspicious_score,
                'patterns': detected_patterns
            }
            self.suspicious_events.append(event)
            return event
        
        return None

class ComprehensiveMonitor:
    """Main comprehensive monitoring system"""
    
    def __init__(self, config):
        self.config = config
        self.running = False
        
        # Models
        self.sentinel_network = SentinelModel(config.get('sentinel_network_model'))
        self.analyst_network = AnalystModel(config.get('analyst_network_model'))
        self.sentinel_logs = SentinelModel(config.get('sentinel_logs_model'))
        self.analyst_logs = AnalystModel(config.get('analyst_logs_model'))
        
        # Components
        self.network_extractor = NetworkFeatureExtractor()
        self.log_monitor = SystemLogMonitor()
        
        # Statistics
        self.stats = {
            'start_time': None,
            'packets_processed': 0,
            'logs_processed': 0,
            'sentinel_alerts': 0,
            'analyst_alerts': 0,
            'flows_analyzed': 0
        }
        
        # Alert queue
        self.alert_queue = Queue()
        
        # Setup signal handling
        signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)
    
    def signal_handler(self, signum, frame):
        """Handle shutdown signals"""
        logger.info(f"📞 Received signal {signum}, shutting down...")
        self.stop()
    
    def packet_handler(self, packet):
        """Handle captured packets"""
        self.stats['packets_processed'] += 1
        
        try:
            # Extract features from packet
            result = self.network_extractor.process_packet(packet)
            
            if result:
                features, flow_info = result
                self.stats['flows_analyzed'] += 1
                
                # Sentinel screening
                sentinel_pred, sentinel_prob = self.sentinel_network.predict(features)
                
                if sentinel_pred == 1:  # Potential threat detected
                    self.stats['sentinel_alerts'] += 1
                    
                    # Analyst detailed analysis
                    analyst_pred, analyst_conf, top_preds = self.analyst_network.predict(features)
                    self.stats['analyst_alerts'] += 1
                    
                    # Create comprehensive alert
                    alert = {
                        'timestamp': datetime.utcnow().isoformat(),
                        'type': 'network_threat',
                        'severity': self.get_severity(sentinel_prob, analyst_conf),
                        'sentinel_probability': float(sentinel_prob),
                        'analyst_prediction': analyst_pred,
                        'analyst_confidence': float(analyst_conf),
                        'top_predictions': top_preds,
                        'flow_info': flow_info,
                        'features': features[:10],  # First 10 features for context
                        'description': f"Network threat detected: {analyst_pred} (Confidence: {analyst_conf:.2f})"
                    }
                    
                    self.alert_queue.put(alert)
                    self.log_alert(alert)
                
                # Log periodic stats
                if self.stats['packets_processed'] % 1000 == 0:
                    self.log_stats()
        
        except Exception as e:
            logger.error(f"❌ Error processing packet: {e}")
    
    def get_severity(self, sentinel_prob, analyst_conf):
        """Determine alert severity"""
        if sentinel_prob >= 0.9 and analyst_conf >= 0.8:
            return 'critical'
        elif sentinel_prob >= 0.7 and analyst_conf >= 0.6:
            return 'high'
        elif sentinel_prob >= 0.5 and analyst_conf >= 0.4:
            return 'medium'
        else:
            return 'low'
    
    def log_alert(self, alert):
        """Log alert to console and optionally send to CNC"""
        logger.warning(f"🚨 THREAT DETECTED: {alert['description']}")
        logger.warning(f"   Severity: {alert['severity'].upper()}")
        logger.warning(f"   Flow: {alert['flow_info']['src_ip']} -> {alert['flow_info']['dst_ip']}:{alert['flow_info']['dst_port']}")
        logger.warning(f"   Sentinel: {alert['sentinel_probability']:.3f}, Analyst: {alert['analyst_prediction']} ({alert['analyst_confidence']:.3f})")
        
        # Send to CNC server if configured
        if self.config.get('cnc_url'):
            self.send_to_cnc(alert)
    
    def send_to_cnc(self, alert):
        """Send alert to CNC server"""
        try:
            url = f"{self.config['cnc_url']}/alerts"
            response = requests.post(
                url,
                json=alert,
                headers={"Content-Type": "application/json"},
                timeout=5
            )
            if response.status_code == 200:
                logger.info("✅ Alert sent to CNC server")
            else:
                logger.error(f"❌ Failed to send alert to CNC: {response.status_code}")
        except Exception as e:
            logger.error(f"❌ Error sending alert to CNC: {e}")
    
    def log_stats(self):
        """Log periodic statistics"""
        runtime = time.time() - self.stats['start_time'] if self.stats['start_time'] else 0
        logger.info(f"📊 Stats: {self.stats['packets_processed']} packets, "
                   f"{self.stats['flows_analyzed']} flows, "
                   f"{self.stats['sentinel_alerts']} Sentinel alerts, "
                   f"{self.stats['analyst_alerts']} Analyst alerts, "
                   f"{runtime:.1f}s runtime")
    
    def start_monitoring(self):
        """Start comprehensive monitoring"""
        logger.info("🚀 Starting A.D.E.P.T. Comprehensive Monitor")
        logger.info(f"   Sentinel Network: {self.config.get('sentinel_network_model', 'Not loaded')}")
        logger.info(f"   Analyst Network: {self.config.get('analyst_network_model', 'Not loaded')}")
        logger.info(f"   Interface: {self.config.get('interface', 'all')}")
        logger.info(f"   CNC Server: {self.config.get('cnc_url', 'Not configured')}")
        logger.info("-" * 50)
        
        self.running = True
        self.stats['start_time'] = time.time()
        
        # Start system log monitoring
        self.log_monitor.start_monitoring()
        
        # Start network monitoring
        try:
            sniff(
                iface=self.config.get('interface'),
                prn=self.packet_handler,
                filter="ip",
                store=0
            )
        except KeyboardInterrupt:
            logger.info("🛑 Monitoring stopped by user")
        except Exception as e:
            logger.error(f"❌ Monitoring error: {e}")
        finally:
            self.stop()
    
    def stop(self):
        """Stop all monitoring"""
        logger.info("🛑 Stopping comprehensive monitoring...")
        
        self.running = False
        self.log_monitor.stop_monitoring()
        
        logger.info("✅ Comprehensive monitoring stopped")

def main():
    parser = argparse.ArgumentParser(description="A.D.E.P.T. Comprehensive Edge Monitor")
    parser.add_argument("--cnc-url", help="CNC server URL for alerts and phone-home")
    parser.add_argument("--interface", help="Network interface to monitor")
    parser.add_argument("--sentinel-network", default="lightgbm_optimized_model.pkl", help="Sentinel network model")
    parser.add_argument("--analyst-network", help="Analyst network model")
    parser.add_argument("--sentinel-logs", help="Sentinel logs model")
    parser.add_argument("--analyst-logs", help="Analyst logs model")
    parser.add_argument("--test", action="store_true", help="Test mode with mock data")
    
    args = parser.parse_args()
    
    # Configuration
    config = {
        'cnc_url': args.cnc_url,
        'interface': args.interface,
        'sentinel_network_model': args.sentinel_network,
        'analyst_network_model': args.analyst_network,
        'sentinel_logs_model': args.sentinel_logs,
        'analyst_logs_model': args.analyst_logs
    }
    
    # Test mode
    if args.test:
        logger.info("🧪 Running in test mode with mock data...")
        test_comprehensive_monitor(config)
        return
    
    # Start monitoring
    monitor = ComprehensiveMonitor(config)
    monitor.start_monitoring()

def test_comprehensive_monitor(config):
    """Test the comprehensive monitor with mock data"""
    logger.info("🧪 Testing comprehensive monitor with mock data...")
    
    # Create monitor
    monitor = ComprehensiveMonitor(config)
    
    # Generate mock network data
    mock_features = [
        80,  # destination_port
        1.5,  # flow_duration
        10,  # total_fwd_packets
        5,   # total_backward_packets
        1200,  # total_length_of_fwd_packets
        600,   # total_length_of_bwd_packets
        200,   # fwd_packet_length_max
        40,    # fwd_packet_length_min
        120,   # fwd_packet_length_mean
        50,    # fwd_packet_length_std
        150,   # bwd_packet_length_max
        30,    # bwd_packet_length_min
        120,   # bwd_packet_length_mean
        40,    # bwd_packet_length_std
        1200,  # flow_bytes_s
        10,    # flow_packets_s
        0.1,   # flow_iat_mean
        0.05,  # flow_iat_std
        0.5,   # flow_iat_max
        0.01,  # flow_iat_min
        1.0,   # fwd_iat_total
        0.1,   # fwd_iat_mean
        0.05,  # fwd_iat_std
        0.3,   # fwd_iat_max
        0.01,  # fwd_iat_min
        0.5,   # bwd_iat_total
        0.1,   # bwd_iat_mean
        0.03,  # bwd_iat_std
        0.2,   # bwd_iat_max
        0.01,  # bwd_iat_min
        6.7,   # fwd_packets_s
        3.3,   # bwd_packets_s
        30,    # min_packet_length
        200,   # max_packet_length
        120,   # packet_length_mean
        50,    # packet_length_std
        2500,  # packet_length_variance
        0.5,   # down_up_ratio
        120,   # average_packet_size
        120,   # avg_fwd_segment_size
        120,   # avg_bwd_segment_size
        10,    # subflow_fwd_packets
        1200,  # subflow_fwd_bytes
        5,     # subflow_bwd_packets
        600,   # subflow_bwd_bytes
        1,     # day_of_week
        1      # time_period
    ]
    
    mock_flow_info = {
        'flow_key': '192.168.1.100:12345-192.168.1.200:80-6',
        'src_ip': '192.168.1.100',
        'dst_ip': '192.168.1.200',
        'dst_port': 80,
        'protocol': 6,
        'duration': 1.5,
        'packet_count': 15
    }
    
    # Test Sentinel prediction
    logger.info("🔍 Testing Sentinel network model...")
    sentinel_pred, sentinel_prob = monitor.sentinel_network.predict(mock_features)
    logger.info(f"   Sentinel prediction: {sentinel_pred} (probability: {sentinel_prob:.3f})")
    
    # Test Analyst prediction
    logger.info("🔍 Testing Analyst network model...")
    analyst_pred, analyst_conf, top_preds = monitor.analyst_network.predict(mock_features)
    logger.info(f"   Analyst prediction: {analyst_pred} (confidence: {analyst_conf:.3f})")
    logger.info(f"   Top predictions: {top_preds}")
    
    # Test alert generation
    if sentinel_pred == 1:
        alert = {
            'timestamp': datetime.utcnow().isoformat(),
            'type': 'network_threat',
            'severity': monitor.get_severity(sentinel_prob, analyst_conf),
            'sentinel_probability': float(sentinel_prob),
            'analyst_prediction': analyst_pred,
            'analyst_confidence': float(analyst_conf),
            'top_predictions': top_preds,
            'flow_info': mock_flow_info,
            'features': mock_features[:10],
            'description': f"Network threat detected: {analyst_pred} (Confidence: {analyst_conf:.2f})"
        }
        
        logger.info("🚨 Generated test alert:")
        logger.info(f"   Severity: {alert['severity']}")
        logger.info(f"   Description: {alert['description']}")
        logger.info(f"   Flow: {alert['flow_info']['src_ip']} -> {alert['flow_info']['dst_ip']}:{alert['flow_info']['dst_port']}")
    
    logger.info("✅ Comprehensive monitor test completed")

if __name__ == "__main__":
    main()
