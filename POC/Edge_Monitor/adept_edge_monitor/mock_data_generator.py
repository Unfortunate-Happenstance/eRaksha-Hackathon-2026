#!/usr/bin/env python3
"""
A.D.E.P.T. Mock Data Generator
Generates realistic mock network traffic and system logs for testing
"""

import random
import time
import json
import logging
import uuid
from datetime import datetime, timedelta
from collections import defaultdict
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class MockNetworkTrafficGenerator:
    """Generate realistic mock network traffic patterns"""
    
    def __init__(self):
        self.attack_types = [
            'DoS Hulk', 'PortScan', 'DDoS', 'DoS GoldenEye', 'FTP-Patator',
            'SSH-Patator', 'DoS slowloris', 'DoS Slowhttptest', 'Bot',
            'Web Attack - Brute Force', 'Web Attack - XSS', 'Infiltration',
            'Web Attack - Sql Injection', 'Heartbleed', 'normal'
        ]
        
        self.attack_patterns = {
            'DoS Hulk': {
                'packet_count_range': (1000, 5000),
                'packet_size_range': (100, 1500),
                'duration_range': (1, 10),
                'port_range': (80, 443),
                'flow_rate_range': (100, 1000)
            },
            'PortScan': {
                'packet_count_range': (50, 200),
                'packet_size_range': (40, 100),
                'duration_range': (0.1, 2),
                'port_range': (1, 65535),
                'flow_rate_range': (10, 100)
            },
            'DDoS': {
                'packet_count_range': (2000, 10000),
                'packet_size_range': (200, 1500),
                'duration_range': (5, 30),
                'port_range': (80, 443),
                'flow_rate_range': (200, 2000)
            },
            'normal': {
                'packet_count_range': (5, 50),
                'packet_size_range': (500, 1500),
                'duration_range': (0.5, 5),
                'port_range': (80, 443),
                'flow_rate_range': (1, 10)
            }
        }
        
        self.ip_ranges = [
            '192.168.1.', '192.168.2.', '10.0.0.', '172.16.0.',
            '203.0.113.', '198.51.100.', '8.8.8.', '1.1.1.'
        ]
    
    def generate_flow_features(self, attack_type='normal'):
        """Generate realistic flow features for a specific attack type"""
        pattern = self.attack_patterns.get(attack_type, self.attack_patterns['normal'])
        
        # Basic flow information
        packet_count = random.randint(*pattern['packet_count_range'])
        duration = random.uniform(*pattern['duration_range'])
        dst_port = random.randint(*pattern['port_range'])
        
        # Split packets between forward and backward
        fwd_packets = random.randint(packet_count // 2, packet_count)
        bwd_packets = packet_count - fwd_packets
        
        # Generate packet sizes
        fwd_sizes = [random.randint(*pattern['packet_size_range']) for _ in range(fwd_packets)]
        bwd_sizes = [random.randint(*pattern['packet_size_range']) for _ in range(bwd_packets)]
        
        # Calculate statistics
        fwd_total_bytes = sum(fwd_sizes)
        bwd_total_bytes = sum(bwd_sizes)
        total_bytes = fwd_total_bytes + bwd_total_bytes
        
        # Flow rates
        flow_bytes_s = total_bytes / duration if duration > 0 else 0
        flow_packets_s = packet_count / duration if duration > 0 else 0
        fwd_packets_s = fwd_packets / duration if duration > 0 else 0
        bwd_packets_s = bwd_packets / duration if duration > 0 else 0
        
        # Packet length statistics
        all_sizes = fwd_sizes + bwd_sizes
        fwd_len_max = max(fwd_sizes) if fwd_sizes else 0
        fwd_len_min = min(fwd_sizes) if fwd_sizes else 0
        fwd_len_mean = np.mean(fwd_sizes) if fwd_sizes else 0
        fwd_len_std = np.std(fwd_sizes) if len(fwd_sizes) > 1 else 0
        
        bwd_len_max = max(bwd_sizes) if bwd_sizes else 0
        bwd_len_min = min(bwd_sizes) if bwd_sizes else 0
        bwd_len_mean = np.mean(bwd_sizes) if bwd_sizes else 0
        bwd_len_std = np.std(bwd_sizes) if len(bwd_sizes) > 1 else 0
        
        # Inter-arrival times (simulated)
        flow_iat_mean = random.uniform(0.001, 0.1)
        flow_iat_std = flow_iat_mean * random.uniform(0.1, 0.5)
        flow_iat_max = flow_iat_mean + random.uniform(0.1, 0.5)
        flow_iat_min = max(0.001, flow_iat_mean - random.uniform(0.01, 0.1))
        
        # Forward IAT
        fwd_iat_total = flow_iat_mean * fwd_packets
        fwd_iat_mean_val = flow_iat_mean
        fwd_iat_std_val = flow_iat_std
        fwd_iat_max_val = flow_iat_max
        fwd_iat_min_val = flow_iat_min
        
        # Backward IAT
        bwd_iat_total = flow_iat_mean * bwd_packets
        bwd_iat_mean_val = flow_iat_mean
        bwd_iat_std_val = flow_iat_std
        bwd_iat_max_val = flow_iat_max
        bwd_iat_min_val = flow_iat_min
        
        # Packet length statistics
        min_pkt_len = min(all_sizes) if all_sizes else 0
        max_pkt_len = max(all_sizes) if all_sizes else 0
        pkt_len_mean = np.mean(all_sizes) if all_sizes else 0
        pkt_len_std = np.std(all_sizes) if len(all_sizes) > 1 else 0
        pkt_len_var = np.var(all_sizes) if len(all_sizes) > 1 else 0
        
        # Ratios and averages
        down_up_ratio = bwd_total_bytes / max(fwd_total_bytes, 1)
        avg_pkt_size = pkt_len_mean
        avg_fwd_seg_size = fwd_len_mean
        avg_bwd_seg_size = bwd_len_mean
        
        # Subflow features
        subflow_fwd_packets = fwd_packets
        subflow_fwd_bytes = fwd_total_bytes
        subflow_bwd_packets = bwd_packets
        subflow_bwd_bytes = bwd_total_bytes
        
        # Temporal features
        now = datetime.now()
        day_of_week = now.weekday()
        hour = now.hour
        time_period = 0 if 6 <= hour < 12 else 1 if 12 <= hour < 18 else 2
        
        # Create feature vector
        features = [
            dst_port,  # destination_port
            duration,  # flow_duration
            fwd_packets,  # total_fwd_packets
            bwd_packets,  # total_backward_packets
            fwd_total_bytes,  # total_length_of_fwd_packets
            bwd_total_bytes,  # total_length_of_bwd_packets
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
            fwd_iat_mean_val,  # fwd_iat_mean
            fwd_iat_std_val,  # fwd_iat_std
            fwd_iat_max_val,  # fwd_iat_max
            fwd_iat_min_val,  # fwd_iat_min
            bwd_iat_total,  # bwd_iat_total
            bwd_iat_mean_val,  # bwd_iat_mean
            bwd_iat_std_val,  # bwd_iat_std
            bwd_iat_max_val,  # bwd_iat_max
            bwd_iat_min_val,  # bwd_iat_min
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
        
        return features, attack_type
    
    def generate_flow_info(self, attack_type='normal'):
        """Generate realistic flow information"""
        src_ip = f"{random.choice(self.ip_ranges)}{random.randint(1, 254)}"
        dst_ip = f"{random.choice(self.ip_ranges)}{random.randint(1, 254)}"
        
        # Avoid same IP for src and dst
        while src_ip == dst_ip:
            dst_ip = f"{random.choice(self.ip_ranges)}{random.randint(1, 254)}"
        
        pattern = self.attack_patterns.get(attack_type, self.attack_patterns['normal'])
        dst_port = random.randint(*pattern['port_range'])
        duration = random.uniform(*pattern['duration_range'])
        packet_count = random.randint(*pattern['packet_count_range'])
        
        return {
            'flow_key': f"{src_ip}:{random.randint(1024, 65535)}-{dst_ip}:{dst_port}-6",
            'src_ip': src_ip,
            'dst_ip': dst_ip,
            'dst_port': dst_port,
            'protocol': 6,  # TCP
            'duration': duration,
            'packet_count': packet_count
        }

class MockSystemLogGenerator:
    """Generate realistic mock system log entries"""
    
    def __init__(self):
        self.log_patterns = {
            'ssh_success': [
                'Accepted password for {user} from {ip} port {port} ssh2',
                'Accepted publickey for {user} from {ip} port {port} ssh2',
                'Accepted keyboard-interactive/pam for {user} from {ip} port {port} ssh2'
            ],
            'ssh_failed': [
                'Failed password for {user} from {ip} port {port} ssh2',
                'Failed publickey for {user} from {ip} port {port} ssh2',
                'Invalid user {user} from {ip} port {port} ssh2'
            ],
            'sudo_activity': [
                '{user} : TTY=pts/0 ; PWD=/home/{user} ; USER=root ; COMMAND=/bin/ls',
                '{user} : TTY=pts/1 ; PWD=/home/{user} ; USER=root ; COMMAND=/usr/bin/apt update',
                '{user} : TTY=pts/2 ; PWD=/home/{user} ; USER=root ; COMMAND=/bin/systemctl restart apache2'
            ],
            'system_error': [
                'kernel: [ERROR] Out of memory: Kill process {pid} ({process}) score {score} or sacrifice child',
                'systemd[1]: Failed to start {service} service',
                'apache2: [error] [client {ip}] File does not exist: /var/www/html/{file}'
            ],
            'network_activity': [
                'NetworkManager[1234]: <info>  [1234567890.1234] device (eth0): state change: ip-config -> ip-check',
                'dhcpcd[5678]: eth0: leased {ip} for 86400 seconds',
                'sshd[9012]: Connection from {ip} port {port} on {interface}'
            ]
        }
        
        self.users = ['admin', 'user', 'root', 'ubuntu', 'debian', 'test', 'guest']
        self.ips = ['192.168.1.100', '192.168.1.101', '10.0.0.50', '172.16.0.10']
        self.services = ['apache2', 'nginx', 'mysql', 'postgresql', 'docker']
        self.processes = ['chrome', 'firefox', 'python', 'node', 'java']
    
    def generate_log_entry(self, log_type='normal'):
        """Generate a realistic log entry"""
        timestamp = datetime.now().strftime('%b %d %H:%M:%S')
        hostname = 'edge-node'
        
        if log_type == 'ssh_success':
            pattern = random.choice(self.log_patterns['ssh_success'])
            user = random.choice(self.users)
            ip = random.choice(self.ips)
            port = random.randint(40000, 65535)
            message = pattern.format(user=user, ip=ip, port=port)
        
        elif log_type == 'ssh_failed':
            pattern = random.choice(self.log_patterns['ssh_failed'])
            user = random.choice(self.users)
            ip = random.choice(self.ips)
            port = random.randint(40000, 65535)
            message = pattern.format(user=user, ip=ip, port=port)
        
        elif log_type == 'sudo_activity':
            pattern = random.choice(self.log_patterns['sudo_activity'])
            user = random.choice(self.users)
            message = pattern.format(user=user)
        
        elif log_type == 'system_error':
            pattern = random.choice(self.log_patterns['system_error'])
            if '{pid}' in pattern:
                pid = random.randint(1000, 9999)
                process = random.choice(self.processes)
                score = random.randint(100, 1000)
                message = pattern.format(pid=pid, process=process, score=score)
            elif '{service}' in pattern:
                service = random.choice(self.services)
                message = pattern.format(service=service)
            else:
                ip = random.choice(self.ips)
                file = f"file{random.randint(1, 100)}.html"
                message = pattern.format(ip=ip, file=file)
        
        elif log_type == 'network_activity':
            pattern = random.choice(self.log_patterns['network_activity'])
            if '{ip}' in pattern:
                ip = random.choice(self.ips)
                port = random.randint(40000, 65535)
                interface = random.choice(['eth0', 'wlan0', 'lo'])
                message = pattern.format(ip=ip, port=port, interface=interface)
            else:
                message = pattern
        
        else:  # normal
            message = f"systemd[1]: Started {random.choice(self.services)} service"
        
        return f"{timestamp} {hostname} {message}"

class MockDataGenerator:
    """Main mock data generator"""
    
    def __init__(self):
        self.network_generator = MockNetworkTrafficGenerator()
        self.log_generator = MockSystemLogGenerator()
        self.generated_data = {
            'network_flows': [],
            'log_entries': [],
            'alerts': []
        }
    
    def generate_network_data(self, count=100, attack_ratio=0.3):
        """Generate mock network flow data"""
        logger.info(f"🌐 Generating {count} network flows (attack ratio: {attack_ratio:.1%})...")
        
        for i in range(count):
            # Determine if this should be an attack
            is_attack = random.random() < attack_ratio
            
            if is_attack:
                # Choose random attack type (excluding normal)
                attack_types = [t for t in self.network_generator.attack_types if t != 'normal']
                attack_type = random.choice(attack_types)
            else:
                attack_type = 'normal'
            
            # Generate features and flow info
            features, predicted_type = self.network_generator.generate_flow_features(attack_type)
            flow_info = self.network_generator.generate_flow_info(attack_type)
            
            # Create flow data
            flow_data = {
                'timestamp': datetime.utcnow().isoformat(),
                'flow_info': flow_info,
                'features': features,
                'attack_type': attack_type,
                'predicted_type': predicted_type
            }
            
            self.generated_data['network_flows'].append(flow_data)
        
        logger.info(f"✅ Generated {len(self.generated_data['network_flows'])} network flows")
    
    def generate_log_data(self, count=50, suspicious_ratio=0.2):
        """Generate mock system log data"""
        logger.info(f"📋 Generating {count} log entries (suspicious ratio: {suspicious_ratio:.1%})...")
        
        log_types = ['ssh_success', 'ssh_failed', 'sudo_activity', 'system_error', 'network_activity', 'normal']
        
        for i in range(count):
            # Determine if this should be suspicious
            is_suspicious = random.random() < suspicious_ratio
            
            if is_suspicious:
                # Choose suspicious log type
                suspicious_types = ['ssh_failed', 'system_error']
                log_type = random.choice(suspicious_types)
            else:
                # Choose normal log type
                normal_types = ['ssh_success', 'sudo_activity', 'network_activity', 'normal']
                log_type = random.choice(normal_types)
            
            # Generate log entry
            log_entry = self.log_generator.generate_log_entry(log_type)
            
            # Create log data
            log_data = {
                'timestamp': datetime.utcnow().isoformat(),
                'log_type': log_type,
                'entry': log_entry,
                'suspicious': is_suspicious
            }
            
            self.generated_data['log_entries'].append(log_data)
        
        logger.info(f"✅ Generated {len(self.generated_data['log_entries'])} log entries")
    
    def generate_alerts(self, count=20):
        """Generate mock security alerts"""
        logger.info(f"🚨 Generating {count} security alerts...")
        
        alert_types = ['network_intrusion', 'suspicious_login', 'privilege_escalation', 'system_anomaly']
        severities = ['low', 'medium', 'high', 'critical']
        
        for i in range(count):
            alert_type = random.choice(alert_types)
            severity = random.choice(severities)
            
            # Generate alert data
            alert_data = {
                'timestamp': datetime.utcnow().isoformat(),
                'alert_id': f"alert-{uuid.uuid4().hex[:8]}",
                'type': alert_type,
                'severity': severity,
                'description': f"Mock {alert_type} detected",
                'source_ip': f"{random.choice(self.network_generator.ip_ranges)}{random.randint(1, 254)}",
                'target_ip': f"{random.choice(self.network_generator.ip_ranges)}{random.randint(1, 254)}",
                'confidence': random.uniform(0.5, 1.0),
                'details': {
                    'attack_type': random.choice(self.network_generator.attack_types),
                    'port': random.randint(1, 65535),
                    'protocol': random.choice(['TCP', 'UDP', 'ICMP']),
                    'packet_count': random.randint(10, 1000)
                }
            }
            
            self.generated_data['alerts'].append(alert_data)
        
        logger.info(f"✅ Generated {len(self.generated_data['alerts'])} alerts")
    
    def save_to_file(self, filename='mock_data.json'):
        """Save generated data to file"""
        try:
            with open(filename, 'w') as f:
                json.dump(self.generated_data, f, indent=2)
            logger.info(f"💾 Saved mock data to {filename}")
        except Exception as e:
            logger.error(f"❌ Failed to save mock data: {e}")
    
    def print_summary(self):
        """Print summary of generated data"""
        logger.info("📊 Generated Data Summary:")
        logger.info(f"   Network flows: {len(self.generated_data['network_flows'])}")
        logger.info(f"   Log entries: {len(self.generated_data['log_entries'])}")
        logger.info(f"   Alerts: {len(self.generated_data['alerts'])}")
        
        # Count attack types
        attack_counts = defaultdict(int)
        for flow in self.generated_data['network_flows']:
            attack_counts[flow['attack_type']] += 1
        
        logger.info("   Attack type distribution:")
        for attack_type, count in attack_counts.items():
            logger.info(f"     {attack_type}: {count}")
        
        # Count suspicious logs
        suspicious_count = sum(1 for log in self.generated_data['log_entries'] if log['suspicious'])
        logger.info(f"   Suspicious log entries: {suspicious_count}")
        
        # Count alert severities
        severity_counts = defaultdict(int)
        for alert in self.generated_data['alerts']:
            severity_counts[alert['severity']] += 1
        
        logger.info("   Alert severity distribution:")
        for severity, count in severity_counts.items():
            logger.info(f"     {severity}: {count}")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="A.D.E.P.T. Mock Data Generator")
    parser.add_argument("--network-flows", type=int, default=100, help="Number of network flows to generate")
    parser.add_argument("--log-entries", type=int, default=50, help="Number of log entries to generate")
    parser.add_argument("--alerts", type=int, default=20, help="Number of alerts to generate")
    parser.add_argument("--attack-ratio", type=float, default=0.3, help="Ratio of attack flows (0.0-1.0)")
    parser.add_argument("--suspicious-ratio", type=float, default=0.2, help="Ratio of suspicious logs (0.0-1.0)")
    parser.add_argument("--output", default="mock_data.json", help="Output file name")
    parser.add_argument("--summary", action="store_true", help="Print summary and exit")
    
    args = parser.parse_args()
    
    # Create generator
    generator = MockDataGenerator()
    
    # Generate data
    generator.generate_network_data(args.network_flows, args.attack_ratio)
    generator.generate_log_data(args.log_entries, args.suspicious_ratio)
    generator.generate_alerts(args.alerts)
    
    # Save to file
    generator.save_to_file(args.output)
    
    # Print summary
    generator.print_summary()
    
    if args.summary:
        logger.info("✅ Mock data generation completed")

if __name__ == "__main__":
    main()
