import time
from scapy.all import sniff, conf
import statistics
import threading
import csv
import pandas as pd
from datetime import datetime
import os
import numpy as np

# Configure Scapy for better macOS compatibility
conf.use_pcap = True  # Use libpcap instead of native sockets
conf.sniff_promisc = False  # Disable promiscuous mode

# Dictionary to store active flows.
active_flows = {}
active_flows_lock = threading.Lock()  # Thread safety
FLOW_TIMEOUT = 60  # seconds
MIN_PACKETS_FOR_FLOW = 2  # Ignore single-packet flows

# CSV output configuration
OUTPUT_CSV = "/Users/nakshatpandey/AI Hackathon/Genesis-Hackathon-2025/captured_flows.csv"
csv_lock = threading.Lock()

def get_cic_columns():
    """Get the column structure from CIC IDS dataset"""
    try:
        # Load a sample from Monday dataset to get column structure
        monday_df = pd.read_csv('/Users/nakshatpandey/AI Hackathon/Genesis-Hackathon-2025/archive/Monday-WorkingHours.pcap_ISCX.csv', nrows=1)
        return [col.strip() for col in monday_df.columns.tolist()]
    except:
        # Fallback to known CIC IDS column structure
        return [
            'Destination Port', 'Flow Duration', 'Total Fwd Packets', 'Total Backward Packets',
            'Total Length of Fwd Packets', 'Total Length of Bwd Packets', 'Fwd Packet Length Max',
            'Fwd Packet Length Min', 'Fwd Packet Length Mean', 'Fwd Packet Length Std',
            'Bwd Packet Length Max', 'Bwd Packet Length Min', 'Bwd Packet Length Mean',
            'Bwd Packet Length Std', 'Flow Bytes/s', 'Flow Packets/s', 'Flow IAT Mean',
            'Flow IAT Std', 'Flow IAT Max', 'Flow IAT Min', 'Fwd IAT Total', 'Fwd IAT Mean',
            'Fwd IAT Std', 'Fwd IAT Max', 'Fwd IAT Min', 'Bwd IAT Total', 'Bwd IAT Mean',
            'Bwd IAT Std', 'Bwd IAT Max', 'Bwd IAT Min', 'Fwd PSH Flags', 'Bwd PSH Flags',
            'Fwd URG Flags', 'Bwd URG Flags', 'Fwd Header Length', 'Bwd Header Length',
            'Fwd Packets/s', 'Bwd Packets/s', 'Min Packet Length', 'Max Packet Length',
            'Packet Length Mean', 'Packet Length Std', 'Packet Length Variance', 'FIN Flag Count',
            'SYN Flag Count', 'RST Flag Count', 'PSH Flag Count', 'ACK Flag Count',
            'URG Flag Count', 'CWE Flag Count', 'ECE Flag Count', 'Down/Up Ratio',
            'Average Packet Size', 'Avg Fwd Segment Size', 'Avg Bwd Segment Size',
            'Fwd Header Length.1', 'Fwd Avg Bytes/Bulk', 'Fwd Avg Packets/Bulk',
            'Fwd Avg Bulk Rate', 'Bwd Avg Bytes/Bulk', 'Bwd Avg Packets/Bulk',
            'Bwd Avg Bulk Rate', 'Subflow Fwd Packets', 'Subflow Fwd Bytes',
            'Subflow Bwd Packets', 'Subflow Bwd Bytes', 'Init_Win_bytes_forward',
            'Init_Win_bytes_backward', 'act_data_pkt_fwd', 'min_seg_size_forward',
            'Active Mean', 'Active Std', 'Active Max', 'Active Min', 'Idle Mean',
            'Idle Std', 'Idle Max', 'Idle Min', 'Label'
        ]

def initialize_csv():
    """Initialize CSV file with CIC IDS column headers"""
    columns = get_cic_columns()
    
    if not os.path.exists(OUTPUT_CSV):
        with open(OUTPUT_CSV, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(columns)
        print(f"📄 Initialized CSV file: {OUTPUT_CSV}")

def create_flow_key(src_ip, src_port, dst_ip, dst_port, protocol):
    """Create a normalized flow key that treats bidirectional traffic as same flow"""
    # Always put the "smaller" endpoint first for consistency
    # This ensures both directions of the same flow have the same key
    if (src_ip, src_port) < (dst_ip, dst_port):
        return (src_ip, src_port, dst_ip, dst_port, protocol)
    else:
        return (dst_ip, dst_port, src_ip, src_port, protocol)

def is_forward_direction(packet_src_ip, packet_src_port, packet_dst_ip, packet_dst_port, flow_key):
    """Determine if this packet is in the forward direction of the flow"""
    src_ip, src_port, dst_ip, dst_port, protocol = flow_key
    # Forward direction: packet matches the flow key's src->dst direction
    return (packet_src_ip == src_ip and packet_src_port == src_port and 
            packet_dst_ip == dst_ip and packet_dst_port == dst_port)

def calculate_flow_features(flow_data, flow_key):
    """
    Calculates statistical features from a completed flow in CIC IDS format.
    Now handles both forward and backward packets.
    """
    fwd_packets = flow_data['fwd_packets']
    bwd_packets = flow_data['bwd_packets']
    monotonic_duration = flow_data['monotonic_duration']
    
    total_packets = len(fwd_packets) + len(bwd_packets)
    if total_packets < MIN_PACKETS_FOR_FLOW:
        return None
    
    # --- RELIABLE Duration Calculation using Monotonic Clock ---
    duration = monotonic_duration
    
    print(f"🕐 BIDIRECTIONAL FLOW LOG for {flow_key}:")
    print(f"   Forward packets: {len(fwd_packets)}")
    print(f"   Backward packets: {len(bwd_packets)}")
    print(f"   Total packets: {total_packets}")
    print(f"   Monotonic duration: {duration:.6f} seconds")
    
    # Sanity check: reject impossible durations
    if duration < 0 or duration > 3600:  # Negative or > 1 hour
        print(f"❌ REJECTING flow with invalid monotonic duration: {duration} seconds")
        return None
    
    # Basic flow info
    src_ip, src_port, dst_ip, dst_port, protocol = flow_key
    
    features = {}
    
    # Initialize all CIC columns with NaN (not measured)
    cic_columns = get_cic_columns()
    for col in cic_columns:
        features[col] = np.nan
    
    # --- FEATURES WE CAN CALCULATE ---
    
    # Basic flow information
    features['Destination Port'] = dst_port
    features['Flow Duration'] = int(duration)  # Convert to microseconds like CIC
    features['Total Fwd Packets'] = len(fwd_packets)
    features['Total Backward Packets'] = len(bwd_packets)
    
    # Calculate packet lengths
    fwd_lengths = [pkt[1] for pkt in fwd_packets]  # Extract lengths
    bwd_lengths = [pkt[1] for pkt in bwd_packets]
    
    features['Total Length of Fwd Packets'] = sum(fwd_lengths)
    features['Total Length of Bwd Packets'] = sum(bwd_lengths)
    
    # Forward packet length statistics
    if fwd_lengths:
        features['Fwd Packet Length Max'] = max(fwd_lengths)
        features['Fwd Packet Length Min'] = min(fwd_lengths)
        features['Fwd Packet Length Mean'] = statistics.mean(fwd_lengths)
        if len(fwd_lengths) > 1:
            features['Fwd Packet Length Std'] = statistics.stdev(fwd_lengths)
        else:
            features['Fwd Packet Length Std'] = 0
    else:
        features['Fwd Packet Length Max'] = 0
        features['Fwd Packet Length Min'] = 0
        features['Fwd Packet Length Mean'] = 0
        features['Fwd Packet Length Std'] = 0
    
    # Backward packet length statistics
    if bwd_lengths:
        features['Bwd Packet Length Max'] = max(bwd_lengths)
        features['Bwd Packet Length Min'] = min(bwd_lengths)
        features['Bwd Packet Length Mean'] = statistics.mean(bwd_lengths)
        if len(bwd_lengths) > 1:
            features['Bwd Packet Length Std'] = statistics.stdev(bwd_lengths)
        else:
            features['Bwd Packet Length Std'] = 0
    else:
        features['Bwd Packet Length Max'] = 0
        features['Bwd Packet Length Min'] = 0
        features['Bwd Packet Length Mean'] = 0
        features['Bwd Packet Length Std'] = 0
    
    # Flow rates (using reliable monotonic duration)
    total_bytes = sum(fwd_lengths) + sum(bwd_lengths)
    if duration > 0:
        features['Flow Bytes/s'] = total_bytes / duration
        features['Flow Packets/s'] = total_packets / duration
        features['Fwd Packets/s'] = len(fwd_packets) / duration
        features['Bwd Packets/s'] = len(bwd_packets) / duration
    else:
        features['Flow Bytes/s'] = 0
        features['Flow Packets/s'] = 0
        features['Fwd Packets/s'] = 0
        features['Bwd Packets/s'] = 0
    
    # Inter-Arrival Time (IAT) Calculation
    # Combine all packets and sort by monotonic time for overall flow IAT
    all_packets = [(pkt[2], 'fwd') for pkt in fwd_packets] + [(pkt[2], 'bwd') for pkt in bwd_packets]
    all_packets.sort(key=lambda x: x[0])  # Sort by monotonic time
    
    if len(all_packets) > 1:
        all_monotonic_times = [pkt[0] for pkt in all_packets]
        flow_iats = [(all_monotonic_times[i] - all_monotonic_times[i-1]) for i in range(1, len(all_monotonic_times))]
        valid_flow_iats = [iat for iat in flow_iats if 0 <= iat <= 60]
        
        if valid_flow_iats:
            features['Flow IAT Mean'] = statistics.mean(valid_flow_iats)
            features['Flow IAT Max'] = max(valid_flow_iats)
            features['Flow IAT Min'] = min(valid_flow_iats)
            if len(valid_flow_iats) > 1:
                features['Flow IAT Std'] = statistics.stdev(valid_flow_iats)
            else:
                features['Flow IAT Std'] = 0
        else:
            features['Flow IAT Mean'] = 0
            features['Flow IAT Max'] = 0
            features['Flow IAT Min'] = 0
            features['Flow IAT Std'] = 0
    
    # Forward IAT calculation
    if len(fwd_packets) > 1:
        fwd_monotonic_times = [pkt[2] for pkt in sorted(fwd_packets, key=lambda x: x[2])]
        fwd_iats = [(fwd_monotonic_times[i] - fwd_monotonic_times[i-1]) for i in range(1, len(fwd_monotonic_times))]
        valid_fwd_iats = [iat for iat in fwd_iats if 0 <= iat <= 60]
        
        if valid_fwd_iats:
            features['Fwd IAT Mean'] = statistics.mean(valid_fwd_iats)
            features['Fwd IAT Max'] = max(valid_fwd_iats)
            features['Fwd IAT Min'] = min(valid_fwd_iats)
            features['Fwd IAT Total'] = sum(valid_fwd_iats)
            if len(valid_fwd_iats) > 1:
                features['Fwd IAT Std'] = statistics.stdev(valid_fwd_iats)
            else:
                features['Fwd IAT Std'] = 0
    
    # Backward IAT calculation
    if len(bwd_packets) > 1:
        bwd_monotonic_times = [pkt[2] for pkt in sorted(bwd_packets, key=lambda x: x[2])]
        bwd_iats = [(bwd_monotonic_times[i] - bwd_monotonic_times[i-1]) for i in range(1, len(bwd_monotonic_times))]
        valid_bwd_iats = [iat for iat in bwd_iats if 0 <= iat <= 60]
        
        if valid_bwd_iats:
            features['Bwd IAT Mean'] = statistics.mean(valid_bwd_iats)
            features['Bwd IAT Max'] = max(valid_bwd_iats)
            features['Bwd IAT Min'] = min(valid_bwd_iats)
            features['Bwd IAT Total'] = sum(valid_bwd_iats)
            if len(valid_bwd_iats) > 1:
                features['Bwd IAT Std'] = statistics.stdev(valid_bwd_iats)
            else:
                features['Bwd IAT Std'] = 0
    
    # Overall packet size statistics
    all_lengths = fwd_lengths + bwd_lengths
    if all_lengths:
        features['Min Packet Length'] = min(all_lengths)
        features['Max Packet Length'] = max(all_lengths)
        features['Packet Length Mean'] = statistics.mean(all_lengths)
        features['Average Packet Size'] = statistics.mean(all_lengths)
        if len(all_lengths) > 1:
            features['Packet Length Std'] = statistics.stdev(all_lengths)
            features['Packet Length Variance'] = statistics.variance(all_lengths)
        else:
            features['Packet Length Std'] = 0
            features['Packet Length Variance'] = 0
    
    # Average segment sizes
    features['Avg Fwd Segment Size'] = statistics.mean(fwd_lengths) if fwd_lengths else 0
    features['Avg Bwd Segment Size'] = statistics.mean(bwd_lengths) if bwd_lengths else 0
    
    # Down/Up ratio (backward bytes / forward bytes)
    if sum(fwd_lengths) > 0:
        features['Down/Up Ratio'] = sum(bwd_lengths) / sum(fwd_lengths)
    else:
        features['Down/Up Ratio'] = 0
    
    # Subflow features
    features['Subflow Fwd Packets'] = len(fwd_packets)
    features['Subflow Fwd Bytes'] = sum(fwd_lengths)
    features['Subflow Bwd Packets'] = len(bwd_packets)
    features['Subflow Bwd Bytes'] = sum(bwd_lengths)
    
    # Label (you can modify this based on your detection logic)
    features['Label'] = 'BENIGN'
    
    print(f"📊 Features calculated: {sum(1 for v in features.values() if not pd.isna(v))}/{len(features)} (rest are NaN)")
    
    return features

def save_flow_to_csv(features):
    """Save flow features to CSV file thread-safely"""
    with csv_lock:
        try:
            columns = get_cic_columns()
            
            with open(OUTPUT_CSV, 'a', newline='') as csvfile:
                writer = csv.writer(csvfile)
                
                # Create row in correct column order, handling NaN values
                row = []
                for col in columns:
                    value = features.get(col, np.nan)
                    # Convert NaN to empty string for CSV compatibility
                    if pd.isna(value):
                        row.append('')  # Empty string instead of NaN for CSV
                    else:
                        row.append(value)
                writer.writerow(row)
                
        except Exception as e:
            print(f"Error writing to CSV: {e}")

def process_packet(packet):
    """
    Processes a captured packet and updates its corresponding bidirectional flow.
    Now tracks both forward and backward packets.
    """
    global active_flows
    
    try:
        if not packet.haslayer('IP'):
            return
            
        if packet.haslayer('TCP'):
            proto = 6
            sport = packet['TCP'].sport
            dport = packet['TCP'].dport
        elif packet.haslayer('UDP'):
            proto = 17
            sport = packet['UDP'].sport
            dport = packet['UDP'].dport
        else:
            return
        
        # Get packet details
        src_ip = packet['IP'].src
        dst_ip = packet['IP'].dst
        wall_clock_time = packet.time
        monotonic_time = time.monotonic()
        length = len(packet)
        
        # Create normalized flow key (bidirectional)
        flow_key = create_flow_key(src_ip, sport, dst_ip, dport, proto)
        
        # Determine packet direction
        is_forward = is_forward_direction(src_ip, sport, dst_ip, dport, flow_key)
        direction = "FWD" if is_forward else "BWD"
        
        # Thread-safe access to active_flows
        with active_flows_lock:
            if flow_key not in active_flows:
                # --- START OF FLOW ---
                print(f"🟢 New bidirectional flow started: {flow_key}")
                active_flows[flow_key] = {
                    'fwd_packets': [],  # Store tuples of (wall_time, length, monotonic_time)
                    'bwd_packets': [],  # Store tuples of (wall_time, length, monotonic_time)
                    'start_wall_time': wall_clock_time,
                    'start_monotonic_time': monotonic_time,
                    'last_seen': monotonic_time,
                    'monotonic_duration': 0
                }
            
            # Add packet to appropriate direction
            packet_data = (wall_clock_time, length, monotonic_time)
            if is_forward:
                active_flows[flow_key]['fwd_packets'].append(packet_data)
            else:
                active_flows[flow_key]['bwd_packets'].append(packet_data)
            
            active_flows[flow_key]['last_seen'] = monotonic_time
            
            print(f"📦 {direction} packet added to flow {flow_key} (FWD:{len(active_flows[flow_key]['fwd_packets'])}, BWD:{len(active_flows[flow_key]['bwd_packets'])})")
            
            # Check for TCP FIN/RST flags
            is_tcp_fin_rst = (packet.haslayer('TCP') and 
                             (packet['TCP'].flags.F or packet['TCP'].flags.R))
            
            if is_tcp_fin_rst:
                # --- END OF FLOW ---
                print(f"🔴 Flow {flow_key} finished (TCP FIN/RST).")
                
                # Calculate reliable monotonic duration
                end_monotonic_time = monotonic_time
                start_monotonic_time = active_flows[flow_key]['start_monotonic_time']
                active_flows[flow_key]['monotonic_duration'] = end_monotonic_time - start_monotonic_time
                
                features = calculate_flow_features(active_flows[flow_key], flow_key)
                if features:  # Only process valid flows
                    total_packets = features['Total Fwd Packets'] + features['Total Backward Packets']
                    print(f"✅ Saving flow: FWD={features['Total Fwd Packets']}, BWD={features['Total Backward Packets']}, Duration={features['Flow Duration']/1000000:.6f}s")
                    save_flow_to_csv(features)
                del active_flows[flow_key]
            
    except Exception as e:
        print(f"Error processing packet: {e}")

def check_for_timeouts():
    """Periodically check for and expire old flows - runs in background thread."""
    while True:
        current_monotonic_time = time.monotonic()
        expired_flows = []
        
        # Thread-safe access to active_flows
        with active_flows_lock:
            for key, flow_data in active_flows.items():
                if current_monotonic_time - flow_data['last_seen'] > FLOW_TIMEOUT:
                    expired_flows.append(key)
                    
            # Process expired flows
            for key in expired_flows:
                print(f"⏰ Flow {key} expired after {FLOW_TIMEOUT}s timeout.")
                
                # Calculate reliable monotonic duration for expired flow
                end_monotonic_time = current_monotonic_time
                start_monotonic_time = active_flows[key]['start_monotonic_time']
                active_flows[key]['monotonic_duration'] = end_monotonic_time - start_monotonic_time
                
                features = calculate_flow_features(active_flows[key], key)
                if features:
                    total_packets = features['Total Fwd Packets'] + features['Total Backward Packets']
                    print(f"✅ Saving expired flow: FWD={features['Total Fwd Packets']}, BWD={features['Total Backward Packets']}, Duration={features['Flow Duration']/1000000:.6f}s")
                    save_flow_to_csv(features)
                del active_flows[key]
        
        # Print periodic stats
        if len(expired_flows) > 0 or int(current_monotonic_time) % 60 == 0:
            with active_flows_lock:
                print(f"📊 Active flows: {len(active_flows)}, Expired: {len(expired_flows)}")
        
        time.sleep(10)  # Check every 10 seconds

# Start sniffing with background timeout thread
try:
    print("🚀 Starting BIDIRECTIONAL network traffic monitoring with MONOTONIC CLOCK...")
    print(f"Flow timeout: {FLOW_TIMEOUT}s, Min packets: {MIN_PACKETS_FOR_FLOW}")
    print(f"Output CSV: {OUTPUT_CSV}")
    print("🔄 Now tracking both forward and backward packets per flow!")
    print("=" * 80)
    
    # Initialize CSV file
    initialize_csv()
    
    # Start timeout checker in background thread
    timeout_thread = threading.Thread(target=check_for_timeouts, daemon=True)
    timeout_thread.start()
    print("✅ Background timeout thread started")
    
    sniff(prn=process_packet, store=False, filter="ip", timeout=None)
    
except PermissionError:
    print("Permission denied. Run with sudo: sudo python3 scapy_network.py")
except KeyboardInterrupt:
    print("\n🛑 Stopping...")
    with active_flows_lock:
        print(f"Final CSV saved to: {OUTPUT_CSV}")
        print(f"Total flows in memory: {len(active_flows)}")
except Exception as e:
    print(f"Error during packet capture: {e}")