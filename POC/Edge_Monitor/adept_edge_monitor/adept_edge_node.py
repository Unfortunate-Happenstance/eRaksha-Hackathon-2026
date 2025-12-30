#!/usr/bin/env python3
"""
A.D.E.P.T. Edge Node - Integrated Network Monitor and Phone-Home Client
Combines real-time network intrusion detection with node registration
"""

import os
import sys
import time
import json
import threading
import argparse
import signal
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

try:
    from network_monitor import NetworkMonitor
    from phone_home import phone_home, generate_node_id, get_hostname, get_ip_address, detect_services
    import requests
except ImportError as e:
    logger.error(f"❌ Missing required modules: {e}")
    sys.exit(1)

class IntegratedEdgeNode:
    """Integrated edge node with monitoring and phone-home capabilities"""
    
    def __init__(self, orchestrator_url=None, node_id=None, interface=None, 
                 model_path="lightgbm_optimized_model.pkl", phone_home_interval=300):
        self.orchestrator_url = orchestrator_url
        self.node_id = node_id or generate_node_id()
        self.interface = interface
        self.model_path = model_path
        self.phone_home_interval = phone_home_interval
        
        # Components
        self.network_monitor = None
        self.phone_home_thread = None
        self.monitor_thread = None
        
        # State tracking
        self.running = False
        self.stats = {
            'start_time': None,
            'packets_processed': 0,
            'alerts_generated': 0,
            'phone_home_count': 0,
            'last_phone_home': None
        }
        
        # Setup signal handling for graceful shutdown
        signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)
    
    def signal_handler(self, signum, frame):
        """Handle shutdown signals"""
        logger.info(f"📞 Received signal {signum}, shutting down...")
        self.stop()
    
    def initialize_components(self):
        """Initialize monitoring and communication components"""
        logger.info("🔧 Initializing A.D.E.P.T. Edge Node components...")
        
        # Initialize network monitor
        try:
            self.network_monitor = NetworkMonitor(
                interface=self.interface,
                model_path=self.model_path,
                orchestrator_url=self.orchestrator_url,
                node_id=self.node_id
            )
            logger.info("✅ Network monitor initialized")
        except Exception as e:
            logger.error(f"❌ Failed to initialize network monitor: {e}")
            return False
        
        return True
    
    def enhanced_phone_home(self):
        """Enhanced phone-home with monitoring statistics"""
        logger.info("📡 Starting enhanced phone-home service...")
        
        while self.running:
            try:
                # Gather standard node information
                hostname = get_hostname()
                ip_address = get_ip_address()
                services = detect_services()
                
                # Add monitoring statistics
                runtime = time.time() - self.stats['start_time'] if self.stats['start_time'] else 0
                
                phone_home_data = {
                    "node_id": self.node_id,
                    "hostname": hostname,
                    "ip_address": ip_address,
                    "services": services,
                    "timestamp": datetime.utcnow().isoformat(),
                    "node_type": "edge_monitor",
                    "monitoring_stats": {
                        "runtime_seconds": runtime,
                        "packets_processed": self.stats['packets_processed'],
                        "alerts_generated": self.stats['alerts_generated'],
                        "active_flows": len(self.network_monitor.feature_extractor.flows) if self.network_monitor else 0,
                        "monitoring_interface": self.interface or "all",
                        "model_loaded": self.network_monitor is not None and self.network_monitor.detector.model is not None
                    }
                }
                
                # Send to orchestrator
                if self.orchestrator_url:
                    url = f"{self.orchestrator_url}/phone-home"
                    response = requests.post(
                        url,
                        json=phone_home_data,
                        headers={"Content-Type": "application/json"},
                        timeout=10
                    )
                    
                    if response.status_code == 200:
                        self.stats['phone_home_count'] += 1
                        self.stats['last_phone_home'] = datetime.utcnow().isoformat()
                        
                        logger.info(f"✅ Phone home successful - {datetime.now().strftime('%H:%M:%S')}")
                        logger.info(f"   📍 Host: {hostname} ({ip_address})")
                        logger.info(f"   📊 Packets: {self.stats['packets_processed']}, "
                                   f"Alerts: {self.stats['alerts_generated']}")
                        
                        # Check for commands from orchestrator
                        try:
                            response_data = response.json()
                            if 'commands' in response_data:
                                self.handle_commands(response_data['commands'])
                        except:
                            pass
                    else:
                        logger.error(f"❌ Phone home failed - Status: {response.status_code}")
                
            except requests.exceptions.RequestException as e:
                logger.error(f"❌ Phone home connection error: {str(e)}")
            except Exception as e:
                logger.error(f"❌ Phone home error: {str(e)}")
            
            # Wait for next phone-home cycle
            time.sleep(self.phone_home_interval)
    
    def handle_commands(self, commands):
        """Handle commands received from orchestrator"""
        for command in commands:
            logger.info(f"📋 Received command: {command.get('type', 'unknown')}")
            
            if command['type'] == 'update_threshold':
                new_threshold = command.get('threshold', 0.5)
                if self.network_monitor:
                    self.network_monitor.detector.alert_threshold = new_threshold
                    logger.info(f"🎛️  Updated alert threshold to {new_threshold}")
            
            elif command['type'] == 'get_stats':
                self.send_detailed_stats()
            
            elif command['type'] == 'restart_monitoring':
                logger.info("🔄 Restarting network monitoring...")
                self.restart_monitoring()
    
    def send_detailed_stats(self):
        """Send detailed statistics to orchestrator"""
        if not self.orchestrator_url:
            return
        
        detailed_stats = {
            "node_id": self.node_id,
            "timestamp": datetime.utcnow().isoformat(),
            "stats_type": "detailed",
            "stats": {
                **self.stats,
                "active_flows": len(self.network_monitor.feature_extractor.flows) if self.network_monitor else 0,
                "recent_alerts": list(self.network_monitor.alert_manager.recent_alerts) if self.network_monitor else [],
                "model_info": {
                    "path": self.model_path,
                    "threshold": self.network_monitor.detector.alert_threshold if self.network_monitor else None
                }
            }
        }
        
        try:
            url = f"{self.orchestrator_url}/stats"
            response = requests.post(
                url,
                json=detailed_stats,
                headers={"Content-Type": "application/json"},
                timeout=10
            )
            logger.info("📊 Detailed stats sent to orchestrator")
        except Exception as e:
            logger.error(f"❌ Failed to send detailed stats: {e}")
    
    def monitoring_thread_func(self):
        """Thread function for network monitoring"""
        try:
            # Update stats reference in monitor
            original_handler = self.network_monitor.packet_handler
            
            def enhanced_packet_handler(packet):
                result = original_handler(packet)
                self.stats['packets_processed'] = self.network_monitor.packet_count
                self.stats['alerts_generated'] = self.network_monitor.alert_count
                return result
            
            self.network_monitor.packet_handler = enhanced_packet_handler
            self.network_monitor.start_monitoring()
        except Exception as e:
            logger.error(f"❌ Monitoring thread error: {e}")
    
    def restart_monitoring(self):
        """Restart network monitoring"""
        if self.monitor_thread and self.monitor_thread.is_alive():
            logger.info("⏹️  Stopping current monitoring...")
            # Note: scapy doesn't have a clean stop method, this is a limitation
        
        # Reinitialize monitor
        self.network_monitor = NetworkMonitor(
            interface=self.interface,
            model_path=self.model_path,
            orchestrator_url=self.orchestrator_url,
            node_id=self.node_id
        )
        
        # Start new monitoring thread
        self.monitor_thread = threading.Thread(target=self.monitoring_thread_func, daemon=True)
        self.monitor_thread.start()
        logger.info("▶️  Network monitoring restarted")
    
    def start(self):
        """Start the integrated edge node"""
        logger.info("🚀 Starting A.D.E.P.T. Edge Node")
        logger.info(f"   Node ID: {self.node_id}")
        logger.info(f"   Interface: {self.interface or 'all'}")
        logger.info(f"   Model: {self.model_path}")
        logger.info(f"   Orchestrator: {self.orchestrator_url or 'local only'}")
        logger.info("-" * 50)
        
        if not self.initialize_components():
            logger.error("❌ Failed to initialize components")
            return False
        
        self.running = True
        self.stats['start_time'] = time.time()
        
        # Start phone-home thread
        self.phone_home_thread = threading.Thread(target=self.enhanced_phone_home, daemon=True)
        self.phone_home_thread.start()
        
        # Start monitoring thread
        self.monitor_thread = threading.Thread(target=self.monitoring_thread_func, daemon=True)
        self.monitor_thread.start()
        
        logger.info("✅ All services started successfully")
        
        # Keep main thread alive
        try:
            while self.running:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        
        self.stop()
        return True
    
    def stop(self):
        """Stop all services"""
        logger.info("🛑 Stopping A.D.E.P.T. Edge Node services...")
        
        self.running = False
        
        # Wait for threads to finish (with timeout)
        if self.phone_home_thread:
            self.phone_home_thread.join(timeout=5)
        
        if self.monitor_thread:
            self.monitor_thread.join(timeout=5)
        
        # Send final phone-home with shutdown status
        if self.orchestrator_url:
            try:
                shutdown_data = {
                    "node_id": self.node_id,
                    "timestamp": datetime.utcnow().isoformat(),
                    "status": "shutting_down",
                    "final_stats": self.stats
                }
                
                url = f"{self.orchestrator_url}/shutdown"
                requests.post(
                    url,
                    json=shutdown_data,
                    headers={"Content-Type": "application/json"},
                    timeout=5
                )
                logger.info("📞 Shutdown notification sent")
            except:
                pass
        
        logger.info("✅ A.D.E.P.T. Edge Node stopped")

def main():
    parser = argparse.ArgumentParser(description="A.D.E.P.T. Edge Node - Integrated Monitor")
    parser.add_argument(
        "--orchestrator",
        default="http://localhost:8000",
        help="Core Orchestrator URL (default: http://localhost:8000)"
    )
    parser.add_argument(
        "--node-id",
        help="Edge node ID (auto-generated if not provided)"
    )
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
        "--phone-home-interval",
        type=int,
        default=300,
        help="Phone-home interval in seconds (default: 300)"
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
        help="Test mode: validate components and exit"
    )
    
    args = parser.parse_args()
    
    # Test mode
    if args.test:
        try:
            node = IntegratedEdgeNode(
                orchestrator_url=args.orchestrator,
                node_id=args.node_id,
                interface=args.interface,
                model_path=args.model,
                phone_home_interval=args.phone_home_interval
            )
            
            success = node.initialize_components()
            if success:
                logger.info("✅ Component test successful")
            else:
                logger.error("❌ Component test failed")
                sys.exit(1)
            return
        except Exception as e:
            logger.error(f"❌ Test failed: {e}")
            sys.exit(1)
    
    # Create and start integrated edge node
    node = IntegratedEdgeNode(
        orchestrator_url=args.orchestrator,
        node_id=args.node_id,
        interface=args.interface,
        model_path=args.model,
        phone_home_interval=args.phone_home_interval
    )
    
    # Set custom threshold if provided
    if hasattr(node, 'network_monitor') and node.network_monitor:
        node.network_monitor.detector.alert_threshold = args.threshold
    
    # Start the node
    success = node.start()
    sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()
