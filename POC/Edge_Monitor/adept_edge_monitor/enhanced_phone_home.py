#!/usr/bin/env python3
"""
A.D.E.P.T. Enhanced Phone-Home System
Advanced phone-home functionality with:
- System information gathering
- Installed programs detection
- Network configuration analysis
- Security status reporting
- CNC server communication
"""

import os
import sys
import json
import socket
import uuid
import time
import argparse
import requests
import subprocess
import platform
import psutil
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class SystemProfiler:
    """Comprehensive system profiling and information gathering"""
    
    def __init__(self):
        self.node_id = self.generate_node_id()
        self.hostname = self.get_hostname()
        self.ip_address = self.get_ip_address()
    
    def generate_node_id(self):
        """Generate a unique node ID"""
        return f"edge-{uuid.uuid4().hex[:8]}"
    
    def get_hostname(self):
        """Get the system hostname"""
        try:
            return socket.gethostname()
        except Exception:
            return "unknown-host"
    
    def get_ip_address(self):
        """Get the primary IP address of the system"""
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
            return ip
        except Exception:
            return "127.0.0.1"
    
    def get_system_info(self):
        """Get comprehensive system information"""
        try:
            return {
                "platform": platform.platform(),
                "system": platform.system(),
                "release": platform.release(),
                "version": platform.version(),
                "machine": platform.machine(),
                "processor": platform.processor(),
                "architecture": platform.architecture(),
                "python_version": platform.python_version(),
                "hostname": self.hostname,
                "ip_address": self.ip_address,
                "node_id": self.node_id
            }
        except Exception as e:
            logger.error(f"❌ Error getting system info: {e}")
            return {"error": str(e)}
    
    def get_network_info(self):
        """Get network configuration information"""
        try:
            network_info = {
                "interfaces": [],
                "connections": [],
                "routing_table": []
            }
            
            # Network interfaces
            for interface, addrs in psutil.net_if_addrs().items():
                interface_info = {
                    "name": interface,
                    "addresses": []
                }
                
                for addr in addrs:
                    interface_info["addresses"].append({
                        "family": str(addr.family),
                        "address": addr.address,
                        "netmask": addr.netmask,
                        "broadcast": addr.broadcast
                    })
                
                network_info["interfaces"].append(interface_info)
            
            # Active connections
            for conn in psutil.net_connections(kind='inet'):
                if conn.status == 'ESTABLISHED':
                    network_info["connections"].append({
                        "local_address": f"{conn.laddr.ip}:{conn.laddr.port}",
                        "remote_address": f"{conn.raddr.ip}:{conn.raddr.port}" if conn.raddr else "N/A",
                        "status": conn.status,
                        "pid": conn.pid
                    })
            
            return network_info
        except Exception as e:
            logger.error(f"❌ Error getting network info: {e}")
            return {"error": str(e)}
    
    def get_installed_programs(self):
        """Detect installed programs and services"""
        programs = []
        
        # Common package managers and their commands
        package_managers = {
            "apt": ["dpkg", "-l"],
            "yum": ["rpm", "-qa"],
            "dnf": ["rpm", "-qa"],
            "pacman": ["pacman", "-Q"],
            "brew": ["brew", "list"],
            "pip": ["pip", "list"],
            "npm": ["npm", "list", "-g"],
            "gem": ["gem", "list"]
        }
        
        # Try different package managers
        for manager, cmd in package_managers.items():
            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=10
                )
                if result.returncode == 0:
                    programs.append({
                        "manager": manager,
                        "packages": result.stdout.split('\n')[:50]  # Limit to first 50
                    })
            except Exception:
                continue
        
        # Detect common services
        common_services = [
            "apache2", "nginx", "mysql", "postgresql", "docker", "redis",
            "mongodb", "elasticsearch", "kibana", "grafana", "prometheus",
            "jenkins", "gitlab", "kubernetes", "openssh", "vsftpd"
        ]
        
        running_services = []
        for service in common_services:
            try:
                result = subprocess.run(
                    ["systemctl", "is-active", service],
                    capture_output=True,
                    text=True,
                    timeout=2
                )
                if result.returncode == 0 and result.stdout.strip() == "active":
                    running_services.append(service)
            except Exception:
                continue
        
        # Detect common applications
        common_apps = [
            {"name": "python3", "display": "Python 3"},
            {"name": "node", "display": "Node.js"},
            {"name": "java", "display": "Java Runtime"},
            {"name": "docker", "display": "Docker"},
            {"name": "kubectl", "display": "Kubernetes CLI"},
            {"name": "ansible", "display": "Ansible"},
            {"name": "terraform", "display": "Terraform"},
            {"name": "git", "display": "Git"}
        ]
        
        installed_apps = []
        for app in common_apps:
            try:
                result = subprocess.run(
                    ["which", app["name"]],
                    capture_output=True,
                    text=True,
                    timeout=2
                )
                if result.returncode == 0:
                    installed_apps.append({
                        "name": app["display"],
                        "command": app["name"],
                        "path": result.stdout.strip()
                    })
            except Exception:
                continue
        
        return {
            "package_managers": programs,
            "running_services": running_services,
            "installed_applications": installed_apps
        }
    
    def get_security_status(self):
        """Get security-related information"""
        try:
            security_info = {
                "firewall_status": "unknown",
                "selinux_status": "unknown",
                "antivirus_status": "unknown",
                "updates_status": "unknown",
                "open_ports": [],
                "suspicious_processes": []
            }
            
            # Check firewall status
            try:
                result = subprocess.run(
                    ["ufw", "status"],
                    capture_output=True,
                    text=True,
                    timeout=5
                )
                if result.returncode == 0:
                    security_info["firewall_status"] = "ufw_active" if "active" in result.stdout else "ufw_inactive"
            except Exception:
                pass
            
            # Check SELinux status
            try:
                result = subprocess.run(
                    ["getenforce"],
                    capture_output=True,
                    text=True,
                    timeout=5
                )
                if result.returncode == 0:
                    security_info["selinux_status"] = result.stdout.strip()
            except Exception:
                pass
            
            # Get open ports
            try:
                for conn in psutil.net_connections(kind='inet'):
                    if conn.status == 'LISTEN':
                        security_info["open_ports"].append({
                            "port": conn.laddr.port,
                            "address": conn.laddr.ip,
                            "pid": conn.pid
                        })
            except Exception:
                pass
            
            # Check for suspicious processes (simplified)
            try:
                for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
                    try:
                        proc_info = proc.info
                        if proc_info['name'] and any(suspicious in proc_info['name'].lower() 
                                                   for suspicious in ['nc', 'netcat', 'ncat', 'socat']):
                            security_info["suspicious_processes"].append({
                                "pid": proc_info['pid'],
                                "name": proc_info['name'],
                                "cmdline": ' '.join(proc_info['cmdline']) if proc_info['cmdline'] else 'N/A'
                            })
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue
            except Exception:
                pass
            
            return security_info
        except Exception as e:
            logger.error(f"❌ Error getting security status: {e}")
            return {"error": str(e)}
    
    def get_resource_usage(self):
        """Get current resource usage"""
        try:
            return {
                "cpu_percent": psutil.cpu_percent(interval=1),
                "memory_percent": psutil.virtual_memory().percent,
                "disk_percent": psutil.disk_usage('/').percent,
                "load_average": os.getloadavg() if hasattr(os, 'getloadavg') else [0, 0, 0],
                "uptime": time.time() - psutil.boot_time(),
                "process_count": len(psutil.pids())
            }
        except Exception as e:
            logger.error(f"❌ Error getting resource usage: {e}")
            return {"error": str(e)}

class EnhancedPhoneHome:
    """Enhanced phone-home system with comprehensive reporting"""
    
    def __init__(self, cnc_url, interval=60):
        self.cnc_url = cnc_url
        self.interval = interval
        self.profiler = SystemProfiler()
        self.running = False
        self.phone_home_count = 0
        self.last_phone_home = None
        
        # Statistics
        self.stats = {
            'successful_calls': 0,
            'failed_calls': 0,
            'last_error': None,
            'start_time': None
        }
    
    def gather_comprehensive_data(self):
        """Gather all system data for phone-home"""
        logger.info("📊 Gathering comprehensive system data...")
        
        data = {
            "node_id": self.profiler.node_id,
            "hostname": self.profiler.hostname,
            "ip_address": self.profiler.ip_address,
            "timestamp": datetime.utcnow().isoformat(),
            "node_type": "comprehensive_edge_monitor",
            "system_info": self.profiler.get_system_info(),
            "network_info": self.profiler.get_network_info(),
            "installed_programs": self.profiler.get_installed_programs(),
            "security_status": self.profiler.get_security_status(),
            "resource_usage": self.profiler.get_resource_usage(),
            "phone_home_stats": {
                "count": self.phone_home_count,
                "last_call": self.last_phone_home,
                "uptime": time.time() - self.stats['start_time'] if self.stats['start_time'] else 0
            }
        }
        
        return data
    
    def send_phone_home(self, data):
        """Send phone-home data to CNC server"""
        try:
            url = f"{self.cnc_url}/phone-home"
            response = requests.post(
                url,
                json=data,
                headers={"Content-Type": "application/json"},
                timeout=30
            )
            
            if response.status_code == 200:
                self.stats['successful_calls'] += 1
                self.last_phone_home = datetime.utcnow().isoformat()
                logger.info("✅ Phone home successful")
                
                # Check for commands from CNC
                try:
                    response_data = response.json()
                    if 'commands' in response_data:
                        self.handle_commands(response_data['commands'])
                except:
                    pass
                
                return True
            else:
                self.stats['failed_calls'] += 1
                self.stats['last_error'] = f"HTTP {response.status_code}"
                logger.error(f"❌ Phone home failed - Status: {response.status_code}")
                return False
                
        except requests.exceptions.RequestException as e:
            self.stats['failed_calls'] += 1
            self.stats['last_error'] = str(e)
            logger.error(f"❌ Phone home connection error: {e}")
            return False
        except Exception as e:
            self.stats['failed_calls'] += 1
            self.stats['last_error'] = str(e)
            logger.error(f"❌ Phone home error: {e}")
            return False
    
    def handle_commands(self, commands):
        """Handle commands received from CNC server"""
        for command in commands:
            logger.info(f"📋 Received command: {command.get('type', 'unknown')}")
            
            if command['type'] == 'get_detailed_info':
                self.send_detailed_info()
            elif command['type'] == 'update_config':
                self.update_config(command.get('config', {}))
            elif command['type'] == 'run_scan':
                self.run_security_scan()
            elif command['type'] == 'restart_monitoring':
                logger.info("🔄 Restart monitoring command received")
    
    def send_detailed_info(self):
        """Send detailed system information"""
        try:
            detailed_data = self.gather_comprehensive_data()
            detailed_data['request_type'] = 'detailed_info'
            
            url = f"{self.cnc_url}/detailed-info"
            response = requests.post(
                url,
                json=detailed_data,
                headers={"Content-Type": "application/json"},
                timeout=60
            )
            
            if response.status_code == 200:
                logger.info("📊 Detailed info sent successfully")
            else:
                logger.error(f"❌ Failed to send detailed info: {response.status_code}")
        except Exception as e:
            logger.error(f"❌ Error sending detailed info: {e}")
    
    def update_config(self, config):
        """Update local configuration based on CNC commands"""
        logger.info(f"⚙️  Updating configuration: {config}")
        # Implementation would depend on what configuration needs to be updated
        pass
    
    def run_security_scan(self):
        """Run a security scan and report results"""
        logger.info("🔍 Running security scan...")
        
        scan_results = {
            "timestamp": datetime.utcnow().isoformat(),
            "node_id": self.profiler.node_id,
            "scan_type": "comprehensive_security",
            "results": {
                "open_ports": self.profiler.get_security_status().get("open_ports", []),
                "running_services": self.profiler.get_installed_programs().get("running_services", []),
                "suspicious_processes": self.profiler.get_security_status().get("suspicious_processes", []),
                "resource_usage": self.profiler.get_resource_usage()
            }
        }
        
        try:
            url = f"{self.cnc_url}/scan-results"
            response = requests.post(
                url,
                json=scan_results,
                headers={"Content-Type": "application/json"},
                timeout=30
            )
            
            if response.status_code == 200:
                logger.info("✅ Security scan results sent")
            else:
                logger.error(f"❌ Failed to send scan results: {response.status_code}")
        except Exception as e:
            logger.error(f"❌ Error sending scan results: {e}")
    
    def start_phone_home(self):
        """Start the phone-home service"""
        logger.info("📡 Starting Enhanced Phone-Home Service")
        logger.info(f"   Node ID: {self.profiler.node_id}")
        logger.info(f"   Hostname: {self.profiler.hostname}")
        logger.info(f"   IP Address: {self.profiler.ip_address}")
        logger.info(f"   CNC Server: {self.cnc_url}")
        logger.info(f"   Interval: {self.interval} seconds")
        logger.info("-" * 50)
        
        self.running = True
        self.stats['start_time'] = time.time()
        
        while self.running:
            try:
                # Gather comprehensive data
                data = self.gather_comprehensive_data()
                self.phone_home_count += 1
                
                # Send to CNC server
                success = self.send_phone_home(data)
                
                if success:
                    logger.info(f"📞 Phone home #{self.phone_home_count} completed - {datetime.now().strftime('%H:%M:%S')}")
                    logger.info(f"   📍 Host: {self.profiler.hostname} ({self.profiler.ip_address})")
                    logger.info(f"   🔧 Services: {len(data['installed_programs']['running_services'])} running")
                    logger.info(f"   📊 Resources: CPU {data['resource_usage']['cpu_percent']:.1f}%, "
                               f"Memory {data['resource_usage']['memory_percent']:.1f}%")
                
                # Log statistics
                logger.info(f"📊 Phone-home stats: {self.stats['successful_calls']} successful, "
                           f"{self.stats['failed_calls']} failed")
                
            except Exception as e:
                logger.error(f"❌ Phone home error: {e}")
                self.stats['failed_calls'] += 1
                self.stats['last_error'] = str(e)
            
            # Wait for next phone-home cycle
            time.sleep(self.interval)
    
    def stop(self):
        """Stop the phone-home service"""
        logger.info("🛑 Stopping phone-home service...")
        self.running = False
        
        # Send final phone-home with shutdown status
        try:
            shutdown_data = {
                "node_id": self.profiler.node_id,
                "timestamp": datetime.utcnow().isoformat(),
                "status": "shutting_down",
                "final_stats": self.stats
            }
            
            url = f"{self.cnc_url}/shutdown"
            requests.post(
                url,
                json=shutdown_data,
                headers={"Content-Type": "application/json"},
                timeout=10
            )
            logger.info("📞 Shutdown notification sent")
        except:
            pass
        
        logger.info("✅ Phone-home service stopped")

def main():
    parser = argparse.ArgumentParser(description="A.D.E.P.T. Enhanced Phone-Home System")
    parser.add_argument(
        "--cnc-url",
        required=True,
        help="CNC server URL (required)"
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=60,
        help="Phone-home interval in seconds (default: 60)"
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Phone home once and exit (don't loop)"
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Test mode: validate components and show data"
    )
    
    args = parser.parse_args()
    
    # Test mode
    if args.test:
        logger.info("🧪 Running in test mode...")
        
        profiler = SystemProfiler()
        
        logger.info("📊 System Information:")
        system_info = profiler.get_system_info()
        for key, value in system_info.items():
            logger.info(f"   {key}: {value}")
        
        logger.info("\n🌐 Network Information:")
        network_info = profiler.get_network_info()
        logger.info(f"   Interfaces: {len(network_info.get('interfaces', []))}")
        logger.info(f"   Active connections: {len(network_info.get('connections', []))}")
        
        logger.info("\n🔧 Installed Programs:")
        programs = profiler.get_installed_programs()
        logger.info(f"   Running services: {len(programs.get('running_services', []))}")
        logger.info(f"   Installed applications: {len(programs.get('installed_applications', []))}")
        
        logger.info("\n🔒 Security Status:")
        security = profiler.get_security_status()
        logger.info(f"   Firewall: {security.get('firewall_status', 'unknown')}")
        logger.info(f"   SELinux: {security.get('selinux_status', 'unknown')}")
        logger.info(f"   Open ports: {len(security.get('open_ports', []))}")
        
        logger.info("\n📊 Resource Usage:")
        resources = profiler.get_resource_usage()
        logger.info(f"   CPU: {resources.get('cpu_percent', 0):.1f}%")
        logger.info(f"   Memory: {resources.get('memory_percent', 0):.1f}%")
        logger.info(f"   Disk: {resources.get('disk_percent', 0):.1f}%")
        
        logger.info("✅ Test completed successfully")
        return
    
    # Create phone-home service
    phone_home = EnhancedPhoneHome(args.cnc_url, args.interval)
    
    if args.once:
        # Single phone-home
        logger.info("📞 Performing single phone-home...")
        data = phone_home.gather_comprehensive_data()
        success = phone_home.send_phone_home(data)
        
        if success:
            logger.info("✅ Single phone-home successful!")
            logger.info(f"📊 Data sent: {len(json.dumps(data))} bytes")
        else:
            logger.error("❌ Single phone-home failed")
            sys.exit(1)
    else:
        # Continuous phone-home
        try:
            phone_home.start_phone_home()
        except KeyboardInterrupt:
            logger.info("🛑 Phone-home interrupted by user")
            phone_home.stop()

if __name__ == "__main__":
    main()
