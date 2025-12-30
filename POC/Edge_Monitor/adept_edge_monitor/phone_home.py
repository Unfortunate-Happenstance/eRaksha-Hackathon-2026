#!/usr/bin/env python3
"""
A.D.E.P.T. Edge Node Phone-Home Client

This script runs on edge nodes to register with the Core Orchestrator.
It sends node information including IP, hostname, and running services.
"""

import json
import socket
import uuid
import time
import argparse
import requests
from datetime import datetime
import subprocess
import sys

def get_hostname():
    """Get the system hostname"""
    try:
        return socket.gethostname()
    except Exception:
        return "unknown-host"

def get_ip_address():
    """Get the primary IP address of the system"""
    try:
        # Create a socket to determine the primary IP
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))  # Connect to Google DNS
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"

def detect_services():
    """Detect common services running on the system"""
    services = []

    # Common service detection
    common_ports = {
        22: "SSH",
        80: "HTTP",
        443: "HTTPS",
        3306: "MySQL",
        5432: "PostgreSQL",
        8080: "HTTP-Alt",
        8443: "HTTPS-Alt",
        27017: "MongoDB"
    }

    # Check common ports
    for port, service_name in common_ports.items():
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(1)
            result = sock.connect_ex(('localhost', port))
            if result == 0:
                services.append({
                    "name": service_name,
                    "port": port,
                    "status": "running",
                    "type": "network"
                })
            sock.close()
        except Exception:
            pass

    # Check for common applications (can be extended)
    common_apps = [
        {"name": "apache2", "display": "Apache HTTP Server"},
        {"name": "nginx", "display": "Nginx"},
        {"name": "mysql", "display": "MySQL Database"},
        {"name": "postgresql", "display": "PostgreSQL Database"},
        {"name": "docker", "display": "Docker"},
        {"name": "python3", "display": "Python 3"},
        {"name": "node", "display": "Node.js"},
        {"name": "java", "display": "Java Runtime"}
    ]

    for app in common_apps:
        try:
            result = subprocess.run(
                ["which", app["name"]],
                capture_output=True,
                text=True,
                timeout=2
            )
            if result.returncode == 0:
                services.append({
                    "name": app["display"],
                    "command": app["name"],
                    "status": "installed",
                    "type": "application"
                })
        except Exception:
            pass

    return services

def generate_node_id():
    """Generate a unique node ID"""
    return f"edge-{uuid.uuid4().hex[:8]}"

def phone_home(orchestrator_url, node_id=None, interval=300):
    """
    Phone home to the orchestrator at regular intervals

    Args:
        orchestrator_url: URL of the Core Orchestrator
        node_id: Optional node ID (generated if not provided)
        interval: Phone-home interval in seconds (default: 5 minutes)
    """
    if node_id is None:
        node_id = generate_node_id()

    print(f"📡 Starting A.D.E.P.T. Edge Node Client")
    print(f"🔗 Node ID: {node_id}")
    print(f"🌐 Orchestrator: {orchestrator_url}")
    print(f"⏰ Check-in interval: {interval} seconds")
    print("-" * 50)

    while True:
        try:
            # Gather node information
            hostname = get_hostname()
            ip_address = get_ip_address()
            services = detect_services()

            # Prepare phone-home data
            phone_home_data = {
                "node_id": node_id,
                "hostname": hostname,
                "ip_address": ip_address,
                "services": services,
                "timestamp": datetime.utcnow().isoformat()
            }

            # Send to orchestrator
            url = f"{orchestrator_url}/phone-home"
            response = requests.post(
                url,
                json=phone_home_data,
                headers={"Content-Type": "application/json"},
                timeout=10
            )

            if response.status_code == 200:
                print(f"✅ Phone home successful - {datetime.now().strftime('%H:%M:%S')}")
                print(f"   📍 Host: {hostname} ({ip_address})")
                print(f"   🔧 Services: {len(services)} detected")

                # Log some service info
                if services:
                    service_names = [s['name'] for s in services[:5]]  # Show first 5
                    if len(services) > 5:
                        service_names.append(f"+{len(services)-5} more")
                    print(f"   📋 Services: {', '.join(service_names)}")
            else:
                print(f"❌ Phone home failed - Status: {response.status_code}")

        except requests.exceptions.RequestException as e:
            print(f"❌ Connection error: {str(e)}")
        except Exception as e:
            print(f"❌ Error: {str(e)}")

        print("-" * 50)
        time.sleep(interval)

def main():
    parser = argparse.ArgumentParser(description="A.D.E.P.T. Edge Node Phone-Home Client")
    parser.add_argument(
        "--orchestrator",
        default="http://localhost:8000",
        help="Orchestrator URL (default: http://localhost:8000)"
    )
    parser.add_argument(
        "--node-id",
        help="Node ID (auto-generated if not provided)"
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=300,
        help="Phone-home interval in seconds (default: 300)"
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Phone home once and exit (don't loop)"
    )

    args = parser.parse_args()

    if args.once:
        # Single phone-home
        node_id = args.node_id or generate_node_id()

        phone_home_data = {
            "node_id": node_id,
            "hostname": get_hostname(),
            "ip_address": get_ip_address(),
            "services": detect_services(),
            "timestamp": datetime.utcnow().isoformat()
        }

        try:
            url = f"{args.orchestrator}/phone-home"
            response = requests.post(
                url,
                json=phone_home_data,
                headers={"Content-Type": "application/json"},
                timeout=10
            )

            if response.status_code == 200:
                print("✅ Single phone-home successful!")
                print(json.dumps(phone_home_data, indent=2))
            else:
                print(f"❌ Phone home failed - Status: {response.status_code}")

        except Exception as e:
            print(f"❌ Error: {str(e)}")
    else:
        # Continuous phone-home
        phone_home(args.orchestrator, args.node_id, args.interval)

if __name__ == "__main__":
    main()
