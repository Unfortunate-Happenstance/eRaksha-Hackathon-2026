# A.D.E.P.T. Edge Monitor for Home IoT Security

A sophisticated edge-based monitoring solution adapted for home IoT networks, integrating Sentinel and Analyst models for comprehensive device and network security monitoring.

## Features

### Core Capabilities
- **Dual-Model Architecture**: Sentinel (binary screening) + Analyst (multi-class classification) optimized for IoT traffic
- **IoT Device Discovery**: Automatic detection and profiling of smart home devices
- **Network Monitoring**: Real-time packet capture and flow analysis for IoT protocols (Zigbee, Matter, etc.)
- **Device Log Monitoring**: Comprehensive IoT device log analysis and anomaly detection
- **Phone-Home System**: Secure communication with central dashboard for threat reporting
- **Mock Data Generation**: Realistic IoT test data generation for development and testing

### Advanced Features
- **Real-time Threat Detection**: Sub-millisecond inference for immediate IoT threat response
- **Explainable AI**: User-friendly explanations for security alerts in home context
- **Comprehensive Device Profiling**: Hardware, firmware, network, and security status for IoT devices
- **Flexible Deployment**: Multiple execution modes for home network environments
- **Edge Optimization**: Designed for Raspberry Pi and similar low-power devices

## Installation

### Using uv (Recommended)
```bash
# Navigate to the POC Edge_Monitor directory
cd "POC/Edge_Monitor/adept_edge_monitor"

# Install dependencies
uv sync

# Run tests
uv run comprehensive-monitor --test
uv run enhanced-phone-home --cnc-url http://localhost:8000 --test
uv run mock-data-generator --summary
```

### Using Docker
```bash
# Build the container
docker build -t adept-edge-monitor .

# Run in comprehensive mode
docker run --privileged --cap-add=NET_ADMIN --cap-add=SYS_ADMIN \
  -e CNC_URL=http://your-cnc-server:8000 \
  -e RUN_MODE=comprehensive \
  adept-edge-monitor

# Run in phone-home only mode
docker run -e CNC_URL=http://your-cnc-server:8000 \
  -e RUN_MODE=phone-home \
  -e PHONE_HOME_INTERVAL=60 \
  adept-edge-monitor

# Generate mock data
docker run -e RUN_MODE=mock-data adept-edge-monitor
```

## Usage

### Command Line Interface

#### Comprehensive Monitor
```bash
# Full monitoring with all models
uv run comprehensive-monitor \
  --cnc-url http://your-cnc-server:8000 \
  --interface eth0 \
  --sentinel-network lightgbm_optimized_model.pkl \
  --analyst-network analyst_models/cicids_analyst_model.pkl

# Test mode with mock data
uv run comprehensive-monitor --test
```

#### Enhanced Phone-Home
```bash
# Continuous phone-home
uv run enhanced-phone-home \
  --cnc-url http://your-cnc-server:8000 \
  --interval 60

# Single phone-home
uv run enhanced-phone-home \
  --cnc-url http://your-cnc-server:8000 \
  --once

# Test mode
uv run enhanced-phone-home \
  --cnc-url http://localhost:8000 \
  --test
```

#### Mock Data Generator
```bash
# Generate comprehensive test data
uv run mock-data-generator \
  --network-flows 100 \
  --log-entries 50 \
  --alerts 20 \
  --attack-ratio 0.3 \
  --suspicious-ratio 0.2

# Quick test
uv run mock-data-generator --summary
```

### Docker Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `CNC_URL` | `http://localhost:8000` | CNC server URL for communication |
| `PHONE_HOME_INTERVAL` | `60` | Phone-home interval in seconds |
| `NODE_ID` | Auto-generated | Unique node identifier |
| `NETWORK_INTERFACE` | All interfaces | Network interface to monitor |
| `SENTINEL_NETWORK_MODEL` | `lightgbm_optimized_model.pkl` | Sentinel network model path |
| `ANALYST_NETWORK_MODEL` | - | Analyst network model path |
| `SENTINEL_LOGS_MODEL` | - | Sentinel logs model path |
| `ANALYST_LOGS_MODEL` | - | Analyst logs model path |
| `ALERT_THRESHOLD` | `0.5` | Alert probability threshold |
| `RUN_MODE` | `comprehensive` | Execution mode |

### Execution Modes

1. **`comprehensive`** (default): Full monitoring with all components
2. **`phone-home`**: Phone-home service only
3. **`monitor`**: Network monitoring only
4. **`mock-data`**: Generate test data
5. **`test`**: Run tests and exit

## Architecture

### Model Integration
```
┌─────────────────┐    ┌─────────────────┐
│   Sentinel      │    │    Analyst       │
│   (Binary)      │───▶│  (Multi-class)   │
│   Screening     │    │ Classification   │
└─────────────────┘    └─────────────────┘
         │                       │
         ▼                       ▼
┌─────────────────────────────────────────┐
│        Comprehensive Monitor            │
│  • Network Flow Analysis               │
│  • System Log Monitoring               │
│  • Real-time Threat Detection          │
│  • Explainable AI                      │
└─────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────┐
│         Phone-Home System               │
│  • System Profiling                    │
│  • CNC Server Communication            │
│  • Command Handling                    │
│  • Status Reporting                    │
└─────────────────────────────────────────┘
```

### Data Flow
1. **Packet Capture**: Scapy captures network packets
2. **Feature Extraction**: Network flows analyzed for ML features
3. **Sentinel Screening**: Binary classification for initial threat detection
4. **Analyst Classification**: Multi-class attack type identification
5. **Alert Generation**: Comprehensive alerts with explanations
6. **Phone-Home**: System status and alerts sent to CNC server

## Monitoring Capabilities

### Network Monitoring
- **Real-time Packet Capture**: All IP traffic analysis
- **Flow-based Analysis**: Bidirectional flow tracking
- **47 Network Features**: Comprehensive flow characteristics
- **Attack Detection**: DoS, DDoS, PortScan, Bot, Web attacks, etc.
- **Performance**: Sub-millisecond inference per flow

### System Monitoring
- **Log Analysis**: SSH, sudo, system errors, network activity
- **Process Monitoring**: Suspicious process detection
- **Security Status**: Firewall, SELinux, open ports
- **Resource Usage**: CPU, memory, disk, network utilization

### Phone-Home Intelligence
- **System Profiling**: Hardware, OS, installed software
- **Network Configuration**: Interfaces, routing, connections
- **Security Assessment**: Firewall status, open ports, suspicious processes
- **Resource Monitoring**: Real-time system performance metrics

## Configuration

### Model Configuration
Place your trained models in the appropriate directories:
```
adept_edge_monitor/
├── lightgbm_optimized_model.pkl          # Sentinel network model
├── analyst_models/
│   ├── cicids_analyst_model.pkl          # Analyst network model
│   └── ngidsds_analyst_model.pkl         # Analyst logs model
└── ...
```

### CNC Server Integration
The monitor expects a CNC server with the following endpoints:
- `POST /phone-home` - Receive node registration and status
- `POST /alerts` - Receive security alerts
- `POST /detailed-info` - Receive detailed system information
- `POST /scan-results` - Receive security scan results
- `POST /shutdown` - Receive shutdown notifications

## Testing

### Mock Data Testing
```bash
# Generate test data
uv run mock-data-generator --network-flows 100 --log-entries 50 --alerts 20

# Test comprehensive monitor
uv run comprehensive-monitor --test

# Test phone-home system
uv run enhanced-phone-home --cnc-url http://localhost:8000 --test
```

### Docker Testing
```bash
# Test mock data generation
docker run -e RUN_MODE=mock-data adept-edge-monitor

# Test comprehensive monitor
docker run -e RUN_MODE=test adept-edge-monitor

# Test phone-home
docker run -e RUN_MODE=phone-home -e CNC_URL=http://localhost:8000 adept-edge-monitor
```

## Performance

### Benchmarks
- **Network Monitoring**: 1000+ packets/second processing
- **Inference Speed**: <2ms per network flow
- **Memory Usage**: ~500MB during operation
- **CPU Usage**: <10% on modern hardware
- **Phone-Home Interval**: Configurable (default: 60 seconds)

### Scalability
- **Concurrent Flows**: 1000+ active flows
- **Alert Processing**: Real-time alert generation
- **Data Persistence**: Configurable local storage
- **Network Overhead**: Minimal bandwidth usage

## Security Considerations

### Container Security
- **Privileged Mode**: Required for packet capture and system monitoring
- **Capabilities**: `NET_ADMIN` and `SYS_ADMIN` for comprehensive monitoring
- **User Permissions**: Runs as `adept` user for non-privileged operations
- **Network Access**: Controlled access to CNC server only

### Data Security
- **Local Processing**: All analysis performed locally
- **Encrypted Communication**: HTTPS/TLS for CNC server communication
- **Data Minimization**: Only necessary data sent to CNC server
- **Audit Logging**: Comprehensive logging of all activities

## Deployment

### Production Deployment
```bash
# Build production image
docker build -t adept-edge-monitor:latest .

# Deploy with proper capabilities
docker run -d \
  --name adept-monitor \
  --restart unless-stopped \
  --privileged \
  --cap-add=NET_ADMIN \
  --cap-add=SYS_ADMIN \
  -e CNC_URL=https://your-cnc-server.com \
  -e RUN_MODE=comprehensive \
  -e PHONE_HOME_INTERVAL=300 \
  adept-edge-monitor:latest
```

### Kubernetes Deployment
```yaml
apiVersion: apps/v1
kind: DaemonSet
metadata:
  name: adept-edge-monitor
spec:
  selector:
    matchLabels:
      app: adept-edge-monitor
  template:
    metadata:
      labels:
        app: adept-edge-monitor
    spec:
      containers:
      - name: adept-monitor
        image: adept-edge-monitor:latest
        securityContext:
          privileged: true
          capabilities:
            add:
            - NET_ADMIN
            - SYS_ADMIN
        env:
        - name: CNC_URL
          value: "https://your-cnc-server.com"
        - name: RUN_MODE
          value: "comprehensive"
        - name: PHONE_HOME_INTERVAL
          value: "300"
```

## Related Documentation

- [Main Repository README](../README.md) - Project overview
- [Core Module README](../Core%20Module/README.md) - Agent orchestration
- [ML Model Training README](../ML%20Model%20Training/README.md) - Model development
- [Sentinel Models README](../ML%20Model%20Training/Sentinel/README.md) - Binary classification models
- [Analyst Models README](../ML%20Model%20Training/Analyst/README.md) - Multi-class classification models
- [Detailed Project Spec](../Detailed%20Project%20Spec.md) - Complete architecture

## Development

### Project Structure
```
Edge Module/
├── pyproject.toml                    # uv project configuration
├── Dockerfile                        # Container configuration
├── docker-compose.yml               # Docker Compose setup
├── README.md                        # This file
└── adept_edge_monitor/              # Main package
    ├── __init__.py                  # Package initialization
    ├── comprehensive_monitor.py     # Main monitoring system
    ├── enhanced_phone_home.py       # Phone-home system
    ├── mock_data_generator.py       # Test data generator
    ├── network_monitor.py          # Network monitoring
    ├── phone_home.py               # Basic phone-home
    ├── adept_edge_node.py          # Integrated edge node
    ├── scapy_network.py            # Scapy network analysis
    ├── lightgbm_optimized_model.pkl # Sentinel model
    └── best_parameters.json        # Model parameters
```

### Adding New Features
1. Create new modules in `adept_edge_monitor/`
2. Add dependencies to `pyproject.toml`
3. Update `__init__.py` for exports
4. Add CLI scripts to `pyproject.toml`
5. Update Dockerfile entrypoint if needed


---

**A.D.E.P.T. Comprehensive Edge Monitor** - Advanced security monitoring for the modern edge.
