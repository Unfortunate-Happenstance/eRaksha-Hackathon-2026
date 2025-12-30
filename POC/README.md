# POC for eRaksha-Hackathon-2026: Agentic AI for Securing Home IoT Devices Using Deception & Autonomous Defence

## Guiding Principle

We trained small, fast models suitable for edge deployment, and used them inside an agentic + deceptive system.

## Overview

This Proof of Concept (POC) demonstrates an agentic AI-powered IoT security system designed to protect home users from cyber attacks. The system leverages autonomous threat detection, deception technologies (honeypots/honeytokens), real-time response, and edge-based firewall + monitoring capabilities.

The POC is built upon the existing A.D.E.P.T. 2.0 architecture from the Genesis-Hackathon-2025, adapted for the consumer IoT security problem statement.

## Key Components

- **ML_Models**: Migrated machine learning models for Analyst and Sentinel agents, trained on CICIDS and NGIDSDS datasets, including trained model files (.pkl)
- **Agents**: Core agent implementations including Hunter, Scout, and database utilities.
- **Edge_Monitor**: Edge-based monitoring system, including trained models for real-time inference.

## Features

1. **IoT Device Discovery & Risk Profiling**:
   - Automatic detection of devices on the home network.
   - Profiling device behavior using baseline modeling.
   - Identification of outdated firmware, weak configurations, open ports.
   - Prediction of devices most likely to be exploited.

2. **Autonomous Threat Detection**: Real-time analysis using AI agents.

3. **Deception Technologies**: Implementation of honeypots and honeytokens.

4. **Real-time Response**: Automated responses to detected threats.

5. **Edge-based Firewall + Monitoring**: Local processing and protection.

## Architecture

The system is based on the A.D.E.P.T. 2.0 framework with agents:
- **Sentinel**: Real-time edge monitor for packet/video classification.
- **Analyst**: SLM reasoning engine for log interpretation.
- **Strategist**: Home automation enforcer for device isolation and updates.
- **Hunter**: Deceptor managing generative honeypots.
- **Scout**: Threat intel aggregator.

## Setup and Installation

1. **Using uv (For Development and Deployment)**:
   ```bash
   cd POC/Edge_Monitor
   uv sync
   python adept_edge_monitor/main.py
   ```

2. **ML Models**: Trained models are available in `POC/ML_Models/models/` for inference.

## Usage

- Start the edge node using Docker or uv.
- The system will automatically discover devices and begin monitoring.
- View the risk dashboard via the integrated interface or logs.

## Datasets Used

- CIC IoT-DIAD 2024 for anomaly detection.
- IoT-23 for malware traffic recognition.

## Technologies

- Python
- ML frameworks: Scikit-learn, etc. (based on existing models)
- Edge hardware: Raspberry Pi simulation
- AI: SLMs like Phi-3 (simulated)

## Future Enhancements

- Integration with Home Assistant for full automation.
- Generative honeypots using LLMs.
- Gamified user interface with "Net-Pet".

## References

Based on IDEATION.md and existing Genesis-Hackathon-2025 materials.