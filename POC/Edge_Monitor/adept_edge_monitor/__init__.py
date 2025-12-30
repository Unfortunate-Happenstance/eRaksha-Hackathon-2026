"""
A.D.E.P.T. Edge Monitor Package
Comprehensive monitoring solution integrating Sentinel and Analyst models
"""

__version__ = "0.1.0"
__author__ = "A.D.E.P.T. Team"
__description__ = "Advanced monitoring solution for network and system security"

from .comprehensive_monitor import ComprehensiveMonitor
from .enhanced_phone_home import EnhancedPhoneHome
from .mock_data_generator import MockDataGenerator

__all__ = [
    "ComprehensiveMonitor",
    "EnhancedPhoneHome", 
    "MockDataGenerator",
]
