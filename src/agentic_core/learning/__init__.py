"""
Learning & Adaptation - Where experience compounds.

This module provides the learning update engine and failure analysis
to enable continuous improvement from outcomes.
"""

from agentic_core.learning.learning_update_engine import LearningEngine, LearningConfig
from agentic_core.learning.failure_analysis_module import FailureAnalyzer, FailureReport

__all__ = [
    "LearningEngine",
    "LearningConfig",
    "FailureAnalyzer",
    "FailureReport",
]
