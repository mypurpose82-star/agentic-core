"""
Enhanced Memory Protocol (EMP) - Defines how the agent remembers, forgets, and reasons over time.

This module provides sophisticated memory management for autonomous agents,
preventing "flat memory" failures and ensuring the agent recalls what matters most.
"""

from agentic_core.memory.memory_encoder import MemoryEncoder, Memory, MemoryType
from agentic_core.memory.memory_salience_engine import SalienceEngine, SalienceConfig
from agentic_core.memory.memory_retrieval_policy import RetrievalPolicy, RetrievalTrigger
from agentic_core.memory.memory_decay_and_compression import MemoryDecayEngine, CompressionEngine

__all__ = [
    "MemoryEncoder",
    "Memory",
    "MemoryType",
    "SalienceEngine",
    "SalienceConfig",
    "RetrievalPolicy",
    "RetrievalTrigger",
    "MemoryDecayEngine",
    "CompressionEngine",
]
