"""
Advanced Elite-Level Modules - Optional but powerful capabilities.

This module provides:
- Multi-agent interface for coordination
- Scenario simulator for counterfactual testing
- Red team memory partition for adversarial testing
"""

from agentic_core.advanced.multi_agent_interface import (
    MultiAgentInterface,
    AgentMessage,
    SharedMemoryPool,
)
from agentic_core.advanced.scenario_simulator import (
    ScenarioSimulator,
    Scenario,
    SimulationResult,
)
from agentic_core.advanced.red_team_memory_partition import (
    RedTeamPartition,
    AdversarialTest,
    SecurityBoundary,
)

__all__ = [
    "MultiAgentInterface",
    "AgentMessage",
    "SharedMemoryPool",
    "ScenarioSimulator",
    "Scenario",
    "SimulationResult",
    "RedTeamPartition",
    "AdversarialTest",
    "SecurityBoundary",
]
