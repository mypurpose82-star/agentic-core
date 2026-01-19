"""
Framework Integrations - Adapters for popular agent frameworks.

Provides integration with:
- LangGraph for agent orchestration
- AutoGen for multi-agent conversation
- CrewAI for crew-based agent coordination
"""

# Conditional imports to avoid requiring all frameworks
try:
    from agentic_core.integrations.langgraph_adapter import LangGraphAdapter
except ImportError:
    LangGraphAdapter = None

try:
    from agentic_core.integrations.autogen_adapter import AutoGenAdapter
except ImportError:
    AutoGenAdapter = None

try:
    from agentic_core.integrations.crewai_adapter import CrewAIAdapter
except ImportError:
    CrewAIAdapter = None

__all__ = [
    "LangGraphAdapter",
    "AutoGenAdapter",
    "CrewAIAdapter",
]
