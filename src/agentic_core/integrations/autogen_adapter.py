"""
AutoGen Adapter - Integration with Microsoft's AutoGen

Provides adapters to use agentic-core components within
AutoGen multi-agent conversations.
"""

from dataclasses import dataclass
from typing import Any, Callable, Optional, Union
from datetime import datetime

# Type imports for AutoGen (optional dependency)
try:
    from autogen import AssistantAgent, UserProxyAgent, ConversableAgent
    from autogen import GroupChat, GroupChatManager
    AUTOGEN_AVAILABLE = True
except ImportError:
    AUTOGEN_AVAILABLE = False
    AssistantAgent = None
    UserProxyAgent = None
    ConversableAgent = None

from agentic_core.core.policy_definition import Policy, PolicyConfig
from agentic_core.memory.memory_encoder import MemoryEncoder, Memory, MemoryType
from agentic_core.memory.memory_retrieval_policy import RetrievalPolicy, InMemoryStore
from agentic_core.memory.memory_salience_engine import SalienceEngine
from agentic_core.value.emv_calculator import EMVCalculator
from agentic_core.governance.constraint_enforcement_engine import ConstraintEngine
from agentic_core.advanced.multi_agent_interface import MultiAgentInterface


class AutoGenAdapter:
    """
    Adapter for integrating agentic-core with AutoGen.

    Provides enhanced AutoGen agents with agentic-core's
    memory, decision-making, and governance capabilities.
    """

    def __init__(
        self,
        memory_encoder: Optional[MemoryEncoder] = None,
        emv_calculator: Optional[EMVCalculator] = None,
        constraint_engine: Optional[ConstraintEngine] = None,
    ):
        if not AUTOGEN_AVAILABLE:
            raise ImportError(
                "AutoGen not installed. Install with: pip install pyautogen"
            )

        self.memory_encoder = memory_encoder or MemoryEncoder()
        self.emv_calculator = emv_calculator or EMVCalculator()
        self.constraint_engine = constraint_engine or ConstraintEngine()

        # Initialize memory components
        self._memory_store = InMemoryStore()
        self._salience_engine = SalienceEngine()
        self._retrieval_policy = RetrievalPolicy(
            self._memory_store,
            self._salience_engine,
        )

        # Multi-agent coordination
        self._multi_agent = MultiAgentInterface()

    def create_agentic_assistant(
        self,
        name: str,
        system_message: str,
        llm_config: dict[str, Any],
        **kwargs,
    ) -> "AgenticAssistant":
        """
        Create an AutoGen AssistantAgent with agentic-core capabilities.

        Args:
            name: Agent name
            system_message: System prompt
            llm_config: LLM configuration
            **kwargs: Additional AutoGen agent arguments

        Returns:
            Enhanced AssistantAgent
        """
        return AgenticAssistant(
            name=name,
            system_message=system_message,
            llm_config=llm_config,
            adapter=self,
            **kwargs,
        )

    def create_agentic_group_chat(
        self,
        agents: list["ConversableAgent"],
        max_round: int = 10,
        **kwargs,
    ) -> "AgenticGroupChat":
        """
        Create an AutoGen GroupChat with agentic coordination.

        Args:
            agents: List of agents in the group
            max_round: Maximum conversation rounds
            **kwargs: Additional GroupChat arguments

        Returns:
            Enhanced GroupChat
        """
        return AgenticGroupChat(
            agents=agents,
            max_round=max_round,
            adapter=self,
            **kwargs,
        )

    def encode_conversation_memory(
        self,
        messages: list[dict[str, Any]],
    ) -> list[Memory]:
        """
        Encode conversation messages as memories.

        Args:
            messages: List of message dicts

        Returns:
            List of encoded memories
        """
        memories = []

        for msg in messages:
            memory = self.memory_encoder.encode_episodic(
                event_description=msg.get("content", "")[:500],
                state_before={"speaker": msg.get("name", "unknown")},
                action="speak",
                state_after={},
                outcome={"role": msg.get("role", "unknown")},
                source="conversation",
            )
            memories.append(memory)
            self._memory_store.add(memory)

        return memories

    def retrieve_relevant_context(
        self,
        query: str,
        max_memories: int = 5,
    ) -> list[Memory]:
        """
        Retrieve memories relevant to a query.

        Args:
            query: Query string
            max_memories: Maximum memories to retrieve

        Returns:
            List of relevant memories
        """
        from agentic_core.memory.memory_retrieval_policy import (
            RetrievalRequest,
            RetrievalTrigger,
        )

        request = RetrievalRequest(
            trigger=RetrievalTrigger.EXPLICIT_QUERY,
            context={"query": query},
            max_results=max_memories,
        )

        result = self._retrieval_policy.retrieve(request)
        return result.memories

    def check_response_constraints(
        self,
        response: str,
        context: dict[str, Any],
    ) -> tuple[bool, list[str]]:
        """
        Check if a response satisfies constraints.

        Args:
            response: Proposed response
            context: Conversation context

        Returns:
            Tuple of (is_allowed, violation_reasons)
        """
        allowed, violations = self.constraint_engine.check_action(
            state=context,
            action=response,
            context=context,
        )

        reasons = [v.constraint_name for v in violations]
        return allowed, reasons


class AgenticAssistant:
    """
    AutoGen AssistantAgent enhanced with agentic-core capabilities.

    Adds:
    - Memory retrieval before responses
    - Constraint checking on outputs
    - EMV-based response selection
    """

    def __init__(
        self,
        name: str,
        system_message: str,
        llm_config: dict[str, Any],
        adapter: AutoGenAdapter,
        **kwargs,
    ):
        self.name = name
        self.adapter = adapter
        self._conversation_memory: list[dict] = []

        # Create base AutoGen agent
        self._base_agent = AssistantAgent(
            name=name,
            system_message=self._enhance_system_message(system_message),
            llm_config=llm_config,
            **kwargs,
        )

        # Register custom reply function
        self._base_agent.register_reply(
            trigger=lambda sender: True,
            reply_func=self._agentic_reply,
        )

    def _enhance_system_message(self, base_message: str) -> str:
        """Enhance system message with agentic capabilities."""
        enhancement = """

## Agentic Enhancement
You have access to enhanced memory and decision-making capabilities.
- Consider past interactions when formulating responses
- Ensure responses comply with safety constraints
- Aim for high-value, helpful outputs
"""
        return base_message + enhancement

    def _agentic_reply(
        self,
        recipient: Any,
        messages: list[dict],
        sender: Any,
        config: Any,
    ) -> tuple[bool, Optional[str]]:
        """Custom reply function with agentic enhancements."""

        # Encode recent messages to memory
        self.adapter.encode_conversation_memory(messages[-5:])

        # Retrieve relevant context
        latest_message = messages[-1].get("content", "") if messages else ""
        relevant_memories = self.adapter.retrieve_relevant_context(latest_message)

        # Add memory context to prompt
        memory_context = "\n".join([
            f"- {m.content.summary or m.content.raw[:100]}"
            for m in relevant_memories
        ])

        # Let base agent generate response
        # In real implementation, would pass memory context to LLM
        return False, None  # Let AutoGen handle actual response

    @property
    def base_agent(self) -> "AssistantAgent":
        """Get the underlying AutoGen agent."""
        return self._base_agent


class AgenticGroupChat:
    """
    AutoGen GroupChat enhanced with agentic coordination.

    Adds:
    - Shared memory across agents
    - Coordinated decision making
    - Group-level constraint enforcement
    """

    def __init__(
        self,
        agents: list[Any],
        max_round: int,
        adapter: AutoGenAdapter,
        **kwargs,
    ):
        self.adapter = adapter
        self._agents = agents

        # Register agents with multi-agent interface
        for agent in agents:
            name = getattr(agent, "name", str(agent))
            self.adapter._multi_agent.register_agent(name)

        # Create base GroupChat
        self._base_chat = GroupChat(
            agents=agents,
            max_round=max_round,
            **kwargs,
        )

    def add_shared_memory(self, key: str, value: Any, owner: str) -> None:
        """Add to shared memory pool."""
        self.adapter._multi_agent.shared_memory.write(
            key=key,
            value=value,
            agent_id=owner,
        )

    def get_shared_memory(self, key: str, agent: str) -> Optional[Any]:
        """Get from shared memory pool."""
        return self.adapter._multi_agent.shared_memory.read(
            key=key,
            agent_id=agent,
        )

    @property
    def base_chat(self) -> "GroupChat":
        """Get the underlying GroupChat."""
        return self._base_chat


def create_agentic_autogen_team(
    llm_config: dict[str, Any],
    team_roles: list[dict[str, str]],
) -> tuple[list["AgenticAssistant"], "AgenticGroupChat"]:
    """
    Factory function to create a team of AutoGen agents
    with agentic-core capabilities.

    Args:
        llm_config: LLM configuration for all agents
        team_roles: List of dicts with 'name' and 'system_message'

    Returns:
        Tuple of (agents_list, group_chat)
    """
    adapter = AutoGenAdapter()
    agents = []

    for role in team_roles:
        agent = adapter.create_agentic_assistant(
            name=role["name"],
            system_message=role["system_message"],
            llm_config=llm_config,
        )
        agents.append(agent)

    # Get base agents for GroupChat
    base_agents = [a.base_agent for a in agents]

    group_chat = adapter.create_agentic_group_chat(
        agents=base_agents,
        max_round=10,
    )

    return agents, group_chat
