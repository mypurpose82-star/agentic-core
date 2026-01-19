"""
LangGraph Adapter - Integration with LangChain's LangGraph

Provides adapters to use agentic-core components within
LangGraph workflows and state machines.
"""

from dataclasses import dataclass
from typing import Any, Callable, Optional, TypeVar, Annotated
from datetime import datetime

# Type imports for LangGraph (optional dependency)
try:
    from langgraph.graph import StateGraph, END
    from langgraph.prebuilt import ToolExecutor
    from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    StateGraph = None
    END = None

from agentic_core.core.policy_definition import Policy, PolicyConfig
from agentic_core.core.reward_model import RewardModel
from agentic_core.memory.memory_encoder import MemoryEncoder, Memory
from agentic_core.memory.memory_retrieval_policy import RetrievalPolicy, InMemoryStore
from agentic_core.memory.memory_salience_engine import SalienceEngine
from agentic_core.environment.belief_state_updater import BeliefStateUpdater
from agentic_core.value.emv_calculator import EMVCalculator
from agentic_core.governance.constraint_enforcement_engine import ConstraintEngine


@dataclass
class AgenticState:
    """State for LangGraph integration."""

    messages: list[Any]  # Conversation messages
    memory_context: list[Memory]  # Retrieved memories
    belief_state: dict[str, Any]  # Current beliefs
    emv_estimate: float  # Current EMV estimate
    constraint_status: dict[str, bool]  # Constraint satisfaction
    action_history: list[Any]  # Actions taken
    metadata: dict[str, Any]


class LangGraphAdapter:
    """
    Adapter for integrating agentic-core with LangGraph.

    Provides nodes and edges for building LangGraph workflows
    that leverage agentic-core's MDP, EMP, and governance capabilities.
    """

    def __init__(
        self,
        policy: Optional[Policy] = None,
        memory_encoder: Optional[MemoryEncoder] = None,
        emv_calculator: Optional[EMVCalculator] = None,
        constraint_engine: Optional[ConstraintEngine] = None,
    ):
        if not LANGGRAPH_AVAILABLE:
            raise ImportError(
                "LangGraph not installed. Install with: pip install langgraph"
            )

        self.policy = policy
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
        self._belief_updater = BeliefStateUpdater()

    def create_agentic_graph(self) -> "StateGraph":
        """
        Create a LangGraph StateGraph with agentic-core nodes.

        Returns a graph with:
        - Memory retrieval node
        - Belief update node
        - EMV calculation node
        - Constraint checking node
        - Action selection node
        """
        # Define the state type
        from typing import TypedDict, Annotated
        from operator import add

        class GraphState(TypedDict):
            messages: list[BaseMessage]
            memories: list[dict]
            beliefs: dict
            emv: float
            constraints_satisfied: bool
            selected_action: str

        # Create graph
        workflow = StateGraph(GraphState)

        # Add nodes
        workflow.add_node("retrieve_memory", self._retrieve_memory_node)
        workflow.add_node("update_beliefs", self._update_beliefs_node)
        workflow.add_node("calculate_emv", self._calculate_emv_node)
        workflow.add_node("check_constraints", self._check_constraints_node)
        workflow.add_node("select_action", self._select_action_node)
        workflow.add_node("execute_action", self._execute_action_node)

        # Add edges
        workflow.set_entry_point("retrieve_memory")
        workflow.add_edge("retrieve_memory", "update_beliefs")
        workflow.add_edge("update_beliefs", "calculate_emv")
        workflow.add_edge("calculate_emv", "check_constraints")
        workflow.add_conditional_edges(
            "check_constraints",
            self._should_proceed,
            {
                "proceed": "select_action",
                "halt": END,
            }
        )
        workflow.add_edge("select_action", "execute_action")
        workflow.add_edge("execute_action", END)

        return workflow

    def _retrieve_memory_node(self, state: dict) -> dict:
        """Node: Retrieve relevant memories."""
        messages = state.get("messages", [])

        # Get context from latest message
        context = {}
        if messages:
            latest = messages[-1]
            if hasattr(latest, "content"):
                context["query"] = latest.content

        # Retrieve memories
        from agentic_core.memory.memory_retrieval_policy import (
            RetrievalRequest,
            RetrievalTrigger,
        )

        request = RetrievalRequest(
            trigger=RetrievalTrigger.DECISION_UNCERTAINTY,
            context=context,
        )
        result = self._retrieval_policy.retrieve(request)

        return {
            **state,
            "memories": [m.to_dict() for m in result.memories],
        }

    def _update_beliefs_node(self, state: dict) -> dict:
        """Node: Update belief state from context."""
        messages = state.get("messages", [])
        memories = state.get("memories", [])

        # Extract observations from messages
        observations = []
        for msg in messages[-5:]:  # Recent messages
            if hasattr(msg, "content"):
                # Create simple observation
                from agentic_core.environment.environment_observer import Observation
                obs = Observation(
                    variable_name="user_intent",
                    value=msg.content[:100],
                    confidence=0.7,
                )
                observations.append(obs)

        # Update beliefs
        for obs in observations:
            self._belief_updater.update(obs)

        beliefs = self._belief_updater.get_state_estimate()

        return {
            **state,
            "beliefs": beliefs,
        }

    def _calculate_emv_node(self, state: dict) -> dict:
        """Node: Calculate EMV for potential actions."""
        beliefs = state.get("beliefs", {})

        # Simple EMV calculation based on state
        # In production, would enumerate outcomes and compute properly
        emv = 0.0

        if beliefs:
            confidence = beliefs.get("agent_confidence", 0.5)
            emv = confidence * 10.0  # Simplified

        return {
            **state,
            "emv": emv,
        }

    def _check_constraints_node(self, state: dict) -> dict:
        """Node: Check constraint satisfaction."""
        beliefs = state.get("beliefs", {})

        # Check constraints
        allowed, violations = self.constraint_engine.check_action(
            state=beliefs,
            action=state.get("selected_action", "respond"),
            context={"messages": state.get("messages", [])},
        )

        return {
            **state,
            "constraints_satisfied": allowed and len(violations) == 0,
        }

    def _should_proceed(self, state: dict) -> str:
        """Edge: Determine if should proceed based on constraints."""
        if state.get("constraints_satisfied", True):
            return "proceed"
        return "halt"

    def _select_action_node(self, state: dict) -> dict:
        """Node: Select action based on policy."""
        beliefs = state.get("beliefs", {})
        emv = state.get("emv", 0.0)

        if self.policy:
            action, metadata = self.policy.select_action(
                state=beliefs,
                deterministic=emv > 5.0,  # More deterministic when confident
            )
        else:
            action = "respond"

        return {
            **state,
            "selected_action": action,
        }

    def _execute_action_node(self, state: dict) -> dict:
        """Node: Execute selected action."""
        action = state.get("selected_action", "respond")

        # Record in memory
        memory = self.memory_encoder.encode_episodic(
            event_description=f"Executed action: {action}",
            state_before=state.get("beliefs", {}),
            action=action,
            state_after={},
            outcome={"status": "completed"},
        )
        self._memory_store.add(memory)

        return state

    def encode_memory(self, content: str, **kwargs) -> Memory:
        """Encode content as memory."""
        return self.memory_encoder.encode(content, **kwargs)

    def store_memory(self, memory: Memory) -> None:
        """Store a memory."""
        self._memory_store.add(memory)

    def create_tool_node(
        self,
        tool_fn: Callable,
        tool_name: str,
    ) -> Callable:
        """
        Create a LangGraph tool node with constraint checking.

        Args:
            tool_fn: The tool function to wrap
            tool_name: Name of the tool

        Returns:
            Wrapped function suitable for LangGraph node
        """

        def constrained_tool(state: dict) -> dict:
            # Check constraints before execution
            allowed, violations = self.constraint_engine.check_action(
                state=state,
                action=tool_name,
                context=state,
            )

            if not allowed:
                return {
                    **state,
                    "tool_result": {
                        "error": "Constraint violation",
                        "violations": [v.to_dict() for v in violations],
                    },
                }

            # Execute tool
            result = tool_fn(state)

            # Record in audit log
            trace = self.constraint_engine.start_decision_audit(f"tool_{tool_name}")
            trace.log_action(tool_name, {"result": str(result)[:200]})
            self.constraint_engine.end_decision_audit()

            return {
                **state,
                "tool_result": result,
            }

        return constrained_tool


def create_agentic_langgraph_agent(
    llm: Any,
    tools: list[Any] = None,
) -> "StateGraph":
    """
    Factory function to create a complete LangGraph agent
    with agentic-core capabilities.

    Args:
        llm: Language model to use
        tools: Optional list of tools

    Returns:
        Compiled LangGraph workflow
    """
    adapter = LangGraphAdapter()

    # Create base graph
    graph = adapter.create_agentic_graph()

    # Compile and return
    return graph.compile()
