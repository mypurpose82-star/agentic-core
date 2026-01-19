"""
CrewAI Adapter - Integration with CrewAI

Provides adapters to use agentic-core components within
CrewAI crews and tasks.
"""

from dataclasses import dataclass
from typing import Any, Callable, Optional, Union
from datetime import datetime

# Type imports for CrewAI (optional dependency)
try:
    from crewai import Agent, Task, Crew, Process
    CREWAI_AVAILABLE = True
except ImportError:
    CREWAI_AVAILABLE = False
    Agent = None
    Task = None
    Crew = None
    Process = None

from agentic_core.core.policy_definition import Policy, PolicyConfig
from agentic_core.core.reward_model import RewardModel, EMVRewardModel
from agentic_core.memory.memory_encoder import MemoryEncoder, Memory, MemoryType
from agentic_core.memory.memory_retrieval_policy import RetrievalPolicy, InMemoryStore
from agentic_core.memory.memory_salience_engine import SalienceEngine
from agentic_core.value.emv_calculator import EMVCalculator, Outcome
from agentic_core.value.risk_model import RiskModel
from agentic_core.governance.constraint_enforcement_engine import ConstraintEngine
from agentic_core.learning.learning_update_engine import LearningEngine, Experience


class CrewAIAdapter:
    """
    Adapter for integrating agentic-core with CrewAI.

    Provides enhanced CrewAI agents and crews with agentic-core's
    memory, EMV-based decision making, and governance capabilities.
    """

    def __init__(
        self,
        memory_encoder: Optional[MemoryEncoder] = None,
        emv_calculator: Optional[EMVCalculator] = None,
        risk_model: Optional[RiskModel] = None,
        constraint_engine: Optional[ConstraintEngine] = None,
    ):
        if not CREWAI_AVAILABLE:
            raise ImportError(
                "CrewAI not installed. Install with: pip install crewai"
            )

        self.memory_encoder = memory_encoder or MemoryEncoder()
        self.emv_calculator = emv_calculator or EMVCalculator()
        self.risk_model = risk_model or RiskModel()
        self.constraint_engine = constraint_engine or ConstraintEngine()

        # Initialize memory components
        self._memory_store = InMemoryStore()
        self._salience_engine = SalienceEngine()
        self._retrieval_policy = RetrievalPolicy(
            self._memory_store,
            self._salience_engine,
        )

        # Learning engine for crew improvement
        self._learning_engine = LearningEngine()

        # Track crew performance
        self._task_history: list[dict[str, Any]] = []

    def create_agentic_agent(
        self,
        role: str,
        goal: str,
        backstory: str,
        llm: Optional[Any] = None,
        tools: Optional[list] = None,
        **kwargs,
    ) -> "AgenticCrewAgent":
        """
        Create a CrewAI Agent with agentic-core capabilities.

        Args:
            role: Agent's role
            goal: Agent's goal
            backstory: Agent's backstory
            llm: Language model (optional)
            tools: Tools available to agent
            **kwargs: Additional CrewAI agent arguments

        Returns:
            Enhanced CrewAI Agent wrapper
        """
        return AgenticCrewAgent(
            role=role,
            goal=goal,
            backstory=backstory,
            llm=llm,
            tools=tools or [],
            adapter=self,
            **kwargs,
        )

    def create_agentic_task(
        self,
        description: str,
        agent: "AgenticCrewAgent",
        expected_output: str,
        emv_outcomes: Optional[list[Outcome]] = None,
        **kwargs,
    ) -> "AgenticTask":
        """
        Create a CrewAI Task with EMV tracking.

        Args:
            description: Task description
            agent: Agent to execute task
            expected_output: Expected output description
            emv_outcomes: Possible outcomes with EMV values
            **kwargs: Additional CrewAI task arguments

        Returns:
            Enhanced Task wrapper
        """
        return AgenticTask(
            description=description,
            agent=agent,
            expected_output=expected_output,
            emv_outcomes=emv_outcomes,
            adapter=self,
            **kwargs,
        )

    def create_agentic_crew(
        self,
        agents: list["AgenticCrewAgent"],
        tasks: list["AgenticTask"],
        process: str = "sequential",
        **kwargs,
    ) -> "AgenticCrew":
        """
        Create a CrewAI Crew with agentic coordination.

        Args:
            agents: List of agents
            tasks: List of tasks
            process: Process type (sequential, hierarchical)
            **kwargs: Additional CrewAI crew arguments

        Returns:
            Enhanced Crew wrapper
        """
        return AgenticCrew(
            agents=agents,
            tasks=tasks,
            process=process,
            adapter=self,
            **kwargs,
        )

    def record_task_completion(
        self,
        task: "AgenticTask",
        output: Any,
        success: bool,
    ) -> None:
        """Record task completion for learning."""
        # Create experience
        experience = Experience(
            state={"task": task.description},
            action=task.agent.role if task.agent else "unknown",
            reward=1.0 if success else -0.5,
            next_state={"output": str(output)[:500]},
            done=True,
        )
        self._learning_engine.record_experience(experience)

        # Record in task history
        self._task_history.append({
            "task": task.description,
            "agent": task.agent.role if task.agent else "unknown",
            "success": success,
            "timestamp": datetime.now().isoformat(),
        })

        # Encode as memory
        memory = self.memory_encoder.encode_episodic(
            event_description=f"Task completed: {task.description[:100]}",
            state_before={},
            action="execute_task",
            state_after={},
            outcome={"success": success, "output_preview": str(output)[:200]},
        )
        self._memory_store.add(memory)

    def get_crew_performance(self) -> dict[str, Any]:
        """Get crew performance statistics."""
        if not self._task_history:
            return {"tasks_completed": 0}

        successful = sum(1 for t in self._task_history if t["success"])
        total = len(self._task_history)

        return {
            "tasks_completed": total,
            "successful": successful,
            "success_rate": successful / total if total > 0 else 0.0,
            "learning_stats": self._learning_engine.get_statistics(),
        }


class AgenticCrewAgent:
    """
    CrewAI Agent enhanced with agentic-core capabilities.

    Adds:
    - Memory retrieval for context
    - Constraint checking on actions
    - Learning from task outcomes
    """

    def __init__(
        self,
        role: str,
        goal: str,
        backstory: str,
        adapter: CrewAIAdapter,
        llm: Optional[Any] = None,
        tools: Optional[list] = None,
        **kwargs,
    ):
        self.role = role
        self.goal = goal
        self.backstory = backstory
        self.adapter = adapter
        self._task_count = 0

        # Enhance backstory with memory capability
        enhanced_backstory = self._enhance_backstory(backstory)

        # Create base CrewAI agent
        agent_kwargs = {
            "role": role,
            "goal": goal,
            "backstory": enhanced_backstory,
            "verbose": kwargs.pop("verbose", True),
            "allow_delegation": kwargs.pop("allow_delegation", False),
        }

        if llm is not None:
            agent_kwargs["llm"] = llm
        if tools:
            agent_kwargs["tools"] = tools

        agent_kwargs.update(kwargs)

        self._base_agent = Agent(**agent_kwargs)

    def _enhance_backstory(self, backstory: str) -> str:
        """Enhance backstory with agentic capabilities description."""
        enhancement = """

You are enhanced with advanced capabilities:
- You can recall relevant past experiences and learnings
- You make decisions based on expected value analysis
- You adhere to safety and ethical constraints
- You learn from successes and failures to improve over time
"""
        return backstory + enhancement

    def get_context_memories(self, query: str, max_memories: int = 3) -> list[Memory]:
        """Retrieve relevant memories for context."""
        return self.adapter.retrieve_relevant_context(query, max_memories)

    @property
    def base_agent(self) -> "Agent":
        """Get the underlying CrewAI agent."""
        return self._base_agent


class AgenticTask:
    """
    CrewAI Task enhanced with EMV tracking.

    Adds:
    - EMV outcome specification
    - Risk assessment
    - Performance tracking
    """

    def __init__(
        self,
        description: str,
        agent: AgenticCrewAgent,
        expected_output: str,
        adapter: CrewAIAdapter,
        emv_outcomes: Optional[list[Outcome]] = None,
        **kwargs,
    ):
        self.description = description
        self.agent = agent
        self.expected_output = expected_output
        self.adapter = adapter
        self.emv_outcomes = emv_outcomes or []

        # Calculate expected EMV if outcomes provided
        self.expected_emv = 0.0
        if self.emv_outcomes:
            emv, _ = adapter.emv_calculator.compute_emv(self.emv_outcomes)
            self.expected_emv = emv

        # Create base CrewAI task
        self._base_task = Task(
            description=description,
            agent=agent.base_agent,
            expected_output=expected_output,
            **kwargs,
        )

    def assess_risk(self) -> dict[str, Any]:
        """Assess risk of this task."""
        if not self.emv_outcomes:
            return {"risk_level": "unknown", "reason": "no_outcomes_specified"}

        outcomes = [(o.value, o.probability) for o in self.emv_outcomes]
        assessment = self.adapter.risk_model.assess_risk(
            outcomes=outcomes,
            context={"task": self.description},
        )

        return assessment.to_dict()

    @property
    def base_task(self) -> "Task":
        """Get the underlying CrewAI task."""
        return self._base_task


class AgenticCrew:
    """
    CrewAI Crew enhanced with agentic coordination.

    Adds:
    - Shared memory across agents
    - Crew-level constraint enforcement
    - Performance tracking and learning
    """

    def __init__(
        self,
        agents: list[AgenticCrewAgent],
        tasks: list[AgenticTask],
        process: str,
        adapter: CrewAIAdapter,
        **kwargs,
    ):
        self.agents = agents
        self.tasks = tasks
        self.adapter = adapter

        # Get base agents and tasks
        base_agents = [a.base_agent for a in agents]
        base_tasks = [t.base_task for t in tasks]

        # Determine process type
        process_type = Process.sequential
        if process == "hierarchical":
            process_type = Process.hierarchical

        # Create base crew
        self._base_crew = Crew(
            agents=base_agents,
            tasks=base_tasks,
            process=process_type,
            verbose=kwargs.pop("verbose", True),
            **kwargs,
        )

    def kickoff(self, inputs: Optional[dict] = None) -> Any:
        """
        Start crew execution with agentic enhancements.

        Args:
            inputs: Optional input dictionary

        Returns:
            Crew output
        """
        # Pre-execution: Retrieve relevant memories for all tasks
        for task in self.tasks:
            memories = self.adapter._retrieval_policy.retrieve_constraints()
            # In production, would inject memory context into task

        # Check constraints
        for task in self.tasks:
            allowed, violations = self.adapter.constraint_engine.check_action(
                state={"task": task.description},
                action="execute_task",
                context=inputs or {},
            )
            if not allowed:
                return {
                    "error": "Constraint violation",
                    "task": task.description,
                    "violations": [v.constraint_name for v in violations],
                }

        # Execute crew
        try:
            result = self._base_crew.kickoff(inputs=inputs)

            # Record successful completion
            for task in self.tasks:
                self.adapter.record_task_completion(task, result, success=True)

            return result

        except Exception as e:
            # Record failure
            for task in self.tasks:
                self.adapter.record_task_completion(task, str(e), success=False)
            raise

    def get_performance_report(self) -> dict[str, Any]:
        """Get crew performance report."""
        return self.adapter.get_crew_performance()

    @property
    def base_crew(self) -> "Crew":
        """Get the underlying CrewAI crew."""
        return self._base_crew


def create_agentic_crew(
    agents_config: list[dict[str, Any]],
    tasks_config: list[dict[str, Any]],
    llm: Optional[Any] = None,
) -> AgenticCrew:
    """
    Factory function to create a complete agentic crew.

    Args:
        agents_config: List of agent configurations
        tasks_config: List of task configurations
        llm: Optional shared LLM

    Returns:
        Configured AgenticCrew
    """
    adapter = CrewAIAdapter()

    # Create agents
    agents = []
    agent_map = {}
    for config in agents_config:
        agent = adapter.create_agentic_agent(
            role=config["role"],
            goal=config["goal"],
            backstory=config.get("backstory", ""),
            llm=llm,
            tools=config.get("tools", []),
        )
        agents.append(agent)
        agent_map[config["role"]] = agent

    # Create tasks
    tasks = []
    for config in tasks_config:
        agent_role = config.get("agent")
        agent = agent_map.get(agent_role, agents[0]) if agent_role else agents[0]

        task = adapter.create_agentic_task(
            description=config["description"],
            agent=agent,
            expected_output=config.get("expected_output", "Task completed"),
        )
        tasks.append(task)

    # Create crew
    crew = adapter.create_agentic_crew(
        agents=agents,
        tasks=tasks,
        process=config.get("process", "sequential"),
    )

    return crew
