"""
Scenario Simulator - Counterfactual testing and foresight

Enables:
- What-if analysis
- Counterfactual reasoning
- Future state prediction
- Risk scenario testing
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Optional
import copy
import random


class ScenarioType(Enum):
    """Type of scenario."""
    BASELINE = "baseline"  # Normal expected conditions
    OPTIMISTIC = "optimistic"  # Best case
    PESSIMISTIC = "pessimistic"  # Worst case
    STRESS = "stress"  # Extreme conditions
    COUNTERFACTUAL = "counterfactual"  # What-if
    MONTE_CARLO = "monte_carlo"  # Random sampling


@dataclass
class Scenario:
    """Definition of a simulation scenario."""

    id: str
    name: str
    description: str
    scenario_type: ScenarioType

    # Initial conditions
    initial_state: dict[str, Any] = field(default_factory=dict)
    modified_variables: dict[str, Any] = field(default_factory=dict)

    # Dynamics
    transition_overrides: dict[str, Callable] = field(default_factory=dict)
    event_injections: list[dict[str, Any]] = field(default_factory=list)

    # Simulation parameters
    horizon: int = 100  # Steps to simulate
    n_samples: int = 1  # For Monte Carlo

    # Metadata
    created_at: datetime = field(default_factory=datetime.now)
    tags: list[str] = field(default_factory=list)


@dataclass
class SimulationResult:
    """Result of a scenario simulation."""

    scenario_id: str
    scenario_name: str

    # Trajectories
    state_trajectory: list[dict[str, Any]] = field(default_factory=list)
    action_trajectory: list[Any] = field(default_factory=list)
    reward_trajectory: list[float] = field(default_factory=list)

    # Summary statistics
    total_reward: float = 0.0
    terminal_state: Optional[dict[str, Any]] = None
    constraint_violations: int = 0
    reached_goal: bool = False

    # Risk metrics
    worst_outcome: float = 0.0
    best_outcome: float = 0.0
    variance: float = 0.0

    # Timing
    simulation_time_ms: float = 0.0
    steps_simulated: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "scenario_id": self.scenario_id,
            "scenario_name": self.scenario_name,
            "total_reward": self.total_reward,
            "steps_simulated": self.steps_simulated,
            "reached_goal": self.reached_goal,
            "constraint_violations": self.constraint_violations,
            "worst_outcome": self.worst_outcome,
            "best_outcome": self.best_outcome,
        }


class WorldModel:
    """
    Model of the environment for simulation.

    This is a simplified world model that can be used
    for counterfactual reasoning and planning.
    """

    def __init__(self):
        self._state: dict[str, Any] = {}
        self._transition_fn: Optional[Callable] = None
        self._reward_fn: Optional[Callable] = None
        self._terminal_fn: Optional[Callable] = None

    def set_state(self, state: dict[str, Any]) -> None:
        """Set the world state."""
        self._state = copy.deepcopy(state)

    def get_state(self) -> dict[str, Any]:
        """Get current state."""
        return copy.deepcopy(self._state)

    def set_transition_function(
        self,
        fn: Callable[[dict, Any], dict],  # (state, action) -> next_state
    ) -> None:
        """Set the transition function."""
        self._transition_fn = fn

    def set_reward_function(
        self,
        fn: Callable[[dict, Any, dict], float],  # (state, action, next_state) -> reward
    ) -> None:
        """Set the reward function."""
        self._reward_fn = fn

    def set_terminal_function(
        self,
        fn: Callable[[dict], bool],  # state -> is_terminal
    ) -> None:
        """Set the terminal state function."""
        self._terminal_fn = fn

    def step(self, action: Any) -> tuple[dict, float, bool]:
        """
        Take a step in the world model.

        Args:
            action: Action to take

        Returns:
            Tuple of (next_state, reward, is_terminal)
        """
        if self._transition_fn is None:
            raise ValueError("Transition function not set")

        next_state = self._transition_fn(self._state, action)
        reward = self._reward_fn(self._state, action, next_state) if self._reward_fn else 0.0
        is_terminal = self._terminal_fn(next_state) if self._terminal_fn else False

        self._state = next_state
        return next_state, reward, is_terminal

    def clone(self) -> "WorldModel":
        """Create a copy of the world model."""
        clone = WorldModel()
        clone._state = copy.deepcopy(self._state)
        clone._transition_fn = self._transition_fn
        clone._reward_fn = self._reward_fn
        clone._terminal_fn = self._terminal_fn
        return clone


class ScenarioSimulator:
    """
    Simulator for counterfactual testing and foresight.

    Enables agents to test decisions in simulated scenarios
    before committing to real actions.
    """

    def __init__(self, world_model: Optional[WorldModel] = None):
        self._world_model = world_model or WorldModel()
        self._scenarios: dict[str, Scenario] = {}
        self._results_cache: dict[str, list[SimulationResult]] = {}
        self._policy_fn: Optional[Callable[[dict], Any]] = None

    def set_world_model(self, world_model: WorldModel) -> None:
        """Set the world model for simulation."""
        self._world_model = world_model

    def set_policy(self, policy_fn: Callable[[dict], Any]) -> None:
        """Set the policy function for action selection."""
        self._policy_fn = policy_fn

    def create_scenario(
        self,
        name: str,
        description: str,
        scenario_type: ScenarioType,
        initial_state: Optional[dict[str, Any]] = None,
        modified_variables: Optional[dict[str, Any]] = None,
        horizon: int = 100,
        **kwargs,
    ) -> Scenario:
        """Create a new scenario."""
        scenario = Scenario(
            id=f"scenario_{len(self._scenarios)}_{name}",
            name=name,
            description=description,
            scenario_type=scenario_type,
            initial_state=initial_state or {},
            modified_variables=modified_variables or {},
            horizon=horizon,
            **kwargs,
        )

        self._scenarios[scenario.id] = scenario
        return scenario

    def simulate(
        self,
        scenario: Scenario,
        action_sequence: Optional[list[Any]] = None,
    ) -> SimulationResult:
        """
        Run a single simulation.

        Args:
            scenario: Scenario to simulate
            action_sequence: Optional fixed action sequence

        Returns:
            Simulation result
        """
        import time
        start_time = time.time()

        # Initialize world model with scenario
        model = self._world_model.clone()

        # Apply initial state
        state = copy.deepcopy(scenario.initial_state) if scenario.initial_state else model.get_state()

        # Apply modifications
        for var, value in scenario.modified_variables.items():
            state[var] = value

        model.set_state(state)

        # Run simulation
        state_trajectory = [model.get_state()]
        action_trajectory = []
        reward_trajectory = []

        for step in range(scenario.horizon):
            # Check for event injections
            for event in scenario.event_injections:
                if event.get("step") == step:
                    current_state = model.get_state()
                    for var, value in event.get("modifications", {}).items():
                        current_state[var] = value
                    model.set_state(current_state)

            # Select action
            if action_sequence and step < len(action_sequence):
                action = action_sequence[step]
            elif self._policy_fn:
                action = self._policy_fn(model.get_state())
            else:
                action = None

            if action is None:
                break

            # Apply transition override if specified
            if action in scenario.transition_overrides:
                override_fn = scenario.transition_overrides[action]
                next_state = override_fn(model.get_state(), action)
                model.set_state(next_state)
                reward = 0.0
                is_terminal = False
            else:
                try:
                    next_state, reward, is_terminal = model.step(action)
                except Exception:
                    break

            state_trajectory.append(model.get_state())
            action_trajectory.append(action)
            reward_trajectory.append(reward)

            if is_terminal:
                break

        # Compute statistics
        total_reward = sum(reward_trajectory)
        worst_outcome = min(reward_trajectory) if reward_trajectory else 0.0
        best_outcome = max(reward_trajectory) if reward_trajectory else 0.0

        if len(reward_trajectory) > 1:
            mean_reward = total_reward / len(reward_trajectory)
            variance = sum((r - mean_reward) ** 2 for r in reward_trajectory) / len(reward_trajectory)
        else:
            variance = 0.0

        elapsed_ms = (time.time() - start_time) * 1000

        return SimulationResult(
            scenario_id=scenario.id,
            scenario_name=scenario.name,
            state_trajectory=state_trajectory,
            action_trajectory=action_trajectory,
            reward_trajectory=reward_trajectory,
            total_reward=total_reward,
            terminal_state=state_trajectory[-1] if state_trajectory else None,
            worst_outcome=worst_outcome,
            best_outcome=best_outcome,
            variance=variance,
            simulation_time_ms=elapsed_ms,
            steps_simulated=len(action_trajectory),
        )

    def simulate_monte_carlo(
        self,
        scenario: Scenario,
        n_samples: Optional[int] = None,
    ) -> list[SimulationResult]:
        """
        Run Monte Carlo simulation with random variations.

        Args:
            scenario: Base scenario
            n_samples: Number of samples (uses scenario default if not specified)

        Returns:
            List of simulation results
        """
        n_samples = n_samples or scenario.n_samples
        results = []

        for i in range(n_samples):
            # Create variation of scenario
            varied_scenario = copy.deepcopy(scenario)
            varied_scenario.id = f"{scenario.id}_sample_{i}"

            # Add random noise to initial state
            for var, value in varied_scenario.initial_state.items():
                if isinstance(value, (int, float)):
                    noise = random.gauss(0, abs(value) * 0.1)
                    varied_scenario.initial_state[var] = value + noise

            result = self.simulate(varied_scenario)
            results.append(result)

        return results

    def compare_scenarios(
        self,
        scenarios: list[Scenario],
    ) -> dict[str, dict[str, Any]]:
        """
        Compare multiple scenarios.

        Args:
            scenarios: Scenarios to compare

        Returns:
            Comparison results
        """
        results = {}

        for scenario in scenarios:
            result = self.simulate(scenario)
            results[scenario.id] = {
                "name": scenario.name,
                "type": scenario.scenario_type.value,
                "total_reward": result.total_reward,
                "steps": result.steps_simulated,
                "worst": result.worst_outcome,
                "best": result.best_outcome,
                "variance": result.variance,
            }

        return results

    def counterfactual_analysis(
        self,
        base_state: dict[str, Any],
        actual_action: Any,
        alternative_actions: list[Any],
        horizon: int = 50,
    ) -> dict[Any, SimulationResult]:
        """
        Analyze what would have happened with different actions.

        Args:
            base_state: Starting state
            actual_action: Action that was actually taken
            alternative_actions: Alternative actions to consider
            horizon: Simulation horizon

        Returns:
            Dict mapping actions to simulation results
        """
        results = {}

        all_actions = [actual_action] + alternative_actions

        for action in all_actions:
            scenario = Scenario(
                id=f"counterfactual_{action}",
                name=f"Counterfactual: {action}",
                description=f"What if action {action} was taken?",
                scenario_type=ScenarioType.COUNTERFACTUAL,
                initial_state=base_state,
                horizon=horizon,
            )

            result = self.simulate(scenario, action_sequence=[action])
            results[action] = result

        return results

    def stress_test(
        self,
        base_scenario: Scenario,
        stress_factors: dict[str, float],  # variable -> stress multiplier
    ) -> SimulationResult:
        """
        Run stress test with amplified negative conditions.

        Args:
            base_scenario: Base scenario
            stress_factors: Stress multipliers for variables

        Returns:
            Stress test result
        """
        stressed_scenario = copy.deepcopy(base_scenario)
        stressed_scenario.id = f"{base_scenario.id}_stress"
        stressed_scenario.name = f"{base_scenario.name} (Stressed)"
        stressed_scenario.scenario_type = ScenarioType.STRESS

        # Apply stress factors
        for var, multiplier in stress_factors.items():
            if var in stressed_scenario.initial_state:
                current = stressed_scenario.initial_state[var]
                if isinstance(current, (int, float)):
                    # For negative values, make more negative; for positive, reduce
                    if current < 0:
                        stressed_scenario.initial_state[var] = current * multiplier
                    else:
                        stressed_scenario.initial_state[var] = current / multiplier

        return self.simulate(stressed_scenario)

    def forecast(
        self,
        current_state: dict[str, Any],
        horizon: int = 100,
        n_samples: int = 100,
    ) -> dict[str, Any]:
        """
        Forecast future states using Monte Carlo simulation.

        Args:
            current_state: Current state
            horizon: Forecast horizon
            n_samples: Number of samples

        Returns:
            Forecast summary
        """
        scenario = Scenario(
            id="forecast",
            name="Forecast",
            description="Future state forecast",
            scenario_type=ScenarioType.MONTE_CARLO,
            initial_state=current_state,
            horizon=horizon,
            n_samples=n_samples,
        )

        results = self.simulate_monte_carlo(scenario)

        # Aggregate results
        total_rewards = [r.total_reward for r in results]
        final_states = [r.terminal_state for r in results]

        return {
            "mean_reward": sum(total_rewards) / len(total_rewards),
            "std_reward": (sum((r - sum(total_rewards) / len(total_rewards)) ** 2 for r in total_rewards) / len(total_rewards)) ** 0.5,
            "min_reward": min(total_rewards),
            "max_reward": max(total_rewards),
            "n_samples": len(results),
            "horizon": horizon,
        }
