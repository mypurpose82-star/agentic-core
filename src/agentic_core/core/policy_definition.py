"""
Policy Definition - Defines how actions are selected

This module implements the agent's policy: the mapping from states to actions.
Without this, the agent has no coherent behavior.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional
import random
import math


class PolicyType(Enum):
    """Type of policy behavior."""
    DETERMINISTIC = "deterministic"
    STOCHASTIC = "stochastic"
    EPSILON_GREEDY = "epsilon_greedy"
    BOLTZMANN = "boltzmann"
    UCB = "ucb"


class ExplorationStrategy(Enum):
    """Exploration vs exploitation strategy."""
    PURE_EXPLOITATION = "pure_exploitation"
    PURE_EXPLORATION = "pure_exploration"
    EPSILON_DECAY = "epsilon_decay"
    BOLTZMANN_EXPLORATION = "boltzmann"
    UCB_EXPLORATION = "ucb"
    THOMPSON_SAMPLING = "thompson_sampling"


@dataclass
class PolicyConfig:
    """Configuration for policy behavior."""

    policy_type: PolicyType = PolicyType.EPSILON_GREEDY
    exploration_strategy: ExplorationStrategy = ExplorationStrategy.EPSILON_DECAY

    # Exploration parameters
    epsilon_initial: float = 1.0
    epsilon_min: float = 0.01
    epsilon_decay: float = 0.995

    # Boltzmann parameters
    temperature_initial: float = 1.0
    temperature_min: float = 0.1
    temperature_decay: float = 0.99

    # UCB parameters
    ucb_c: float = 2.0

    # Policy versioning
    version: str = "1.0.0"

    # Action constraints
    max_consecutive_same_action: int = 5
    forbidden_action_patterns: list[str] = field(default_factory=list)

    # Safety parameters
    require_confidence_threshold: float = 0.0
    escalation_uncertainty_threshold: float = 0.8


@dataclass
class ActionConstraint:
    """Constraint on action selection."""

    name: str
    condition: Callable[[Any, Any], bool]  # (state, action) -> bool
    is_hard: bool = True  # Hard constraints cannot be violated
    penalty: float = 0.0  # Penalty for soft constraint violation


class Policy(ABC):
    """
    Abstract base class for agent policies.

    A policy defines how the agent selects actions given the current state,
    balancing exploration and exploitation while respecting constraints.
    """

    def __init__(self, config: PolicyConfig):
        self.config = config
        self._step_count = 0
        self._epsilon = config.epsilon_initial
        self._temperature = config.temperature_initial
        self._constraints: list[ActionConstraint] = []
        self._action_history: list[tuple[Any, Any]] = []  # (state, action) pairs
        self._action_counts: dict[Any, int] = {}
        self._action_values: dict[Any, float] = {}

    @abstractmethod
    def get_action_values(self, state: Any) -> dict[Any, float]:
        """
        Compute values for all available actions given state.

        Args:
            state: Current environment/agent state

        Returns:
            Dictionary mapping actions to their estimated values
        """
        pass

    @abstractmethod
    def get_available_actions(self, state: Any) -> list[Any]:
        """
        Get list of available actions in current state.

        Args:
            state: Current state

        Returns:
            List of valid actions
        """
        pass

    def add_constraint(self, constraint: ActionConstraint) -> None:
        """Add an action constraint to the policy."""
        self._constraints.append(constraint)

    def select_action(self, state: Any, deterministic: bool = False) -> tuple[Any, dict[str, Any]]:
        """
        Select an action based on current state and policy.

        Args:
            state: Current environment/agent state
            deterministic: If True, always select best action (no exploration)

        Returns:
            Tuple of (selected_action, metadata_dict)
        """
        available_actions = self.get_available_actions(state)
        action_values = self.get_action_values(state)

        # Filter by constraints
        valid_actions = self._filter_by_constraints(state, available_actions)

        if not valid_actions:
            # Escalate if no valid actions
            return self._handle_no_valid_actions(state)

        # Select action based on policy type
        if deterministic or self.config.policy_type == PolicyType.DETERMINISTIC:
            action = self._select_deterministic(valid_actions, action_values)
            exploration_used = False
        else:
            action, exploration_used = self._select_with_exploration(
                valid_actions, action_values
            )

        # Update internal state
        self._update_state(state, action)

        metadata = {
            "exploration_used": exploration_used,
            "epsilon": self._epsilon,
            "temperature": self._temperature,
            "action_value": action_values.get(action, 0.0),
            "step": self._step_count,
            "valid_action_count": len(valid_actions),
        }

        return action, metadata

    def _filter_by_constraints(self, state: Any, actions: list[Any]) -> list[Any]:
        """Filter actions by constraints, returning only valid ones."""
        valid = []
        for action in actions:
            is_valid = True
            for constraint in self._constraints:
                if constraint.is_hard and not constraint.condition(state, action):
                    is_valid = False
                    break
            if is_valid:
                # Check consecutive action limit
                if self._check_consecutive_limit(action):
                    valid.append(action)
        return valid

    def _check_consecutive_limit(self, action: Any) -> bool:
        """Check if action would violate consecutive action limit."""
        if not self._action_history:
            return True

        consecutive = 0
        for _, past_action in reversed(self._action_history):
            if past_action == action:
                consecutive += 1
            else:
                break

        return consecutive < self.config.max_consecutive_same_action

    def _select_deterministic(
        self, actions: list[Any], values: dict[Any, float]
    ) -> Any:
        """Select the action with highest value."""
        return max(actions, key=lambda a: values.get(a, float("-inf")))

    def _select_with_exploration(
        self, actions: list[Any], values: dict[Any, float]
    ) -> tuple[Any, bool]:
        """Select action with exploration/exploitation balance."""

        if self.config.exploration_strategy == ExplorationStrategy.EPSILON_DECAY:
            if random.random() < self._epsilon:
                return random.choice(actions), True
            return self._select_deterministic(actions, values), False

        elif self.config.exploration_strategy == ExplorationStrategy.BOLTZMANN_EXPLORATION:
            return self._boltzmann_select(actions, values), True

        elif self.config.exploration_strategy == ExplorationStrategy.UCB_EXPLORATION:
            return self._ucb_select(actions, values), True

        elif self.config.exploration_strategy == ExplorationStrategy.PURE_EXPLORATION:
            return random.choice(actions), True

        else:  # PURE_EXPLOITATION
            return self._select_deterministic(actions, values), False

    def _boltzmann_select(
        self, actions: list[Any], values: dict[Any, float]
    ) -> Any:
        """Boltzmann (softmax) action selection."""
        temps = [values.get(a, 0.0) / self._temperature for a in actions]
        max_temp = max(temps)
        exp_temps = [math.exp(t - max_temp) for t in temps]
        total = sum(exp_temps)
        probs = [e / total for e in exp_temps]

        r = random.random()
        cumsum = 0.0
        for action, prob in zip(actions, probs):
            cumsum += prob
            if r <= cumsum:
                return action
        return actions[-1]

    def _ucb_select(self, actions: list[Any], values: dict[Any, float]) -> Any:
        """Upper Confidence Bound action selection."""
        ucb_values = {}
        total_counts = sum(self._action_counts.values()) + 1

        for action in actions:
            count = self._action_counts.get(action, 0) + 1
            value = values.get(action, 0.0)
            exploration_bonus = self.config.ucb_c * math.sqrt(
                math.log(total_counts) / count
            )
            ucb_values[action] = value + exploration_bonus

        return max(actions, key=lambda a: ucb_values[a])

    def _handle_no_valid_actions(self, state: Any) -> tuple[Any, dict[str, Any]]:
        """Handle case where no valid actions are available."""
        return "escalate", {
            "exploration_used": False,
            "reason": "no_valid_actions",
            "state": state,
            "step": self._step_count,
        }

    def _update_state(self, state: Any, action: Any) -> None:
        """Update internal policy state after action selection."""
        self._step_count += 1
        self._action_history.append((state, action))
        self._action_counts[action] = self._action_counts.get(action, 0) + 1

        # Decay exploration parameters
        self._epsilon = max(
            self.config.epsilon_min,
            self._epsilon * self.config.epsilon_decay
        )
        self._temperature = max(
            self.config.temperature_min,
            self._temperature * self.config.temperature_decay
        )

        # Keep history bounded
        if len(self._action_history) > 1000:
            self._action_history = self._action_history[-500:]

    def update_action_value(self, action: Any, value: float, alpha: float = 0.1) -> None:
        """Update the estimated value for an action."""
        current = self._action_values.get(action, 0.0)
        self._action_values[action] = current + alpha * (value - current)

    def reset(self) -> None:
        """Reset policy to initial state."""
        self._step_count = 0
        self._epsilon = self.config.epsilon_initial
        self._temperature = self.config.temperature_initial
        self._action_history.clear()
        self._action_counts.clear()

    def get_version(self) -> str:
        """Get policy version string."""
        return self.config.version


class TablePolicy(Policy):
    """
    Simple tabular policy for discrete state/action spaces.

    Useful for testing and simple environments.
    """

    def __init__(
        self,
        config: PolicyConfig,
        action_space: list[Any],
        default_value: float = 0.0,
    ):
        super().__init__(config)
        self._action_space = action_space
        self._q_table: dict[Any, dict[Any, float]] = {}
        self._default_value = default_value

    def get_action_values(self, state: Any) -> dict[Any, float]:
        """Get Q-values for state from table."""
        state_key = self._state_to_key(state)
        if state_key not in self._q_table:
            self._q_table[state_key] = {
                a: self._default_value for a in self._action_space
            }
        return self._q_table[state_key]

    def get_available_actions(self, state: Any) -> list[Any]:
        """Return full action space (all actions available)."""
        return self._action_space.copy()

    def set_q_value(self, state: Any, action: Any, value: float) -> None:
        """Set Q-value for state-action pair."""
        state_key = self._state_to_key(state)
        if state_key not in self._q_table:
            self._q_table[state_key] = {
                a: self._default_value for a in self._action_space
            }
        self._q_table[state_key][action] = value

    def _state_to_key(self, state: Any) -> Any:
        """Convert state to hashable key."""
        if isinstance(state, (list, dict)):
            return str(state)
        return state


class NeuralPolicy(Policy):
    """
    Neural network-based policy for continuous/large state spaces.

    This is a placeholder for integration with deep learning frameworks.
    """

    def __init__(
        self,
        config: PolicyConfig,
        action_space: list[Any],
        state_dim: int,
        hidden_dims: list[int] = None,
    ):
        super().__init__(config)
        self._action_space = action_space
        self._state_dim = state_dim
        self._hidden_dims = hidden_dims or [256, 256]
        self._model = None  # Placeholder for neural network

    def get_action_values(self, state: Any) -> dict[Any, float]:
        """Get action values from neural network."""
        # Placeholder - would use actual neural network inference
        # For now, return uniform values
        return {a: 0.0 for a in self._action_space}

    def get_available_actions(self, state: Any) -> list[Any]:
        """Return full action space."""
        return self._action_space.copy()

    def load_model(self, path: str) -> None:
        """Load neural network weights from file."""
        # Placeholder for model loading
        pass

    def save_model(self, path: str) -> None:
        """Save neural network weights to file."""
        # Placeholder for model saving
        pass
