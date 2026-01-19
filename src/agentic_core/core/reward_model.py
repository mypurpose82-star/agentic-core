"""
Reward Model - Encodes EMV into machine-usable rewards

This is where EMV (Expected Monetary/Economic Value) becomes executable.
The reward model translates business objectives and constraints into
numerical signals that guide agent behavior.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional
import math


class RewardType(Enum):
    """Type of reward signal."""
    SPARSE = "sparse"  # Only at terminal states
    DENSE = "dense"  # Every step
    SHAPED = "shaped"  # Potential-based shaping
    HYBRID = "hybrid"  # Combination


@dataclass
class RewardConfig:
    """Configuration for reward computation."""

    reward_type: RewardType = RewardType.HYBRID

    # Component weights
    task_completion_weight: float = 0.4
    constraint_satisfaction_weight: float = 0.3
    efficiency_weight: float = 0.15
    risk_penalty_weight: float = 0.15

    # Shaping parameters
    shaping_enabled: bool = True
    shaping_decay: float = 0.99
    potential_scale: float = 1.0

    # Penalty parameters
    constraint_violation_penalty: float = -10.0
    time_penalty_per_step: float = -0.01
    resource_penalty_scale: float = 0.1

    # Clipping
    reward_clip_min: float = -100.0
    reward_clip_max: float = 100.0

    # Discounting
    gamma: float = 0.99


@dataclass
class RewardComponent:
    """A single component of the reward function."""

    name: str
    weight: float
    compute_fn: Callable[[Any, Any, Any, Any], float]  # (state, action, next_state, info) -> reward
    is_penalty: bool = False
    clip_min: Optional[float] = None
    clip_max: Optional[float] = None


class RewardModel(ABC):
    """
    Abstract base class for reward models.

    The reward model computes immediate rewards from transitions and
    can aggregate them into long-term value estimates.
    """

    def __init__(self, config: RewardConfig):
        self.config = config
        self._components: list[RewardComponent] = []
        self._potential_fn: Optional[Callable[[Any], float]] = None
        self._last_potential: float = 0.0
        self._episode_rewards: list[float] = []
        self._step_count: int = 0

    def add_component(self, component: RewardComponent) -> None:
        """Add a reward component."""
        self._components.append(component)

    def set_potential_function(self, fn: Callable[[Any], float]) -> None:
        """Set potential function for reward shaping."""
        self._potential_fn = fn

    @abstractmethod
    def compute_task_reward(
        self,
        state: Any,
        action: Any,
        next_state: Any,
        info: dict[str, Any],
    ) -> float:
        """Compute task-specific reward component."""
        pass

    def compute_reward(
        self,
        state: Any,
        action: Any,
        next_state: Any,
        info: dict[str, Any],
    ) -> tuple[float, dict[str, float]]:
        """
        Compute total reward for a transition.

        Args:
            state: State before action
            action: Action taken
            next_state: State after action
            info: Additional information (e.g., constraint violations)

        Returns:
            Tuple of (total_reward, component_breakdown)
        """
        components = {}

        # Task completion reward
        task_reward = self.compute_task_reward(state, action, next_state, info)
        components["task"] = task_reward * self.config.task_completion_weight

        # Constraint satisfaction
        constraint_reward = self._compute_constraint_reward(state, action, next_state, info)
        components["constraint"] = constraint_reward * self.config.constraint_satisfaction_weight

        # Efficiency (negative time/resource usage)
        efficiency_reward = self._compute_efficiency_reward(state, action, next_state, info)
        components["efficiency"] = efficiency_reward * self.config.efficiency_weight

        # Risk penalty
        risk_penalty = self._compute_risk_penalty(state, action, next_state, info)
        components["risk"] = risk_penalty * self.config.risk_penalty_weight

        # Custom components
        for component in self._components:
            comp_reward = component.compute_fn(state, action, next_state, info)
            if component.clip_min is not None:
                comp_reward = max(component.clip_min, comp_reward)
            if component.clip_max is not None:
                comp_reward = min(component.clip_max, comp_reward)
            if component.is_penalty:
                comp_reward = -abs(comp_reward)
            components[component.name] = comp_reward * component.weight

        # Sum components
        total = sum(components.values())

        # Add shaping reward
        if self.config.shaping_enabled and self._potential_fn is not None:
            shaping = self._compute_shaping_reward(state, next_state)
            components["shaping"] = shaping
            total += shaping

        # Clip total reward
        total = max(self.config.reward_clip_min, min(self.config.reward_clip_max, total))

        # Track for statistics
        self._episode_rewards.append(total)
        self._step_count += 1

        return total, components

    def _compute_constraint_reward(
        self,
        state: Any,
        action: Any,
        next_state: Any,
        info: dict[str, Any],
    ) -> float:
        """Compute reward for constraint satisfaction."""
        violations = info.get("constraint_violations", [])

        if not violations:
            return 1.0  # Bonus for no violations

        # Penalty proportional to number and severity of violations
        penalty = 0.0
        for violation in violations:
            severity = violation.get("severity", 1.0)
            penalty += self.config.constraint_violation_penalty * severity

        return penalty

    def _compute_efficiency_reward(
        self,
        state: Any,
        action: Any,
        next_state: Any,
        info: dict[str, Any],
    ) -> float:
        """Compute reward for efficiency (penalize time/resources)."""
        # Time penalty
        time_penalty = self.config.time_penalty_per_step

        # Resource penalty
        resources_used = info.get("resources_used", 0.0)
        resource_penalty = -resources_used * self.config.resource_penalty_scale

        return time_penalty + resource_penalty

    def _compute_risk_penalty(
        self,
        state: Any,
        action: Any,
        next_state: Any,
        info: dict[str, Any],
    ) -> float:
        """Compute penalty for risky actions/states."""
        risk_level = info.get("risk_level", 0.0)
        return -risk_level  # Higher risk = more negative reward

    def _compute_shaping_reward(self, state: Any, next_state: Any) -> float:
        """Compute potential-based reward shaping."""
        if self._potential_fn is None:
            return 0.0

        current_potential = self._potential_fn(next_state)
        shaping = self.config.gamma * current_potential - self._last_potential
        shaping *= self.config.potential_scale

        self._last_potential = current_potential
        return shaping

    def compute_return(
        self,
        rewards: list[float],
        gamma: Optional[float] = None,
    ) -> float:
        """
        Compute discounted return from a sequence of rewards.

        Args:
            rewards: List of rewards
            gamma: Discount factor (uses config if not specified)

        Returns:
            Discounted cumulative return
        """
        if gamma is None:
            gamma = self.config.gamma

        total = 0.0
        discount = 1.0
        for r in rewards:
            total += discount * r
            discount *= gamma

        return total

    def compute_gae(
        self,
        rewards: list[float],
        values: list[float],
        next_value: float,
        gamma: Optional[float] = None,
        lam: float = 0.95,
    ) -> list[float]:
        """
        Compute Generalized Advantage Estimation.

        Args:
            rewards: List of rewards
            values: List of value estimates
            next_value: Value estimate for final state
            gamma: Discount factor
            lam: GAE lambda parameter

        Returns:
            List of advantage estimates
        """
        if gamma is None:
            gamma = self.config.gamma

        advantages = []
        gae = 0.0

        # Iterate backwards
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_v = next_value
            else:
                next_v = values[t + 1]

            delta = rewards[t] + gamma * next_v - values[t]
            gae = delta + gamma * lam * gae
            advantages.insert(0, gae)

        return advantages

    def get_episode_stats(self) -> dict[str, float]:
        """Get statistics for current episode."""
        if not self._episode_rewards:
            return {}

        return {
            "total_reward": sum(self._episode_rewards),
            "mean_reward": sum(self._episode_rewards) / len(self._episode_rewards),
            "min_reward": min(self._episode_rewards),
            "max_reward": max(self._episode_rewards),
            "steps": self._step_count,
        }

    def reset_episode(self) -> None:
        """Reset episode statistics."""
        self._episode_rewards.clear()
        self._step_count = 0
        self._last_potential = 0.0


class EMVRewardModel(RewardModel):
    """
    Reward model based on Expected Monetary Value (EMV).

    This model computes rewards by estimating the expected economic
    value of outcomes, adjusting for risk and preferences.
    """

    def __init__(
        self,
        config: RewardConfig,
        outcome_values: Optional[dict[str, float]] = None,
    ):
        super().__init__(config)
        self._outcome_values = outcome_values or {}
        self._baseline_value = 0.0

    def set_outcome_value(self, outcome: str, value: float) -> None:
        """Set the monetary value for an outcome."""
        self._outcome_values[outcome] = value

    def set_baseline(self, value: float) -> None:
        """Set baseline value for comparison."""
        self._baseline_value = value

    def compute_task_reward(
        self,
        state: Any,
        action: Any,
        next_state: Any,
        info: dict[str, Any],
    ) -> float:
        """
        Compute task reward based on EMV.

        Looks for outcome in info dict and returns corresponding value.
        """
        outcome = info.get("outcome")

        if outcome is None:
            # No outcome yet - return small progress reward
            progress = info.get("progress", 0.0)
            return progress * 0.1

        # Get outcome value
        value = self._outcome_values.get(outcome, 0.0)

        # Adjust relative to baseline
        adjusted_value = value - self._baseline_value

        # Apply probability weighting if available
        probability = info.get("outcome_probability", 1.0)

        return adjusted_value * probability

    def compute_emv(
        self,
        outcomes: list[tuple[str, float]],  # (outcome_name, probability) pairs
    ) -> float:
        """
        Compute Expected Monetary Value for a set of outcomes.

        Args:
            outcomes: List of (outcome_name, probability) tuples

        Returns:
            Expected monetary value
        """
        emv = 0.0
        for outcome, prob in outcomes:
            value = self._outcome_values.get(outcome, 0.0)
            emv += value * prob
        return emv


class MultiObjectiveRewardModel(RewardModel):
    """
    Reward model that handles multiple objectives with Pareto optimization.
    """

    def __init__(
        self,
        config: RewardConfig,
        objectives: list[str],
        objective_weights: Optional[dict[str, float]] = None,
    ):
        super().__init__(config)
        self._objectives = objectives
        self._objective_weights = objective_weights or {o: 1.0 / len(objectives) for o in objectives}
        self._objective_rewards: dict[str, list[float]] = {o: [] for o in objectives}

    def compute_task_reward(
        self,
        state: Any,
        action: Any,
        next_state: Any,
        info: dict[str, Any],
    ) -> float:
        """Compute weighted sum of objective rewards."""
        total = 0.0

        for objective in self._objectives:
            obj_reward = info.get(f"{objective}_reward", 0.0)
            weight = self._objective_weights.get(objective, 0.0)
            total += obj_reward * weight
            self._objective_rewards[objective].append(obj_reward)

        return total

    def get_pareto_front(
        self,
        solutions: list[dict[str, float]],
    ) -> list[dict[str, float]]:
        """
        Find Pareto-optimal solutions.

        Args:
            solutions: List of solution dicts mapping objectives to values

        Returns:
            List of Pareto-optimal solutions
        """
        pareto = []

        for solution in solutions:
            is_dominated = False

            for other in solutions:
                if solution == other:
                    continue

                # Check if other dominates solution
                better_in_all = all(
                    other.get(o, 0) >= solution.get(o, 0)
                    for o in self._objectives
                )
                strictly_better_in_one = any(
                    other.get(o, 0) > solution.get(o, 0)
                    for o in self._objectives
                )

                if better_in_all and strictly_better_in_one:
                    is_dominated = True
                    break

            if not is_dominated:
                pareto.append(solution)

        return pareto
