"""
Learning Update Engine - Updates models from outcomes

This is where experience compounds through:
- Policy updates
- Reward model updates
- Memory salience adjustments
- Environment model corrections
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Optional
import math


@dataclass
class LearningConfig:
    """Configuration for learning updates."""

    # Learning rates
    policy_learning_rate: float = 0.01
    reward_learning_rate: float = 0.001
    salience_learning_rate: float = 0.05
    environment_learning_rate: float = 0.01

    # Update frequency
    update_every_n_steps: int = 1
    batch_size: int = 32

    # Experience replay
    use_experience_replay: bool = True
    replay_buffer_size: int = 10000
    prioritized_replay: bool = True

    # Regularization
    l2_regularization: float = 0.0001
    gradient_clip: float = 1.0

    # Adaptation speed control
    min_learning_rate: float = 0.0001
    learning_rate_decay: float = 0.9999
    adaptive_learning_rate: bool = True

    # Confidence-based learning
    require_min_confidence: float = 0.5
    weight_by_outcome_confidence: bool = True


@dataclass
class Experience:
    """A single experience for learning."""

    state: Any
    action: Any
    reward: float
    next_state: Any
    done: bool

    # Metadata
    timestamp: datetime = field(default_factory=datetime.now)
    confidence: float = 1.0
    predicted_reward: Optional[float] = None
    policy_version: Optional[str] = None

    # Priority for replay
    td_error: Optional[float] = None
    priority: float = 1.0


@dataclass
class LearningUpdate:
    """Result of a learning update."""

    update_type: str  # policy, reward, salience, environment
    parameters_updated: int
    loss_before: float
    loss_after: float
    improvement: float
    timestamp: datetime = field(default_factory=datetime.now)


class ExperienceReplayBuffer:
    """Buffer for experience replay."""

    def __init__(self, capacity: int, prioritized: bool = True):
        self.capacity = capacity
        self.prioritized = prioritized
        self._buffer: list[Experience] = []
        self._position = 0
        self._priorities: list[float] = []
        self._alpha = 0.6  # Priority exponent
        self._beta = 0.4  # Importance sampling weight

    def add(self, experience: Experience) -> None:
        """Add experience to buffer."""
        max_priority = max(self._priorities) if self._priorities else 1.0

        if len(self._buffer) < self.capacity:
            self._buffer.append(experience)
            self._priorities.append(max_priority)
        else:
            self._buffer[self._position] = experience
            self._priorities[self._position] = max_priority

        self._position = (self._position + 1) % self.capacity

    def sample(self, batch_size: int) -> tuple[list[Experience], list[int], list[float]]:
        """
        Sample experiences from buffer.

        Returns:
            Tuple of (experiences, indices, importance_weights)
        """
        import random

        if len(self._buffer) < batch_size:
            batch_size = len(self._buffer)

        if self.prioritized and sum(self._priorities) > 0:
            # Prioritized sampling
            probs = [p ** self._alpha for p in self._priorities]
            total = sum(probs)
            probs = [p / total for p in probs]

            indices = random.choices(range(len(self._buffer)), weights=probs, k=batch_size)

            # Importance sampling weights
            min_prob = min(probs)
            weights = [(len(self._buffer) * probs[i]) ** (-self._beta) for i in indices]
            max_weight = (len(self._buffer) * min_prob) ** (-self._beta)
            weights = [w / max_weight for w in weights]

        else:
            # Uniform sampling
            indices = random.sample(range(len(self._buffer)), batch_size)
            weights = [1.0] * batch_size

        experiences = [self._buffer[i] for i in indices]
        return experiences, indices, weights

    def update_priorities(self, indices: list[int], td_errors: list[float]) -> None:
        """Update priorities based on TD errors."""
        for idx, error in zip(indices, td_errors):
            self._priorities[idx] = abs(error) + 0.01  # Small constant for stability

    def __len__(self) -> int:
        return len(self._buffer)


class LearningEngine:
    """
    Updates models from outcomes.

    This is where experience compounds - the learning engine
    updates all agent models based on observed outcomes.
    """

    def __init__(self, config: Optional[LearningConfig] = None):
        self.config = config or LearningConfig()

        # Experience replay buffer
        self._replay_buffer = ExperienceReplayBuffer(
            capacity=self.config.replay_buffer_size,
            prioritized=self.config.prioritized_replay,
        )

        # Learning statistics
        self._total_updates = 0
        self._step_count = 0
        self._update_history: list[LearningUpdate] = []

        # Current learning rates (can be adapted)
        self._current_lr = {
            "policy": self.config.policy_learning_rate,
            "reward": self.config.reward_learning_rate,
            "salience": self.config.salience_learning_rate,
            "environment": self.config.environment_learning_rate,
        }

        # Model references (set by agent)
        self._policy_updater: Optional[Callable[[list[Experience]], LearningUpdate]] = None
        self._reward_updater: Optional[Callable[[list[Experience]], LearningUpdate]] = None
        self._salience_updater: Optional[Callable[[list[Experience]], LearningUpdate]] = None
        self._environment_updater: Optional[Callable[[list[Experience]], LearningUpdate]] = None

    def set_policy_updater(self, updater: Callable[[list[Experience]], LearningUpdate]) -> None:
        """Set the policy update function."""
        self._policy_updater = updater

    def set_reward_updater(self, updater: Callable[[list[Experience]], LearningUpdate]) -> None:
        """Set the reward model update function."""
        self._reward_updater = updater

    def set_salience_updater(self, updater: Callable[[list[Experience]], LearningUpdate]) -> None:
        """Set the memory salience update function."""
        self._salience_updater = updater

    def set_environment_updater(self, updater: Callable[[list[Experience]], LearningUpdate]) -> None:
        """Set the environment model update function."""
        self._environment_updater = updater

    def record_experience(self, experience: Experience) -> None:
        """Record an experience for learning."""
        # Calculate prediction error if predicted reward available
        if experience.predicted_reward is not None:
            experience.td_error = abs(experience.reward - experience.predicted_reward)
            experience.priority = experience.td_error + 0.01

        self._replay_buffer.add(experience)
        self._step_count += 1

    def step(self) -> list[LearningUpdate]:
        """
        Perform learning update if conditions are met.

        Returns:
            List of learning updates performed
        """
        updates = []

        # Check if we should update
        if self._step_count % self.config.update_every_n_steps != 0:
            return updates

        if len(self._replay_buffer) < self.config.batch_size:
            return updates

        # Sample experiences
        experiences, indices, weights = self._replay_buffer.sample(
            self.config.batch_size
        )

        # Filter by confidence if required
        if self.config.require_min_confidence > 0:
            experiences = [
                e for e in experiences
                if e.confidence >= self.config.require_min_confidence
            ]

        if not experiences:
            return updates

        # Perform updates
        if self._policy_updater:
            update = self._update_with_weights(
                self._policy_updater,
                experiences,
                weights if self.config.weight_by_outcome_confidence else None,
                "policy",
            )
            if update:
                updates.append(update)

        if self._reward_updater:
            update = self._update_with_weights(
                self._reward_updater,
                experiences,
                weights if self.config.weight_by_outcome_confidence else None,
                "reward",
            )
            if update:
                updates.append(update)

        if self._salience_updater:
            update = self._update_with_weights(
                self._salience_updater,
                experiences,
                weights if self.config.weight_by_outcome_confidence else None,
                "salience",
            )
            if update:
                updates.append(update)

        if self._environment_updater:
            update = self._update_with_weights(
                self._environment_updater,
                experiences,
                weights if self.config.weight_by_outcome_confidence else None,
                "environment",
            )
            if update:
                updates.append(update)

        # Update priorities in buffer
        if self.config.prioritized_replay:
            td_errors = [e.td_error or 0.0 for e in experiences]
            self._replay_buffer.update_priorities(indices[:len(td_errors)], td_errors)

        # Decay learning rates
        if self.config.adaptive_learning_rate:
            self._decay_learning_rates()

        self._total_updates += len(updates)
        self._update_history.extend(updates)

        return updates

    def _update_with_weights(
        self,
        updater: Callable[[list[Experience]], LearningUpdate],
        experiences: list[Experience],
        weights: Optional[list[float]],
        update_type: str,
    ) -> Optional[LearningUpdate]:
        """Perform update with optional importance weights."""
        try:
            # Apply importance weights to experience rewards
            if weights:
                weighted_experiences = []
                for exp, weight in zip(experiences, weights):
                    weighted_exp = Experience(
                        state=exp.state,
                        action=exp.action,
                        reward=exp.reward * weight,
                        next_state=exp.next_state,
                        done=exp.done,
                        confidence=exp.confidence,
                        predicted_reward=exp.predicted_reward,
                    )
                    weighted_experiences.append(weighted_exp)
                experiences = weighted_experiences

            update = updater(experiences)
            return update

        except Exception as e:
            # Log error but don't crash
            return None

    def _decay_learning_rates(self) -> None:
        """Decay learning rates."""
        for key in self._current_lr:
            self._current_lr[key] = max(
                self.config.min_learning_rate,
                self._current_lr[key] * self.config.learning_rate_decay,
            )

    def get_learning_rate(self, update_type: str) -> float:
        """Get current learning rate for update type."""
        return self._current_lr.get(update_type, 0.01)

    def get_statistics(self) -> dict[str, Any]:
        """Get learning statistics."""
        return {
            "total_updates": self._total_updates,
            "step_count": self._step_count,
            "buffer_size": len(self._replay_buffer),
            "current_learning_rates": self._current_lr.copy(),
            "recent_improvements": self._compute_recent_improvements(),
        }

    def _compute_recent_improvements(self, n_recent: int = 100) -> dict[str, float]:
        """Compute average improvement for recent updates."""
        recent = self._update_history[-n_recent:]
        if not recent:
            return {}

        improvements = {}
        for update_type in ["policy", "reward", "salience", "environment"]:
            type_updates = [u for u in recent if u.update_type == update_type]
            if type_updates:
                improvements[update_type] = sum(u.improvement for u in type_updates) / len(type_updates)

        return improvements


class OnlineLearner:
    """
    Simple online learning for immediate updates.

    Uses exponential moving average for quick adaptation.
    """

    def __init__(self, alpha: float = 0.1):
        """
        Args:
            alpha: Learning rate (0-1). Higher = faster adaptation.
        """
        self.alpha = alpha
        self._estimates: dict[str, float] = {}
        self._counts: dict[str, int] = {}

    def update(self, key: str, value: float) -> float:
        """
        Update estimate for a key.

        Args:
            key: Identifier for the estimate
            value: New observed value

        Returns:
            Updated estimate
        """
        if key not in self._estimates:
            self._estimates[key] = value
            self._counts[key] = 1
        else:
            self._estimates[key] += self.alpha * (value - self._estimates[key])
            self._counts[key] += 1

        return self._estimates[key]

    def get_estimate(self, key: str, default: float = 0.0) -> float:
        """Get current estimate for a key."""
        return self._estimates.get(key, default)

    def get_confidence(self, key: str) -> float:
        """Get confidence in estimate based on sample count."""
        count = self._counts.get(key, 0)
        # Confidence increases with samples but saturates
        return 1.0 - math.exp(-count / 10)


class QLearner:
    """
    Simple Q-learning for action value estimation.
    """

    def __init__(
        self,
        learning_rate: float = 0.1,
        discount_factor: float = 0.99,
        initial_value: float = 0.0,
    ):
        self.alpha = learning_rate
        self.gamma = discount_factor
        self.initial_value = initial_value
        self._q_table: dict[tuple, dict[Any, float]] = {}

    def get_q_value(self, state: Any, action: Any) -> float:
        """Get Q-value for state-action pair."""
        state_key = self._state_to_key(state)
        if state_key not in self._q_table:
            return self.initial_value
        return self._q_table[state_key].get(action, self.initial_value)

    def update(
        self,
        state: Any,
        action: Any,
        reward: float,
        next_state: Any,
        done: bool,
    ) -> float:
        """
        Update Q-value based on experience.

        Returns:
            TD error
        """
        state_key = self._state_to_key(state)
        next_state_key = self._state_to_key(next_state)

        # Initialize state if needed
        if state_key not in self._q_table:
            self._q_table[state_key] = {}

        current_q = self.get_q_value(state, action)

        # Compute target
        if done:
            target = reward
        else:
            next_q_values = self._q_table.get(next_state_key, {})
            max_next_q = max(next_q_values.values()) if next_q_values else self.initial_value
            target = reward + self.gamma * max_next_q

        # Update
        td_error = target - current_q
        new_q = current_q + self.alpha * td_error
        self._q_table[state_key][action] = new_q

        return td_error

    def get_best_action(self, state: Any) -> Optional[Any]:
        """Get best action for a state."""
        state_key = self._state_to_key(state)
        q_values = self._q_table.get(state_key, {})
        if not q_values:
            return None
        return max(q_values.keys(), key=lambda a: q_values[a])

    def _state_to_key(self, state: Any) -> tuple:
        """Convert state to hashable key."""
        if isinstance(state, (list, tuple)):
            return tuple(state)
        if isinstance(state, dict):
            return tuple(sorted(state.items()))
        return (state,)
