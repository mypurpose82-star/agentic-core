"""
Memory Salience Engine - Computes priority of memories

This module ensures the agent recalls what matters most by computing
dynamic salience scores based on EMV impact, risk amplification,
recency decay, and frequency reinforcement.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Optional
import math

from agentic_core.memory.memory_encoder import Memory, MemoryType


@dataclass
class SalienceConfig:
    """Configuration for salience computation."""

    # EMV impact weighting
    emv_weight: float = 0.3
    emv_scale: float = 1.0

    # Risk amplification
    risk_weight: float = 0.25
    risk_amplification_factor: float = 2.0
    critical_risk_threshold: float = 0.8

    # Recency decay
    recency_weight: float = 0.25
    recency_half_life: float = 100.0  # steps
    recency_min_factor: float = 0.1

    # Frequency reinforcement
    frequency_weight: float = 0.2
    frequency_log_base: float = 2.0
    max_frequency_bonus: float = 2.0

    # Type-specific multipliers
    type_multipliers: dict[str, float] = None

    # Context relevance
    context_match_bonus: float = 1.5
    goal_relevance_weight: float = 0.3

    # Novelty factor
    novelty_bonus: float = 1.2
    novelty_decay_rate: float = 0.95

    def __post_init__(self):
        if self.type_multipliers is None:
            self.type_multipliers = {
                "constraint": 2.0,
                "strategic": 1.5,
                "episodic": 1.0,
                "semantic": 0.8,
                "procedural": 1.2,
            }


class SalienceEngine:
    """
    Computes priority/salience of memories for retrieval.

    The salience engine dynamically adjusts memory importance based on:
    - EMV impact: How much the memory affects expected value
    - Risk amplification: Higher priority for risk-related memories
    - Recency decay: Recent memories are more salient
    - Frequency reinforcement: Often-accessed memories stay salient
    """

    def __init__(self, config: Optional[SalienceConfig] = None):
        self.config = config or SalienceConfig()
        self._current_step = 0
        self._current_context: dict[str, Any] = {}
        self._current_goals: list[str] = []
        self._emv_estimator: Optional[Callable[[Memory], float]] = None

    def set_emv_estimator(self, estimator: Callable[[Memory], float]) -> None:
        """Set function to estimate EMV impact of memories."""
        self._emv_estimator = estimator

    def set_context(self, context: dict[str, Any]) -> None:
        """Set current context for relevance calculation."""
        self._current_context = context

    def set_goals(self, goals: list[str]) -> None:
        """Set current goals for relevance calculation."""
        self._current_goals = goals

    def step(self) -> None:
        """Advance time step for recency calculations."""
        self._current_step += 1

    def compute_salience(self, memory: Memory) -> float:
        """
        Compute current salience score for a memory.

        Args:
            memory: The memory to score

        Returns:
            Salience score (higher = more important)
        """
        components = {}

        # EMV impact component
        components["emv"] = self._compute_emv_impact(memory) * self.config.emv_weight

        # Risk amplification component
        components["risk"] = self._compute_risk_factor(memory) * self.config.risk_weight

        # Recency decay component
        components["recency"] = self._compute_recency_factor(memory) * self.config.recency_weight

        # Frequency reinforcement component
        components["frequency"] = self._compute_frequency_factor(memory) * self.config.frequency_weight

        # Base salience
        base_salience = sum(components.values())

        # Apply type multiplier
        type_mult = self.config.type_multipliers.get(memory.type.value, 1.0)
        salience = base_salience * type_mult

        # Apply context relevance bonus
        if self._is_context_relevant(memory):
            salience *= self.config.context_match_bonus

        # Apply goal relevance bonus
        goal_relevance = self._compute_goal_relevance(memory)
        salience *= (1.0 + goal_relevance * self.config.goal_relevance_weight)

        # Apply immutability bonus (constraints should never be forgotten)
        if memory.decay_profile.is_immutable:
            salience = max(salience, memory.salience.base_score)

        return salience

    def compute_salience_batch(self, memories: list[Memory]) -> list[tuple[Memory, float]]:
        """
        Compute salience for multiple memories efficiently.

        Args:
            memories: List of memories to score

        Returns:
            List of (memory, salience_score) tuples, sorted by salience
        """
        scored = [(m, self.compute_salience(m)) for m in memories]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def update_memory_salience(self, memory: Memory) -> Memory:
        """
        Update a memory's salience metrics in place.

        Args:
            memory: Memory to update

        Returns:
            Updated memory
        """
        new_salience = self.compute_salience(memory)
        memory.salience.current_score = new_salience
        return memory

    def _compute_emv_impact(self, memory: Memory) -> float:
        """Compute EMV impact factor."""
        # Use custom estimator if available
        if self._emv_estimator is not None:
            return self._emv_estimator(memory) * self.config.emv_scale

        # Fall back to stored utility relevance
        emv_impact = memory.utility_relevance.get("emv_impact", 0.0)

        # Normalize to reasonable range
        return min(2.0, max(0.0, 1.0 + emv_impact * self.config.emv_scale))

    def _compute_risk_factor(self, memory: Memory) -> float:
        """Compute risk amplification factor."""
        risk_level = memory.risk_impact.get("risk_level", 0.0)

        if risk_level >= self.config.critical_risk_threshold:
            # Critical risk - maximum amplification
            return self.config.risk_amplification_factor

        # Linear amplification below threshold
        amplification = 1.0 + (risk_level / self.config.critical_risk_threshold) * (
            self.config.risk_amplification_factor - 1.0
        )

        return amplification

    def _compute_recency_factor(self, memory: Memory) -> float:
        """Compute recency decay factor."""
        # Calculate steps since last access or creation
        last_access = memory.timestamp.last_accessed or memory.timestamp.created
        steps_elapsed = self._current_step  # Simplified - would track actual step at access

        # Exponential decay with half-life
        decay = math.exp(
            -math.log(2) * steps_elapsed / self.config.recency_half_life
        )

        # Ensure minimum factor
        return max(self.config.recency_min_factor, decay)

    def _compute_frequency_factor(self, memory: Memory) -> float:
        """Compute frequency reinforcement factor."""
        access_count = memory.salience.access_count
        reinforcement_count = memory.salience.reinforcement_count

        # Combined frequency score
        total_interactions = access_count + reinforcement_count * 2

        if total_interactions == 0:
            return 1.0

        # Logarithmic scaling to prevent runaway
        frequency_bonus = math.log(1 + total_interactions, self.config.frequency_log_base)

        return min(self.config.max_frequency_bonus, 1.0 + frequency_bonus * 0.2)

    def _is_context_relevant(self, memory: Memory) -> bool:
        """Check if memory is relevant to current context."""
        if not self._current_context:
            return False

        # Check context key overlap
        context_keys = set(self._current_context.keys())
        memory_keys = set(memory.context_keys)

        if context_keys & memory_keys:
            return True

        # Check tag overlap with context
        context_tags = set(self._current_context.get("tags", []))
        memory_tags = set(memory.tags)

        if context_tags & memory_tags:
            return True

        return False

    def _compute_goal_relevance(self, memory: Memory) -> float:
        """Compute relevance to current goals."""
        if not self._current_goals:
            return 0.0

        goal_relevances = memory.utility_relevance.get("goal_relevance", [])

        if not goal_relevances:
            return 0.0

        # Find max relevance to any current goal
        max_relevance = 0.0
        goal_set = set(self._current_goals)

        for goal_rel in goal_relevances:
            if goal_rel.get("goal_id") in goal_set:
                max_relevance = max(max_relevance, goal_rel.get("relevance_score", 0.0))

        return max_relevance

    def reinforce_memory(self, memory: Memory, amount: float = 1.0) -> Memory:
        """
        Reinforce a memory (increase its salience).

        Args:
            memory: Memory to reinforce
            amount: Reinforcement amount

        Returns:
            Updated memory
        """
        memory.salience.reinforcement_count += 1
        memory.salience.base_score += amount * 0.1
        memory.salience.current_score = self.compute_salience(memory)
        return memory

    def record_access(self, memory: Memory) -> Memory:
        """
        Record that a memory was accessed.

        Args:
            memory: Accessed memory

        Returns:
            Updated memory
        """
        memory.salience.access_count += 1
        memory.timestamp.last_accessed = datetime.now()
        memory.salience.current_score = self.compute_salience(memory)
        return memory


class AdaptiveSalienceEngine(SalienceEngine):
    """
    Salience engine that adapts weights based on performance feedback.
    """

    def __init__(self, config: Optional[SalienceConfig] = None):
        super().__init__(config)
        self._weight_history: list[dict[str, float]] = []
        self._performance_history: list[float] = []
        self._learning_rate = 0.01

    def record_retrieval_performance(
        self,
        retrieved_memories: list[Memory],
        actual_usefulness: list[float],
    ) -> None:
        """
        Record how useful retrieved memories actually were.

        This feedback is used to adapt salience weights.

        Args:
            retrieved_memories: Memories that were retrieved
            actual_usefulness: How useful each memory actually was (0-1)
        """
        if len(retrieved_memories) != len(actual_usefulness):
            return

        # Calculate correlation between predicted salience and actual usefulness
        predicted = [m.salience.current_score for m in retrieved_memories]
        correlation = self._compute_correlation(predicted, actual_usefulness)

        self._performance_history.append(correlation)

        # Adapt weights if performance is poor
        if correlation < 0.5 and len(self._performance_history) > 10:
            self._adapt_weights(retrieved_memories, actual_usefulness)

    def _compute_correlation(self, x: list[float], y: list[float]) -> float:
        """Compute Pearson correlation coefficient."""
        n = len(x)
        if n < 2:
            return 0.0

        mean_x = sum(x) / n
        mean_y = sum(y) / n

        cov = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))
        std_x = math.sqrt(sum((xi - mean_x) ** 2 for xi in x))
        std_y = math.sqrt(sum((yi - mean_y) ** 2 for yi in y))

        if std_x == 0 or std_y == 0:
            return 0.0

        return cov / (std_x * std_y)

    def _adapt_weights(
        self,
        memories: list[Memory],
        usefulness: list[float],
    ) -> None:
        """Adapt weights based on feedback."""
        # Simple gradient-based adaptation
        # In practice, would use more sophisticated optimization

        current_weights = {
            "emv": self.config.emv_weight,
            "risk": self.config.risk_weight,
            "recency": self.config.recency_weight,
            "frequency": self.config.frequency_weight,
        }

        self._weight_history.append(current_weights.copy())

        # Compute gradients (simplified)
        # Would need proper gradient computation in production
        pass
